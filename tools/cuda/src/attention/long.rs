//! Six 256-key groups. Eight complete rows of probabilities fit in a
//! 48 KiB tile, reused first for queries and finally for partial results.
use crate::exp;
use cuda_device::{
    SharedArray,
    float::{add_rn_f32, fma_rn_f32},
    kernel, thread,
    vector::{F32x2, F32x4},
    warp,
};

const PITCH: usize = 1536 / 4;

/// # Safety
/// Launch heads * ceil(queries / 8) blocks of 384 threads. Q and output
/// are [heads, queries, 64], K is [heads, 64, tokens] and V is
/// [heads, tokens, 64]. Positive dimensions, 1280 < tokens <= 1536,
/// tokens divisible by four. Require 16-byte alignment, disjoint output
/// and at most 2^28 floats per tensor. No score bias or multiplier.
#[kernel]
pub unsafe fn attention64_long(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    queries: u32,
    tokens: u32,
) {
    static mut TILE: SharedArray<F32x4, 3072> = SharedArray::UNINIT;
    let tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TILE) };
    let tid = thread::threadIdx_x();
    let lane = warp::lane_id();
    let block = thread::blockIdx_x();
    let per_head = queries.div_ceil(8);
    let head = block / per_head;
    let first = block % per_head * 8;

    // Two vectors per channel, each covering four adjacent queries.
    // Duplicate the last partial row and suppress its stores below.
    if tid < 128 {
        let mut x = [0.; 4];
        #[unroll]
        for r in 0..4 {
            let row = (first + tid / 64 * 4 + r as u32).min(queries - 1);
            let at = (head * queries + row) * 64 + tid % 64;
            x[r] = unsafe { *q.add(at as usize) };
        }
        unsafe { *tile.add(tid as usize) = F32x4(x) };
    }
    thread::sync_threads();

    // Four consecutive keys per lane. Finish all reads of the queries
    // before replacing them by the 8 x tokens score matrix.
    let vectors = tokens / 4;
    let mut dots = [[0.; 4]; 8];
    if tid < vectors {
        #[unroll(4)]
        for d in 0..64u32 {
            let at = (head * 64 + d) * vectors + tid;
            let keys = unsafe { *k.cast::<F32x4>().add(at as usize) };
            #[unroll]
            for h in 0..2 {
                let query = unsafe { *tile.add(h * 64 + d as usize) };
                #[unroll]
                for i in 0..4 {
                    #[unroll]
                    for j in 0..4 {
                        let s = &mut dots[h * 4 + i][j];
                        *s = fma_rn_f32(query.0[i], keys.0[j], *s);
                    }
                }
            }
        }
    }
    thread::sync_threads();
    if tid < vectors {
        #[unroll]
        for r in 0..8 {
            #[unroll]
            for j in 0..4 {
                dots[r][j] = add_rn_f32(0., dots[r][j]);
            }
            unsafe { *tile.add(r * PITCH + tid as usize) = F32x4(dots[r]) };
        }
    }
    thread::sync_threads();

    // Eight warps perform a row each, in the standalone softmax order.
    // The first 40 values of every lane are always present.
    if tid < 256 {
        let base = tid as usize / 32 * PITCH * 4 + lane as usize;
        let row = unsafe { tile.cast::<f32>().add(base) };
        let mut logits = [0.; 48];
        let mut peak = f32::NEG_INFINITY;
        #[unroll]
        for i in 0..48 {
            if i < 40 || lane + i as u32 * 32 < tokens {
                logits[i] = unsafe { *row.add(i * 32) };
                peak = peak.max(logits[i]);
            }
        }
        peak = warp::reduce_max_f32(peak);
        let mut sum = 0.;
        #[unroll]
        for i in 0..48 {
            if i < 40 || lane + i as u32 * 32 < tokens {
                logits[i] = exp(logits[i] - peak);
                sum += logits[i];
            }
        }
        let inv = 1. / warp::reduce_sum_f32(sum);
        #[unroll]
        for i in 0..48 {
            if i < 40 || lane + i as u32 * 32 < tokens {
                unsafe { *row.add(i * 32) = logits[i] * inv };
            }
        }
    }
    thread::sync_threads();

    // Adjacent channels share the same probability. Keep six independent
    // partial products and combine them only after the final key.
    let group = tid / 64;
    let start = tid as usize / 32 % 2 * 4;
    let begin = group * 256;
    let count = (tokens - begin).min(256);
    let mut partial = [[0.; 2]; 4];
    #[unroll(4)]
    for j in 0..count / 4 {
        let key = begin + j * 4;
        let base = (head * tokens + key) * 32 + lane;
        let mut values = [F32x2([0.; 2]); 4];
        #[unroll]
        for t in 0..4 {
            values[t] = unsafe { *v.cast::<F32x2>().add(base as usize + t * 32) };
        }
        #[unroll]
        for r in 0..4 {
            let p = unsafe { *tile.add((start + r) * PITCH + key as usize / 4) };
            #[unroll]
            for t in 0..4 {
                #[unroll]
                for d in 0..2 {
                    partial[r][d] = fma_rn_f32(p.0[t], values[t].0[d], partial[r][d]);
                }
            }
        }
    }
    if count % 8 == 4 {
        #[unroll]
        for r in 0..4 {
            #[unroll]
            for d in 0..2 {
                #[unroll]
                for _ in 0..4 {
                    partial[r][d] = fma_rn_f32(0., 0., partial[r][d]);
                }
            }
        }
    }
    thread::sync_threads();
    #[unroll]
    for r in 0..4 {
        let offset = (start + r) * 192 + (group * 32 + lane) as usize;
        unsafe { *tile.cast::<F32x2>().add(offset) = F32x2(partial[r]) };
    }
    thread::sync_threads();

    // Combine all six groups from left to right, exactly as matmul.
    let row = tid / 16;
    let col = tid % 16;
    if row < 8 && first + row < queries {
        let mut y = [0.; 4];
        #[unroll]
        for g in 0..6u32 {
            let part = unsafe { *tile.add((row * 96 + g * 16 + col) as usize) };
            #[unroll]
            for i in 0..4 {
                y[i] = add_rn_f32(y[i], part.0[i]);
            }
        }
        let at = (head * queries + first + row) * 16 + col;
        unsafe { *out.cast::<F32x4>().add(at as usize) = F32x4(y) };
    }
}
