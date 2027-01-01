//! Each block shares a key tile. Scores and probabilities stay on the GPU
//! in block-local storage, which is reused for the final partial products.
mod channel;
mod long;

use crate::exp;
use cuda_device::{
    SharedArray, device,
    float::fma_rn_f32,
    kernel, thread,
    vector::{F32x2, F32x4},
    warp,
};

/// # Safety
/// Launch batch * heads * ceil(queries / 8) blocks of 256, 288 or 320
/// threads. Use at least one thread for every key.
/// Queries are [batch, heads, queries, 64], keys [batch, heads, 64, tokens],
/// values [batch, tokens, heads, 64], output [batch, queries, heads, 64].
/// For head-major values and output, pass heads = 1 and fold heads into batch.
/// Require positive dimensions, at most 320 tokens and 2^28 floats per
/// array. Output cannot alias an input.
#[kernel]
pub unsafe fn attention64(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    dst: *mut f32,
    tokens: u32,
    queries: u32,
    heads: u32,
    scale: f32,
) {
    unsafe { compute::<8, false>(q, k, v, dst, tokens, queries, heads, scale) };
}

macro_rules! wide_attention {
    ($name:ident, $packed:literal) => {
        /// Share each key and value load across twice as many queries.
        ///
        /// # Safety
        /// Same dimensions and buffer requirements as [`attention64`]. Launch
        /// batch * heads * ceil(queries / 16) blocks of the same size.
        /// Packed keys have shape [batch, heads, 16, tokens, 4], aligned to 16
        /// bytes, and require at least 128 tokens.
        #[kernel]
        pub unsafe fn $name(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            dst: *mut f32,
            tokens: u32,
            queries: u32,
            heads: u32,
            scale: f32,
        ) {
            unsafe { compute::<16, $packed>(q, k, v, dst, tokens, queries, heads, scale) };
        }
    };
}
wide_attention!(attention64_wide, false);
wide_attention!(attention64_packed, true);

// All variants keep four independent key groups and the same FP32 order.
// Each block needs ROWS * 64 floats for queries and ROWS * 320 for scores.
// Keep shared addresses local so loads use the shared-memory address space.
#[device]
unsafe fn compute<const ROWS: usize, const PACKED: bool>(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    dst: *mut f32,
    tokens: u32,
    queries: u32,
    heads: u32,
    scale: f32,
) {
    let panel = if ROWS == 8 {
        static mut NARROW: SharedArray<F32x4, 768> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut NARROW) }
    } else {
        static mut WIDE: SharedArray<F32x4, 1536> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut WIDE) }
    };
    let tile = unsafe { panel.add(ROWS * 16) };
    let scores = tile.cast::<f32>();
    let tid = thread::threadIdx_x();
    let lane = warp::lane_id();
    let group = tid / 64;
    let col = tid % 64;
    let tiles = queries.div_ceil(ROWS as u32);
    let head = thread::blockIdx_x() / tiles;
    let first = thread::blockIdx_x() % tiles * ROWS as u32;
    let channel = head % heads;
    let sample = head - channel;
    let stride = heads * 64;

    // Transpose groups of four queries into a vector per channel.
    // Duplicate the last partial row and suppress its stores below.
    if tid < ROWS as u32 * 16 {
        let mut x = [0.0; 4];
        #[unroll]
        for r in 0..4 {
            let row = (first + group * 4 + r as u32).min(queries - 1);
            let index = (head * queries + row) * 64 + col;
            x[r] = unsafe { *q.add(index as usize) };
        }
        unsafe { *panel.add(tid as usize) = F32x4(x) };
    }
    thread::sync_threads();

    if PACKED {
        // Two warps cover 64 keys, one warp per eight query rows. For
        // up to 32 remaining keys, one warp splits the rows across its halves.
        let short = tid / 64 * 64 + 32 >= tokens;
        let width = if short { 16 } else { 32 };
        let key = if short {
            tid / 32 * 32 + lane % 16
        } else {
            tid / 64 * 64 + lane
        };
        let first_row = if short {
            lane as usize / 16 * 8
        } else {
            tid as usize / 32 % 2 * 8
        };
        if key < tokens {
            let next = (key + width).min(tokens - 1);
            let mut dots = [0.0; 16];
            #[unroll(2)]
            for vec in 0..16u32 {
                let at = (head * 16 + vec) * tokens;
                let x = unsafe { *k.cast::<F32x4>().add((at + key) as usize) };
                let z = unsafe { *k.cast::<F32x4>().add((at + next) as usize) };
                #[unroll]
                for d in 0..4 {
                    #[unroll]
                    for h in 0..2 {
                        let y =
                            unsafe { *panel.add((first_row / 4 + h) * 64 + vec as usize * 4 + d) };
                        #[unroll]
                        for j in 0..4 {
                            let r = h * 4 + j;
                            dots[r] = fma_rn_f32(y.0[j], x.0[d], dots[r]);
                            dots[r + 8] = fma_rn_f32(y.0[j], z.0[d], dots[r + 8]);
                        }
                    }
                }
            }
            #[unroll]
            for r in 0..8 {
                let at = (first_row + r) * 320 + key as usize;
                unsafe { *scores.add(at) = dots[r] * scale };
                if key + width < tokens {
                    unsafe { *scores.add(at + width as usize) = dots[r + 8] * scale };
                }
            }
        }
    } else {
        // A warp reads consecutive keys. Apply the scale after all 64 terms.
        let key = tid;
        if key < tokens {
            let start = head * 64 * tokens + key;
            let mut dots = [0.0; ROWS];
            #[unroll(8)]
            for d in 0..64u32 {
                let x = unsafe { *k.add((start + d * tokens) as usize) };
                #[unroll]
                for h in 0..ROWS / 4 {
                    let y = unsafe { *panel.add(h * 64 + d as usize) };
                    #[unroll]
                    for j in 0..4 {
                        dots[h * 4 + j] = fma_rn_f32(y.0[j], x, dots[h * 4 + j]);
                    }
                }
            }
            #[unroll]
            for r in 0..ROWS {
                unsafe { *scores.add(r * 320 + key as usize) = dots[r] * scale };
            }
        }
    }
    thread::sync_threads();

    // Extra warps only compute scores. They still cross every barrier.
    // The first eight warps normalize rows in the same reduction order as
    // the separate softmax kernel. No padding enters the sum.
    if tid < 256 {
        for t in 0..ROWS as u32 / 8 {
            let base = (tid / 32 + t * 8) * 320 + lane;
            let mut logits = [f32::NEG_INFINITY; 10];
            let mut peak = f32::NEG_INFINITY;
            #[unroll]
            for i in 0..10 {
                if (PACKED && i < 4) || lane + i as u32 * 32 < tokens {
                    logits[i] = unsafe { *scores.add(base as usize + i * 32) };
                    peak = peak.max(logits[i]);
                }
            }
            peak = warp::reduce_max_f32(peak);
            let mut sum = 0.0;
            #[unroll]
            for i in 0..10 {
                if (PACKED && i < 4) || lane + i as u32 * 32 < tokens {
                    logits[i] = exp(logits[i] - peak);
                    sum += logits[i];
                }
            }
            let inv = 1.0 / warp::reduce_sum_f32(sum);
            #[unroll]
            for i in 0..10 {
                // Padding fits in the tile. The value loop reads only real keys.
                unsafe { *scores.add(base as usize + i * 32) = logits[i] * inv };
            }
        }
    }
    thread::sync_threads();

    // A warp owns two adjacent channels per lane and half the queries.
    // Each probability now contributes to both values in a pair. Keep
    // the same four groups of keys and the original FP32 summation order.
    let start = (tid as usize / 32 % 2) * (ROWS / 2);
    let vbase = (sample * tokens + channel) * 64 + 2 * lane;
    let mut total = [0.0; ROWS];
    let mut key = if tid < 256 { group * 4 } else { tokens };
    while key + 4 <= tokens {
        let mut values = [F32x2([0.0; 2]); 4];
        #[unroll]
        for j in 0..4 {
            let at = vbase + (key + j as u32) * stride;
            values[j] = unsafe { *v.add(at as usize).cast::<F32x2>() };
        }
        #[unroll]
        for r in 0..ROWS / 2 {
            let p = unsafe { *tile.add((r + start) * 80 + key as usize / 4) };
            #[unroll]
            for j in 0..4 {
                #[unroll]
                for d in 0..2 {
                    let acc = &mut total[r * 2 + d];
                    *acc = fma_rn_f32(p.0[j], values[j].0[d], *acc);
                }
            }
        }
        key += 16;
    }
    while key < tokens {
        let at = vbase + key * stride;
        let x = unsafe { *v.add(at as usize).cast::<F32x2>() };
        #[unroll]
        for r in 0..ROWS / 2 {
            let p = unsafe { *scores.add((r + start) * 320 + key as usize) };
            #[unroll]
            for d in 0..2 {
                let acc = &mut total[r * 2 + d];
                *acc = fma_rn_f32(p, x.0[d], *acc);
            }
        }
        key += 1;
    }
    thread::sync_threads();

    // All probabilities have been consumed. Reuse that space to sum
    // four partial products per output and write full four-channel vectors.
    if tid < 256 {
        #[unroll]
        for r in 0..ROWS / 2 {
            let at = (r + start) * 128 + (group * 32 + lane) as usize;
            let pair = F32x2([total[r * 2], total[r * 2 + 1]]);
            unsafe { *scores.cast::<F32x2>().add(at) = pair };
        }
    }
    thread::sync_threads();
    let row = tid / 16;
    let col = tid % 16;
    if row < ROWS as u32 && first + row < queries {
        let mut answer = F32x4([0.; 4]);
        #[unroll]
        for g in 0..4u32 {
            let x = unsafe { *tile.add((row * 64 + g * 16 + col) as usize) };
            #[unroll]
            for j in 0..4 {
                answer.0[j] += x.0[j];
            }
        }
        let out = (sample * queries + channel) * 64 + (first + row) * stride + col * 4;
        unsafe { *dst.add(out as usize).cast::<F32x4>() = answer };
    }
}
