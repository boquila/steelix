//! Each block shares a key tile. Scores and probabilities stay on the GPU
//! in block-local storage, which is reused for the final partial products.
use crate::exp;
use cuda_device::{SharedArray, device, float::fma_rn_f32, kernel, thread, vector::F32x4, warp};

/// # Safety
/// Launch batch * heads * ceil(queries / 8) blocks of 256 threads.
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
    static mut QUERIES: SharedArray<F32x4, 128> = SharedArray::UNINIT;
    static mut TILE: SharedArray<F32x4, 640> = SharedArray::UNINIT;
    let panel = unsafe { SharedArray::as_raw_mut_ptr(&raw mut QUERIES) };
    let tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TILE) };
    unsafe { compute::<8>(q, k, v, dst, tokens, queries, heads, scale, panel, tile) };
}

/// Share each key and value load across twice as many queries.
///
/// # Safety
/// Same dimensions and buffer requirements as [`attention64`]. Launch
/// batch * heads * ceil(queries / 16) blocks of 256 threads.
#[kernel]
pub unsafe fn attention64_wide(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    dst: *mut f32,
    tokens: u32,
    queries: u32,
    heads: u32,
    scale: f32,
) {
    static mut QUERIES: SharedArray<F32x4, 256> = SharedArray::UNINIT;
    static mut TILE: SharedArray<F32x4, 1280> = SharedArray::UNINIT;
    let panel = unsafe { SharedArray::as_raw_mut_ptr(&raw mut QUERIES) };
    let tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TILE) };
    unsafe { compute::<16>(q, k, v, dst, tokens, queries, heads, scale, panel, tile) };
}

// Both variants keep four independent key groups and the same FP32 order.
// Each block needs ROWS * 64 floats for queries and ROWS * 320 for scores.
#[device]
unsafe fn compute<const ROWS: usize>(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    dst: *mut f32,
    tokens: u32,
    queries: u32,
    heads: u32,
    scale: f32,
    panel: *mut F32x4,
    tile: *mut F32x4,
) {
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
    let vbase = (sample * tokens + channel) * 64 + col;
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

    // A warp reads consecutive keys. Apply the scale after all 64 terms.
    let mut key = tid;
    while key < tokens {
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
        key += 256;
    }
    thread::sync_threads();

    // Each warp normalizes one or two rows in the same reduction order as
    // the separate softmax kernel. No padding enters the sum.
    for t in 0..ROWS as u32 / 8 {
        let base = (tid / 32 + t * 8) * 320 + lane;
        let mut logits = [f32::NEG_INFINITY; 10];
        let mut peak = f32::NEG_INFINITY;
        #[unroll]
        for i in 0..10 {
            if lane + i as u32 * 32 < tokens {
                logits[i] = unsafe { *scores.add(base as usize + i * 32) };
                peak = peak.max(logits[i]);
            }
        }
        peak = warp::reduce_max_f32(peak);
        let mut sum = 0.0;
        #[unroll]
        for i in 0..10 {
            if lane + i as u32 * 32 < tokens {
                logits[i] = exp(logits[i] - peak);
                sum += logits[i];
            }
        }
        let inv = 1.0 / warp::reduce_sum_f32(sum);
        #[unroll]
        for i in 0..10 {
            if lane + i as u32 * 32 < tokens {
                unsafe { *scores.add(base as usize + i * 32) = logits[i] * inv };
            }
        }
    }
    thread::sync_threads();

    // Four groups split the keys. Each lane reuses one channel of V across
    // the tile, reading four adjacent probabilities in one load.
    let mut total = [0.0; ROWS];
    let mut key = group * 4;
    while key + 4 <= tokens {
        let mut values = [0.0; 4];
        #[unroll]
        for j in 0..4 {
            let offset = vbase + (key + j as u32) * stride;
            values[j] = unsafe { *v.add(offset as usize) };
        }
        #[unroll]
        for r in 0..ROWS {
            let weight = unsafe { *tile.add(r * 80 + key as usize / 4) };
            #[unroll]
            for j in 0..4 {
                total[r] = fma_rn_f32(weight.0[j], values[j], total[r]);
            }
        }
        key += 16;
    }
    while key < tokens {
        let x = unsafe { *v.add((vbase + key * stride) as usize) };
        #[unroll]
        for r in 0..ROWS {
            let p = unsafe { *scores.add(r * 320 + key as usize) };
            total[r] = fma_rn_f32(p, x, total[r]);
        }
        key += 1;
    }
    thread::sync_threads();

    // Every probability has been consumed. Reuse its space for four
    // partial products per output, then write complete rows.
    #[unroll]
    for r in 0..ROWS {
        unsafe { *scores.add(r * 256 + tid as usize) = total[r] };
    }
    thread::sync_threads();
    for h in 0..ROWS as u32 / 4 {
        let row = group + h * 4;
        if first + row < queries {
            let mut y = 0.0;
            #[unroll]
            for g in 0..4u32 {
                y += unsafe { *scores.add((row * 256 + g * 64 + col) as usize) };
            }
            let out = (sample * queries + channel) * 64 + (first + row) * stride + col;
            unsafe { *dst.add(out as usize) = y };
        }
    }
}
