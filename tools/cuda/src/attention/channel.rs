//! Channel-first values and output. A block keeps eight complete attention
//! rows in shared memory, including the probabilities used by the last dot.
use crate::exp;
use cuda_device::{
    SharedArray,
    float::{add_rn_f32, fma_rn_f32, mul_rn_f32},
    kernel, thread,
    vector::F32x4,
    warp,
};

// An extra vector keeps the two four-row halves on separate banks.
const PITCH: usize = 1024 / 4 + 1;

/// # Safety
/// Launch heads * (queries / 8) blocks of 256 threads. Queries are
/// [heads, queries, 32], keys and values [heads, 32, tokens], output
/// [heads, 32, queries]. Scale holds one float. Use disjoint output
/// and 16-byte aligned tensors with at most 2^28 floats each. Counts
/// are positive, queries divisible by eight and tokens one to four
/// complete groups of 256.
#[kernel]
pub unsafe fn channel_attention32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    scale: *const f32,
    out: *mut f32,
    queries: u32,
    tokens: u32,
) {
    static mut QUERIES: SharedArray<F32x4, 64> = SharedArray::UNINIT;
    static mut SCORES: SharedArray<F32x4, 2056> = SharedArray::UNINIT;
    let panel = unsafe { SharedArray::as_raw_mut_ptr(&raw mut QUERIES) };
    let scores = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCORES) };
    let tid = thread::threadIdx_x();
    let lane = warp::lane_id();
    let first = thread::blockIdx_x() * 8;
    let head = first / queries;
    let groups = tokens / 256;
    let vectors = tokens / 4;

    // Transpose groups of four queries into a vector per channel.
    if tid < 64 {
        let mut x = [0.; 4];
        #[unroll]
        for r in 0..4 {
            let row = first + tid / 32 * 4 + r as u32;
            x[r] = unsafe { *q.add((row * 32 + lane) as usize) };
        }
        unsafe { *panel.add(tid as usize) = F32x4(x) };
    }
    thread::sync_threads();

    // Each lane owns four consecutive keys for all eight queries.
    // Match matmul_pipeline's one group, including its add to +0.
    if tid < vectors {
        let mut dots = [[0.; 4]; 8];
        #[unroll(4)]
        for d in 0..32u32 {
            let at = (head * 32 + d) * vectors + tid;
            let keys = unsafe { *k.cast::<F32x4>().add(at as usize) };
            #[unroll]
            for h in 0..2 {
                let query = unsafe { *panel.add(h * 32 + d as usize) };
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
        let factor = unsafe { *scale };
        #[unroll]
        for r in 0..8 {
            #[unroll]
            for j in 0..4 {
                dots[r][j] = mul_rn_f32(add_rn_f32(0., dots[r][j]), factor);
            }
            unsafe { *scores.add(r * PITCH + tid as usize) = F32x4(dots[r]) };
        }
    }
    thread::sync_threads();

    // One warp per query. Visit every term in the order of softmax,
    // caching the exponentials instead of evaluating them twice.
    let base = tid as usize / 32 * PITCH * 4 + lane as usize;
    let row = unsafe { scores.cast::<f32>().add(base) };
    let mut logits = [0.; 32];
    let mut peak = f32::NEG_INFINITY;
    #[unroll]
    for i in 0..32 {
        if i * 32 < tokens as usize {
            logits[i] = unsafe { *row.add(i * 32) };
            peak = peak.max(logits[i]);
        }
    }
    peak = warp::reduce_max_f32(peak);
    let mut sum = 0.;
    #[unroll]
    for i in 0..32 {
        if i * 32 < tokens as usize {
            logits[i] = exp(logits[i] - peak);
            sum += logits[i];
        }
    }
    let inv = 1. / warp::reduce_sum_f32(sum);
    #[unroll]
    for i in 0..32 {
        if i * 32 < tokens as usize {
            unsafe { *row.add(i * 32) = logits[i] * inv };
        }
    }
    thread::sync_threads();

    // V times the transposed probabilities. Each pair of lanes handles
    // all eight queries for a single channel and one group of 256 keys.
    let group = tid / 64;
    let channel = head * 32 + tid % 64 / 2;
    let half = tid as usize % 2 * 4;
    let mut partial = [0.; 4];
    if group < groups {
        #[unroll(4)]
        for j in 0..64u32 {
            let key = group * 64 + j;
            let at = channel * vectors + key;
            let values = unsafe { *v.cast::<F32x4>().add(at as usize) };
            #[unroll]
            for i in 0..4 {
                let p = unsafe { *scores.add((half + i) * PITCH + key as usize) };
                #[unroll]
                for t in 0..4 {
                    partial[i] = fma_rn_f32(values.0[t], p.0[t], partial[i]);
                }
            }
        }
    }
    thread::sync_threads();
    // All probabilities have been consumed. Reuse the same tile to
    // combine partials in ascending order, skipping nonexistent groups.
    unsafe { *scores.add(tid as usize) = F32x4(partial) };
    thread::sync_threads();
    if tid < 64 {
        let mut y = [0.; 4];
        #[unroll]
        for g in 0..4u32 {
            if g < groups {
                let x = unsafe { *scores.add((g * 64 + tid) as usize) };
                #[unroll]
                for i in 0..4 {
                    y[i] = add_rn_f32(y[i], x.0[i]);
                }
            }
        }
        let at = channel * queries + first % queries + half as u32;
        unsafe { *out.add(at as usize).cast::<F32x4>() = F32x4(y) };
    }
}
