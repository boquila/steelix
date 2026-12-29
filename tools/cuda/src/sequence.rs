//! Token-major sequence operations. Attention keeps only one tile of scores
//! in shared memory, even when the sequence spans several thousand tokens.
use crate::{exp, index};
use cuda_device::{SharedArray, float::fma_rn_f32, kernel, thread, warp};

/// # Safety
/// Launch a 1D grid covering `rows`. Both disjoint buffers hold `rows * width`
/// floats. All dimensions are positive and `inner` divides `rows`.
#[kernel]
pub unsafe fn cumsum(x: *const f32, out: *mut f32, rows: u32, width: u32, inner: u32) {
    let row = index();
    if row < rows {
        let base = row / inner * width * inner + row % inner;
        // Preserve the addition order within each prefix.
        let mut sum = 0.0;
        for j in 0..width {
            let i = (base + j * inner) as usize;
            unsafe {
                sum += *x.add(i);
                *out.add(i) = sum;
            }
        }
    }
}

/// # Safety
/// Launch a 1D grid covering `pairs`. Input and output have 2 * pairs floats.
/// Each position ID selects two tables with `positions * (width / 2)` floats
/// apiece. There is one ID per token, each with `heads` vectors of even width.
/// All dimensions are positive and the output is disjoint from the inputs.
#[kernel]
pub unsafe fn rotary_embedding(
    x: *const f32,
    pos: *const f32,
    cos: *const f32,
    sin: *const f32,
    out: *mut f32,
    pairs: u32,
    heads: u32,
    width: u32,
    positions: u32,
) {
    let i = index();
    if i < pairs {
        let half = width / 2;
        let row = i / half;
        let lo = (row * half + i) as usize;
        let hi = lo + half as usize;
        unsafe {
            // Clamp again after conversion in case the last position rounds up.
            let id = *pos.add((row / heads) as usize);
            let p = (id.max(0.0) as u32).min(positions - 1);
            let table = (p * half + i % half) as usize;
            let (a, b) = (*x.add(lo), *x.add(hi));
            let (c, s) = (*cos.add(table), *sin.add(table));
            *out.add(lo) = a * c - b * s;
            *out.add(hi) = b * c + a * s;
        }
    }
}

/// One block computes one token and query head. Query and key channels are
/// distributed across a warp. Output channels are distributed across a block.
///
/// # Safety
/// Launch 256 threads per block, one block for each of `batch * tokens * heads`
/// rows in a 1D grid. Q and output have shape [batch, tokens, heads, width].
/// K and V use kv_heads in place of heads, and bias is [batch, heads, tokens,
/// tokens]. Dimensions are positive, kv_heads divides heads, each buffer has
/// at most 2^28 floats, and no input aliases the output.
#[kernel]
pub unsafe fn attention(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    bias: *const f32,
    out: *mut f32,
    tokens: u32,
    heads: u32,
    kv_heads: u32,
    width: u32,
    scale: f32,
) {
    // Two extra words hold the running average's multiplier and denominator.
    static mut SCORES: SharedArray<f32, 258> = SharedArray::UNINIT;
    let scores = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCORES) };
    let row = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let lane = warp::lane_id();
    let head = row % heads;
    let token = row / heads % tokens;
    let batch = row / heads / tokens;
    let qbase = row * width;
    let kvbase = (batch * tokens * kv_heads + head / (heads / kv_heads)) * width;
    let stride = kv_heads * width;
    let mask = ((batch * heads + head) * tokens + token) * tokens;

    // Eight registers per lane keep a 256-wide query live across every key.
    let mut query = [0.0; 8];
    if width == 256 {
        #[unroll]
        for j in 0..8 {
            query[j] = unsafe { *q.add((qbase + lane + j as u32 * 32) as usize) };
        }
    }
    let mut peak = f32::NEG_INFINITY;
    let mut norm = 0.0;
    let mut start = 0;
    while start < tokens {
        let count = (tokens - start).min(256);
        let mut j = tid / 32;
        while j < count {
            let key = kvbase + (start + j) * stride;
            let mut dot = 0.0;
            if width == 256 {
                #[unroll]
                for d in 0..8 {
                    let value = unsafe { *k.add((key + lane + d as u32 * 32) as usize) };
                    dot = fma_rn_f32(query[d], value, dot);
                }
            } else {
                let mut d = lane;
                while d < width {
                    let x = unsafe { *q.add((qbase + d) as usize) };
                    let y = unsafe { *k.add((key + d) as usize) };
                    dot = fma_rn_f32(x, y, dot);
                    d += 32;
                }
            }
            let score = warp::reduce_sum_f32(dot) * scale;
            if lane == 0 {
                unsafe { *scores.add(j as usize) = score + *bias.add((mask + start + j) as usize) };
            }
            j += 8;
        }
        thread::sync_threads();

        // The first warp replaces logits with normalized weights. Rescale
        // earlier tiles to the new peak without ever storing the whole row.
        if tid < 32 {
            let mut next = peak;
            let mut i = lane;
            while i < count {
                next = next.max(unsafe { *scores.add(i as usize) });
                i += 32;
            }
            next = warp::reduce_max_f32(next);
            let prior = if norm == 0.0 {
                0.0
            } else {
                norm * exp(peak - next)
            };
            peak = next;
            let mut sum = 0.0;
            i = lane;
            while i < count {
                let p = if peak == f32::NEG_INFINITY {
                    0.0
                } else {
                    exp(unsafe { *scores.add(i as usize) } - peak)
                };
                unsafe { *scores.add(i as usize) = p };
                sum += p;
                i += 32;
            }
            norm = prior + warp::reduce_sum_f32(sum);
            let inv = if norm == 0.0 { 0.0 } else { 1.0 / norm };
            if lane == 0 {
                unsafe {
                    *scores.add(256) = prior * inv;
                    *scores.add(257) = norm;
                }
            }
            i = lane;
            while i < count {
                unsafe { *scores.add(i as usize) *= inv };
                i += 32;
            }
        }
        thread::sync_threads();

        let carry = unsafe { *scores.add(256) };
        let masked = unsafe { *scores.add(257) } == 0.0;
        let mut d = tid;
        while d < width {
            let dst = unsafe { out.add((qbase + d) as usize) };
            let mut value = if start == 0 {
                0.0
            } else {
                (unsafe { *dst }) * carry
            };
            if !masked {
                let base = kvbase + start * stride + d;
                #[unroll(8)]
                for i in 0..count {
                    let p = unsafe { *scores.add(i as usize) };
                    let x = unsafe { *v.add((base + i * stride) as usize) };
                    value = fma_rn_f32(p, x, value);
                }
            }
            unsafe { *dst = value };
            d += 256;
        }
        thread::sync_threads();
        start += count;
    }
}
