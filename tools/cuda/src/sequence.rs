//! Token-major sequence operations. Attention keeps only one tile of scores
//! in shared memory, even when the sequence spans several thousand tokens.
use crate::{exp, index};
use cuda_device::{
    SharedArray, device,
    float::fma_rn_f32,
    kernel, thread,
    vector::{F32x4, U32x2, U32x4},
    warp,
};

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
    unsafe {
        attend::<false>(
            q, k, v, bias, out, tokens, heads, kv_heads, width, scale, tokens, tokens, 0.0,
        )
    };
}

// The two modes share the tiled softmax and all synchronization. Cached
// rows have contiguous keys per head and read a last index instead of bias.
#[device]
pub(super) unsafe fn attend<const CACHED: bool>(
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
    total: u32,
    window: u32,
    softcap: f32,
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
    let kv = head / (heads / kv_heads);
    let (kvbase, stride, mask, valid, end) = if CACHED {
        let valid = crate::cache::valid(unsafe { *bias.add(batch as usize) }, total);
        let end = valid.saturating_sub(tokens) + token + 1;
        (
            (batch * kv_heads + kv) * total * width,
            width,
            0,
            valid,
            end,
        )
    } else {
        let mask = ((batch * heads + head) * tokens + token) * tokens;
        (
            (batch * tokens * kv_heads + kv) * width,
            kv_heads * width,
            mask,
            tokens,
            tokens,
        )
    };
    let first = end.saturating_sub(window);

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
    let mut start = first;
    while start < end {
        let count = (end - start).min(256);
        let values = if CACHED {
            valid.saturating_sub(start).min(count)
        } else {
            count
        };
        let mut j = tid / 32;
        while j < count {
            // Padding contributes zero logits to the denominator, but
            // neither key nor value may be loaded from a padded position.
            if j >= values {
                if lane == 0 {
                    unsafe { *scores.add(j as usize) = 0.0 };
                }
                j += 8;
                continue;
            }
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
                let value = if !CACHED {
                    score + unsafe { *bias.add((mask + start + j) as usize) }
                } else if softcap > 0.0 {
                    softcap * crate::map::tanh(score / softcap)
                } else {
                    score
                };
                unsafe { *scores.add(j as usize) = value };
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
            let mut value = if start == first {
                0.0
            } else {
                (unsafe { *dst }) * carry
            };
            if !masked {
                let base = kvbase + start * stride + d;
                #[unroll(8)]
                for i in 0..values {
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

// Sum two independent reductions across a lane bit with a single shuffle.
// The low lanes keep the first result and high lanes keep the second.
#[inline(always)]
fn fold_pair(a: f32, b: f32, bit: u32) -> f32 {
    let low = warp::lane_id() & bit == 0;
    let keep = if low { a } else { b };
    let send = if low { b } else { a };
    keep + warp::shuffle_xor_f32(send, bit)
}

/// Identify runs of identical four-query tiles within one head. K and V
/// are shared. Compare every bit of both Q and the additive mask. Start a
/// new run at least every eight tiles to bound the number of copies.
///
/// # Safety
/// Launch one block of 256 threads per four queries. Same Q and bias as
/// attention_short, with tokens divisible by 4 and 16-byte alignment.
/// Flags is disjoint and has one u32 per block.
#[kernel]
pub unsafe fn query_changes(
    q: *const U32x4,
    bias: *const U32x2,
    flags: *mut u32,
    tokens: u32,
    heads: u32,
) {
    let tid = thread::threadIdx_x();
    let tile = thread::blockIdx_x();
    let start = tile * 4 % tokens;
    if start % 32 == 0 {
        if tid == 0 {
            unsafe {
                *flags.add(tile as usize) = 1;
            }
        }
        return;
    }
    let head_row = tile * 4 / tokens;
    let row = start + tid / 64;
    let col = tid % 64;
    let a = ((head_row / heads * tokens + row) * heads + head_row % heads) * 64 + col;
    let b = (head_row * tokens + start) * tokens / 2 + tid;
    let cur = unsafe { *q.add(a as usize) };
    let prev = unsafe { *q.add((a - 4 * heads * 64) as usize) };
    let mut diff = 0u32;
    #[unroll]
    for j in 0..4 {
        diff |= cur.0[j] ^ prev.0[j];
    }
    if tid < tokens * 2 {
        let c = unsafe { *bias.add(b as usize) };
        let d = unsafe { *bias.add((b - tokens * 2) as usize) };
        diff |= c.0[0] ^ d.0[0] | c.0[1] ^ d.0[1];
    }
    static mut DIFFS: SharedArray<u32, 8> = SharedArray::UNINIT;
    let different = warp::any(diff != 0);
    let partial = unsafe { SharedArray::as_raw_mut_ptr(&raw mut DIFFS) };
    if warp::lane_id() == 0 {
        unsafe { *partial.add((tid / 32) as usize) = different as u32 };
    }
    thread::sync_threads();
    if tid == 0 {
        let mut v = 0;
        #[unroll]
        for j in 0..8 {
            v |= unsafe { *partial.add(j) };
        }
        unsafe {
            *flags.add(tile as usize) = v;
        }
    }
}

/// # Safety
/// Same storage as attention, with width 256, 1..=128 tokens and 16-byte
/// aligned Q, K, V and output. Launch 256 threads per block with
/// batch * heads * ceil(tokens / 4) blocks in one dimension. If reuse is
/// enabled, flags must come from query_changes for these exact inputs.
#[kernel]
pub unsafe fn attention_short(
    flags: *const u32,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    bias: *const f32,
    out: *mut f32,
    tokens: u32,
    heads: u32,
    kv_heads: u32,
    reuse: u32,
    scale: f32,
) {
    static mut SCORES: SharedArray<f32, 516> = SharedArray::UNINIT;
    static mut PARTS: SharedArray<F32x4, 1024> = SharedArray::UNINIT;
    let scores = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCORES) };
    let parts = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTS) };
    let tile = thread::blockIdx_x();
    if reuse != 0 && unsafe { *flags.add(tile as usize) } == 0 {
        return;
    }
    let down = tokens.div_ceil(4);
    let head_row = tile / down;
    let head = head_row % heads;
    let batch = head_row / heads;
    let start = tile % down * 4;
    let base = (batch * tokens * kv_heads + head / (heads / kv_heads)) * 64;
    let stride = kv_heads * 64;
    let q = q.cast::<F32x4>();
    let k = k.cast::<F32x4>();
    let v = v.cast::<F32x4>();
    let out = out.cast::<F32x4>();
    let tid = thread::threadIdx_x();
    let lane = warp::lane_id();
    let warp = tid / 32;

    // All eight warps hold identical copies of the four queries.
    let mut queries = [[[0.0; 4]; 2]; 4];
    #[unroll]
    for r in 0..4 {
        let token = (start + r as u32).min(tokens - 1);
        let first = ((batch * tokens + token) * heads + head) * 64 + lane;
        #[unroll]
        for i in 0..2 {
            queries[r][i] = unsafe { (*q.add((first + i as u32 * 32) as usize)).0 };
        }
    }

    #[unroll(4)]
    for j in 0..16u32 {
        let key = warp + j * 8;
        if key < tokens {
            let mut dots = [0.0; 4];
            #[unroll]
            for i in 0..2 {
                let offset = base + key * stride + lane + i as u32 * 32;
                let values = unsafe { (*k.add(offset as usize)).0 };
                #[unroll]
                for c in 0..4 {
                    #[unroll]
                    for r in 0..4 {
                        dots[r] = fma_rn_f32(queries[r][i][c], values[c], dots[r]);
                    }
                }
            }
            // Same butterfly tree as reduce_sum_f32. Map query bits to
            // lane bits 4 and 3, then reduce the remaining eight lanes.
            let even = fold_pair(dots[0], dots[2], 16);
            let odd = fold_pair(dots[1], dots[3], 16);
            let mut sum = fold_pair(even, odd, 8);
            sum += warp::shuffle_xor_f32(sum, 4);
            sum += warp::shuffle_xor_f32(sum, 2);
            sum += warp::shuffle_xor_f32(sum, 1);
            if lane % 8 == 0 {
                // Pad each row to put all four stores in distinct banks.
                let pos = lane / 8 * 129 + key;
                unsafe { *scores.add(pos as usize) = sum * scale };
            }
        }
    }
    thread::sync_threads();

    // Add each row's mask with contiguous reads and normalize in one warp.
    if warp < 4 {
        let token = (start + warp).min(tokens - 1);
        let mask = (head_row * tokens + token) * tokens;
        let first = warp * 129;
        let mut p = [f32::NEG_INFINITY; 4];
        let mut peak = f32::NEG_INFINITY;
        #[unroll]
        for i in 0..4 {
            let key = lane + i as u32 * 32;
            if key < tokens {
                p[i] = unsafe {
                    *scores.add((first + key) as usize) + *bias.add((mask + key) as usize)
                };
                peak = peak.max(p[i]);
            }
        }
        peak = warp::reduce_max_f32(peak);
        let mut norm = 0.0;
        #[unroll]
        for i in 0..4 {
            p[i] = if peak == f32::NEG_INFINITY {
                0.0
            } else {
                exp(p[i] - peak)
            };
            norm += p[i];
        }
        norm = warp::reduce_sum_f32(norm);
        let inv = if norm == 0.0 { 0.0 } else { 1.0 / norm };
        if lane == 0 {
            unsafe { *scores.add((first + 128) as usize) = norm };
        }
        #[unroll]
        for i in 0..4 {
            unsafe { *scores.add((first + lane + i as u32 * 32) as usize) = p[i] * inv };
        }
    }
    thread::sync_threads();

    // Four groups split the keys in the same order for all four rows.
    let col = tid % 64;
    let group = tid / 64;
    let mut acc = [[0.0; 4]; 4];
    #[unroll(4)]
    for j in 0..32u32 {
        let key = group + j * 4;
        if key < tokens {
            let values = unsafe { (*v.add((base + key * stride + col) as usize)).0 };
            #[unroll]
            for r in 0..4 {
                let p = unsafe { *scores.add(r * 129 + key as usize) };
                #[unroll]
                for c in 0..4 {
                    acc[r][c] = fma_rn_f32(p, values[c], acc[r][c]);
                }
            }
        }
    }
    #[unroll]
    for r in 0..4 {
        unsafe { *parts.add(r * 256 + tid as usize) = F32x4(acc[r]) };
    }
    thread::sync_threads();
    let token = start + group;
    if token < tokens {
        let mut total = [0.0; 4];
        // A fully masked row must stay zero even if a V entry is nonfinite.
        if unsafe { *scores.add((group * 129 + 128) as usize) } != 0.0 {
            #[unroll]
            for i in 0..4u32 {
                let part = unsafe { (*parts.add((group * 256 + i * 64 + col) as usize)).0 };
                #[unroll]
                for c in 0..4 {
                    total[c] += part[c];
                }
            }
        }
        let dst = ((batch * tokens + token) * heads + head) * 64 + col;
        let mut copy = 0;
        loop {
            let offset = dst + copy * heads * 256;
            unsafe { *out.add(offset as usize) = F32x4(total) };
            copy += 1;
            if reuse == 0
                || start + copy * 4 >= tokens
                || unsafe { *flags.add((tile + copy) as usize) != 0 }
            {
                break;
            }
        }
    }
}
