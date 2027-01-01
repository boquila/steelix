//! Head-major key/value caches with a per-sample valid prefix.
use crate::{index, sequence};
use cuda_device::kernel;

// The input is the last valid index. Clamp in integers after converting
// so lengths above 2^24 cannot round past the end of the allocation.
#[inline(always)]
pub(super) fn valid(last: f32, total: u32) -> u32 {
    ((last + 1.0).max(0.0) as u32).min(total)
}

/// # Safety
/// Launch a linear grid covering len = batch * heads * total * width.
/// Input shapes are [batch, heads, total-tokens, width], [batch, tokens,
/// heads, width] and [batch]. Output is disjoint and head-major. Positive
/// total, heads and width, tokens <= total, at most 2^28 floats per buffer.
#[kernel]
pub unsafe fn cache_append(
    past: *const f32,
    current: *const f32,
    lengths: *const f32,
    out: *mut f32,
    len: u32,
    tokens: u32,
    total: u32,
    heads: u32,
    width: u32,
) {
    let i = index();
    if i >= len {
        return;
    }
    let bh = i / width / total;
    let batch = bh / heads;
    let t = i / width % total;
    let c = i % width;
    let start = valid(unsafe { *lengths.add(batch as usize) }, total).saturating_sub(tokens);
    let value = if t < start {
        let row = bh * (total - tokens) + t;
        unsafe { *past.add((row * width + c) as usize) }
    } else if t < start + tokens {
        let row = (batch * tokens + (t - start)) * heads + bh % heads;
        unsafe { *current.add((row * width + c) as usize) }
    } else {
        0.0
    };
    unsafe { *out.add(i as usize) = value };
}

/// # Safety
/// Launch batch * tokens * heads blocks of 256 threads. Q and disjoint
/// output are [batch, tokens, heads, width]. K and V are [batch, kv_heads,
/// total, width]. Lengths holds one index per sample. Positive dimensions,
/// kv_heads divides heads, tokens and window are at most total. Every
/// buffer is bounded by 2^28 floats.
#[kernel]
pub unsafe fn causal_attention(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    lengths: *const f32,
    out: *mut f32,
    tokens: u32,
    total: u32,
    heads: u32,
    kv_heads: u32,
    width: u32,
    window: u32,
    scale: f32,
    softcap: f32,
) {
    unsafe {
        sequence::attend::<true>(
            q, k, v, lengths, out, tokens, heads, kv_heads, width, scale, total, window, softcap,
        )
    };
}
