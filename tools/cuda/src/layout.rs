//! Broadcast and layout transforms. The host writes dimensions in reverse
//! order, interleaved with the corresponding stride for each source.
use crate::index;
use cuda_device::{
    SharedArray,
    float::{add_rn_f32, mul_rn_f32},
    kernel, thread,
    vector::{F32x4, U32x4},
};

/// Multiply contiguous channels by the scale for this sample, skipping
/// the general broadcast kernel's per-axis stride lookups.
///
/// # Safety
/// Launch one thread per four floats. All buffers must be 16-byte aligned.
/// `len` is a positive multiple of `sample`, which is a positive multiple
/// of `channels`. The latter is a positive multiple of four. The scale holds
/// `len / sample * channels` floats and the other buffers hold `len` each.
#[kernel]
pub unsafe fn channel_scale(
    x: *const F32x4,
    scale: *const F32x4,
    dst: *mut F32x4,
    len: u32,
    sample: u32,
    channels: u32,
) {
    let i = index() * 4;
    if i < len {
        let offset = i / sample * channels + i % channels;
        let v = unsafe { *x.add((i / 4) as usize) };
        let w = unsafe { *scale.add((offset / 4) as usize) };
        let mut y = [0.; 4];
        #[unroll]
        for j in 0..4 {
            y[j] = mul_rn_f32(v.0[j], w.0[j]);
        }
        unsafe { *dst.add((i / 4) as usize) = F32x4(y) };
    }
}

/// # Safety
/// Launch one thread per output in 1D. A checked plan bounds all index
/// and table rows. The final pointer addresses a shared, aligned error flag.
#[kernel]
pub unsafe fn gather(
    x: *const f32,
    ids: *const f32,
    dst: *mut f32,
    error: *mut u32,
    len: u32,
    width: u32,
    inner: u32,
    count: u32,
    mode: u32,
) {
    use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
    let i = index();
    if i >= len {
        return;
    }
    let row = i / inner;
    let j = match mode {
        0 => row % count,
        2 => i,
        _ => row,
    };
    let value = unsafe { *ids.add(j as usize) };
    let raw = value as i32;
    let column = if raw < 0 { raw + width as i32 } else { raw };
    let result = if mode == 3
        && value < 0.0
        && value.is_finite()
        && (value <= -16_777_216.0 || value == raw as f32)
    {
        // Remap reserves negative integers for zero padding.
        0.0
    } else if value != raw as f32 || column < 0 || column >= width as i32 {
        unsafe { DeviceAtomicU32::from_ptr(error) }.store(1, AtomicOrdering::Relaxed);
        0.0
    } else {
        let source = (row / count * width + column as u32) * inner + i % inner;
        unsafe { *x.add(source as usize) }
    };
    unsafe { *dst.add(i as usize) = result };
}

#[inline(always)]
fn combine(a: f32, b: f32, kind: u32) -> f32 {
    match kind {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => a / b,
        4 => a.max(b),
        5 => {
            if a < 0.0 {
                a * b
            } else {
                a
            }
        }
        6 => (a == b) as u32 as f32,
        7 => (a > b) as u32 as f32,
        8 => (a >= b) as u32 as f32,
        9 => (a < b) as u32 as f32,
        10 => (a != 0.0 && b != 0.0) as u32 as f32,
        11 => ((a != 0.0) ^ (b != 0.0)) as u32 as f32,
        _ => crate::map::arithmetic(a, b, kind),
    }
}

/// # Safety
/// Launch one thread per output in 1D. Input lengths are at least the
/// corresponding nonzero periods. The output is disjoint and holds len floats.
#[kernel]
pub unsafe fn binary_rows(
    a: *const f32,
    b: *const f32,
    dst: *mut f32,
    len: u32,
    kind: u32,
    left: u32,
    right: u32,
) {
    let i = index();
    if i < len {
        unsafe {
            let x = *a.add((i % left) as usize);
            let y = *b.add((i % right) as usize);
            *dst.add(i as usize) = combine(x, y, kind);
        }
    }
}

/// # Safety
/// Launch one thread per output in 1D. The descriptor holds rank triples
/// (size, stride A, stride B) within the inputs and the disjoint output.
#[kernel]
pub unsafe fn binary(
    a: *const f32,
    b: *const f32,
    dst: *mut f32,
    layout: *const u32,
    len: u32,
    kind: u32,
    rank: u32,
) {
    let i = index();
    if i < len {
        let (mut rem, mut x, mut y) = (i, 0, 0);
        unsafe {
            for d in 0..rank {
                let p = layout.add(3 * d as usize);
                let j = rem % *p;
                rem /= *p;
                x += j * *p.add(1);
                y += j * *p.add(2);
            }
            *dst.add(i as usize) = combine(*a.add(x as usize), *b.add(y as usize), kind);
        }
    }
}

/// # Safety
/// As for binary, with three strides per dimension instead of two.
#[kernel]
pub unsafe fn choose(
    cond: *const f32,
    a: *const f32,
    b: *const f32,
    dst: *mut f32,
    layout: *const u32,
    len: u32,
    rank: u32,
) {
    let i = index();
    if i < len {
        let (mut rem, mut z, mut x, mut y) = (i, 0, 0, 0);
        unsafe {
            for d in 0..rank {
                let p = layout.add(4 * d as usize);
                let j = rem % *p;
                rem /= *p;
                z += j * *p.add(1);
                x += j * *p.add(2);
                y += j * *p.add(3);
            }
            *dst.add(i as usize) = if *cond.add(z as usize) != 0.0 {
                *a.add(x as usize)
            } else {
                *b.add(y as usize)
            };
        }
    }
}

/// # Safety
/// As for binary, with one stride per dimension.
#[kernel]
pub unsafe fn permute(x: *const f32, dst: *mut f32, layout: *const u32, len: u32, rank: u32) {
    let i = index();
    if i < len {
        let (mut rem, mut src) = (i, 0);
        unsafe {
            for d in 0..rank {
                let p = layout.add(2 * d as usize);
                src += rem % *p * *p.add(1);
                rem /= *p;
            }
            *dst.add(i as usize) = *x.add(src as usize);
        }
    }
}

/// # Safety
/// Launch one thread per four copied floats. Same bounds and disjointness
/// as copy_rows. Both pointers are 16-byte aligned, and all six scalar
/// parameters are multiples of four, measured in floats.
#[kernel]
pub unsafe fn copy_vectors(
    x: *const f32,
    dst: *mut f32,
    count: u32,
    width: u32,
    from: u32,
    to: u32,
    src_pitch: u32,
    dst_pitch: u32,
) {
    let i = index() * 4;
    if i < count {
        let row = i / width;
        let col = i - row * width;
        let source = from + row * src_pitch + col;
        let target = to + row * dst_pitch + col;
        unsafe {
            *dst.add(target as usize).cast::<U32x4>() = *x.add(source as usize).cast::<U32x4>();
        }
    }
}

/// # Safety
/// Launch one thread per copied element. All row segments are within their
/// respective buffers. Output segments are disjoint from each other and x.
#[kernel]
pub unsafe fn copy_rows(
    x: *const f32,
    dst: *mut f32,
    count: u32,
    width: u32,
    from: u32,
    to: u32,
    src_pitch: u32,
    dst_pitch: u32,
) {
    let i = index();
    if i < count {
        let row = i / width;
        let col = i % width;
        unsafe {
            *dst.add((to + row * dst_pitch + col) as usize) =
                *x.add((from + row * src_pitch + col) as usize);
        }
    }
}

/// # Safety
/// Launch batch * ceil(m/32) * ceil(n/32) blocks of 256 threads.
/// Buffers are disjoint and each holds batch * m * n words in row-major
/// order. Dimensions are positive with at most 2^28 words apiece.
#[kernel]
pub unsafe fn transpose_tiles(x: *const u32, out: *mut u32, m: u32, n: u32) {
    // The extra column keeps adjacent rows in distinct shared memory banks.
    static mut TILES: SharedArray<u32, 1056> = SharedArray::UNINIT;
    let tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TILES) };
    let b = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let col = tid % 32;
    let row = tid / 32;
    let across = n.div_ceil(32);
    let down = m.div_ceil(32);
    let x0 = b % across * 32;
    let y0 = b / across % down * 32;
    let start = b / across / down * m * n;
    #[unroll]
    for i in 0..4u32 {
        let r = row + i * 8;
        if x0 + col < n && y0 + r < m {
            unsafe {
                *tile.add((r * 33 + col) as usize) =
                    *x.add((start + (y0 + r) * n + x0 + col) as usize);
            }
        }
    }
    thread::sync_threads();
    #[unroll]
    for i in 0..4u32 {
        let r = row + i * 8;
        if y0 + col < m && x0 + r < n {
            unsafe {
                *out.add((start + (x0 + r) * m + y0 + col) as usize) =
                    *tile.add((col * 33 + r) as usize);
            }
        }
    }
}

/// # Safety
/// Treat each cell as v contiguous vectors of four words. Each matrix
/// has m by n cells. Launch ceil(len/1024) blocks of 256. Inputs and
/// output are 16-byte aligned, disjoint, and hold len = batch*m*n*v*4
/// floats, positive and at most 2^28.
#[kernel]
pub unsafe fn transpose_vectors(
    x: *const U32x4,
    out: *mut U32x4,
    m: u32,
    n: u32,
    v: u32,
    len: u32,
) {
    let idx = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if idx < len / 4 {
        let cell = idx / v;
        let addr = (cell / (m * n) * m * n + (cell % m) * n + (cell / m) % n) * v + idx % v;
        unsafe {
            *out.add(idx as usize) = *x.add(addr as usize);
        }
    }
}

/// Prepare [token, batch, 3, head, 64] or [batch, token, 3, head, 64].
/// Values follow the input order. Queries and keys remain head-major.
///
/// # Safety
/// Launch batch * heads * ceil(tokens/32) blocks of 256 threads. Positive
/// groups is the token stride in heads: batch * heads for token-major input
/// or heads for batch-major. Tokens is 128..=320. Each disjoint output holds
/// batch*heads*tokens*64 floats, input holds three times as many (at most
/// 2^28). All are 16-byte aligned. The two scale pointers each hold a float.
#[kernel]
pub unsafe fn split_heads64(
    input: *const F32x4,
    q_scale: *const f32,
    k_scale: *const f32,
    q: *mut F32x4,
    k: *mut f32,
    v: *mut F32x4,
    tokens: u32,
    groups: u32,
    heads: u32,
) {
    unsafe {
        split::<false, false>(
            input, input, q_scale, k_scale, q, k, v, tokens, groups, heads,
        )
    };
}

macro_rules! biased_heads {
    ($name:ident, $packed:literal) => {
        /// Add the per-head biases as we prepare the attention keys and values.
        ///
        /// # Safety
        /// Same dimensions and buffer requirements as [`split_heads64`]. The
        /// additional bias holds 3 * heads * 64 aligned, read-only floats.
        /// Heads divides groups. The result buffers must be disjoint from it.
        /// The packed variant stores keys as [batch, heads, 16, tokens, 4].
        #[kernel]
        pub unsafe fn $name(
            input: *const F32x4,
            bias: *const F32x4,
            q_scale: *const f32,
            k_scale: *const f32,
            q: *mut F32x4,
            k: *mut f32,
            v: *mut F32x4,
            tokens: u32,
            groups: u32,
            heads: u32,
        ) {
            unsafe {
                split::<true, $packed>(
                    input, bias, q_scale, k_scale, q, k, v, tokens, groups, heads,
                )
            };
        }
    };
}
biased_heads!(attention_inputs, false);
biased_heads!(attention_inputs_packed, true);

#[cuda_device::device]
unsafe fn split<const BIASED: bool, const PACKED: bool>(
    input: *const F32x4,
    bias: *const F32x4,
    q_scale: *const f32,
    k_scale: *const f32,
    q: *mut F32x4,
    k: *mut f32,
    v: *mut F32x4,
    tokens: u32,
    groups: u32,
    heads: u32,
) {
    static mut KEYS: SharedArray<f32, 2048> = SharedArray::UNINIT;
    let keys = unsafe { SharedArray::as_raw_mut_ptr(&raw mut KEYS) };
    let tiles = tokens.div_ceil(32);
    let group = thread::blockIdx_x() / tiles;
    let first = thread::blockIdx_x() % tiles * 32;
    let tid = thread::threadIdx_x();
    let x = tid % 16;
    let sample = group / heads * heads;
    let offset = if groups == heads {
        sample * (tokens - 1)
    } else {
        0
    };
    let src = group + 2 * sample + 3 * offset;
    let (sq, sk) = unsafe { (*q_scale, *k_scale) };
    let off = (group % heads) * 16 + x;
    let bias_at = |i: u32| {
        if BIASED {
            unsafe { *bias.add((off + heads * 16 * i) as usize) }
        } else {
            F32x4([0.; 4])
        }
    };
    let (bq, bk, bv) = (bias_at(0), bias_at(1), bias_at(2));
    #[unroll]
    for half in 0..2u32 {
        let row = tid / 16 + half * 16;
        let t = first + row;
        if t < tokens {
            let base = (t * groups * 3 + src) * 16 + x;
            let mut query = unsafe { *input.add(base as usize) };
            let mut key = unsafe { *input.add((base + heads * 16) as usize) };
            let mut value = unsafe { *input.add((base + heads * 32) as usize) };
            // XOR permutes the 16 vectors in a row. A warp can write two
            // complete rows or read one complete column without bank conflicts.
            let pos = row * 16 + (x ^ (row / 2));
            #[unroll]
            for j in 0..4 {
                if BIASED {
                    query.0[j] = add_rn_f32(bq.0[j], query.0[j]);
                    key.0[j] = add_rn_f32(bk.0[j], key.0[j]);
                    value.0[j] = add_rn_f32(bv.0[j], value.0[j]);
                }
                query.0[j] = mul_rn_f32(query.0[j], sq);
                key.0[j] = mul_rn_f32(key.0[j], sk);
                if !PACKED {
                    unsafe { *keys.add(pos as usize + j * 512) = key.0[j] };
                }
            }
            unsafe {
                if PACKED {
                    let at = (group * 16 + x) * tokens + t;
                    *k.cast::<F32x4>().add(at as usize) = key;
                }
                *q.add(((group * tokens + t) * 16 + x) as usize) = query;
                *v.add(((t * groups + group + offset) * 16 + x) as usize) = value;
            }
        }
    }
    if PACKED {
        return;
    }
    thread::sync_threads();
    let row = tid % 32;
    if first + row < tokens {
        #[unroll]
        for i in 0..8u32 {
            let col = tid / 32 + i * 8;
            let pos = (col % 4) * 512 + row * 16 + ((col / 4) ^ (row / 2));
            let out = (group * 64 + col) * tokens + first + row;
            unsafe { *k.add(out as usize) = *keys.add(pos as usize) };
        }
    }
}
