//! Split-half rotation, with an optional fused permutation of 64-wide heads.
use crate::index;
use cuda_device::{
    SharedArray, device,
    float::{add_rn_f32, mul_rn_f32},
    kernel, thread,
    vector::F32x4,
};

// Keep the two rounded products from the original pointwise operations.
#[inline(always)]
fn rotate(a: f32, b: f32, c: f32, s: f32) -> f32 {
    add_rn_f32(mul_rn_f32(a, c), mul_rn_f32(b, s))
}

/// # Safety
/// Launch one thread per pair. Input and disjoint output each hold 2 * pairs
/// floats, evenly divided into groups of pitch floats. Each group consists of
/// prefix unchanged elements then pitch - prefix elements with matching cosine
/// and sine tables. Both sections contain whole rows of width 2 * half.
#[kernel]
pub unsafe fn rotary(
    x: *const f32,
    cos: *const f32,
    sin: *const f32,
    out: *mut f32,
    pairs: u32,
    half: u32,
    pitch: u32,
    prefix: u32,
) {
    let i = index();
    if i < pairs {
        let lo = i + i / half * half;
        let hi = lo + half;
        let pos = lo % pitch;
        unsafe {
            let a = *x.add(lo as usize);
            let b = *x.add(hi as usize);
            if pos < prefix {
                *out.add(lo as usize) = a;
                *out.add(hi as usize) = b;
            } else {
                let j = (pos - prefix) as usize;
                let k = j + half as usize;
                *out.add(lo as usize) = rotate(a, -b, *cos.add(j), *sin.add(j));
                *out.add(hi as usize) = rotate(b, a, *cos.add(k), *sin.add(k));
            }
        }
    }
}

/// # Safety
/// Launch 128 threads and batch * heads * ceil(tokens / 16) blocks in 1D.
/// Read [batch, tokens, heads, 64]. Each table holds [tokens - prefix, 64].
/// The disjoint output holds [batch, heads, tokens, 64], with the last two axes
/// exchanged when flags & 1 != 0. All buffers start on 16-byte boundaries.
/// All dimensions are positive, with 0 <= prefix < tokens.
#[kernel]
pub unsafe fn rotary_heads(
    x: *const f32,
    cos: *const f32,
    sin: *const f32,
    out: *mut f32,
    heads: u32,
    tokens: u32,
    prefix: u32,
    flags: u32,
    scale: f32,
) {
    unsafe {
        heads_tile::<1, false>(
            [x; 2], cos, sin, [out; 2], heads, tokens, prefix, flags, scale,
        )
    };
}

macro_rules! paired_rotation {
    ($name:ident, $packed:literal) => {
        /// Rotate a query and transposed key together using the same coefficients.
        ///
        /// # Safety
        /// Same dimensions and launch as rotary_heads. q and k are token-major.
        /// queries is head-major and keys has its last two axes transposed. Both
        /// outputs are disjoint from each other and all inputs. Flags are 0 or 2,
        /// applying the same optional post-rotation scale to both.
        /// The packed variant stores keys as [batch, heads, 16, tokens, 4].
        #[kernel]
        pub unsafe fn $name(
            q: *const f32,
            k: *const f32,
            cos: *const f32,
            sin: *const f32,
            queries: *mut f32,
            keys: *mut f32,
            heads: u32,
            tokens: u32,
            prefix: u32,
            flags: u32,
            scale: f32,
        ) {
            unsafe {
                heads_tile::<2, $packed>(
                    [q, k],
                    cos,
                    sin,
                    [queries, keys],
                    heads,
                    tokens,
                    prefix,
                    flags,
                    scale,
                )
            };
        }
    };
}
paired_rotation!(rotary_pair, false);
paired_rotation!(rotary_pair_packed, true);

#[device]
unsafe fn heads_tile<const COUNT: usize, const PACKED: bool>(
    input: [*const f32; 2],
    cos: *const f32,
    sin: *const f32,
    output: [*mut f32; 2],
    heads: u32,
    tokens: u32,
    prefix: u32,
    flags: u32,
    scale: f32,
) {
    let tid = thread::threadIdx_x();
    let blocks = tokens.div_ceil(16);
    let head = thread::blockIdx_x() / blocks;
    let start = thread::blockIdx_x() % blocks * 16;
    let row = tid / 8;
    let col = tid % 8 * 4;
    // Keep the entire workgroup active until the key transpose barrier.
    let token = (start + row).min(tokens - 1);
    let offset = (((head / heads * tokens + token) * heads + head % heads) * 64 + col) as usize;
    let mut lo = [F32x4([0.; 4]); COUNT];
    let mut hi = lo;
    #[unroll]
    for v in 0..COUNT {
        lo[v] = unsafe { *input[v].add(offset).cast::<F32x4>() };
        hi[v] = unsafe { *input[v].add(offset + 32).cast::<F32x4>() };
    }
    if token >= prefix {
        let j = ((token - prefix) * 64 + col) as usize;
        let c = unsafe { *cos.add(j).cast::<F32x4>() };
        let d = unsafe { *cos.add(j + 32).cast::<F32x4>() };
        let s = unsafe { *sin.add(j).cast::<F32x4>() };
        let t = unsafe { *sin.add(j + 32).cast::<F32x4>() };
        #[unroll]
        for v in 0..COUNT {
            #[unroll]
            for i in 0..4 {
                let a = lo[v].0[i];
                let b = hi[v].0[i];
                lo[v].0[i] = rotate(a, -b, c.0[i], s.0[i]);
                hi[v].0[i] = rotate(b, a, d.0[i], t.0[i]);
            }
        }
    }
    if flags & 2 != 0 {
        #[unroll]
        for v in 0..COUNT {
            #[unroll]
            for i in 0..4 {
                lo[v].0[i] *= scale;
                hi[v].0[i] *= scale;
            }
        }
    }
    if (COUNT == 2 || flags & 1 == 0) && start + row < tokens {
        let dst = ((head * tokens + token) * 64 + col) as usize;
        unsafe {
            *output[0].add(dst).cast::<F32x4>() = lo[0];
            *output[0].add(dst + 32).cast::<F32x4>() = hi[0];
        }
    }
    if PACKED {
        if start + row < tokens {
            let target = output[1].cast::<F32x4>();
            let low = (head * 16 + col / 4) * tokens + token;
            unsafe {
                *target.add(low as usize) = lo[1];
                *target.add((low + tokens * 8) as usize) = hi[1];
            }
        }
    } else if COUNT == 2 || flags & 1 != 0 {
        static mut TILE: SharedArray<f32, 1040> = SharedArray::UNINIT;
        let (lo, hi, out) = (lo[COUNT - 1], hi[COUNT - 1], output[COUNT - 1]);
        // Padding shifts successive rows by one shared bank. On the way
        // out, the two halves of a warp start sixteen banks apart.
        let tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TILE) };
        let pos = (row * 65 + col) as usize;
        #[unroll]
        for i in 0..4 {
            unsafe {
                *tile.add(pos + i) = lo.0[i];
                *tile.add(pos + i + 32) = hi.0[i];
            }
        }
        thread::sync_threads();
        let tok = start + tid % 16;
        if tok < tokens {
            let first = tid / 16 % 2 * 16 + tid / 32 * 4;
            #[unroll]
            for i in 0..8u32 {
                let channel = first + i / 4 * 32 + i % 4;
                let dst = (head * 64 + channel) * tokens + tok;
                let src = tid % 16 * 65 + channel;
                unsafe { *out.add(dst as usize) = *tile.add(src as usize) };
            }
        }
    }
}
