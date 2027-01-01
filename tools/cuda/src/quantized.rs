//! Dynamic byte quantization and integer products. Tensors of byte values
//! use FP32 storage. Constant projection weights may use packed signed bytes.
use crate::index;
use cuda_device::{
    SharedArray,
    dotprod::dp4a_s32,
    float::{add_rn_f32, div_rn_f32, mul_rn_f32},
    kernel, ptx_asm, thread,
    vector::{F32x2, F32x4},
    warp,
};

// Keep division and rounding separate. Multiplying by a rounded reciprocal
// can turn the quotient into a false half-integer tie.
#[inline(always)]
fn nearest(v: f32, scale: f32) -> f32 {
    let q = div_rn_f32(v, scale);
    let r: f32;
    // SAFETY: this operation touches only its two designated FP32 registers.
    unsafe {
        ptx_asm!("cvt.rni.f32.f32 %0, %1;", out("=f") r, in("f") q, options(register_only));
    }
    r
}

// Comparisons leave NaNs and signed zeros unchanged, like f32::clamp.
#[inline(always)]
fn clip(v: f32, low: f32) -> f32 {
    if v < low {
        low
    } else if v > low + 255. {
        low + 255.
    } else {
        v
    }
}

/// # Safety
/// Launch one 1024-thread block. Input holds len <= 2^28 floats aligned
/// to 16 bytes. The two disjoint output floats are scale and zero point.
#[kernel]
pub unsafe fn quantization_range(x: *const f32, dst: *mut f32, len: u32) {
    static mut BOUNDS: SharedArray<F32x2, 32> = SharedArray::UNINIT;
    let bounds = unsafe { SharedArray::as_raw_mut_ptr(&raw mut BOUNDS) };
    let tid = thread::threadIdx_x();
    let (mut lo, mut hi) = (0.0f32, 0.0f32);
    let mut i = tid;
    while i < len / 4 {
        let values = unsafe { *x.cast::<F32x4>().add(i as usize) };
        #[unroll]
        for j in 0..4 {
            lo = lo.min(values.0[j]);
            hi = hi.max(values.0[j]);
        }
        i += 1024;
    }
    if tid < len % 4 {
        let tail = unsafe { *x.add((len / 4 * 4 + tid) as usize) };
        lo = lo.min(tail);
        hi = hi.max(tail);
    }
    lo = warp::reduce_min_f32(lo);
    hi = warp::reduce_max_f32(hi);
    if warp::lane_id() == 0 {
        unsafe { *bounds.add((tid / 32) as usize) = F32x2([lo, hi]) };
    }
    thread::sync_threads();
    if tid < 32 {
        let [a, b] = unsafe { (*bounds.add(tid as usize)).0 };
        let lo = warp::reduce_min_f32(a);
        let hi = warp::reduce_max_f32(b);
        if tid == 0 {
            let s = div_rn_f32(hi - lo, 255.);
            let scale = if s > 0. { s } else { 1. };
            unsafe {
                *dst = scale;
                *dst.add(1) = clip(nearest(-lo, scale), 0.);
            }
        }
    }
}

/// # Safety
/// Launch one thread per element in 1D. Input and disjoint output hold
/// len floats. Scale and zero each hold width floats. Positive width and
/// inner divide len. Mode 0 decodes, 1 encodes unsigned, 2 encodes signed.
#[kernel]
pub unsafe fn linear_quantization(
    x: *const f32,
    scale: *const f32,
    zero: *const f32,
    dst: *mut f32,
    len: u32,
    width: u32,
    inner: u32,
    mode: u32,
) {
    let i = index();
    if i < len {
        let j = (if width == 1 { 0 } else { i / inner % width }) as usize;
        let v = unsafe { *x.add(i as usize) };
        let s = unsafe { *scale.add(j) };
        let z = unsafe { *zero.add(j) };
        let y = if mode == 0 {
            mul_rn_f32(v - z, s)
        } else {
            clip(
                add_rn_f32(nearest(v, s), z),
                if mode == 2 { -128. } else { 0. },
            )
        };
        unsafe { *dst.add(i as usize) = y };
    }
}

/// # Safety
/// One thread per output. A and B hold batch*m*k and batch*k*n byte values
/// as floats. The disjoint output holds len = batch*m*n floats. Zero points
/// are scalar unless flags & 1 (m left entries) or flags & 2 (n right entries).
/// All dimensions are positive. All buffers hold at most 2^28 elements.
#[kernel]
pub unsafe fn matmul_integer(
    a: *const f32,
    b: *const f32,
    az: *const f32,
    bz: *const f32,
    dst: *mut f32,
    len: u32,
    m: u32,
    k: u32,
    n: u32,
    flags: u32,
) {
    let i = index();
    if i >= len {
        return;
    }
    let row = i / n;
    let col = i % n;
    let left = if flags & 1 != 0 { row % m } else { 0 };
    let right = if flags & 2 != 0 { col } else { 0 };
    let x = unsafe { *az.add(left as usize) } as i32;
    let y = unsafe { *bz.add(right as usize) } as i32;
    let base = row / m * k * n + col;
    let mut sum = 0i32;
    #[unroll(4)]
    for j in 0..k {
        let lhs = unsafe { *a.add((row * k + j) as usize) } as i32;
        let rhs = unsafe { *b.add((base + j * n) as usize) } as i32;
        sum = sum.wrapping_add(lhs.wrapping_sub(x).wrapping_mul(rhs.wrapping_sub(y)));
    }
    // Keep integer precision even when intermediate sums exceed 2^24.
    unsafe { *dst.add(i as usize) = sum as f32 };
}

/// # Safety
/// Launch 128 threads and ceil(rows*ceil(n/32)/4) blocks. X contains rows*k
/// unsigned byte values as floats aligned to 16 bytes. K is divisible by four.
/// Weights hold k/4 rows of n signed byte groups plus n signed column sums.
/// Zero is a scalar, dst disjoint with rows*n floats. Positive dimensions,
/// at most 2^28 words per buffer.
#[kernel]
pub unsafe fn packed_matmul_integer(
    x: *const f32,
    weights: *const u32,
    zero: *const f32,
    dst: *mut f32,
    rows: u32,
    k: u32,
    n: u32,
) {
    let tile = thread::blockIdx_x() * 4 + thread::threadIdx_x() / 32;
    let across = n.div_ceil(32);
    let row = tile / across;
    if row >= rows {
        return;
    }
    let lane = warp::lane_id();
    let col = tile % across * 32 + lane;
    // Keep every lane participating in the shuffles at a partial edge.
    let c = col.min(n - 1);
    let groups = k / 4;
    let total = unsafe { *weights.add((groups * n + c) as usize) } as i32;
    let z = unsafe { *zero } as i32;
    // XOR maps unsigned activations to signed bytes centered at 128.
    // Restore the true zero point with the importer's signed column sum.
    let mut sum = 128i32.wrapping_sub(z).wrapping_mul(total);
    let mut start = 0;
    while start < groups {
        let g = start + lane;
        let mut bytes = 0u32;
        if g < groups {
            let v = unsafe { *x.cast::<F32x4>().add((row * groups + g) as usize) };
            #[unroll]
            for p in 0..4 {
                bytes |= (v.0[p] as u32 & 255) << (p * 8);
            }
        }
        #[unroll(8)]
        for j in 0..(groups - start).min(32) {
            let word = warp::shuffle(bytes ^ 0x8080_8080, j);
            let w = unsafe { *weights.add(((start + j) * n + c) as usize) };
            sum = dp4a_s32(word, w, sum);
        }
        start += 32;
    }
    if col < n {
        unsafe { *dst.add((row * n + col) as usize) = sum as f32 };
    }
}
