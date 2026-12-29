//! FP32 matrix products that overlap vector loads with arithmetic.
use crate::activate;
use cuda_device::{
    SharedArray, device,
    float::{fma_rn_f32, mul_rn_f32},
    kernel, thread,
    vector::F32x4,
    warp,
};

// Keep the same FP32 addition order whether the groups are computed by
// one block in sequence or several blocks in parallel.
const GROUP: u32 = 256;

/// Four warps share a 64 by 16 left tile and a 16 by 64 right tile.
/// Each thread accumulates eight rows by four consecutive columns.
///
/// # Safety
/// Launch 128 threads and batch * ceil(m/64) * ceil(n/64) blocks in 1D.
/// Positive dimensions, K divisible by 16 and N divisible by four. The
/// 16-byte aligned, row-major inputs hold batch*m*k and batch*k*n floats.
/// The disjoint 16-byte aligned output holds batch*m*n floats. Each length
/// must be within the runtime's 2^28 limit. For a pointwise convolution
/// (kind != 5), bias holds n floats and the batch count is one.
#[kernel]
pub unsafe fn matmul_pipeline(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    let work = thread::blockIdx_x();
    unsafe { product::<16, false, false>(a, b, bias, dst, m, k, n, kind, 0, work, a, a, 1) };
}

/// Fuse per-image channel scaling, pointwise projection and residual addition.
///
/// # Safety
/// Launch ceil(m/64) * ceil(n/64) blocks of 128 threads. Positive dimensions,
/// k divisible by 16, n divisible by 4 and m divisible by spatial. Inputs
/// x, gate, weights, bias, residual and the disjoint output hold m*k,
/// (m/spatial)*k, k*n, n, m*n and m*n floats respectively. All arrays are
/// 16-byte aligned, row-major and bounded by 2^28 floats apiece.
#[kernel]
pub unsafe fn matmul_gated_residual(
    x: *const f32,
    gate: *const f32,
    weights: *const f32,
    bias: *const f32,
    residual: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    spatial: u32,
) {
    let work = thread::blockIdx_x();
    unsafe {
        product::<16, false, true>(
            x, weights, bias, dst, m, k, n, 0, 0, work, gate, residual, spatial,
        )
    };
}

/// Use eight-term tiles when the reduction would end in a half tile.
///
/// # Safety
/// Same launch and buffers as matmul_pipeline, with K divisible by eight.
#[kernel]
pub unsafe fn matmul_narrow(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    let work = thread::blockIdx_x();
    unsafe { product::<8, false, false>(a, b, bias, dst, m, k, n, kind, 0, work, a, a, 1) };
}

/// One block writes a 64 by 64 output tile for at most 256 terms.
/// Each partial product is stored in its own contiguous output plane.
///
/// # Safety
/// Launch batch * ceil(m/64) * ceil(n/64) * ceil(k/256) blocks of 128.
/// The inputs follow matmul_pipeline and len = batch*m*n. Scratch is
/// 16-byte aligned, disjoint, and holds len*ceil(k/256) floats. All
/// counts must fit in 2^28 floats.
#[kernel]
pub unsafe fn matmul_split(
    a: *const f32,
    b: *const f32,
    tmp: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    len: u32,
) {
    // Kind 5 keeps the bias pointer unused. Only matmul_finish applies bias.
    let work = thread::blockIdx_x();
    unsafe { product::<16, true, false>(a, b, a, tmp, m, k, n, 5, len, work, a, a, 1) };
}

/// Three adjacent blocks read the same input tile and project it against
/// separate right operands. No concatenation, copying or output splitting.
///
/// # Safety
/// Launch 128 threads and 3 * batch * ceil(m/64) * ceil(n/64) blocks in 1D.
/// Positive dimensions, k divisible by 16, n divisible by four. All pointers
/// have 16-byte alignment. The common input has batch*m*k floats. Each
/// right operand and result has batch*k*n and batch*m*n floats respectively.
/// The three outputs are mutually disjoint and disjoint from all four
/// inputs. Each length is at most 2^28 floats.
#[kernel]
pub unsafe fn matmul_three(
    a: *const f32,
    b0: *const f32,
    b1: *const f32,
    b2: *const f32,
    d0: *mut f32,
    d1: *mut f32,
    d2: *mut f32,
    m: u32,
    k: u32,
    n: u32,
) {
    let work = thread::blockIdx_x();
    let (b, dst) = match work % 3 {
        0 => (b0, d0),
        1 => (b1, d1),
        _ => (b2, d2),
    };
    unsafe { product::<16, false, false>(a, b, a, dst, m, k, n, 5, 0, work / 3, a, a, 1) };
}

// The split specialization needs only one set of accumulators per block.
// Only the gated specialization reads the last three arguments.
#[device]
unsafe fn product<const TILE: u32, const SPLIT: bool, const GATED: bool>(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    len: u32,
    work: u32,
    gate: *const f32,
    residual: *const f32,
    spatial: u32,
) {
    // Two stages. Pad A by the number of rows a warp loads so each
    // four-float vector within a row writes to a separate set of banks.
    let vectors = TILE / 4;
    let stride = 64 + 32 / vectors;
    let (left, right) = if TILE == 8 {
        static mut A8: SharedArray<F32x4, 320> = SharedArray::UNINIT;
        static mut B8: SharedArray<F32x4, 256> = SharedArray::UNINIT;
        unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut A8),
                SharedArray::as_raw_mut_ptr(&raw mut B8),
            )
        }
    } else {
        static mut A: SharedArray<F32x4, 576> = SharedArray::UNINIT;
        static mut B: SharedArray<F32x4, 512> = SharedArray::UNINIT;
        unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut A),
                SharedArray::as_raw_mut_ptr(&raw mut B),
            )
        }
    };
    let thread = thread::threadIdx_x();

    let chunks = if SPLIT { k.div_ceil(GROUP) } else { 1 };
    let chunk = work % chunks;
    let block = work / chunks;
    let start_k = chunk * GROUP;
    let count = if SPLIT { (k - start_k).min(GROUP) } else { k };
    let across = n.div_ceil(64);
    let down = m.div_ceil(64);
    let tile = block / across;
    let batch = tile / down;
    let row = tile % down * 64;
    let column = block % across * 64;
    let x = thread % 16;
    let y = thread / 16;
    let col = column + x * 4;

    // Read valid neighbors for partial edges. Only complete vectors are
    // written, and all threads participate in every barrier.
    let row_a = row + thread / vectors;
    let base = start_k + thread % vectors * 4;
    let a0 = (batch * m + row_a.min(m - 1)) * k + base;
    let a1 = (batch * m + (row_a + 32).min(m - 1)) * k + base;
    let b0 = (batch * k + start_k + y) * n + col.min(n - 4);
    let b1 = b0 + 8 * n;
    let mut top = unsafe { *a.add(a0 as usize).cast::<F32x4>() };
    let mut low = unsafe { *b.add(b0 as usize).cast::<F32x4>() };
    let (mut bottom, mut high) = (top, low);
    if TILE == 16 {
        bottom = unsafe { *a.add(a1 as usize).cast::<F32x4>() };
        high = unsafe { *b.add(b1 as usize).cast::<F32x4>() };
    }
    // A tile can straddle multiple images. Use each clamped input row to
    // locate its own gate vector, including at the last partial tile.
    let mut g0 = 0;
    let mut g1 = 0;
    let mut top_gate = F32x4([1.; 4]);
    let mut bottom_gate = top_gate;
    if GATED {
        g0 = row_a.min(m - 1) / spatial * k + base;
        g1 = (row_a + 32).min(m - 1) / spatial * k + base;
        unsafe {
            top_gate = *gate.add(g0 as usize).cast::<F32x4>();
            bottom_gate = *gate.add(g1 as usize).cast::<F32x4>();
        }
    }
    let mut acc = [[0.0f32; 4]; 8];
    let mut sum = [[0.0f32; 4]; 8];
    let mut start = 0u32;
    while start < count {
        let stage = start / TILE % 2;
        let l = unsafe { left.add((stage * vectors * stride) as usize) };
        let r = unsafe { right.add((stage * vectors * 64) as usize) };
        #[unroll]
        for i in 0..4 {
            // Group K by the element in each vector, then the vector index.
            let pos = (i as u32 * vectors + thread % vectors) * stride + thread / vectors;
            // Match the standalone scaling kernel's FP32 rounding.
            if GATED {
                top.0[i] = mul_rn_f32(top.0[i], top_gate.0[i]);
                bottom.0[i] = mul_rn_f32(bottom.0[i], bottom_gate.0[i]);
            }
            unsafe {
                *l.cast::<f32>().add(pos as usize) = top.0[i];
                if TILE == 16 {
                    *l.cast::<f32>().add((pos + 32) as usize) = bottom.0[i];
                }
            }
        }
        unsafe {
            *r.add(thread as usize) = low;
            if TILE == 16 {
                *r.add((thread + 128) as usize) = high;
            }
        }
        // This barrier also retires readers of the previous stage before
        // anyone can overwrite it on the next iteration.
        thread::sync_threads();
        start += TILE;
        if start < count {
            let next = start * n;
            unsafe {
                top = *a.add((a0 + start) as usize).cast::<F32x4>();
                low = *b.add((b0 + next) as usize).cast::<F32x4>();
                if GATED {
                    top_gate = *gate.add((g0 + start) as usize).cast::<F32x4>();
                    bottom_gate = *gate.add((g1 + start) as usize).cast::<F32x4>();
                }
                if TILE == 16 {
                    bottom = *a.add((a1 + start) as usize).cast::<F32x4>();
                    high = *b.add((b1 + next) as usize).cast::<F32x4>();
                }
            }
        }
        #[unroll]
        for p in 0..TILE {
            let weights = unsafe { *r.add((p * 16 + x) as usize) };
            let pos = (p % 4 * vectors + p / 4) * (stride / 4) + y;
            #[unroll]
            for h in 0..2 {
                let values = unsafe { *l.add((pos + h as u32 * 8) as usize) };
                #[unroll]
                for i in 0..4 {
                    #[unroll]
                    for j in 0..4 {
                        let s = &mut acc[h * 4 + i][j];
                        *s = fma_rn_f32(values.0[i], weights.0[j], *s);
                    }
                }
            }
        }
        if !SPLIT && (start % GROUP == 0 || start == k) {
            #[unroll]
            for i in 0..8 {
                #[unroll]
                for j in 0..4 {
                    sum[i][j] += acc[i][j];
                    acc[i][j] = 0.0;
                }
            }
        }
    }

    #[unroll]
    for i in 0..8 {
        let row = row + y * 4 + i as u32 % 4 + i as u32 / 4 * 32;
        if row < m && col < n {
            let out = chunk * len + (batch * m + row) * n + col;
            let mut v = if SPLIT { acc[i] } else { sum[i] };
            if !SPLIT && kind != 5 {
                let b = unsafe { *bias.add(col as usize).cast::<F32x4>() };
                #[unroll]
                for c in 0..4 {
                    v[c] = activate(v[c] + b.0[c], kind);
                }
            }
            if GATED {
                let skip = unsafe { *residual.add(out as usize).cast::<F32x4>() };
                #[unroll]
                for c in 0..4 {
                    v[c] += skip.0[c];
                }
            }
            unsafe { *dst.add(out as usize).cast::<F32x4>() = F32x4(v) };
        }
    }
}

/// Sum partial products in the same 256-term order as matmul_pipeline.
///
/// # Safety
/// Launch ceil(len/512) blocks of 128 after matmul_split completes.
/// Pass its scratch buffer and matching len, k and n. Output must hold
/// len floats, be disjoint from inputs and be 16-byte aligned. For a
/// pointwise convolution (kind != 5), bias holds n aligned floats.
#[kernel]
pub unsafe fn matmul_finish(
    tmp: *const f32,
    bias: *const f32,
    dst: *mut f32,
    len: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    let pos = (thread::blockIdx_x() * 128 + thread::threadIdx_x()) * 4;
    if pos < len {
        let mut sum = [0.0f32; 4];
        #[unroll(4)]
        for chunk in 0..k.div_ceil(GROUP) {
            let off = chunk * len + pos;
            let v = unsafe { *tmp.add(off as usize).cast::<F32x4>() };
            #[unroll]
            for j in 0..4 {
                sum[j] += v.0[j];
            }
        }
        if kind != 5 {
            let b = unsafe { *bias.add((pos % n) as usize).cast::<F32x4>() };
            #[unroll]
            for j in 0..4 {
                sum[j] = activate(sum[j] + b.0[j], kind);
            }
        }
        unsafe { *dst.add(pos as usize).cast::<F32x4>() = F32x4(sum) };
    }
}

/// Sixteen lanes share each dot product. Eight neighboring lanes handle
/// consecutive columns so a warp can read four short stretches of weights.
///
/// # Safety
/// Launch 128 threads per block over batch * m * ceil(n / 8) blocks.
/// The three row-major buffers hold batch*m*k, batch*k*n and batch*m*n
/// floats, respectively. All sizes are positive and at most 2^28 floats.
/// The output is disjoint. Kind 5 is a plain matrix product. For all other
/// kinds bias holds n floats and the batch count is one.
#[kernel]
pub unsafe fn linear(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    static mut SUMS: SharedArray<f32, 32> = SharedArray::UNINIT;
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    let block = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let across = n.div_ceil(8);
    let row = block / across;
    let col = block % across * 8 + tid % 8;
    let base = row / m * k;
    let mut sum = 0.0f32;
    if col < n {
        #[unroll(8)]
        for i in 0..k / 16 {
            let j = i * 16 + tid / 8;
            let a = unsafe { *x.add((row * k + j) as usize) };
            let b = unsafe { *weights.add(((base + j) * n + col) as usize) };
            sum = fma_rn_f32(a, b, sum);
        }
        let j = k / 16 * 16 + tid / 8;
        if j < k {
            let a = unsafe { *x.add((row * k + j) as usize) };
            let b = unsafe { *weights.add(((base + j) * n + col) as usize) };
            sum = fma_rn_f32(a, b, sum);
        }
    }
    sum += warp::shuffle_xor_f32(sum, 16);
    sum += warp::shuffle_xor_f32(sum, 8);
    if warp::lane_id() < 8 {
        unsafe { *sums.add((tid / 32 * 8 + tid % 8) as usize) = sum };
    }
    thread::sync_threads();
    if tid < 8 && col < n {
        let mut total = if kind == 5 {
            0.0
        } else {
            unsafe { *bias.add(col as usize) }
        };
        #[unroll]
        for j in 0..4u32 {
            total += unsafe { *sums.add((j * 8 + tid) as usize) };
        }
        unsafe { *out.add((row * n + col) as usize) = activate(total, kind) };
    }
}
