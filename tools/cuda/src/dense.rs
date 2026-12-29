//! FP32 matrix products that overlap vector loads with arithmetic.
use crate::activate;
use cuda_device::{SharedArray, float::fma_rn_f32, kernel, thread, vector::F32x4, warp};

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
    // Two stages. Pad A by eight floats per K slice to separate the four
    // groups of eight rows written by each warp into distinct banks.
    static mut A: SharedArray<F32x4, 576> = SharedArray::UNINIT;
    static mut B: SharedArray<F32x4, 512> = SharedArray::UNINIT;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut A) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut B) };
    let thread = thread::threadIdx_x();
    let block = thread::blockIdx_x();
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
    let row_a = row + thread / 4;
    let a0 = (batch * m + row_a.min(m - 1)) * k + thread % 4 * 4;
    let a1 = (batch * m + (row_a + 32).min(m - 1)) * k + thread % 4 * 4;
    let b0 = (batch * k + y) * n + col.min(n - 4);
    let b1 = b0 + 8 * n;
    let mut top = unsafe { *a.add(a0 as usize).cast::<F32x4>() };
    let mut bottom = unsafe { *a.add(a1 as usize).cast::<F32x4>() };
    let mut low = unsafe { *b.add(b0 as usize).cast::<F32x4>() };
    let mut high = unsafe { *b.add(b1 as usize).cast::<F32x4>() };
    let mut acc = [[0.0f32; 4]; 8];
    let mut sum = [[0.0f32; 4]; 8];
    let mut start = 0u32;
    while start < k {
        let stage = start / 16 % 2;
        let l = unsafe { left.add((stage * 288) as usize) };
        let r = unsafe { right.add((stage * 256) as usize) };
        #[unroll]
        for i in 0..4 {
            // Group K by its low two bits, then its high two bits.
            let pos = (i as u32 * 4 + thread % 4) * 72 + thread / 4;
            unsafe {
                *l.cast::<f32>().add(pos as usize) = top.0[i];
                *l.cast::<f32>().add((pos + 32) as usize) = bottom.0[i];
            }
        }
        unsafe {
            *r.add(thread as usize) = low;
            *r.add((thread + 128) as usize) = high;
        }
        // This barrier also retires readers of the previous stage before
        // anyone can overwrite it on the next iteration.
        thread::sync_threads();
        start += 16;
        if start < k {
            let next = start * n;
            unsafe {
                top = *a.add((a0 + start) as usize).cast::<F32x4>();
                bottom = *a.add((a1 + start) as usize).cast::<F32x4>();
                low = *b.add((b0 + next) as usize).cast::<F32x4>();
                high = *b.add((b1 + next) as usize).cast::<F32x4>();
            }
        }
        #[unroll]
        for p in 0..16u32 {
            let weights = unsafe { *r.add((p * 16 + x) as usize) };
            let pos = (p % 4 * 4 + p / 4) * 18 + y;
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
        // Keep the 256-term grouping of the generic product.
        if start % 256 == 0 || start == k {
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
            let out = (batch * m + row) * n + col;
            let mut v = sum[i];
            if kind != 5 {
                let b = unsafe { *bias.add(col as usize).cast::<F32x4>() };
                #[unroll]
                for c in 0..4 {
                    v[c] = activate(v[c] + b.0[c], kind);
                }
            }
            unsafe { *dst.add(out as usize).cast::<F32x4>() = F32x4(v) };
        }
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
