//! FP32 products for grids with few blocks. Eight warps share a
//! 64 by 64 output tile. Each lane accumulates four rows by four columns.
use super::{GROUP, POST, STANDARD, store};
use cuda_device::{SharedArray, device, float::fma_rn_f32, kernel, thread, vector::F32x4};

const TILE: u32 = 16;
// One stage holds 64 by 16 floats of A and 16 by 64 floats of B.
const STAGE: usize = 512;

/// # Safety
/// Launch 256 threads and batch * ceil(m/64) * ceil(n/64) blocks in 1D.
/// Positive dimensions, k divisible by 16 and n divisible by four.
/// Inputs hold batch*m*k and batch*k*n row-major floats. The disjoint
/// output holds batch*m*n floats. All arrays have 16-byte alignment
/// and at most 2^28 floats each. Bias holds n floats. For post=2, scale
/// holds n floats and skip holds batch*m*n.
/// For post=15, scale and skip are ignored. Output is disjoint from inputs.
#[kernel]
pub unsafe fn matmul_compact_post(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    scale: *const f32,
    skip: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    post: u32,
) {
    let block = thread::blockIdx_x();
    unsafe { multiply::<POST>(a, b, bias, scale, skip, dst, m, k, n, post, block) };
}

/// # Safety
/// Same input and output sizes as three matmul_compact_post products
/// sharing A. No bias, scale or skip. Use 256 threads per block.
/// Launch three times the block count. The three outputs must be mutually
/// disjoint and disjoint from all four inputs.
#[kernel]
pub unsafe fn matmul_compact_three(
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
    unsafe { multiply::<STANDARD>(a, b, a, a, a, dst, m, k, n, 5, work / 3) };
}

#[device]
unsafe fn multiply<const MODE: u32>(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    scale: *const f32,
    skip: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    block: u32,
) {
    static mut DATA: SharedArray<F32x4, { 2 * STAGE }> = SharedArray::UNINIT;
    let base = unsafe { SharedArray::as_raw_mut_ptr(&raw mut DATA) };
    let tid = thread::threadIdx_x();
    let x = tid % 16;
    let y = tid / 16;
    let across = n.div_ceil(64);
    let down = m.div_ceil(64);
    let tile = block / across;
    let batch = tile / down;
    let row = tile % down * 64;
    let col = block % across * 64 + x * 4;

    // Clamp incomplete edges to valid vectors. Every lane must take part
    // in the loads and barriers, even if its output is out of range.
    let a0 = (batch * m + (row + tid / 4).min(m - 1)) * k + tid % 4 * 4;
    let b0 = (batch * k + y) * n + col.min(n - 4);
    // Reorder adjacent four-float vectors for each odd pair of rows.
    // Undo this permutation on read to keep the original arithmetic order.
    let lane = (tid ^ ((tid >> 3) & 1)) as usize;
    let mut left = unsafe { *a.add(a0 as usize).cast::<F32x4>() };
    let mut right = unsafe { *b.add(b0 as usize).cast::<F32x4>() };
    let mut acc = [[0.0f32; 4]; 4];
    let mut sum = [[0.0f32; 4]; 4];
    let mut start = 0u32;
    while start < k {
        let read = unsafe { base.add((start / TILE % 2) as usize * STAGE) };
        unsafe {
            *read.add(lane) = left;
            *read.add(256 + tid as usize) = right;
        }
        // This barrier also retires readers of the previous stage.
        thread::sync_threads();
        start += TILE;
        if start < k {
            unsafe {
                left = *a.add((a0 + start) as usize).cast::<F32x4>();
                right = *b.add((b0 + start * n) as usize).cast::<F32x4>();
            }
        }
        #[unroll]
        for q in 0..4u32 {
            let at = y * 4 + (q ^ ((y / 2) & 1));
            let mut rows = [[0.0f32; 4]; 4];
            #[unroll]
            for i in 0..4 {
                rows[i] = unsafe { (*read.add((at + i as u32 * 64) as usize)).0 };
            }
            #[unroll]
            for r in 0..4 {
                let offset = 256 + (q * 4 + r as u32) * 16 + x;
                let weights = unsafe { *read.add(offset as usize) };
                #[unroll]
                for i in 0..4 {
                    #[unroll]
                    for j in 0..4 {
                        acc[i][j] = fma_rn_f32(rows[i][r], weights.0[j], acc[i][j]);
                    }
                }
            }
        }
        if start % GROUP == 0 || start == k {
            #[unroll]
            for i in 0..4 {
                #[unroll]
                for j in 0..4 {
                    sum[i][j] += acc[i][j];
                    acc[i][j] = 0.0;
                }
            }
        }
    }
    #[unroll]
    for i in 0..4 {
        let row = row + y + i as u32 * 16;
        if row < m && col < n {
            let pos = (batch * m + row) * n + col;
            unsafe { store::<MODE>(sum[i], bias, scale, skip, dst, col, pos, kind) };
        }
    }
}
