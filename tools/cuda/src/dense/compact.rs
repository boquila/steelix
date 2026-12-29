//! FP32 projection tile for short grids. Four warps share 32x16 and
//! 16x64 panels, with a second stage for the following reduction step.
use super::{GROUP, POST, STANDARD, store};
use cuda_device::{SharedArray, device, float::fma_rn_f32, kernel, thread, vector::F32x4};

const TILE: u32 = 16;
const STAGE: usize = 128 + 256;

/// # Safety
/// Launch 128 threads and batch * ceil(m/32) * ceil(n/64) blocks in 1D.
/// Positive dimensions, k divisible by 16 and n divisible by four.
/// Inputs hold batch*m*k and batch*k*n row-major floats. The disjoint
/// output holds batch*m*n floats. All arrays have 16-byte alignment
/// and at most 2^28 floats each. Bias holds n floats. For post=2, scale
/// holds n floats and skip holds batch*m*n. For post=15, both are ignored.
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
    unsafe { multiply::<false, POST>(a, b, bias, scale, skip, dst, m, k, n, post, 0, block) };
}

/// # Safety
/// Same dimensions and alignment as matmul_compact_post, with three
/// separate right operands and outputs sharing the left operand.
/// No bias, scale or skip. Launch three times the block count at 128 threads
/// per block. The three outputs must be mutually disjoint and disjoint
/// from all four inputs.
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
    unsafe { multiply::<false, STANDARD>(a, b, a, a, a, dst, m, k, n, 5, 0, work / 3) };
}

/// # Safety
/// Launch 128 threads and batch * ceil(m/32) * ceil(n/64) * ceil(k/256)
/// blocks in 1D. Positive dimensions, k divisible by 16, n divisible by
/// four and len = batch*m*n. A and B have batch*m*k and batch*k*n row-major
/// floats. Disjoint scratch holds len*ceil(k/256) floats. Each allocation
/// is 16-byte aligned and contains at most 2^28 floats.
#[kernel]
pub unsafe fn matmul_compact_split(
    a: *const f32,
    b: *const f32,
    tmp: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    len: u32,
) {
    let work = thread::blockIdx_x();
    unsafe { multiply::<true, STANDARD>(a, b, a, a, a, tmp, m, k, n, 5, len, work) };
}

// Split blocks each compute one group. Only the unsplit paths accumulate
// successive groups here. The finish kernels combine the split groups.
#[device]
unsafe fn multiply<const SPLIT: bool, const MODE: u32>(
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
    len: u32,
    work: u32,
) {
    static mut DATA: SharedArray<F32x4, { 2 * STAGE }> = SharedArray::UNINIT;
    let base = unsafe { SharedArray::as_raw_mut_ptr(&raw mut DATA) };
    let tid = thread::threadIdx_x();
    let x = tid % 16;
    let y = tid / 16;
    let parts = if SPLIT { k.div_ceil(GROUP) } else { 1 };
    let chunk = work % parts;
    let block = work / parts;
    let first = chunk * GROUP;
    let count = if SPLIT { (k - first).min(GROUP) } else { k };
    let across = n.div_ceil(64);
    let down = m.div_ceil(32);
    let tile = block / across;
    let batch = tile / down;
    let row = tile % down * 32;
    let col = block % across * 64 + x * 4;

    // All lanes load valid vectors and participate in every barrier, even
    // at a partial edge. A short last group still contains whole K tiles.
    let a0 = (batch * m + (row + tid / 4).min(m - 1)) * k + first + tid % 4 * 4;
    let b0 = (batch * k + first + y) * n + col.min(n - 4);
    let b1 = b0 + 8 * n;
    let lane = (tid ^ ((tid >> 3) & 1)) as usize;
    let mut left = unsafe { *a.add(a0 as usize).cast::<F32x4>() };
    let mut low = unsafe { *b.add(b0 as usize).cast::<F32x4>() };
    let mut high = unsafe { *b.add(b1 as usize).cast::<F32x4>() };
    let mut acc = [[0.0f32; 4]; 4];
    let mut sum = [[0.0f32; 4]; 4];
    let mut start = 0u32;
    while start < count {
        let read = unsafe { base.add((start / TILE % 2) as usize * STAGE) };
        unsafe {
            *read.add(lane) = left;
            *read.add(128 + tid as usize) = low;
            *read.add(256 + tid as usize) = high;
        }
        // All readers of the previous stage retire before its next write.
        thread::sync_threads();
        start += TILE;
        if start < count {
            let next = start * n;
            unsafe {
                left = *a.add((a0 + start) as usize).cast::<F32x4>();
                low = *b.add((b0 + next) as usize).cast::<F32x4>();
                high = *b.add((b1 + next) as usize).cast::<F32x4>();
            }
        }
        #[unroll]
        for q in 0..4u32 {
            // Undo the lane permutation for rows y, y+8, y+16 and y+24.
            let at = y * 4 + (q ^ ((y / 2) & 1));
            let mut rows = [[0.0f32; 4]; 4];
            #[unroll]
            for i in 0..4 {
                rows[i] = unsafe { (*read.add((at + i as u32 * 32) as usize)).0 };
            }
            #[unroll]
            for r in 0..4 {
                let offset = 128 + (q * 4 + r as u32) * 16 + x;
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
        if !SPLIT && (start % GROUP == 0 || start == k) {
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
        let row = row + y + i as u32 * 8;
        if row < m && col < n {
            let pos = chunk * len + (batch * m + row) * n + col;
            if SPLIT {
                unsafe { *dst.add(pos as usize).cast::<F32x4>() = F32x4(acc[i]) };
            } else {
                unsafe { store::<MODE>(sum[i], bias, scale, skip, dst, col, pos, kind) };
            }
        }
    }
}
