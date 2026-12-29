//! Row-major batched products. Each input has its own matrix in every batch.
use cuda_device::{SharedArray, float::fma_rn_f32, kernel, thread};

/// One 64 × 64 output tile per block, accumulated in 4 × 4 register tiles.
///
/// # Safety
/// Launch 256 threads per block and `batch * ceil(m/64) * ceil(n/64)` blocks
/// in one dimension. The inputs must contain `batch*m*k` and `batch*k*n`
/// floats. The disjoint output must hold `batch*m*n` floats. All dimensions
/// are positive and all three lengths are at most the runtime's 2^28 limit.
#[kernel]
pub unsafe fn matmul(a: *const f32, b: *const f32, out: *mut f32, m: u32, k: u32, n: u32) {
    static mut A: SharedArray<f32, 512> = SharedArray::UNINIT;
    static mut B: SharedArray<f32, 512> = SharedArray::UNINIT;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut A) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut B) };

    let block = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let across = n.div_ceil(64);
    let down = m.div_ceil(64);
    let batch = block / (across * down);
    let row = (block / across % down) * 64;
    let col = (block % across) * 64;
    let y = tid / 16;
    let x = tid % 16;
    let mut acc = [0.0f32; 16];
    // Limit rounding error in long inner products. Each partial dot product
    // covers at most 256 channels before joining the running total.
    let mut total = [0.0f32; 16];
    let mut start = 0;
    while start < k {
        // Each thread fills two cells of each tile. Pad the edges here so
        // every thread can participate in both barriers and the same FMAs.
        #[unroll]
        for half in 0..2u32 {
            let i = tid + half * 256;
            let ar = row + i / 8;
            let ac = start + i % 8;
            let br = start + i / 64;
            let bc = col + i % 64;
            unsafe {
                *left.add(i as usize) = if ar < m && ac < k {
                    *a.add(((batch * m + ar) * k + ac) as usize)
                } else {
                    0.0
                };
                *right.add(i as usize) = if br < k && bc < n {
                    *b.add(((batch * k + br) * n + bc) as usize)
                } else {
                    0.0
                };
            }
        }
        thread::sync_threads();

        // Adjacent lanes read adjacent columns of B and share a value of A.
        #[unroll]
        for p in 0..8u32 {
            let mut bv = [0.0f32; 4];
            #[unroll]
            for j in 0..4 {
                bv[j] = unsafe { *right.add((p * 64 + x + j as u32 * 16) as usize) };
            }
            #[unroll]
            for i in 0..4 {
                let av = unsafe { *left.add(((y + i as u32 * 16) * 8 + p) as usize) };
                #[unroll]
                for j in 0..4 {
                    acc[i * 4 + j] = fma_rn_f32(av, bv[j], acc[i * 4 + j]);
                }
            }
        }
        thread::sync_threads();
        start += 8;
        if start % 256 == 0 || start >= k {
            #[unroll]
            for i in 0..16 {
                total[i] += acc[i];
                acc[i] = 0.0;
            }
        }
    }

    #[unroll]
    for i in 0..4 {
        let r = row + y + i as u32 * 16;
        #[unroll]
        for j in 0..4 {
            let c = col + x + j as u32 * 16;
            if r < m && c < n {
                unsafe { *out.add(((batch * m + r) * n + c) as usize) = total[i * 4 + j] };
            }
        }
    }
}

/// One thread per result for products too narrow to fill a shared tile.
///
/// # Safety
/// Same storage and size requirements as [`matmul`]. Launch 128 threads
/// per block and `batch * ceil(m*n/128)` blocks in one dimension.
#[kernel]
pub unsafe fn matmul_small(a: *const f32, b: *const f32, out: *mut f32, m: u32, k: u32, n: u32) {
    let block = thread::blockIdx_x();
    let tiles = (m * n).div_ceil(128);
    let batch = block / tiles;
    let i = (block % tiles) * 128 + thread::threadIdx_x();
    if i < m * n {
        let row = (batch * m + i / n) * k;
        let col = batch * k * n + i % n;
        let mut acc = 0.0;
        #[unroll(4)]
        for p in 0..k {
            let av = unsafe { *a.add((row + p) as usize) };
            let bv = unsafe { *b.add((col + p * n) as usize) };
            acc = fma_rn_f32(av, bv, acc);
        }
        unsafe { *out.add((batch * m * n + i) as usize) = acc };
    }
}
