//! FP32 activations times constants stored losslessly in BF16.
use cuda_device::{
    SharedArray,
    convert::{cvt_bf16x2_f32, cvt_f32x2_bf16x2, cvt_rz_bf16x2_f32},
    kernel, thread,
    vector::{F32x4, U32x4},
    warp,
    wmma::mma_m16n8k16_f32_bf16,
};

const WARPS: u32 = 4;

// Truncate once so that even a finite input near f32::MAX has a finite
// leading component. Round both residuals to nearest. The final residual
// can underflow for values near the lower limit of BF16.
#[inline(always)]
fn split(x: f32, y: f32) -> (u32, u32, u32) {
    let high = cvt_rz_bf16x2_f32(x, y);
    let (a, b) = cvt_f32x2_bf16x2(high);
    // Keep an infinite leading term intact. Subtracting it from itself
    // would introduce a spurious NaN into both residual products.
    let dx = if x.is_finite() { x - a } else { 0. };
    let dy = if y.is_finite() { y - b } else { 0. };
    let mid = cvt_bf16x2_f32(dx, dy);
    let (c, d) = cvt_f32x2_bf16x2(mid);
    let low = cvt_bf16x2_f32(dx - c, dy - d);
    (high, mid, low)
}

/// Four warps split the reduction of a 16 by 32 output tile. The two
/// residual products have their own FP32 accumulator to preserve low bits.
///
/// # Safety
/// SM80+, 128 threads, batch * ceil(m/16) * (n/32) blocks. Positive
/// dimensions, k divisible by 128 and n divisible by 32. Arrays have
/// 16-byte alignment, disjoint output and at most 2^28 logical elements
/// apiece. A and output contain batch*m*k and batch*m*n row-major floats.
/// B contains batch*k/2*n words. Pack adjacent K rows at the same column
/// into one word, with the earlier BF16 in its low half. Only pack finite
/// constants exactly representable in BF16.
#[kernel]
pub unsafe fn matmul_panels(a: *const f32, b: *const u32, dst: *mut f32, m: u32, k: u32, n: u32) {
    static mut SUMS: SharedArray<F32x4, { WARPS as usize * 128 }> = SharedArray::UNINIT;
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    let block = thread::blockIdx_x();
    let down = m.div_ceil(16);
    let across = n / 32;
    let tile = block / across;
    let batch = tile / down;
    let col = block % across * 32;
    let warp = thread::threadIdx_x() / 32;
    let lane = warp::lane_id();
    let group = lane / 4;
    let sub = lane % 4;
    let row = tile % down * 16 + group;
    let first = warp * 16 + sub * 4;
    let top = (batch * m + row.min(m - 1)) * k + first;
    let bottom = (batch * m + (row + 8).min(m - 1)) * k + first;
    let panel = (batch * k + first) / 2 * n + col + group * 4;
    let mut main = [[0.0f32; 4]; 4];
    let mut carry = [[0.0f32; 4]; 4];
    #[unroll(4)]
    for step in 0..k / (WARPS * 32) {
        // Stage two independent 16-wide slices before dependent arithmetic.
        // Both A and B apply the same permutation within the K slice.
        let mut lhs = [[[0.0f32; 4]; 2]; 2];
        let mut rhs = [[[0u32; 4]; 2]; 2];
        #[unroll]
        for i in 0..2 {
            let p = (step * 2 + i as u32) * WARPS * 16;
            let q = panel + p / 2 * n;
            unsafe {
                lhs[i][0] = (*a.add((top + p) as usize).cast::<F32x4>()).0;
                lhs[i][1] = (*a.add((bottom + p) as usize).cast::<F32x4>()).0;
                rhs[i][0] = (*b.add(q as usize).cast::<U32x4>()).0;
                rhs[i][1] = (*b.add((q + n) as usize).cast::<U32x4>()).0;
            }
        }
        #[unroll]
        for i in 0..2 {
            let mut hi = [0u32; 4];
            let mut mid = [0u32; 4];
            let mut lo = [0u32; 4];
            #[unroll]
            for j in 0..4 {
                let v = lhs[i][j % 2];
                let p = j / 2 * 2;
                (hi[j], mid[j], lo[j]) = split(v[p], v[p + 1]);
            }
            #[unroll]
            for c in 0..4 {
                let w = [rhs[i][0][c], rhs[i][1][c]];
                unsafe {
                    main[c] = mma_m16n8k16_f32_bf16(main[c], hi, w);
                    let small = mma_m16n8k16_f32_bf16(carry[c], lo, w);
                    carry[c] = mma_m16n8k16_f32_bf16(small, mid, w);
                }
            }
        }
    }

    // Four interleaved eight-column fragments become four adjacent floats
    // at a time. Each warp contributes a disjoint plane of partial sums.
    #[unroll]
    for j in 0..4 {
        let mut partial = [0.0f32; 4];
        #[unroll]
        for c in 0..4 {
            partial[c] = main[c][j] + carry[c][j];
        }
        let pos = warp * 128 + j as u32 * 32 + lane;
        unsafe { *sums.add(pos as usize) = F32x4(partial) };
    }
    thread::sync_threads();
    let r = row + warp / 2 * 8;
    if r < m {
        let mut result = [0.0f32; 4];
        #[unroll]
        for w in 0..WARPS {
            let pos = w * 128 + warp * 32 + lane;
            let partial = unsafe { *sums.add(pos as usize) };
            #[unroll]
            for c in 0..4 {
                result[c] += partial.0[c];
            }
        }
        let out = (batch * m + r) * n + col + sub * 8 + warp % 2 * 4;
        unsafe { *dst.add(out as usize).cast::<F32x4>() = F32x4(result) };
    }
}
