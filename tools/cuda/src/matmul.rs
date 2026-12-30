//! Row-major batched products. Each input has its own matrix in every batch.
use crate::dense::Rows;
use cuda_device::{
    SharedArray,
    float::{add_rn_f32, fma_rn_f32},
    kernel, thread,
    vector::F32x4,
};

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
/// For kind != 5, bias holds n floats and batch is one.
#[kernel]
pub unsafe fn matmul_small(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    out: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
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
        if kind != 5 {
            let b = unsafe { *bias.add((i % n) as usize) };
            acc = crate::activate(add_rn_f32(acc, b), kind);
        }
        unsafe { *out.add((batch * m * n + i) as usize) = acc };
    }
}

/// Use small tiles to keep more multiprocessors busy on short products.
///
/// # Safety
/// Launch batch * ceil(m/16) * ceil(n/32) blocks of 128 threads.
/// Require positive m, k, n, k divisible by 16 and at most 256, n divisible
/// by four. Aligned row-major A, B and disjoint output hold batch*m*k,
/// batch*k*n and batch*m*n floats, each at most 2^28. When kind != 5,
/// batch is one and bias holds n floats. All base addresses are 16-byte aligned.
#[kernel]
pub unsafe fn matmul_short(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    unsafe { short::<false>(Rows::plain(a), b, bias, dst, m, k, n, kind) };
}

/// # Safety
/// Same inputs and safety requirements as matmul_join, with k at most
/// 256. Launch ceil(m/16) * ceil(n/32) blocks of 128 threads.
#[kernel]
pub unsafe fn matmul_join_short(
    a: *const f32,
    b: *const f32,
    c: *const f32,
    weights: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    first: u32,
    second: u32,
) {
    let rows = Rows::joined(a, b, c, first, second);
    unsafe { short::<true>(rows, weights, bias, dst, m, k, n, kind) };
}

#[cuda_device::device]
unsafe fn short<const JOINED: bool>(
    a: Rows,
    b: *const f32,
    bias: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
) {
    use crate::activate;
    // Alternate stages so only one barrier is needed per 16 terms.
    // A row holds four vectors and a pad vector. The four rows read
    // by each warp then occupy different shared-memory banks.
    static mut A: SharedArray<F32x4, 160> = SharedArray::UNINIT;
    static mut B: SharedArray<F32x4, 256> = SharedArray::UNINIT;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut A) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut B) };
    let tid = thread::threadIdx_x();
    let block = thread::blockIdx_x();
    let across = n.div_ceil(32);
    let down = m.div_ceil(16);
    let tile = block / across;
    let batch = tile / down;
    let base = tile % down * 16;
    let x = tid % 8;
    let y = tid / 8;
    let row = base + y;
    let col = block % across * 32 + x * 4;

    // Clamp duplicate edge loads. Every lane participates in all barriers.
    let a0 = batch * m + (base + tid / 4).min(m - 1);
    let shift = tid % 4 * 4;
    let b0 = (batch * k + y) * n + col.min(n - 4);
    let mut av = F32x4([0.; 4]);
    if tid < 64 {
        av = unsafe { a.read(JOINED, k, a0, shift) };
    }
    let mut bv = unsafe { *b.add(b0 as usize).cast::<F32x4>() };
    let write = (tid / 4 * 5 + tid % 4) as usize;
    let mut acc = [0.0f32; 4];
    let mut start = 0u32;
    while start < k {
        let stage = start / 16 % 2;
        let l = unsafe { left.add((stage * 80) as usize) };
        let r = unsafe { right.add((stage * 128) as usize) };
        if tid < 64 {
            unsafe { *l.add(write) = av };
        }
        unsafe { *r.add(tid as usize) = bv };
        thread::sync_threads();
        start += 16;
        if start < k {
            if tid < 64 {
                av = unsafe { a.read(JOINED, k, a0, shift + start) };
            }
            bv = unsafe { *b.add((b0 + start * n) as usize).cast::<F32x4>() };
        }
        #[unroll]
        for q in 0..4u32 {
            let values = unsafe { *l.add((y * 5 + q) as usize) };
            #[unroll]
            for i in 0..4 {
                let weights = unsafe { *r.add(((q * 4 + i as u32) * 8 + x) as usize) };
                #[unroll]
                for j in 0..4 {
                    acc[j] = fma_rn_f32(values.0[i], weights.0[j], acc[j]);
                }
            }
        }
    }
    if row < m && col < n {
        // The ordinary pipeline adds its single group to an initial +0.
        #[unroll]
        for j in 0..4 {
            acc[j] = add_rn_f32(0., acc[j]);
        }
        if kind != 5 {
            let shift = unsafe { *bias.add(col as usize).cast::<F32x4>() };
            #[unroll]
            for j in 0..4 {
                acc[j] = activate(acc[j] + shift.0[j], kind);
            }
        }
        let out = (batch * m + row) * n + col;
        unsafe { *dst.add(out as usize).cast::<F32x4>() = F32x4(acc) };
    }
}

/// Weight-only matmul. Each warp computes one output, reading quantized
/// groups from consecutive words of one column without expanding the table.
///
/// # Safety
/// Launch ceil(len/4) blocks of 128 threads. Input holds len/n rows of k
/// floats aligned to 16 bytes, disjoint dst holds len floats. Columns have
/// ceil(k/block) groups of 2, 4 or 8-bit values. Each group holds exactly
/// 2^word_shift words, one scale and (if present) one zero point. Require
/// positive dimensions, at most 2^28 elements per buffer, and a power-of-two
/// block length of at least 16. Unused zeros may alias scales.
#[kernel]
pub unsafe fn matmul_nbits(
    x: *const f32,
    weights: *const u32,
    scales: *const f32,
    zeros: *const f32,
    dst: *mut f32,
    len: u32,
    k: u32,
    n: u32,
    bits: u32,
    word_shift: u32,
    has_zero: u32,
) {
    use cuda_device::{float::mul_rn_f32, warp};
    let i = thread::blockIdx_x() * 4 + thread::threadIdx_x() / 32;
    if i >= len {
        return;
    }
    let row = i / n * k;
    let last_word = (k * bits - 1) / 32;
    let groups = (last_word >> word_shift) + 1;
    let base = i % n * groups;
    let mask = (1u32 << bits) - 1;
    let mut acc = [0.0f32; 4];
    let mut j = warp::lane_id() * 4;
    while j < k {
        // Four consecutive values always fit inside one packed word.
        let bit = j * bits;
        let word = bit / 32;
        let group = (base + (word >> word_shift)) as usize;
        let packed = unsafe { *weights.add(((base << word_shift) + word) as usize) };
        let codes = packed >> (bit % 32);
        let scale = unsafe { *scales.add(group) };
        let zero = if has_zero != 0 {
            unsafe { *zeros.add(group) }
        } else {
            (1u32 << (bits - 1)) as f32
        };
        let a = unsafe { x.add((row + j) as usize) };
        let aligned = k % 4 == 0;
        let values = if aligned {
            unsafe { (*a.cast::<F32x4>()).0 }
        } else {
            [0.; 4]
        };
        #[unroll]
        for p in 0..4 {
            if aligned || j + (p as u32) < k {
                let v = if aligned {
                    values[p]
                } else {
                    unsafe { *a.add(p) }
                };
                let q = (codes >> (p as u32 * bits)) & mask;
                let weight = mul_rn_f32(q as f32 - zero, scale);
                acc[p] = fma_rn_f32(v, weight, acc[p]);
            }
        }
        j += 128;
    }
    let sum = warp::reduce_sum_f32((acc[0] + acc[1]) + (acc[2] + acc[3]));
    if warp::lane_id() == 0 {
        unsafe { *dst.add(i as usize) = sum };
    }
}
