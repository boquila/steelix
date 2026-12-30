//! Framing, one-sided real Fourier transforms and max-pooled projections.
use crate::index;
use cuda_device::{SharedArray, float, kernel, thread, vector::F32x4};

/// # Safety
/// Launch one thread per output in 1D. The inputs have `signal` values
/// per batch and the disjoint output has `frames * len` values per batch.
/// The importer bounds the final frame end and left + signal by u32::MAX.
#[kernel]
pub unsafe fn frames(
    x: *const f32,
    out: *mut f32,
    count: u32,
    signal: u32,
    frames: u32,
    len: u32,
    hop: u32,
    left: u32,
) {
    let i = index();
    if i < count {
        let frame = i / len;
        let pos = (frame % frames * hop + i % len).wrapping_sub(left);
        let value = if pos < signal {
            unsafe { *x.add((frame / frames * signal + pos) as usize) }
        } else {
            0.0
        };
        unsafe { *out.add(i as usize) = value };
    }
}

// Each block owns a transform. Bit-reversed input order lets every stage
// update disjoint pairs in place, leaving the output in frequency order.
#[inline(always)]
unsafe fn fft(
    x: *const f32,
    window: *const f32,
    out: *mut f32,
    len: u32,
    hop: u32,
    frames: u32,
    signal: u32,
    windowed: bool,
) {
    static mut REAL: SharedArray<f32, 1024> = SharedArray::UNINIT;
    static mut IMAG: SharedArray<f32, 1024> = SharedArray::UNINIT;
    let real = unsafe { SharedArray::as_raw_mut_ptr(&raw mut REAL) };
    let imag = unsafe { SharedArray::as_raw_mut_ptr(&raw mut IMAG) };
    let frame = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let threads = thread::blockDim_x();
    let base = frame / frames * signal + frame % frames * hop;
    let shift = len.leading_zeros() + 1;
    let mut j = tid;
    while j < len {
        let mut v = 0.0;
        if j < signal {
            v = unsafe { *x.add((base + j) as usize) };
            if windowed {
                v *= unsafe { *window.add(j as usize) };
            }
        }
        let i = (j.reverse_bits() >> shift) as usize;
        unsafe {
            *real.add(i) = v;
            *imag.add(i) = 0.0;
        }
        j += threads;
    }
    thread::sync_threads();

    // Halving a binary float is exact for every supported stage. This
    // keeps the same angles as -PI * t / half without a per-pair division.
    let mut phase = -core::f32::consts::PI;
    let mut half = 1;
    while half < len {
        let mut j = tid;
        while j < len / 2 {
            let t = j & (half - 1);
            let a = (2 * j - t) as usize;
            let b = a + half as usize;
            let angle = phase * t as f32;
            let c = float::cos_approx_f32(angle);
            let s = float::sin_approx_f32(angle);
            unsafe {
                let ar = *real.add(a);
                let ai = *imag.add(a);
                let br = *real.add(b);
                let bi = *imag.add(b);
                // Match the CPU butterfly's separately rounded products.
                let re = float::mul_rn_f32(br, c) - float::mul_rn_f32(bi, s);
                let im = float::mul_rn_f32(br, s) + float::mul_rn_f32(bi, c);
                *real.add(a) = ar + re;
                *imag.add(a) = ai + im;
                *real.add(b) = ar - re;
                *imag.add(b) = ai - im;
            }
            j += threads;
        }
        thread::sync_threads();
        half *= 2;
        phase *= 0.5;
    }

    let mut j = tid;
    while j <= len / 2 {
        let i = (frame * (len + 2) + 2 * j) as usize;
        unsafe {
            *out.add(i) = *real.add(j as usize);
            *out.add(i + 1) = *imag.add(j as usize);
        }
        j += threads;
    }
}

/// # Safety
/// Launch one 1D block per frame, with min(len / 2, 256) threads.
/// len is a power of two in 2..=1024. The input covers every frame's
/// min(signal, len) samples and the disjoint output has len + 2 floats
/// per frame. The counts fit the runtime's tensor storage limit.
#[kernel]
pub unsafe fn fourier(x: *const f32, out: *mut f32, len: u32, hop: u32, frames: u32, signal: u32) {
    unsafe { fft(x, x, out, len, hop, frames, signal, false) };
}

/// # Safety
/// As for [`fourier`], with an additional input of len window weights.
#[kernel]
pub unsafe fn fourier_windowed(
    x: *const f32,
    window: *const f32,
    out: *mut f32,
    len: u32,
    hop: u32,
    frames: u32,
    signal: u32,
) {
    unsafe { fft(x, window, out, len, hop, frames, signal, true) };
}

/// Multiply contiguous groups of input rows by the same weight matrix.
/// Reduce each 64-column tile before writing it to global memory.
///
/// # Safety
/// Launch 256 threads per block and batch * ceil(n / 64) blocks in 1D.
/// Inputs cover batch * rows * k and k * n floats, and the disjoint
/// output covers batch * n. All dimensions are positive and buffer
/// lengths fit the runtime's 2^28 element limit.
#[kernel]
pub unsafe fn max_projection(
    x: *const f32,
    weights: *const f32,
    out: *mut f32,
    rows: u32,
    k: u32,
    n: u32,
) {
    static mut INPUT: SharedArray<f32, 512> = SharedArray::UNINIT;
    static mut WEIGHTS: SharedArray<f32, 512> = SharedArray::UNINIT;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INPUT) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WEIGHTS) };
    let block = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let batch = block / n.div_ceil(64);
    let col = block % n.div_ceil(64) * 64;
    let lane = tid % 32;
    let warp = tid / 32;
    let mut peak = [f32::NEG_INFINITY; 2];
    let mut row = 0;
    while row < rows {
        let mut acc = [0.0f32; 16];
        let mut start = 0;
        while start < k {
            #[unroll]
            for h in 0..2u32 {
                let i = tid + h * 256;
                let r = row + i / 8;
                let c = col + i % 64;
                let p = start + i % 8;
                let q = start + i / 64;
                unsafe {
                    *left.add(i as usize) = if r < rows && p < k {
                        *x.add(((batch * rows + r) * k + p) as usize)
                    } else {
                        0.0
                    };
                    *right.add(i as usize) = if q < k && c < n {
                        *weights.add((q * n + c) as usize)
                    } else {
                        0.0
                    };
                }
            }
            thread::sync_threads();
            // Each warp computes eight rows across 64 columns. Shared
            // input values broadcast to all 32 lanes of that warp.
            #[unroll]
            for p in 0..8u32 {
                let pos = (p * 64 + lane) as usize;
                let b0 = unsafe { *right.add(pos) };
                let b1 = unsafe { *right.add(pos + 32) };
                #[unroll]
                for j in 0..8 {
                    let a = unsafe { *left.add(((warp + j as u32 * 8) * 8 + p) as usize) };
                    acc[j * 2] = float::fma_rn_f32(a, b0, acc[j * 2]);
                    acc[j * 2 + 1] = float::fma_rn_f32(a, b1, acc[j * 2 + 1]);
                }
            }
            thread::sync_threads();
            start += 8;
        }
        #[unroll]
        for j in 0..8 {
            if row + warp + j as u32 * 8 < rows {
                peak[0] = peak[0].max(acc[j * 2]);
                peak[1] = peak[1].max(acc[j * 2 + 1]);
            }
        }
        row += 64;
    }

    // The final multiply barrier frees the weight tile for eight partial
    // maxima per column. Tail rows never contribute a zero to a negative max.
    unsafe {
        *right.add((warp * 64 + lane) as usize) = peak[0];
        *right.add((warp * 64 + lane + 32) as usize) = peak[1];
    }
    thread::sync_threads();
    if tid < 64 && col + tid < n {
        let mut best = f32::NEG_INFINITY;
        #[unroll]
        for i in 0..8u32 {
            best = best.max(unsafe { *right.add((64 * i + tid) as usize) });
        }
        unsafe { *out.add((batch * n + col + tid) as usize) = best };
    }
}

/// Eight warps cover 64 rows by 128 channels. A warp reuses one vector
/// of weights across eight rows, with all lanes reading the same inputs.
///
/// # Safety
/// Launch 256 threads per block and batch * ceil(n / 128) blocks in 1D.
/// Require 1..=64 rows, positive k divisible by 16 and n divisible by four.
/// All pointers are 16-byte aligned. The row-major input and shared weights
/// hold batch * rows * k and k * n floats. The disjoint output holds
/// batch * n floats. Each length is at most 2^28.
#[kernel]
pub unsafe fn max_projection_fast(
    x: *const f32,
    weights: *const f32,
    out: *mut f32,
    rows: u32,
    k: u32,
    n: u32,
) {
    static mut INPUT: SharedArray<F32x4, 576> = SharedArray::UNINIT;
    static mut WEIGHTS: SharedArray<F32x4, 1024> = SharedArray::UNINIT;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INPUT) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WEIGHTS) };
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let warp = tid / 32;

    // Neighboring blocks read the same panel for different batches.
    let batches = thread::gridDim_x() / n.div_ceil(128);
    let batch = thread::blockIdx_x() % batches;
    let col = thread::blockIdx_x() / batches * 128 + lane * 4;
    // Duplicate the last real row instead of introducing a zero maximum.
    let row = (tid / 4).min(rows - 1);
    let a = (batch * rows + row) * k + tid % 4 * 4;
    let b = warp * n + col.min(n - 4);
    let mut values = unsafe { *x.add(a as usize).cast::<F32x4>() };
    let mut lo = unsafe { *weights.add(b as usize).cast::<F32x4>() };
    let mut hi = unsafe { *weights.add((b + 8 * n) as usize).cast::<F32x4>() };
    let mut acc = [[0.0f32; 4]; 8];
    let mut start = 0;
    while start < k {
        let stage = start / 16 % 2;
        let l = unsafe { left.add((stage * 288) as usize) };
        let r = unsafe { right.add((stage * 512) as usize) };
        // Transpose the input into groups of four rows. The extra eight
        // words per slice separate each warp's stores across shared banks.
        #[unroll]
        for i in 0..4 {
            let pos = (i as u32 * 4 + tid % 4) * 72 + tid / 4;
            unsafe { *l.cast::<f32>().add(pos as usize) = values.0[i] };
        }
        unsafe {
            *r.add(tid as usize) = lo;
            *r.add((tid + 256) as usize) = hi;
        }
        thread::sync_threads();
        start += 16;
        if start < k {
            let next = b + start * n;
            unsafe {
                values = *x.add((a + start) as usize).cast::<F32x4>();
                lo = *weights.add(next as usize).cast::<F32x4>();
                hi = *weights.add((next + 8 * n) as usize).cast::<F32x4>();
            }
        }
        #[unroll]
        for p in 0..16u32 {
            let w = unsafe { *r.add((p * 32 + lane) as usize) };
            let pos = (p % 4 * 4 + p / 4) * 18 + warp * 2;
            #[unroll]
            for h in 0..2 {
                let v = unsafe { *l.add((pos + h as u32) as usize) };
                #[unroll]
                for i in 0..4 {
                    #[unroll]
                    for j in 0..4 {
                        let s = &mut acc[h * 4 + i][j];
                        *s = float::fma_rn_f32(v.0[i], w.0[j], *s);
                    }
                }
            }
        }
    }

    // The last barrier retired readers of the inactive weight tile.
    // Reuse it for the eight partial maxima in each column.
    let peaks = unsafe { right.add((k / 16 % 2 * 512) as usize) };
    let mut peak = [f32::NEG_INFINITY; 4];
    #[unroll]
    for i in 0..8 {
        #[unroll]
        for j in 0..4 {
            peak[j] = peak[j].max(acc[i][j]);
        }
    }
    unsafe { *peaks.add(tid as usize) = F32x4(peak) };
    thread::sync_threads();
    if tid < 32 && col < n {
        #[unroll]
        for i in 1..8u32 {
            let part = unsafe { *peaks.add((i * 32 + lane) as usize) };
            #[unroll]
            for j in 0..4 {
                peak[j] = peak[j].max(part.0[j]);
            }
        }
        unsafe { *out.add((batch * n + col) as usize).cast::<F32x4>() = F32x4(peak) };
    }
}

// Each lane owns an 8x8 result. At depth 16 each warp covers half the
// columns and twice as many rows. Both tiles keep the same eight-row
// groups and the same order within each dot product and maximum.
// Keep shared arrays local to the kernel so their address space is known.
macro_rules! projection_pair {
    ($name:ident, $tile:literal, $inputs:literal, $weights:literal) => {
        /// Share one weight tile across two independent 64-row reductions.
        ///
        /// # Safety
        /// Launch (batch / 2) * ceil(n / 128) blocks of 256. Require rows == 64,
        /// even positive batch, positive k divisible by the tile depth and n divisible by four.
        /// The 16-byte aligned, row-major x, weights and disjoint out cover
        /// batch * rows * k, k * n and batch * n floats, all at most 2^28.
        #[kernel]
        pub unsafe fn $name(
            x: *const f32,
            weights: *const f32,
            out: *mut f32,
            rows: u32,
            k: u32,
            n: u32,
        ) {
            const TILE: u32 = $tile;
            static mut INPUT: SharedArray<F32x4, $inputs> = SharedArray::UNINIT;
            static mut WEIGHTS: SharedArray<F32x4, $weights> = SharedArray::UNINIT;
            let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INPUT) };
            let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WEIGHTS) };
            let vectors = TILE / 4;
            let lanes = 128 / TILE;
            let pitch = 128 + lanes;
            let inputs = pitch * vectors;
            let coeffs_per_stage = TILE * 32;
            let tid = thread::threadIdx_x();
            let pairs = thread::gridDim_x() / n.div_ceil(128);
            let batch = thread::blockIdx_x() % pairs * 2;
            let col = thread::blockIdx_x() / pairs * 128 + tid % 32 * 4;
            let a = (batch * rows + tid / vectors) * k + tid % vectors * 4;
            let b = tid / 32 * n + col.min(n - 4);
            let mut values = unsafe { *x.add(a as usize).cast::<F32x4>() };
            let mut coeffs = unsafe { *weights.add(b as usize).cast::<F32x4>() };
            let (mut bottom, mut upper) = (values, coeffs);
            if TILE == 16 {
                unsafe {
                    bottom = *x.add((a + 64 * k) as usize).cast::<F32x4>();
                    upper = *weights.add((b + 8 * n) as usize).cast::<F32x4>();
                }
            }
            let mut acc = [[0.0f32; 8]; 8];
            let mut start = 0;
            while start < k {
                let stage = start / TILE % 2;
                let l = unsafe { left.add((stage * inputs) as usize) };
                let r = unsafe { right.add((stage * coeffs_per_stage) as usize) };
                // Pad by one subwarp to keep the transpose stores in distinct banks.
                #[unroll]
                for i in 0..4 {
                    let pos = (i as u32 * vectors + tid % vectors) * pitch + tid / vectors;
                    unsafe {
                        *l.cast::<f32>().add(pos as usize) = values.0[i];
                        if TILE == 16 {
                            *l.cast::<f32>().add((pos + 64) as usize) = bottom.0[i];
                        }
                    }
                }
                unsafe {
                    *r.add(tid as usize) = coeffs;
                    if TILE == 16 {
                        *r.add((tid + 256) as usize) = upper;
                    }
                }
                thread::sync_threads();
                start += TILE;
                if start < k {
                    unsafe {
                        values = *x.add((a + start) as usize).cast::<F32x4>();
                        coeffs = *weights.add((b + start * n) as usize).cast::<F32x4>();
                        if TILE == 16 {
                            bottom = *x.add((a + 64 * k + start) as usize).cast::<F32x4>();
                            upper = *weights.add((b + (start + 8) * n) as usize).cast::<F32x4>();
                        }
                    }
                }
                #[unroll]
                for p in 0..TILE {
                    let offset = if TILE == 16 { tid / 64 % 2 * 16 } else { 0 };
                    let col4 = p * 32 + offset + tid % lanes;
                    let row4 =
                        (p % 4 * vectors + p / 4) * (pitch / 4) + tid / 128 * 16 + tid / lanes % 8;
                    let lo = unsafe { *r.add(col4 as usize) };
                    let hi = unsafe { *r.add((col4 + lanes) as usize) };
                    #[unroll]
                    for h in 0..2 {
                        let v = unsafe { *l.add((row4 + h as u32 * 8) as usize) };
                        #[unroll]
                        for i in 0..4 {
                            #[unroll]
                            for j in 0..4 {
                                let row = &mut acc[h * 4 + i];
                                row[j] = float::fma_rn_f32(v.0[i], lo.0[j], row[j]);
                                row[j + 4] = float::fma_rn_f32(v.0[i], hi.0[j], row[j + 4]);
                            }
                        }
                    }
                }
            }

            // Both inactive tiles are free for each group's eight partial maxima.
            let low = unsafe { right.add((k / TILE % 2 * coeffs_per_stage) as usize) };
            let high = unsafe { left.add((k / TILE % 2 * inputs) as usize) };
            let mut lo = [f32::NEG_INFINITY; 4];
            let mut hi = [f32::NEG_INFINITY; 4];
            #[unroll]
            for i in 0..8 {
                #[unroll]
                for j in 0..4 {
                    lo[j] = lo[j].max(acc[i][j]);
                    hi[j] = hi[j].max(acc[i][j + 4]);
                }
            }
            unsafe {
                *low.add(tid as usize) = F32x4(lo);
                *high.add(tid as usize) = F32x4(hi);
            }
            thread::sync_threads();
            if tid < 64 && col < n {
                let peaks = if tid % (2 * lanes) < lanes { low } else { high };
                let offset = if TILE == 16 { tid % 32 / 16 * 64 } else { 0 };
                let base = tid / 32 * 128 + offset + tid % lanes;
                let mut best = unsafe { *peaks.add(base as usize) };
                #[unroll]
                for i in 1..8u32 {
                    let part = unsafe { *peaks.add((base + lanes * i) as usize) };
                    #[unroll]
                    for j in 0..4 {
                        best.0[j] = best.0[j].max(part.0[j]);
                    }
                }
                let pos = (batch + tid / 32) * n + col;
                unsafe { *out.add(pos as usize).cast::<F32x4>() = best };
            }
        }
    };
}

projection_pair!(max_projection_pair, 8, 576, 512);
projection_pair!(max_projection_pair16, 16, 1088, 1024);
