//! Framing, one-sided real Fourier transforms and max-pooled projections.
use crate::index;
use cuda_device::{SharedArray, float, kernel, thread};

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
