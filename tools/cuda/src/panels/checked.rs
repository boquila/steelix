//! Select two or three terms from the error measured on each live input.
use super::{RESTORE_BF16, TWO_TERM, project};
use cuda_device::{
    SharedArray,
    convert::{cvt_bf16x2_f32, cvt_f16x2_f32, cvt_f32x2_f16x2},
    float, kernel, thread,
    vector::{F32x4, U32x2},
    warp,
};

// Keep the same leading BF16 bits. Center the discarded tail before
// converting it to FP16 so that both signs use its available precision.
pub(super) const CENTER: f32 = 3. / 1024.;
pub(super) const HIGH_SCALE: f32 = 128.;
pub(super) const LOW_SCALE: f32 = 16384.;

#[inline(always)]
pub(super) fn split_half(x: f32, y: f32) -> (u32, u32) {
    let a = f32::from_bits(x.to_bits() & 0xffff_0000);
    let b = f32::from_bits(y.to_bits() & 0xffff_0000);
    let high = cvt_f16x2_f32(a * HIGH_SCALE, b * HIGH_SCALE);
    // Subtracting a finite value's truncated leading part is exact. Fold
    // that subtraction into the existing FMA, since 1+CENTER is exact.
    let r = float::fma_rn_f32(a, -(1. + CENTER), x);
    let s = float::fma_rn_f32(b, -(1. + CENTER), y);
    (high, cvt_f16x2_f32(r * LOW_SCALE, s * LOW_SCALE))
}

#[inline(always)]
fn squared_loss(x: f32, y: f32) -> f32 {
    let (high, low) = split_half(x, y);
    let (a, b) = cvt_f32x2_f16x2(high);
    let (u, v) = cvt_f32x2_f16x2(low);
    let dx = float::fma_rn_f32(a, -(1. + CENTER) / HIGH_SCALE, x);
    let dy = float::fma_rn_f32(b, -(1. + CENTER) / HIGH_SCALE, y);
    let dx = float::fma_rn_f32(u, -1. / LOW_SCALE, dx);
    let dy = float::fma_rn_f32(v, -1. / LOW_SCALE, dy);
    dx * dx + dy * dy
}

/// Estimate the effect of using two terms, independently for each row.
/// A block reports the largest squared estimate among four rows.
///
/// # Safety
/// Launch 4 * ceil(m/16) blocks of 128 threads. Positive k is divisible
/// by 128. A holds m*k row-major floats, at most 2^28. Flags holds one
/// float per block, disjoint from A. Both buffers are 16-byte aligned.
#[kernel]
pub unsafe fn panel_error(a: *const f32, flags: *mut f32, m: u32, k: u32) {
    static mut ERRORS: SharedArray<F32x4, 1> = SharedArray::UNINIT;
    let errors = unsafe { SharedArray::as_raw_mut_ptr(&raw mut ERRORS) };
    let tid = thread::threadIdx_x();
    let warp = tid / 32;
    let lane = warp::lane_id();
    let block = thread::blockIdx_x();
    let row = block * 4 + warp;
    let mut norm = 0.0f32;
    let mut loss = 0.0f32;
    let mut peak = 0u32;
    if row < m {
        let start = row * (k / 4) + lane;
        #[unroll(2)]
        for i in 0..k / 128 {
            let v = unsafe { *a.cast::<F32x4>().add((start + i * 32) as usize) }.0;
            norm += (v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3]);
            // Unsigned magnitudes order all nonfinite values above 64.
            let lo = v[0].abs().to_bits().max(v[1].abs().to_bits());
            let hi = v[2].abs().to_bits().max(v[3].abs().to_bits());
            peak = peak.max(lo.max(hi));
            loss += squared_loss(v[0], v[1]) + squared_loss(v[2], v[3]);
        }
    }
    let reject = warp::any(peak > 64.0f32.to_bits());
    let loss = float::sqrt_rn_f32(warp::reduce_sum_f32(loss));
    let norm = float::sqrt_rn_f32(warp::reduce_sum_f32(norm));
    // Include the residual accumulation in the conversion estimate.
    // The product separately checks the actual partial sums before storing.
    let carry = (k / 64 + 2) as f32 * (f32::EPSILON / 128.) * norm;
    let squared = (loss + carry) * (loss + carry);
    let value = if !reject && squared.is_finite() {
        squared
    } else {
        f32::INFINITY
    };
    if lane == 0 {
        unsafe { *errors.cast::<f32>().add(warp as usize) = value };
    }
    thread::sync_threads();
    if tid == 0 {
        let e = unsafe { *errors }.0;
        unsafe { *flags.add(block as usize) = e[0].max(e[1]).max(e[2].max(e[3])) };
    }
}

// A BF16 exponent e becomes e - offset in the encoded half. When that
// is nonpositive the subnormal significand must shift right by 1+offset-e.
// Count the three extra low bits in a half and allow only lossless shifts.
#[inline(always)]
fn exact_offset(magnitude: u32) -> u32 {
    if magnitude == 0 {
        u32::MAX
    } else if magnitude < 128 {
        0
    } else {
        (magnitude >> 7) + 2 + ((magnitude & 127) | 128).trailing_zeros()
    }
}

#[inline(always)]
fn encode_lane(word: u32, offset: u32) -> u32 {
    let sign = word & 0x8000;
    let magnitude = word & 0x7fff;
    let exponent = magnitude >> 7;
    if magnitude == 0 {
        sign
    } else if exponent > offset {
        sign | ((magnitude - (offset << 7)) << 3)
    } else {
        // A successful exact_offset check proves the shift is in 1..=10.
        let shift = offset + 1 - exponent;
        sign | ((((magnitude & 127) | 128) << 3) >> shift)
    }
}

/// Convert each 64-column panel once, after upload and before graph capture.
/// A failed panel retains every BF16 word and receives a negative threshold.
/// No replay writes to this allocation.
///
/// # Safety
/// SM80+, exactly n/64 blocks of 512 threads. B holds k*n/2 uploaded BF16
/// pairs in the matmul_panels layout, plus n/32 writable metadata words.
/// Positive k and n are divisible by 128 and 64 respectively, k <= 4096,
/// k*n <= 2^28. The allocation has no concurrent readers or writers.
#[kernel]
pub unsafe fn pack_panel_weights(b: *mut u32, k: u32, n: u32) {
    static mut SUM: SharedArray<f64, 512> = SharedArray::UNINIT;
    static mut MAX: SharedArray<u32, 512> = SharedArray::UNINIT;
    static mut CAP: SharedArray<u32, 512> = SharedArray::UNINIT;
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUM) };
    let highs = unsafe { SharedArray::as_raw_mut_ptr(&raw mut MAX) };
    let caps = unsafe { SharedArray::as_raw_mut_ptr(&raw mut CAP) };
    let tile = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let column = tile * 64 + tid % 64;
    let first = tid / 64 * n + column;
    let mut norm = 0.0f64;
    let mut high = 0u32;
    let mut cap = u32::MAX;
    #[unroll(4)]
    for i in 0..k / 16 {
        let word = unsafe { *b.add((first + i * (8 * n)) as usize) };
        let lo = word & 0x7fff;
        let hi = (word >> 16) & 0x7fff;
        let x = f32::from_bits(lo << 16) as f64;
        let y = f32::from_bits(hi << 16) as f64;
        norm += x * x + y * y;
        high = high.max(lo).max(hi);
        cap = cap.min(exact_offset(lo)).min(exact_offset(hi));
    }

    // Sum eight independent stripes of K per column. Then maximize over
    // columns, keeping the complete panel's exponent range throughout.
    let lane = tid as usize;
    unsafe {
        *sums.add(lane) = norm;
        *highs.add(lane) = high;
        *caps.add(lane) = cap;
    }
    thread::sync_threads();
    if tid < 64 {
        #[unroll]
        for stripe in 1..8 {
            let from = lane + stripe * 64;
            unsafe {
                norm += *sums.add(from);
                high = high.max(*highs.add(from));
                cap = cap.min(*caps.add(from));
            }
        }
        unsafe {
            *sums.add(lane) = norm;
            *highs.add(lane) = high;
            *caps.add(lane) = cap;
        }
    }
    thread::sync_threads();
    // Keep every column's FP64 sum and order intact. Only the maximum
    // and exponent bounds cross columns, so one warp can reduce them.
    if tid < 32 {
        unsafe {
            let other = *sums.add(lane + 32);
            if norm < other {
                norm = other;
            }
            high = high.max(*highs.add(lane + 32));
            cap = cap.min(*caps.add(lane + 32));
        }
        high = warp::redux_sync_max_u32(u32::MAX, high);
        cap = warp::redux_sync_min_u32(u32::MAX, cap);
        #[unroll]
        for j in 0..5u32 {
            let other = warp::shuffle_xor_f64(norm, 16u32 >> j);
            if norm < other {
                norm = other;
            }
        }
    }
    if tid == 0 {
        let exponent = high >> 7;
        let offset = if exponent > 30 { exponent - 30 } else { 0 };
        let rounds = k / 128 + 8;
        let budget = 2.25e-10f64 * (1. - (f32::EPSILON as f64) * (rounds as f64));
        let limit = float::div_rn_f64(budget, if norm > budget { norm } else { budget }) as f32;
        let valid = cap != 0 && offset <= cap && high <= 0x5f80 && limit >= f32::MIN_POSITIVE;
        let inverse = if high == 0 {
            1.0f32.to_bits()
        } else {
            (offset + 15) << 23
        };
        let at = (k / 2 * n + tile * 2) as usize;
        unsafe {
            *b.add(at) = if valid {
                limit.to_bits()
            } else {
                (-1.0f32).to_bits()
            };
            *b.add(at + 1) = if valid { inverse } else { 0 };
            *caps = if valid { offset } else { u32::MAX };
        }
    }
    thread::sync_threads();
    let offset = unsafe { *caps };
    if offset == u32::MAX {
        return;
    }
    #[unroll(4)]
    for i in 0..k / 16 {
        let p = unsafe { b.add((first + i * (8 * n)) as usize) };
        let word = unsafe { *p };
        let lo = encode_lane(word, offset);
        let hi = encode_lane(word >> 16, offset);
        unsafe { *p = lo | (hi << 16) };
    }
}

#[inline(always)]
pub(super) fn restore(word: u32, inverse: f32) -> u32 {
    // A tile that cannot be represented exactly was never converted.
    if inverse == 0. {
        return word;
    }
    let (x, y) = cvt_f32x2_f16x2(word);
    cvt_bf16x2_f32(x * inverse, y * inverse)
}

/// Each block selects one product for the entire 16 by 64 output tile.
/// Rejected tiles recover the original BF16 operands and use three terms.
///
/// # Safety
/// Same launch, dimensions and alignment as matmul_panels_wide. B holds
/// k*n/2 immutable words followed by n/64 (limit, inverse) pairs from
/// pack_panel_weights. A zero inverse marks an unconverted BF16 tile. Otherwise
/// the weights are losslessly scaled FP16, including exact subnormals.
/// When post != 5, require finite bias of magnitude at most eight. Flags
/// holds 4 * ceil(m/16) aligned floats from panel_error on this exact A,
/// unchanged since the scan and disjoint from the destination.
#[kernel]
#[cuda_device::launch_bounds(128, 4)]
pub unsafe fn matmul_panels_checked(
    a: *const f32,
    b: *const u32,
    bias: *const f32,
    skip: *const f32,
    flags: *const f32,
    dst: *mut f32,
    m: u32,
    k: u32,
    n: u32,
    post: u32,
) {
    let block = thread::blockIdx_x();
    let across = n / 64;
    let tile = block / across;
    let col = block % across * 64;
    let error = unsafe { *flags.cast::<F32x4>().add(tile as usize) }.0;
    let worst = error[0].max(error[1]).max(error[2].max(error[3]));
    // k, n and the aligned base guarantee a full eight-byte pair.
    let at = (k / 2 * n + (col / 64) * 2) as usize;
    let pair = unsafe { *b.add(at).cast::<U32x2>() }.0;
    let limit = f32::from_bits(pair[0]);
    let inverse = f32::from_bits(pair[1]);
    unsafe {
        if worst <= limit {
            // The threshold is (1.5e-5 / max column norm)^2, capped at one.
            // Reserve enough for rounding each partial, three additions
            // and any bias. Four partials contribute to each final result.
            // A one-ULP downward step on the rounded reciprocals makes
            // this product no larger than the original rounded quotient.
            const PLAIN: f32 = 1. / (2.01 * f32::EPSILON);
            const BIASED: f32 = 1. / (2.51 * f32::EPSILON);
            let (budget, factor) = if post == 5 {
                (2e-5, PLAIN)
            } else {
                (2e-5 - 4. * f32::EPSILON, BIASED)
            };
            let ratio = float::sqrt_rn_f32(worst / limit);
            let remaining = float::fma_rn_f32(-1.5e-5, ratio, budget);
            let room = float::mul_rn_f32(remaining, f32::from_bits(factor.to_bits() - 1));
            // All accepted inverses are normal powers of two with biased
            // exponent 15..=176. Both the reciprocal and rescale are exact.
            let reciprocal = f32::from_bits((254u32 << 23) - pair[1]);
            let ceiling = room * (HIGH_SCALE / 4.) * reciprocal;
            if project::<true, 8, false, TWO_TERM>(
                a,
                b,
                a.cast(),
                dst,
                m,
                k,
                n,
                0,
                tile,
                col,
                bias,
                skip,
                post,
                b,
                inverse,
                ceiling,
            ) {
                return;
            }
        }
        project::<true, 8, false, RESTORE_BF16>(
            a,
            b,
            a.cast(),
            dst,
            m,
            k,
            n,
            0,
            tile,
            col,
            bias,
            skip,
            post,
            b,
            inverse,
            0.,
        );
    }
}
