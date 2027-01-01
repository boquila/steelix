//! Scalar operations on device data. No dependency on CUDA libdevice.
use crate::{activate, exp, index};
pub(super) use crate::{erf, gelu};
use core::f32::consts::{FRAC_PI_2, LN_2};
use cuda_device::{float, kernel, ptx_asm};

// Round in floating point so large integers, infinities and -0 survive.
#[inline(always)]
fn trunc(x: f32) -> f32 {
    let t: f32;
    // SAFETY: this instruction reads and writes only the designated registers.
    unsafe {
        ptx_asm!("cvt.rzi.f32.f32 %0, %1;", out("=f") t, in("f") x, options(register_only));
    }
    t
}

#[inline(always)]
fn floor(x: f32) -> f32 {
    let t = trunc(x);
    if x < t { t - 1.0 } else { t }
}

// Low word first of floor(2/pi * 2^192), used for angle reduction.
#[inline(always)]
fn digit(i: u32) -> u64 {
    match i {
        0 => 0x3c439041,
        1 => 0xdb629599,
        2 => 0xf534ddc0,
        3 => 0xfc2757d1,
        4 => 0x4e441529,
        5 => 0xa2f9836e,
        _ => 0,
    }
}

#[inline(always)]
pub(super) fn trig(x: f32, cosine: bool) -> f32 {
    if x.abs() < 1.0 {
        return if cosine {
            float::cos_approx_f32(x)
        } else {
            float::sin_approx_f32(x)
        };
    }
    if !x.is_finite() {
        return f32::NAN;
    }
    // The hardware sine and cosine require a small argument. Keep the low
    // two quadrant bits and 30 fractional bits of abs(x) * 2/pi. Multiplying
    // just the three relevant words avoids losing the angle for large x.
    let bits = x.abs().to_bits();
    let mantissa = ((bits & 0x007fffff) | 0x00800000) as u64;
    let shift = 192 + 23 + 127 - 30 - (bits >> 23);
    let i = shift / 32;
    let lo = mantissa * digit(i - 1) >> 32;
    let mid = mantissa * digit(i);
    let hi = mantissa * digit(i + 1) << 32;
    let q = (hi.wrapping_add(mid + lo) >> (shift % 32)) as u32;
    let quadrant = (q >> 30) + cosine as u32;
    let r = (q & 0x3fff_ffff) as f32 * (FRAC_PI_2 / 1_073_741_824.0);
    let value = if quadrant & 1 == 0 {
        float::sin_approx_f32(r)
    } else {
        float::cos_approx_f32(r)
    };
    if (quadrant & 2 != 0) ^ (x < 0.0 && !cosine) {
        -value
    } else {
        value
    }
}

#[inline(always)]
fn pow(x: f32, y: f32) -> f32 {
    if y == 2.0 {
        return x * x;
    }
    if y == 0.0 || x == 1.0 || (x == -1.0 && y.is_infinite()) {
        return 1.0;
    }
    if y == trunc(y) && y.abs() < 4_294_967_296.0 {
        // Avoid rounding just below an integer before IntPow truncates.
        // A wider intermediate also preserves reciprocals of large powers.
        let mut n = y.abs() as u32;
        let mut base = x as f64;
        let mut value = 1.0_f64;
        while n != 0 {
            if n & 1 != 0 {
                value *= base;
            }
            n >>= 1;
            base *= base;
        }
        return if y < 0.0 {
            (1.0 / value) as f32
        } else {
            value as f32
        };
    }
    if x < 0.0 && x.is_finite() && y != trunc(y) {
        return f32::NAN;
    }
    float::ex2_approx_f32(y * float::lg2_approx_f32(x.abs()))
}

#[inline(always)]
fn fmod(x: f32, y: f32) -> f32 {
    if !x.is_finite() || y.is_nan() || y == 0.0 {
        return f32::NAN;
    }
    // Exact binary long division avoids overflowing or rounding the quotient.
    let mut r = x.abs();
    let mut d = y.abs();
    while d <= r * 0.5 {
        d += d;
    }
    while d >= y.abs() && d <= f32::MAX {
        if r >= d {
            r -= d;
        }
        d *= 0.5;
    }
    f32::from_bits(r.to_bits() | (x.to_bits() & 0x8000_0000))
}

#[inline(always)]
pub(crate) fn arithmetic(x: f32, y: f32, kind: u32) -> f32 {
    match kind {
        12 => trunc(x / y),
        13 => pow(x, y),
        14 => trunc(pow(x, y)),
        15 => x - float::mul_rn_f32(y, floor(x / y)),
        _ => fmod(x, y),
    }
}

/// # Safety
/// Launch a 1D grid. Both buffers must hold len floats and be disjoint.
#[kernel]
pub unsafe fn map_values(
    x: *const f32,
    out: *mut f32,
    len: u32,
    kind: u32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
) {
    let i = index();
    if i >= len {
        return;
    }
    let v = unsafe { *x.add(i as usize) };
    let value = match kind {
        0 => -v,
        1 => v.abs(),
        2 => trig(v, true),
        3 => trig(v, false),
        4 => exp(v),
        5 => float::lg2_approx_f32(v) * LN_2,
        6 => float::sqrt_rn_f32(v),
        7 => 1.0 / v,
        8 => tanh(v),
        9 => {
            if v >= 0.0 && v < a && v == trunc(v) {
                v
            } else {
                -1.0
            }
        }
        10 => floor(v),
        11 => -floor(-v),
        12 => trunc(v),
        13 => {
            let t = trunc(v);
            t - floor(t / 256.0) * 256.0
        }
        14 => erf(v),
        15..=17 => gelu(v, kind),
        18 => (v == 0.0) as u32 as f32,
        19 => (v != 0.0) as u32 as f32,
        20 => v.max(a).min(b),
        21 => {
            let u = float::mul_rn_f32(v, a) + b;
            if u.is_nan() { u } else { u.max(0.0).min(1.0) }
        }
        22 => activate(v, 2),
        _ => float::mul_rn_f32(activate(float::mul_rn_f32(v, a) + b, 2), c) + d,
    };
    unsafe {
        *out.add(i as usize) = value;
    }
}

#[inline(always)]
pub(super) fn tanh(v: f32) -> f32 {
    // Avoid cancellation near zero and retain the sign of -0.
    if v.abs() < 0.125 {
        let z = v * v;
        v * (1.0 + z * (-1.0 / 3.0 + z * (2.0 / 15.0 - z * (17.0 / 315.0))))
    } else {
        let e = exp(-2.0 * v.abs());
        let t = (1.0 - e) / (1.0 + e);
        if v < 0.0 { -t } else { t }
    }
}

/// # Safety
/// Launch over len floats. X, skip and dst cover len. Y and Z cover their
/// nonzero periods. Only full-length inputs may alias dst at the same offset.
#[kernel]
pub unsafe fn elementwise_chain(
    x: *const f32,
    y: *const f32,
    z: *const f32,
    skip: *const f32,
    dst: *mut f32,
    len: u32,
    kind: u32,
    period: u32,
    post: u32,
    width: u32,
    add: u32,
) {
    let i = index();
    if i >= len {
        return;
    }
    let row = i as usize;
    // Preserve the rounding of the standalone product before any addition.
    unsafe {
        let a = *x.add(row);
        let v = if kind == 16 {
            gelu(a, kind)
        } else {
            let b = *y.add(if period == len {
                row
            } else {
                (i % period) as usize
            });
            if kind == 0 {
                float::add_rn_f32(a, b)
            } else {
                float::mul_rn_f32(a, b)
            }
        };
        let value = match post {
            0 | 2 => {
                let c = *z.add(if width == len {
                    row
                } else {
                    (i % width) as usize
                });
                if post == 0 {
                    float::add_rn_f32(v, c)
                } else {
                    float::mul_rn_f32(v, c)
                }
            }
            3..=7 => activate(v, post - 3),
            _ => gelu(v, post),
        };
        *dst.add(row) = if add != 0 {
            value + *skip.add(row)
        } else {
            value
        };
    }
}

/// Evaluate a cubic tanh gate with the original nine operations. Round
/// separately even around the cubic and the tanh approximation.
///
/// # Safety
/// Launch a 1D grid over len floats. X and out hold len values, each
/// coefficient points to one float, and out is disjoint from all inputs.
#[kernel]
pub unsafe fn cubic_tanh(
    x: *const f32,
    cubic: *const f32,
    scale: *const f32,
    offset: *const f32,
    gain: *const f32,
    out: *mut f32,
    len: u32,
) {
    use cuda_device::float::{add_rn_f32, mul_rn_f32};
    let i = index();
    if i < len {
        unsafe {
            let v = *x.add(i as usize);
            let t = mul_rn_f32(v, mul_rn_f32(v, mul_rn_f32(*cubic, v)));
            let y = tanh(mul_rn_f32(*scale, add_rn_f32(v, t)));
            let gate = mul_rn_f32(*gain, add_rn_f32(*offset, y));
            *out.add(i as usize) = mul_rn_f32(v, gate);
        }
    }
}

#[inline(always)]
fn gated_value(x: f32, bias: f32, y: f32, offset: f32) -> f32 {
    use cuda_device::float::{add_rn_f32, mul_rn_f32};
    let a = add_rn_f32(x, bias);
    let b = add_rn_f32(y, offset);
    // Keep the separately rounded sigmoid and multiply.
    mul_rn_f32(mul_rn_f32(a, activate(a, 3)), b)
}

/// # Safety
/// Launch over len floats. Both rows of coefficients contain width > 0
/// values. X, y and the disjoint output each hold len floats.
#[kernel]
pub unsafe fn biased_gate(
    x: *const f32,
    bias: *const f32,
    y: *const f32,
    offset: *const f32,
    dst: *mut f32,
    len: u32,
    width: u32,
) {
    let i = index();
    if i < len {
        let c = (i % width) as usize;
        let i = i as usize;
        unsafe {
            *dst.add(i) = gated_value(*x.add(i), *bias.add(c), *y.add(i), *offset.add(c));
        }
    }
}

/// # Safety
/// As for biased_gate, with all buffers 16-byte aligned, len and width
/// divisible by four and one thread per vector of four floats.
#[kernel]
pub unsafe fn biased_gate4(
    x: *const f32,
    bias: *const f32,
    y: *const f32,
    offset: *const f32,
    dst: *mut f32,
    len: u32,
    width: u32,
) {
    use cuda_device::vector::F32x4;
    let i = index();
    if i < len / 4 {
        let c = (i % (width / 4)) as usize;
        let i = i as usize;
        unsafe {
            let mut a = *x.cast::<F32x4>().add(i);
            let b = *y.cast::<F32x4>().add(i);
            let left = *bias.cast::<F32x4>().add(c);
            let right = *offset.cast::<F32x4>().add(c);
            #[unroll]
            for j in 0..4 {
                a.0[j] = gated_value(a.0[j], left.0[j], b.0[j], right.0[j]);
            }
            *dst.cast::<F32x4>().add(i) = a;
        }
    }
}
