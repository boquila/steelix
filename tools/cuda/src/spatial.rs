//! Image transforms. Each thread owns one output value.
use crate::index;
use cuda_device::{float::mul_rn_f32, kernel};

/// # Safety
/// Launch a 1D grid covering `len` values. The validated pool dimensions
/// describe disjoint input and output buffers with the same channel count.
#[kernel]
pub unsafe fn pool(
    x: *const f32,
    out: *mut f32,
    len: u32,
    h: u32,
    w: u32,
    c: u32,
    oh: u32,
    ow: u32,
    kh: u32,
    kw: u32,
    sy: u32,
    sx: u32,
    py: u32,
    px: u32,
    average: u32,
) {
    let i = index();
    if i >= len {
        return;
    }
    let pixel = i / c;
    let base = pixel / (oh * ow) * h;
    let top = pixel / ow % oh * sy;
    let left = pixel % ow * sx;
    let bottom = (top + kh).saturating_sub(py).min(h);
    let right = (left + kw).saturating_sub(px).min(w);
    let mut value = if average != 0 { 0.0 } else { f32::NEG_INFINITY };
    for row in top.saturating_sub(py)..bottom {
        for col in left.saturating_sub(px)..right {
            let offset = ((base + row) * w + col) * c + i % c;
            let v = unsafe { *x.add(offset as usize) };
            if average != 0 {
                value += v;
            } else if v > value {
                value = v;
            }
        }
    }
    if average != 0 {
        // Padded averages include zeros. A 65536 x 65536 window exceeds u32.
        value /= kh as f32 * kw as f32;
    }
    unsafe { *out.add(i as usize) = value };
}

// Output rows are contiguous across batches. Integer scales divide both
// output axes, so the same division also locates the correct input image.
#[inline(always)]
fn nearest(i: u32, ow: u32, c: u32, sy: u32, sx: u32) -> usize {
    if sy == 1 && sx == 1 {
        return i as usize;
    }
    let pixel = i / c;
    let row = pixel / ow / sy;
    let col = pixel % ow / sx;
    ((row * (ow / sx) + col) * c + i % c) as usize
}

/// # Safety
/// Launch a 1D grid covering `len` values. Positive integer scales divide
/// the output dimensions exactly. Input and output buffers are disjoint.
#[kernel]
pub unsafe fn resize(x: *const f32, out: *mut f32, len: u32, ow: u32, c: u32, sy: u32, sx: u32) {
    let i = index();
    if i < len {
        unsafe { *out.add(i as usize) = *x.add(nearest(i, ow, c, sy, sx)) };
    }
}

/// # Safety
/// As for [`resize`], with an independent pair of scales for each source.
#[kernel]
pub unsafe fn resize_sum2(
    a: *const f32,
    b: *const f32,
    out: *mut f32,
    len: u32,
    ow: u32,
    c: u32,
    ay: u32,
    ax: u32,
    by: u32,
    bx: u32,
) {
    let i = index();
    if i < len {
        unsafe {
            *out.add(i as usize) =
                *a.add(nearest(i, ow, c, ay, ax)) + *b.add(nearest(i, ow, c, by, bx));
        }
    }
}

/// # Safety
/// As for [`resize`], with an independent pair of scales for each source.
#[kernel]
pub unsafe fn resize_sum3(
    a: *const f32,
    b: *const f32,
    d: *const f32,
    out: *mut f32,
    len: u32,
    ow: u32,
    c: u32,
    ay: u32,
    ax: u32,
    by: u32,
    bx: u32,
    dy: u32,
    dx: u32,
) {
    let i = index();
    if i < len {
        unsafe {
            *out.add(i as usize) = *a.add(nearest(i, ow, c, ay, ax))
                + *b.add(nearest(i, ow, c, by, bx))
                + *d.add(nearest(i, ow, c, dy, dx));
        }
    }
}

#[inline(always)]
fn position(i: u32, n: u32, m: u32, aligned: u32) -> (u32, u32, f32) {
    if n == m {
        return (i, i, 0.0);
    }
    let p = if aligned != 0 {
        i as f32 * (n - 1) as f32 / (m - 1).max(1) as f32
    } else {
        (i as f32 + 0.5) * n as f32 / m as f32 - 0.5
    };
    let p = p.max(0.0).min((n - 1) as f32);
    let lo = p as u32;
    (lo, (lo + 1).min(n - 1), p - lo as f32)
}

#[inline(always)]
fn interpolate(a: f32, b: f32, d: f32) -> f32 {
    // Keep CPU rounding at both products so tied classes stay tied.
    mul_rn_f32(a, 1.0 - d) + mul_rn_f32(b, d)
}

#[inline(always)]
unsafe fn pixel(plane: *const f32, h: u32, w: u32, row: i32, col: i32) -> f32 {
    let (row, col) = (row as u32, col as u32);
    if row < h && col < w {
        unsafe { *plane.add((row * w + col) as usize) }
    } else {
        0.0
    }
}

/// Bilinear GridSample with zero padding. Each channel uses the same
/// coordinates for its batch element.
///
/// # Safety
/// Launch a 1D grid covering `len = batch * c * points` values. Inputs are
/// [batch, c, h, w] and [batch, points, 2] with a disjoint output. Dimensions
/// are positive, h and w at most 2^24, buffers at most 2^28 floats. Pass
/// 1 for aligned corners or 0 for half-pixel centers.
#[kernel]
pub unsafe fn grid_sample(
    x: *const f32,
    grid: *const f32,
    out: *mut f32,
    len: u32,
    c: u32,
    h: u32,
    w: u32,
    points: u32,
    aligned: u32,
) {
    let i = index();
    if i >= len {
        return;
    }
    let plane = i / points;
    let pair = ((plane / c * points + i % points) * 2) as usize;
    let (gx, gy) = unsafe { (*grid.add(pair), *grid.add(pair + 1)) };
    let shift = (1 - aligned) as f32;
    let u = (mul_rn_f32(gx + 1.0, (w - aligned) as f32) - shift) * 0.5;
    let v = (mul_rn_f32(gy + 1.0, (h - aligned) as f32) - shift) * 0.5;
    // Reject nonfinite or wholly padded points before converting to
    // indices. For the remaining negative coordinates the floor is -1.
    let value = if u > -1.0 && u < w as f32 && v > -1.0 && v < h as f32 {
        let col = if u < 0.0 { -1 } else { u as i32 };
        let row = if v < 0.0 { -1 } else { v as i32 };
        let (dx, dy) = (u - col as f32, v - row as f32);
        unsafe {
            let p = x.add((plane * h * w) as usize);
            let a = pixel(p, h, w, row, col);
            let b = pixel(p, h, w, row, col + 1);
            let d = pixel(p, h, w, row + 1, col);
            let e = pixel(p, h, w, row + 1, col + 1);
            interpolate(interpolate(a, b, dx), interpolate(d, e, dx), dy)
        }
    } else {
        0.0
    };
    unsafe { *out.add(i as usize) = value };
}

/// # Safety
/// Launch a 1D grid covering `len` values. The input has c channels and
/// the disjoint output has c channels or one winning index per pixel.
#[kernel]
pub unsafe fn upsample(
    x: *const f32,
    out: *mut f32,
    len: u32,
    h: u32,
    w: u32,
    c: u32,
    oh: u32,
    ow: u32,
    aligned: u32,
    argmax: u32,
) {
    let i = index();
    if i >= len {
        return;
    }
    let pixel = if argmax != 0 { i } else { i / c };
    let base = pixel / (oh * ow) * h;
    let (y0, y1, dy) = position(pixel / ow % oh, h, oh, aligned);
    let (x0, x1, dx) = position(pixel % ow, w, ow, aligned);
    let row0 = (base + y0) * w;
    let row1 = (base + y1) * w;
    let first = if argmax != 0 { 0 } else { i % c };
    let end = if argmax != 0 { c } else { first + 1 };
    let mut best = f32::NEG_INFINITY;
    let mut result = 0.0;
    for j in first..end {
        let value = unsafe {
            let a = *x.add(((row0 + x0) * c + j) as usize);
            let b = *x.add(((row0 + x1) * c + j) as usize);
            let d = *x.add(((row1 + x0) * c + j) as usize);
            let e = *x.add(((row1 + x1) * c + j) as usize);
            interpolate(interpolate(a, b, dx), interpolate(d, e, dx), dy)
        };
        if argmax == 0 {
            result = value;
        } else if value > best {
            best = value;
            result = j as f32;
        }
    }
    unsafe { *out.add(i as usize) = result };
}

/// # Safety
/// Launch a 1D grid covering `len` values. The disjoint output doubles
/// both spatial dimensions. Weights contain a 4x4 filter per channel.
#[kernel]
pub unsafe fn depth_transpose(
    x: *const f32,
    weights: *const f32,
    out: *mut f32,
    len: u32,
    h: u32,
    w: u32,
    c: u32,
) {
    let i = index();
    if i >= len {
        return;
    }
    let pixel = i / c;
    let channel = i % c;
    let base = pixel / (4 * h * w) * h;
    let y = pixel / (2 * w) % (2 * h) + 1;
    let u = pixel % (2 * w) + 1;
    let mut sum = 0.0;
    // Only the two rows and columns matching the stride parity contribute.
    #[unroll]
    for r in 0..2 {
        let ky = y % 2 + r * 2;
        let row = y.wrapping_sub(ky) / 2;
        #[unroll]
        for q in 0..2 {
            let kx = u % 2 + q * 2;
            let col = u.wrapping_sub(kx) / 2;
            if row < h && col < w {
                let src = ((base + row) * w + col) * c + channel;
                let tap = channel * 16 + ky * 4 + kx;
                unsafe { sum += *x.add(src as usize) * *weights.add(tap as usize) };
            }
        }
    }
    unsafe { *out.add(i as usize) = sum };
}

/// Max pool over the current pixel, its right neighbor and the pair below.
/// Missing pixels are explicit +0. Compare in row order, including for
/// NaNs and ties between signed zeros.
///
/// # Safety
/// Launch one thread per vector. Both buffers are disjoint, aligned NHWC
/// tensors of the same shape. c is the number of four-float vectors per pixel.
/// All dimensions are positive. Each tensor has len <= 2^28 floats.
#[kernel]
pub unsafe fn pool_trailing(x: *const f32, out: *mut f32, len: u32, h: u32, w: u32, c: u32) {
    use cuda_device::vector::F32x4;
    let i = index();
    if i >= len / 4 {
        return;
    }
    let pixel = i / c;
    let row = pixel / w % h;
    let col = pixel % w;
    let mut best = [f32::NEG_INFINITY; 4];
    #[unroll]
    for tap in 0..4u32 {
        let valid = row + tap / 2 < h && col + tap % 2 < w;
        let v = if valid {
            let pos = i + (tap / 2 * w + tap % 2) * c;
            unsafe { (*x.cast::<F32x4>().add(pos as usize)).0 }
        } else {
            [0.; 4]
        };
        #[unroll]
        for j in 0..4 {
            if v[j] > best[j] {
                best[j] = v[j];
            }
        }
    }
    unsafe { *out.cast::<F32x4>().add(i as usize) = F32x4(best) };
}
