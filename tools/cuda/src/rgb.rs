//! Image filters with overlapping horizontal windows. Each lane computes four
//! horizontal pixels by four channels.
use crate::{activate, index};
use cuda_device::{float::fma_rn_f32, kernel, vector::F32x4};

/// # Safety
/// Launch ceil(pixels / 4 * (oc / 4) / 128) blocks of 128 threads.
/// Input is RGB in NHWC (planar = 0) or NCHW (planar = 1). Output
/// is NHWC and weights are [3, 3, 3, oc]. Require 16-byte alignment,
/// one group, stride [2,2], top and left padding <= 1, w=2*ow and both ow and oc
/// divisible by four.
/// All dimensions are positive. Arrays have at most 2^28 floats.
/// The output cannot alias any input.
#[kernel]
pub unsafe fn conv_rgb(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    h: u32,
    w: u32,
    planar: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    kh: u32,
    kw: u32,
    sy: u32,
    sx: u32,
    py: u32,
    px: u32,
    groups: u32,
    kind: u32,
) {
    let _ = (kh, kw, sy, sx, py, px, groups);
    let tid = index();
    let outputs = oc / 4;
    let channel = tid % outputs;
    let tile = tid / outputs;
    if tile >= pixels / 4 {
        return;
    }
    let row = tile / (ow / 4);
    let u = tile % (ow / 4) * 8;
    let top = row % oh * 2;
    let plane = h * w;
    let batch = row / oh * 3 * plane;
    let weights = weights.cast::<F32x4>();
    let mut acc = [unsafe { (*bias.cast::<F32x4>().add(channel as usize)).0 }; 4];
    let left = px == 1;
    let halo = if left { u != 0 } else { u + 8 < w };
    for r in 0..3u32 {
        let y = (top + r).wrapping_sub(py);
        if y >= h {
            continue;
        }
        // Keep the extra neighbor in the first three registers. With no
        // left pad the tap sequence wraps to that neighbor on the right.
        let pixel = y * w + u;
        let mut window = [0.0; 27];
        if planar == 1 {
            #[unroll]
            for c in 0..3 {
                let p = unsafe { x.add((batch + c as u32 * plane + pixel) as usize) };
                if halo {
                    window[c] = unsafe { if left { *p.sub(1) } else { *p.add(8) } };
                }
                #[unroll]
                for v in 0..2 {
                    let values = unsafe { *p.cast::<F32x4>().add(v) };
                    #[unroll]
                    for j in 0..4 {
                        window[(1 + 4 * v + j) * 3 + c] = values.0[j];
                    }
                }
            }
        } else {
            let p = unsafe { x.add((batch + 3 * pixel) as usize).cast::<F32x4>() };
            if halo {
                let edge = unsafe { if left { *p.sub(1) } else { *p.add(6) } };
                #[unroll]
                for c in 0..3 {
                    window[c] = if left { edge.0[c + 1] } else { edge.0[c] };
                }
            }
            #[unroll]
            for v in 0..6 {
                let values = unsafe { *p.add(v) };
                #[unroll]
                for j in 0..4 {
                    window[3 + 4 * v + j] = values.0[j];
                }
            }
        }
        #[unroll]
        for tap in 0..9 {
            let address = (r * 9 + tap as u32) * outputs + channel;
            let f = unsafe { *weights.add(address as usize) };
            #[unroll]
            for i in 0..4 {
                let pos = i * 6 + tap;
                let valid = if left { pos >= 3 } else { pos < 24 };
                if halo || valid {
                    let v = if left {
                        window[pos]
                    } else {
                        window[(pos + 3) % 27]
                    };
                    #[unroll]
                    for j in 0..4 {
                        acc[i][j] = fma_rn_f32(v, f.0[j], acc[i][j]);
                    }
                }
            }
        }
    }
    #[unroll]
    for i in 0..4 {
        #[unroll]
        for j in 0..4 {
            acc[i][j] = activate(acc[i][j], kind);
        }
        let dst = (tile * 4 + i as u32) * outputs + channel;
        unsafe { *out.cast::<F32x4>().add(dst as usize) = F32x4(acc[i]) };
    }
}

/// # Safety
/// Launch ceil(pixels / 4 * (oc / 4) / 128) blocks of 128 threads.
/// Input is RGB in NHWC (planar = 0) or NCHW (planar = 1). Output
/// is NHWC and weights are [6, 6, 3, oc]. Require 16-byte alignment,
/// one group, stride [2,2], pad [2,2], w=2*ow and both ow and oc
/// divisible by four.
/// All dimensions are positive. Arrays have at most 2^28 floats.
/// The output cannot alias any input.
#[kernel]
pub unsafe fn conv_rgb6(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    h: u32,
    w: u32,
    planar: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    kh: u32,
    kw: u32,
    sy: u32,
    sx: u32,
    py: u32,
    px: u32,
    groups: u32,
    kind: u32,
) {
    let _ = (kh, kw, sy, sx, py, px, groups);
    let tid = index();
    let outputs = oc / 4;
    let channel = tid % outputs;
    let tile = tid / outputs;
    if tile >= pixels / 4 {
        return;
    }
    let row = tile / (ow / 4);
    let u = tile % (ow / 4) * 8;
    let top = row % oh * 2;
    let plane = h * w;
    let batch = row / oh * 3 * plane;
    let weights = weights.cast::<F32x4>();
    let mut acc = [unsafe { (*bias.cast::<F32x4>().add(channel as usize)).0 }; 4];
    // Four adjacent 6-wide windows span twelve input pixels. Load
    // aligned quartets and skip both unused pairs in the outer quartets.
    #[nounroll]
    for r in 0..6u32 {
        let y = (top + r).wrapping_sub(2);
        if y >= h {
            continue;
        }
        let mut window = [0.0; 48];
        #[unroll]
        for group in 0..4 {
            let at = (u + group as u32 * 4).wrapping_sub(4);
            if at < w {
                let pixel = y * w + at;
                #[unroll]
                for c in 0..3 {
                    let pos = if planar == 1 {
                        c as u32 * plane + pixel
                    } else {
                        3 * pixel + c as u32 * 4
                    };
                    let v = unsafe { *x.add((batch + pos) as usize).cast::<F32x4>() };
                    #[unroll]
                    for j in 0..4 {
                        if planar == 1 {
                            window[group * 12 + j * 3 + c] = v.0[j];
                        } else {
                            window[group * 12 + c * 4 + j] = v.0[j];
                        }
                    }
                }
            }
        }
        #[unroll]
        for tap in 0..18 {
            let address = (r * 18 + tap as u32) * outputs + channel;
            let f = unsafe { *weights.add(address as usize) };
            #[unroll]
            for i in 0..4 {
                // Skipping padded taps also preserves behavior for infinite weights.
                if (i > 0 || tap >= 6 || u != 0) && (i < 3 || tap < 12 || u + 8 < w) {
                    let v = window[6 + i * 6 + tap];
                    #[unroll]
                    for j in 0..4 {
                        acc[i][j] = fma_rn_f32(v, f.0[j], acc[i][j]);
                    }
                }
            }
        }
    }
    #[unroll]
    for i in 0..4 {
        #[unroll]
        for j in 0..4 {
            acc[i][j] = activate(acc[i][j], kind);
        }
        let dst = (tile * 4 + i as u32) * outputs + channel;
        unsafe { *out.cast::<F32x4>().add(dst as usize) = F32x4(acc[i]) };
    }
}

/// Four adjacent output pixels by four output channels. Each line needs
/// ten RGB pixels, covered by three aligned quartets including the halo.
///
/// # Safety
/// As for [`conv_rgb`], with filters [7, 7, 3, oc], stride one, pad three,
/// h=oh, w=ow and both ow and oc divisible by four.
#[kernel]
pub unsafe fn conv_rgb7(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    h: u32,
    w: u32,
    planar: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    kh: u32,
    kw: u32,
    sy: u32,
    sx: u32,
    py: u32,
    px: u32,
    groups: u32,
    kind: u32,
) {
    let _ = (kh, kw, sy, sx, py, px, groups);
    let tid = index();
    let outputs = oc / 4;
    let channel = tid % outputs;
    let tile = tid / outputs;
    if tile >= pixels / 4 {
        return;
    }
    let row = tile / (ow / 4);
    let u = tile % (ow / 4) * 4;
    let top = row % oh;
    let plane = h * w;
    let batch = row / oh * 3 * plane;
    let weights = weights.cast::<F32x4>();
    let mut acc = [unsafe { (*bias.cast::<F32x4>().add(channel as usize)).0 }; 4];
    #[nounroll]
    for r in 0..7u32 {
        let y = (top + r).wrapping_sub(3);
        if y >= h {
            continue;
        }
        let mut window = [0.0; 36];
        #[unroll]
        for group in 0..3 {
            let at = (u + group as u32 * 4).wrapping_sub(4);
            if at < w {
                let pixel = y * w + at;
                #[unroll]
                for c in 0..3 {
                    let pos = if planar == 1 {
                        c as u32 * plane + pixel
                    } else {
                        3 * pixel + c as u32 * 4
                    };
                    let v = unsafe { *x.add((batch + pos) as usize).cast::<F32x4>() };
                    #[unroll]
                    for j in 0..4 {
                        if planar == 1 {
                            window[group * 12 + j * 3 + c] = v.0[j];
                        } else {
                            window[group * 12 + c * 4 + j] = v.0[j];
                        }
                    }
                }
            }
        }
        #[unroll]
        for tap in 0..21 {
            let address = (r * 21 + tap as u32) * outputs + channel;
            let f = unsafe { *weights.add(address as usize) };
            #[unroll]
            for i in 0..4 {
                // Skip padding even for infinite weights and signed zero.
                let col = i + tap / 3;
                if (col >= 3 || u != 0) && (col < 7 || u + 4 < w) {
                    let v = window[3 + i * 3 + tap];
                    #[unroll]
                    for j in 0..4 {
                        acc[i][j] = fma_rn_f32(v, f.0[j], acc[i][j]);
                    }
                }
            }
        }
    }
    #[unroll]
    for i in 0..4 {
        #[unroll]
        for j in 0..4 {
            acc[i][j] = activate(acc[i][j], kind);
        }
        let dst = (tile * 4 + i as u32) * outputs + channel;
        unsafe { *out.cast::<F32x4>().add(dst as usize) = F32x4(acc[i]) };
    }
}

// Four adjacent output pixels span six input columns plus the filter.
macro_rules! gray_strip {
    ($entry:ident, $side:literal, $span:literal, $hint:ident) => {
        /// # Safety
        /// Launch ceil((pixels/ow)*ceil(ow/4)*(oc/4)/128) blocks of 128 threads.
        /// Single-channel input, stride two, pixels=batch*oh*ow. Use [3,3,1,oc]
        /// filters with padding at most one, or [7,7,1,oc] with padding three.
        /// Dimensions are positive with oc divisible by four. Arrays are 16-byte
        /// aligned and at most 2^28 floats. Output must be disjoint from all inputs.
        #[kernel]
        pub unsafe fn $entry(
            x: *const f32,
            weights: *const f32,
            bias: *const f32,
            out: *mut f32,
            pixels: u32,
            h: u32,
            w: u32,
            ic: u32,
            oh: u32,
            ow: u32,
            oc: u32,
            kh: u32,
            kw: u32,
            sy: u32,
            sx: u32,
            py: u32,
            px: u32,
            groups: u32,
            kind: u32,
        ) {
            let _ = (ic, kh, kw, sy, sx, groups);
            let (py, px) = if $side == 7 { (3, 3) } else { (py, px) };
            let outputs = oc / 4;
            let tid = index();
            let channel = tid % outputs;
            let tile = tid / outputs;
            let strips = ow.div_ceil(4);
            if tile >= pixels / ow * strips {
                return;
            }
            let row = tile / strips;
            let first = tile % strips * 4;
            let left = first * 2;
            let top = row % oh * 2;
            let batch = row / oh * h * w;
            let weights = weights.cast::<F32x4>();
            let mut acc = [unsafe { (*bias.cast::<F32x4>().add(channel as usize)).0 }; 4];
            #[$hint]
            for r in 0..$side {
                let y = (top + r).wrapping_sub(py);
                if y >= h {
                    continue;
                }
                let mut window = [0.; $span];
                #[unroll]
                for i in 0..$span {
                    let col = (left + i as u32).wrapping_sub(px);
                    if col < w {
                        window[i] = unsafe { *x.add((batch + y * w + col) as usize) };
                    }
                }
                #[unroll]
                for tap in 0..$side {
                    let address = (r * $side + tap as u32) * outputs + channel;
                    let f = unsafe { *weights.add(address as usize) };
                    #[unroll]
                    for i in 0..4 {
                        let at = i * 2 + tap;
                        // Skip padded taps even when the weight is infinite.
                        if (left + at as u32).wrapping_sub(px) < w {
                            #[unroll]
                            for j in 0..4 {
                                acc[i][j] = fma_rn_f32(window[at], f.0[j], acc[i][j]);
                            }
                        }
                    }
                }
            }
            #[unroll]
            for i in 0..4 {
                let col = first + i as u32;
                if col < ow {
                    #[unroll]
                    for j in 0..4 {
                        acc[i][j] = activate(acc[i][j], kind);
                    }
                    let dst = (row * ow + col) * outputs + channel;
                    unsafe { *out.cast::<F32x4>().add(dst as usize) = F32x4(acc[i]) };
                }
            }
        }
    };
}

gray_strip!(conv_gray3, 3, 9, unroll);
gray_strip!(conv_gray7, 7, 13, nounroll);
