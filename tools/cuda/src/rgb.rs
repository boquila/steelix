//! RGB filters with overlapping horizontal windows. Each lane computes four
//! horizontal pixels by four channels.
use crate::{activate, index};
use cuda_device::{
    float::fma_rn_f32,
    kernel,
    vector::{F32x2, F32x4},
};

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
    // Four consecutive windows cover twelve RGB pixels. Read each pair
    // of adjacent pixels once, including at the left and right edges.
    #[nounroll]
    for r in 0..6u32 {
        let y = (top + r).wrapping_sub(2);
        if y >= h {
            continue;
        }
        let mut window = [0.0; 36];
        #[unroll]
        for j in 0..6 {
            let at = (u + j as u32 * 2).wrapping_sub(2);
            if at < w {
                let pixel = y * w + at;
                #[unroll]
                for c in 0..3 {
                    let pos = if planar == 1 {
                        c as u32 * plane + pixel
                    } else {
                        3 * pixel + c as u32 * 2
                    };
                    let values = unsafe { *x.add((batch + pos) as usize).cast::<F32x2>() };
                    if planar == 1 {
                        window[j * 6 + c] = values.0[0];
                        window[j * 6 + c + 3] = values.0[1];
                    } else {
                        window[j * 6 + c * 2] = values.0[0];
                        window[j * 6 + c * 2 + 1] = values.0[1];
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
                    let v = window[i * 6 + tap];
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
