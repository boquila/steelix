//! NHWC convolution filters. Each path skips padding even for nonfinite weights.
use crate::{activate, index};
use cuda_device::{
    SharedArray, device,
    float::fma_rn_f32,
    kernel, thread,
    vector::{F32x2, F32x4},
    warp,
};

/// Each thread computes two or four pixels across four adjacent channels.
///
/// # Safety
/// Same buffers as the scalar convolution, with 16-byte alignment, 3x3 or 5x5
/// filters, both strides in 1..=2, and groups == ic == oc divisible by four.
/// Launch (pixels / ow) * ceil(ow / P) * (oc / 4) threads, rounded up
/// to whole blocks. P = 4 for 5x5 filters with unit horizontal stride, else 2.
#[kernel]
pub unsafe fn conv_depthwise(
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
    let _ = (ic, kw, groups);
    unsafe {
        if kh == 3 {
            depthwise::<3, 2, 5>(
                x, weights, bias, out, pixels, h, w, oh, ow, oc, sy, sx, py, px, kind,
            );
        } else if sx == 1 {
            depthwise::<5, 4, 8>(
                x, weights, bias, out, pixels, h, w, oh, ow, oc, sy, sx, py, px, kind,
            );
        } else {
            depthwise::<5, 2, 7>(
                x, weights, bias, out, pixels, h, w, oh, ow, oc, sy, sx, py, px, kind,
            );
        }
    }
}

/// Reuse six input columns for four neighboring results on large grids.
///
/// # Safety
/// Same buffers and alignment as conv_depthwise. Require 3x3 filters,
/// unit stride and P = 4 for the launch geometry.
#[kernel]
pub unsafe fn conv_depthwise4(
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
    let _ = (ic, kh, kw, groups);
    unsafe {
        depthwise::<3, 4, 6>(
            x, weights, bias, out, pixels, h, w, oh, ow, oc, sy, sx, py, px, kind,
        );
    }
}

/// Each lane covers three rows by three columns in a pair of channels.
/// The patch reads 25 input vectors and nine filter vectors.
///
/// # Safety
/// Same buffers as conv_depthwise with a 3x3 filter, unit strides, one
/// pixel of padding and unchanged spatial size. Launch 128 threads per
/// block covering batch * ceil(h/3) * ceil(w/3) * (oc/2) threads.
#[kernel]
pub unsafe fn conv_depthwise_box(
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
    let _ = (ic, oh, ow, kh, kw, sy, sx, py, px, groups);
    let tid = index();
    let channels = oc / 2;
    let channel = tid % channels;
    let tile = tid / channels;
    let across = w.div_ceil(3);
    let strip = tile / across;
    let down = h.div_ceil(3);
    let batch = strip / down;
    if batch >= pixels / (h * w) {
        return;
    }
    let top = strip % down * 3;
    let left = tile % across * 3;
    let x = x.cast::<F32x2>();
    let weights = weights.cast::<F32x2>();
    let out = out.cast::<F32x2>();
    let bias = unsafe { (*bias.cast::<F32x2>().add(channel as usize)).0 };
    let mut acc = [[bias; 3]; 3];
    let mut filters = [[[0.0f32; 2]; 3]; 3];
    #[unroll]
    for r in 0..3 {
        #[unroll]
        for j in 0..3 {
            let tap = (3 * r + j) as u32 * channels + channel;
            filters[r][j] = unsafe { (*weights.add(tap as usize)).0 };
        }
    }

    // A row enters once, in increasing order for every output.
    // Its five vectors feed up to three consecutive filter rows.
    #[unroll]
    for r in 0..5 {
        let y = (top + r as u32).wrapping_sub(1);
        if y < h {
            let row = (batch * h + y) * w;
            let mut data = [[0.0f32; 2]; 5];
            #[unroll]
            for j in 0..5 {
                let col = (left + j as u32).saturating_sub(1).min(w - 1);
                let pos = (row + col) * channels + channel;
                data[j] = unsafe { (*x.add(pos as usize)).0 };
            }
            #[unroll]
            for dy in 0..3 {
                if r >= dy && r < dy + 3 {
                    #[unroll]
                    for j in 0..3 {
                        let f = filters[r - dy][j];
                        #[unroll]
                        for dx in 0..3 {
                            // Clamping protects the loads. Omit padding
                            // from the dot even for nonfinite taps.
                            if (j + dx != 0 || left != 0) && (j != 2 || left + dx as u32 + 1 < w) {
                                #[unroll]
                                for c in 0..2 {
                                    let a = &mut acc[dy][dx][c];
                                    *a = fma_rn_f32(data[j + dx][c], f[c], *a);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    #[unroll]
    for dy in 0..3 {
        #[unroll]
        for dx in 0..3 {
            let y = top + dy as u32;
            let col = left + dx as u32;
            if y < h && col < w {
                let dst = ((batch * h + y) * w + col) * channels + channel;
                let mut v = acc[dy][dx];
                #[unroll]
                for c in 0..2 {
                    v[c] = activate(v[c], kind);
                }
                unsafe { *out.add(dst as usize) = F32x2(v) };
            }
        }
    }
}

// K is the filter width and height, P the number of horizontal results.
// W is the largest input span: K+2 for pairs at stride 1 or 2, K+3 for
// four results at stride 1. Each lane handles four consecutive channels.
#[device]
unsafe fn depthwise<const K: usize, const P: usize, const W: usize>(
    x: *const f32,
    weights: *const f32,
    bias: *const f32,
    out: *mut f32,
    pixels: u32,
    h: u32,
    w: u32,
    oh: u32,
    ow: u32,
    oc: u32,
    sy: u32,
    sx: u32,
    py: u32,
    px: u32,
    kind: u32,
) {
    let tid = index();
    let channels = oc / 4;
    let channel = tid % channels;
    let tile = tid / channels;
    let across = ow.div_ceil(P as u32);
    let row = tile / across;
    if row >= pixels / ow {
        return;
    }
    let sx = if P == 2 { sx } else { 1 };
    let col = tile % across * P as u32;
    let batch_row = row / oh * h;
    let top = row % oh * sy;
    let left = col * sx;
    let x = x.cast::<F32x4>();
    let weights = weights.cast::<F32x4>();
    let initial = unsafe { (*bias.cast::<F32x4>().add(channel as usize)).0 };
    let mut acc = [initial; P];
    #[nounroll]
    for r in 0..K {
        let y = (top + r as u32).wrapping_sub(py);
        if y < h {
            let start = (batch_row + y) * w;
            let mut input = [[0.0f32; 4]; W];
            #[unroll]
            for j in 0..W {
                let ix = (left + j as u32).wrapping_sub(px);
                if ix < w && (P > 2 || j < K + 1 || sx == 2) {
                    let src = (start + ix) * channels + channel;
                    input[j] = unsafe { (*x.add(src as usize)).0 };
                }
            }
            #[unroll]
            for j in 0..K {
                let tap = (K * r + j) as u32 * channels + channel;
                let filter = unsafe { (*weights.add(tap as usize)).0 };
                #[unroll]
                for p in 0..P {
                    // Do not multiply padded zeros by nonfinite weights.
                    if (left + p as u32 * sx + j as u32).wrapping_sub(px) < w {
                        let values = if P == 2 && p == 1 && sx == 2 {
                            input[j + 2]
                        } else {
                            input[j + p]
                        };
                        #[unroll]
                        for c in 0..4 {
                            acc[p][c] = fma_rn_f32(values[c], filter[c], acc[p][c]);
                        }
                    }
                }
            }
        }
    }
    let dst = (row * ow + col) * channels + channel;
    let out = out.cast::<F32x4>();
    #[unroll]
    for p in 0..P {
        if col + (p as u32) < ow {
            let mut value = acc[p];
            #[unroll]
            for c in 0..4 {
                value[c] = activate(value[c], kind);
            }
            unsafe { *out.add((dst + p as u32 * channels) as usize) = F32x4(value) };
        }
    }
}

/// Each pair of lanes handles four rows and all eight output channels.
///
/// # Safety
/// Standard convolution storage. One group, unit stride, 3x3 with one
/// pixel of padding on all sides. Require h=oh, w=ow, oc=8 and positive
/// ic divisible by four. All arrays aligned to 16 bytes, at most 2^28
/// elements each and output disjoint. Launch 128 threads per block over
/// batch * ceil(h / 4) * w * 2 threads rounded up.
#[kernel]
pub unsafe fn conv_eight(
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
    let _ = (oh, ow, oc, kh, kw, sy, sx, py, px, groups);
    let tid = index();
    let slice = tid % 2;
    let col = tid / 2 % w;
    let strip = tid / 2 / w;
    let down = h.div_ceil(4);
    let batch = strip / down;
    let row = strip % down * 4;
    let base = batch * h * w;
    if base >= pixels {
        return;
    }
    let input = ic / 4;
    let x = x.cast::<F32x4>();
    let weights = weights.cast::<F32x4>();
    let initial = unsafe { (*bias.cast::<F32x4>().add(slice as usize)).0 };
    let mut acc = [initial; 4];

    // Horizontal neighbors use the same filter vectors. Preserve scalar
    // tap and input-channel order, including skipping padded terms.
    #[nounroll]
    for r in 0..3u32 {
        let y = (row + r).wrapping_sub(1);
        #[nounroll]
        for s in 0..3u32 {
            let ix = (col + s).wrapping_sub(1);
            if ix < w {
                let top = base + ix;
                let tap = (r * 3 + s) * ic * 2 + slice;
                #[unroll(4)]
                for k in 0..input {
                    let mut coeff = [[0.0; 4]; 4];
                    #[unroll]
                    for d in 0..4 {
                        let j = tap + k * 8 + d as u32 * 2;
                        coeff[d] = unsafe { (*weights.add(j as usize)).0 };
                    }
                    #[unroll]
                    for p in 0..4 {
                        let iy = y.wrapping_add(p as u32);
                        if iy < h {
                            let j = (top + iy * w) * input + k;
                            let v = unsafe { *x.add(j as usize) };
                            #[unroll]
                            for d in 0..4 {
                                #[unroll]
                                for j in 0..4 {
                                    acc[p][j] = fma_rn_f32(v.0[d], coeff[d][j], acc[p][j]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    #[unroll]
    for p in 0..4 {
        let y = row + p as u32;
        if y < h {
            let dst = (base + y * w + col) * 2 + slice;
            let mut v = acc[p];
            #[unroll]
            for i in 0..4 {
                v[i] = activate(v[i], kind);
            }
            unsafe { *out.cast::<F32x4>().add(dst as usize) = F32x4(v) };
        }
    }
}

/// One thread produces six horizontal pixels by four output channels.
/// Adjacent lanes read adjacent weights and broadcast the same eight input
/// vectors. Each of the six interior vectors is reused across width taps.
///
/// # Safety
/// Launch 128 threads per block over (pixels / ow) * ceil(ow / 6) * (oc / 4)
/// threads in one dimension. The validated convolution must have one group,
/// 3×3 filters, unit stride, ic and oc divisible by four, ow >= 6, px <= 1
/// and ow + 1 <= w + px. Use 16-byte aligned, full-size NHWC inputs and
/// outputs, [3, 3, ic, oc] filters, and oc biases. The output is disjoint.
/// Bit 8 of kind adds the input after activation. In this mode every
/// output has a matching input at the same offset, and bit 9 selects
/// the input as the first operand.
/// Each buffer contains at most 2^28 floats.
#[kernel]
pub unsafe fn conv_fast3(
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
    let _ = (kh, kw, sy, sx, groups);
    let input = ic / 4;
    let output = oc / 4;
    let tid = index();
    let channel = tid % output;
    let tile = tid / output;
    let across = ow.div_ceil(6);
    let row = tile / across;
    if row >= pixels / ow {
        return;
    }

    // Shift a short last tile left. Only the two ends of the window can
    // hit padding, even in this tile. Suppress overlapping stores below.
    let first = tile % across * 6;
    let col = first.min(ow - 6);
    let left = col >= px;
    let right = col + 7 < w + px;
    let base = row / oh * h;
    let top = row % oh;
    let x = x.cast::<F32x4>();
    let weights = weights.cast::<F32x4>();
    let initial = unsafe { (*bias.cast::<F32x4>().add(channel as usize)).0 };
    let mut acc = [initial; 6];
    for r in 0..3u32 {
        let y = (top + r).wrapping_sub(py);
        if y >= h {
            continue;
        }
        let line = (base + y) * w;
        for k in 0..input {
            let mut window = [[0.0f32; 4]; 8];
            #[unroll]
            for i in 0..8 {
                let ix = (col + i as u32).saturating_sub(px).min(w - 1);
                let src = (line + ix) * input + k;
                window[i] = unsafe { (*x.add(src as usize)).0 };
            }
            #[unroll]
            for s in 0..3 {
                let tap = ((3 * r + s as u32) * ic + 4 * k) * output + channel;
                let mut filter = [[0.0f32; 4]; 4];
                #[unroll]
                for d in 0..4 {
                    let offset = tap + d as u32 * output;
                    filter[d] = unsafe { (*weights.add(offset as usize)).0 };
                }
                #[unroll]
                for i in 0..6 {
                    // Skip the FMA for padding so a nonfinite weight does
                    // not contaminate a result outside that filter tap.
                    if (i + s != 0 || left) && (i + s != 7 || right) {
                        #[unroll]
                        for d in 0..4 {
                            #[unroll]
                            for j in 0..4 {
                                acc[i][j] = fma_rn_f32(window[i + s][d], filter[d][j], acc[i][j]);
                            }
                        }
                    }
                }
            }
        }
    }

    #[unroll]
    for i in 0..6 {
        let pixel = col + i as u32;
        if pixel >= first {
            let mut result = [0.0f32; 4];
            #[unroll]
            for j in 0..4 {
                result[j] = activate(acc[i][j], kind & 255);
            }
            let offset = (row * ow + pixel) * output + channel;
            if kind & 256 != 0 {
                let skip = unsafe { (*x.add(offset as usize)).0 };
                #[unroll]
                for j in 0..4 {
                    result[j] = if kind & 512 != 0 {
                        cuda_device::float::add_rn_f32(skip[j], result[j])
                    } else {
                        cuda_device::float::add_rn_f32(result[j], skip[j])
                    };
                }
            }
            unsafe { *out.cast::<F32x4>().add(offset as usize) = F32x4(result) };
        }
    }
}

// Reduce two outputs across a lane bit. The low lane keeps the first,
// the high lane the second. Preserve the low-plus-high operand order.
#[inline(always)]
fn fold_outputs(a: f32, b: f32, bit: u32) -> f32 {
    let low = warp::lane_id() & bit == 0;
    let keep = if low { a } else { b };
    let send = if low { b } else { a };
    let other = warp::shuffle_xor_f32(send, bit);
    if low { keep + other } else { other + keep }
}

/// One block computes four adjacent pixels and sixteen output channels.
/// Each warp owns one tap. Its eight groups split the input channels.
///
/// # Safety
/// Launch 288 threads and (pixels / ow) * ceil(ow/4) * (oc/16) blocks.
/// Stock convolution storage with 16-byte alignment, 3x3, one group,
/// strides in 1..=2, positive ic divisible by 32 and oc divisible by 16,
/// ow >= 4, px <= 1, (ow - 1) * sx + 2 <= w + px. Each buffer holds
/// at most 2^28 floats. The output must be disjoint from all inputs.
#[kernel]
pub unsafe fn conv_spatial_split(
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
    let _ = (pixels, kh, kw, groups);
    static mut SUMS: SharedArray<F32x4, 144> = SharedArray::UNINIT;
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    let id = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let tap = tid / 32;
    let lane = warp::lane_id();
    let input = ic / 4;
    let output = oc / 4;
    let tile = id / (oc / 16);
    let channel = id % (oc / 16) * 4 + lane % 4;
    let across = ow.div_ceil(4);
    let row = tile / across;
    let first = tile % across * 4;
    // Shift a short final tile left to keep padding at the ends only.
    let col = first.min(ow - 4);
    let y = (row % oh * sy + tap / 3).wrapping_sub(py);
    let left = col * sx + tap % 3;
    let right = left + 3 * sx;
    let mut acc = [[0.0f32; 4]; 4];
    if y < h {
        let line = (row / oh * h + y) * w;
        let mut offsets = [0u32; 4];
        #[unroll]
        for i in 0..4 {
            let ix = (left + i as u32 * sx).saturating_sub(px).min(w - 1);
            offsets[i] = (line + ix) * input + lane / 4;
        }
        let base = (tap * ic + lane / 4 * 4) * output + channel;
        #[unroll(2)]
        for k in 0..ic / 32 {
            let mut a = [[0.0f32; 4]; 4];
            let mut b = [[0.0f32; 4]; 4];
            #[unroll]
            for i in 0..4 {
                let src = offsets[i] + k * 8;
                let filter = base + (k * 32 + i as u32) * output;
                a[i] = unsafe { (*x.cast::<F32x4>().add(src as usize)).0 };
                b[i] = unsafe { (*weights.cast::<F32x4>().add(filter as usize)).0 };
            }
            #[unroll]
            for d in 0..4 {
                #[unroll]
                for i in 0..4 {
                    #[unroll]
                    for j in 0..4 {
                        acc[i][j] = fma_rn_f32(a[i][d], b[d][j], acc[i][j]);
                    }
                }
            }
        }
    }

    // Shuffle bits 16, 8 and 4 in the original order, distributing the
    // four pixels and the two channel pairs to all 32 lanes of the warp.
    let mut cols = [0.0f32; 4];
    #[unroll]
    for j in 0..4 {
        let even = fold_outputs(acc[0][j], acc[2][j], 16);
        let odd = fold_outputs(acc[1][j], acc[3][j], 16);
        cols[j] = fold_outputs(even, odd, 8);
    }
    let mut pair = [
        fold_outputs(cols[0], cols[2], 4),
        fold_outputs(cols[1], cols[3], 4),
    ];
    let pixel = lane / 8;
    if (pixel == 0 && left < px) || (pixel == 3 && right >= w + px) {
        pair = [0.0; 2];
    }
    let pos = tap * 32 + pixel * 8 + lane % 4 * 2 + lane / 4 % 2;
    unsafe { *sums.cast::<F32x2>().add(pos as usize) = F32x2(pair) };
    thread::sync_threads();
    if tid < 16 && col + tid / 4 >= first {
        let mut total = unsafe { (*bias.cast::<F32x4>().add(channel as usize)).0 };
        #[unroll]
        for r in 0..9u32 {
            let values = unsafe { *sums.add((r * 16 + tid) as usize) };
            #[unroll]
            for j in 0..4 {
                total[j] += values.0[j];
            }
        }
        #[unroll]
        for j in 0..4 {
            total[j] = activate(total[j], kind);
        }
        let dst = (row * ow + col + tid / 4) * output + channel;
        unsafe { *out.cast::<F32x4>().add(dst as usize) = F32x4(total) };
    }
}

/// Keep the large filter's extra registers out of the three- and five-tap cases.
///
/// # Safety
/// Same conditions as conv_depthwise with a 7x7 filter, unit horizontal
/// stride, vertical stride 1 or 2 and four results per thread.
#[kernel]
pub unsafe fn conv_depthwise7(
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
    let _ = (ic, kh, kw, groups);
    unsafe {
        depthwise::<7, 4, 10>(
            x, weights, bias, out, pixels, h, w, oh, ow, oc, sy, sx, py, px, kind,
        );
    }
}
