//! NHWC three-tap filters. Each path skips padding even for nonfinite weights.
use crate::{activate, index};
use cuda_device::{SharedArray, float::fma_rn_f32, kernel, thread, vector::F32x4, warp};

/// Each thread computes two adjacent pixels and four adjacent channels.
/// The two windows share a filter and either one or two input columns.
///
/// # Safety
/// Same buffers as the scalar convolution, with 16-byte alignment, 3x3
/// filters, both strides in 1..=2, and groups == ic == oc divisible by four.
/// Launch a 1D grid covering (pixels / ow) * ceil(ow / 2) * (oc / 4) threads.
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
    let _ = (ic, kh, kw, groups);
    let tid = index();
    let channels = oc / 4;
    let channel = tid % channels;
    let pair = tid / channels;
    let across = ow.div_ceil(2);
    let row = pair / across;
    if row >= pixels / ow {
        return;
    }
    let col = pair % across * 2;
    let batch_row = row / oh * h;
    let top = row % oh * sy;
    let left = col * sx;
    let x = x.cast::<F32x4>();
    let weights = weights.cast::<F32x4>();
    let mut a = unsafe { (*bias.cast::<F32x4>().add(channel as usize)).0 };
    let mut b = a;
    #[unroll]
    for r in 0..3u32 {
        let y = (top + r).wrapping_sub(py);
        if y < h {
            let start = (batch_row + y) * w;
            let mut input = [[0.0f32; 4]; 5];
            #[unroll]
            for j in 0..5 {
                let ix = (left + j as u32).wrapping_sub(px);
                if ix < w && (j < 4 || sx == 2) {
                    let src = (start + ix) * channels + channel;
                    input[j] = unsafe { (*x.add(src as usize)).0 };
                }
            }
            #[unroll]
            for j in 0..3 {
                let tap = (3 * r + j as u32) * channels + channel;
                let filter = unsafe { (*weights.add(tap as usize)).0 };
                // Skip padded taps even when the filter contains NaNs.
                if (left + j as u32).wrapping_sub(px) < w {
                    #[unroll]
                    for c in 0..4 {
                        a[c] = fma_rn_f32(input[j][c], filter[c], a[c]);
                    }
                }
                if (left + sx + j as u32).wrapping_sub(px) < w {
                    let v = if sx == 1 { input[j + 1] } else { input[j + 2] };
                    #[unroll]
                    for c in 0..4 {
                        b[c] = fma_rn_f32(v[c], filter[c], b[c]);
                    }
                }
            }
        }
    }
    let dst = (row * ow + col) * channels + channel;
    let out = out.cast::<F32x4>();
    #[unroll]
    for c in 0..4 {
        a[c] = activate(a[c], kind);
        b[c] = activate(b[c], kind);
    }
    unsafe { *out.add(dst as usize) = F32x4(a) };
    if col + 1 < ow {
        unsafe { *out.add((dst + channels) as usize) = F32x4(b) };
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
                result[j] = activate(acc[i][j], kind);
            }
            let offset = (row * ow + pixel) * output + channel;
            unsafe { *out.cast::<F32x4>().add(offset as usize) = F32x4(result) };
        }
    }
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

    #[unroll]
    for i in 0..4 {
        let mut part = [0.0f32; 4];
        #[unroll]
        for j in 0..4 {
            let mut v = acc[i][j];
            v += warp::shuffle_xor_f32(v, 16);
            v += warp::shuffle_xor_f32(v, 8);
            v += warp::shuffle_xor_f32(v, 4);
            part[j] = v;
        }
        if lane < 4 {
            // Discard the whole padded tap even if its weight was NaN.
            if (i == 0 && left < px) || (i == 3 && right >= w + px) {
                part = [0.0; 4];
            }
            let pos = tap * 16 + i as u32 * 4 + lane;
            unsafe { *sums.add(pos as usize) = F32x4(part) };
        }
    }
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
