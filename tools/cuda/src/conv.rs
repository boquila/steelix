//! NHWC images and filters in [kernel row, kernel column, input/group, output] order.
use crate::{activate, index};
use cuda_device::{SharedArray, float::fma_rn_f32, kernel, thread};

/// One thread per output. Depthwise filters address just one input per tap.
///
/// # Safety
/// Launch a 1D grid covering `pixels * oc` values. Inputs, filters and bias
/// must cover the validated convolution dimensions, with a disjoint output.
/// `pixels` is batch * oh * ow. Each buffer holds at most 2^28 floats.
#[kernel]
pub unsafe fn conv(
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
    let i = index();
    if i >= pixels * oc {
        return;
    }
    let pixel = i / oc;
    let channel = i % oc;
    let batch = pixel / (oh * ow);
    let y = pixel / ow % oh * sy;
    let u = pixel % ow * sx;
    let cin = ic / groups;
    let first = channel / (oc / groups) * cin;
    let mut sum = unsafe { *bias.add(channel as usize) };
    for r in 0..kh {
        let iy = (y + r).wrapping_sub(py);
        if iy >= h {
            continue;
        }
        for s in 0..kw {
            let ix = (u + s).wrapping_sub(px);
            if ix < w {
                let src = ((batch * h + iy) * w + ix) * ic + first;
                let tap = (r * kw + s) * cin * oc + channel;
                unsafe {
                    if cin == 1 {
                        sum = fma_rn_f32(*x.add(src as usize), *weights.add(tap as usize), sum);
                    } else {
                        #[unroll(4)]
                        for k in 0..cin {
                            let a = *x.add((src + k) as usize);
                            let b = *weights.add((tap + k * oc) as usize);
                            sum = fma_rn_f32(a, b, sum);
                        }
                    }
                }
            }
        }
    }
    unsafe { *out.add(i as usize) = activate(sum, kind) };
}

/// Compute 32 pixels by 64 output channels per block. Stage eight input
/// channels per tap without expanding the image into a matrix of windows.
///
/// # Safety
/// As for [`conv`], with one group, 128 threads per block and a 1D grid
/// of `ceil(pixels/32) * ceil(oc/64)` blocks.
#[kernel]
pub unsafe fn conv_tiled(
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
    static mut INPUT: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut FILTER: SharedArray<f32, 512> = SharedArray::UNINIT;
    static mut VALID: SharedArray<u32, 32> = SharedArray::UNINIT;
    let input = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INPUT) };
    let filter = unsafe { SharedArray::as_raw_mut_ptr(&raw mut FILTER) };
    let valid = unsafe { SharedArray::as_raw_mut_ptr(&raw mut VALID) };
    let _ = groups;
    let tid = thread::threadIdx_x();
    let block = thread::blockIdx_x();
    let across = oc.div_ceil(64);
    let row = block / across * 32;
    let col = block % across * 64;

    // Each thread owns four rows and four channels, interleaved so that
    // neighboring lanes read the same input and consecutive weights.
    let my_row = tid / 16;
    let my_col = col + tid % 16;
    let mut acc = [0.0f32; 16];
    #[unroll]
    for j in 0..4 {
        let channel = my_col + j as u32 * 16;
        if channel < oc {
            let b = unsafe { *bias.add(channel as usize) };
            #[unroll]
            for i in 0..4 {
                acc[i * 4 + j] = b;
            }
        }
    }

    // Four threads stage each pixel. Compute its coordinates only once,
    // including when a tile straddles a row or a batch boundary.
    let pixel = row + tid / 4;
    let batch = pixel / (oh * ow);
    let y = pixel / ow % oh * sy;
    let u = pixel % ow * sx;
    for r in 0..kh {
        let iy = (y + r).wrapping_sub(py);
        for s in 0..kw {
            let ix = (u + s).wrapping_sub(px);
            let inside = pixel < pixels && iy < h && ix < w;
            if tid % 4 == 0 {
                unsafe { *valid.add((tid / 4) as usize) = inside as u32 };
            }
            let tap = (r * kw + s) * ic;
            let mut start = 0;
            while start < ic {
                #[unroll]
                for j in 0..2u32 {
                    let lane = tid % 4 + j * 4;
                    let k = start + lane;
                    let value = if inside && k < ic {
                        let src = ((batch * h + iy) * w + ix) * ic + k;
                        unsafe { *x.add(src as usize) }
                    } else {
                        0.0
                    };
                    unsafe { *input.add((tid / 4 * 8 + lane) as usize) = value };
                }
                #[unroll]
                for j in 0..4u32 {
                    let i = tid + j * 128;
                    let k = start + i / 64;
                    let c = col + i % 64;
                    let value = if k < ic && c < oc {
                        unsafe { *weights.add(((tap + k) * oc + c) as usize) }
                    } else {
                        0.0
                    };
                    unsafe { *filter.add(i as usize) = value };
                }
                thread::sync_threads();

                // Skip padding even for nonfinite weights. No thread exits
                // early, so both barriers also cover partial edge tiles.
                #[unroll(2)]
                for p in 0..8u32 {
                    let mut b = [0.0f32; 4];
                    #[unroll]
                    for j in 0..4 {
                        let pos = p * 64 + tid % 16 + j as u32 * 16;
                        b[j] = unsafe { *filter.add(pos as usize) };
                    }
                    #[unroll]
                    for i in 0..4 {
                        let offset = my_row + i as u32 * 8;
                        if unsafe { *valid.add(offset as usize) } != 0 {
                            let a = unsafe { *input.add((offset * 8 + p) as usize) };
                            #[unroll]
                            for j in 0..4 {
                                acc[i * 4 + j] = fma_rn_f32(a, b[j], acc[i * 4 + j]);
                            }
                        }
                    }
                }
                thread::sync_threads();
                start += 8;
            }
        }
    }

    #[unroll]
    for i in 0..4 {
        let p = row + my_row + i as u32 * 8;
        #[unroll]
        for j in 0..4 {
            let c = my_col + j as u32 * 16;
            if p < pixels && c < oc {
                unsafe { *out.add((p * oc + c) as usize) = activate(acc[i * 4 + j], kind) };
            }
        }
    }
}
