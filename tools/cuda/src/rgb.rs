//! RGB input with a 3x3 filter and stride two. Each lane computes four
//! horizontal pixels by four channels.
use crate::{activate, index};
use cuda_device::{float::fma_rn_f32, kernel, vector::F32x4};

/// # Safety
/// Launch ceil(pixels / 4 * (oc / 4) / 128) blocks of 128 threads.
/// Same NHWC layout as conv, 16-byte alignment, one group, three input
/// channels, 3x3 filter, stride [2,2] and pad [1,1]. Require w=2*ow
/// and both ow and oc divisible by four.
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
    let _ = (ic, kh, kw, sy, sx, py, px, groups);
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
    let batch = row / oh * h;
    let weights = weights.cast::<F32x4>();
    let x = x.cast::<F32x4>();
    let mut acc = [unsafe { (*bias.cast::<F32x4>().add(channel as usize)).0 }; 4];
    for r in 0..3u32 {
        let y = (top + r).wrapping_sub(1);
        if y >= h {
            continue;
        }
        // The first center in each tile lies on an eight-pixel input boundary.
        // Six vectors contain eight RGB pixels. One more, on the left,
        // provides the three components of the overlapping ninth pixel.
        let origin = (((batch + y) * w + u) * 3 / 4) as usize;
        let mut window = [[0.0; 4]; 7];
        if u != 0 {
            window[0] = unsafe { (*x.add(origin - 1)).0 };
        }
        #[unroll]
        for j in 0..6 {
            window[j + 1] = unsafe { (*x.add(origin + j)).0 };
        }
        #[unroll]
        for tap in 0..9 {
            let address = (r * 9 + tap as u32) * outputs + channel;
            let f = unsafe { *weights.add(address as usize) };
            #[unroll]
            for i in 0..4 {
                if i > 0 || tap >= 3 || u != 0 {
                    let offset = 1 + i * 6 + tap;
                    let v = window[offset / 4][offset % 4];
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
