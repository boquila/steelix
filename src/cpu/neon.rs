//! Direct NHWC convolution. Reuse each weight vector across six output pixels.
use super::{Activation, Conv, Kernel, Op, Plan};
use rayon::prelude::*;
use std::arch::aarch64::*;

pub(super) fn prepare(plan: &mut Plan, kernels: &mut [Kernel]) {
    let uses = plan.uses();
    for (s, k) in plan.steps.iter().zip(kernels) {
        let Op::Conv(c) = s.op else { continue };
        if !matches!(k, Kernel::Generic) || !eligible(c) || s.src.len() != 3 {
            continue;
        }
        let id = s.src[1];
        if c.groups == 1 && c.output[3] > 16 {
            // A second consumer may still expect the original layout.
            if uses[id] != 1 {
                continue;
            }
            let Some(w) = plan.slots[id].initial.as_mut() else {
                continue;
            };
            if (c.kernel[0] * c.kernel[1] * c.input[3]).checked_mul(c.output[3]) != Some(w.len()) {
                continue;
            }
            pack(w, c.output[3]);
        }
        *k = Kernel::NeonConv;
    }
}

fn pack(w: &mut Vec<f32>, oc: usize) {
    let width = if oc.is_multiple_of(16) { 16 } else { 8 };
    let rows = w.len() / oc;
    let mut panels = vec![0.; w.len()];
    panels
        .par_chunks_exact_mut(rows * width)
        .enumerate()
        .for_each(|(i, panel)| {
            for (row, src) in panel.chunks_exact_mut(width).zip(w.chunks_exact(oc)) {
                row.copy_from_slice(&src[i * width..(i + 1) * width]);
            }
        });
    *w = panels;
}

fn eligible(c: Conv) -> bool {
    let [b, h, width, ic] = c.input;
    let [n, oh, ow, oc] = c.output;
    let depthwise = c.groups == ic && ic == oc;
    (c.groups == 1 || depthwise)
        && matches!(c.kernel, [1, 1] | [3, 3])
        && (1..=4096).contains(&ic)
        && oc > 0
        && oc.is_multiple_of(8)
        && b == n
        && b > 0
        && h > 0
        && width > 0
        && oh > 0
        && ow > 0
}

pub(super) fn run(c: Conv, x: &[f32], w: &[f32], bias: &[f32], dst: &mut [f32]) {
    let ic = c.input[3];
    let oc = c.output[3];
    assert!(eligible(c));
    let size = |shape: [usize; 4]| {
        shape
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .unwrap()
    };
    assert!(x.len() >= size(c.input) && dst.len() == size(c.output));
    assert!(bias.len() >= oc && w.len() >= size([c.kernel[0], c.kernel[1], ic / c.groups, oc]));
    if c.groups != 1 {
        depth(c, x, w, bias, dst);
    } else if oc.is_multiple_of(16) {
        dense::<6, 4>(c, x, w, bias, dst);
    } else {
        dense::<8, 2>(c, x, w, bias, dst);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn finish(x: float32x4_t, act: Activation) -> float32x4_t {
    let f = vdupq_n_f32;
    let a = match act {
        Activation::Identity => return x,
        Activation::Relu => return vmaxq_f32(x, f(0.)),
        Activation::HardSwish => {
            return vmulq_f32(
                x,
                vminq_f32(f(1.), vmaxq_f32(f(0.), vfmaq_n_f32(f(0.5), x, 1. / 6.))),
            );
        }
        Activation::Silu => x,
        Activation::Sigmoid => f(1.),
    };
    // exp(-x) = 2^n exp(r), with |r| <= ln(2)/2. Keep the exponent normal.
    let v = vmaxq_f32(f(-87.), vminq_f32(f(87.), vnegq_f32(x)));
    let n = vrndnq_f32(vmulq_n_f32(v, std::f32::consts::LOG2_E));
    let r = vfmsq_n_f32(v, n, 0.6933594);
    let r = vfmsq_n_f32(r, n, -0.00021219444);
    let mut p = f(1. / 5040.);
    for a in [1. / 720., 1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
        p = vfmaq_f32(f(a), r, p);
    }
    let pow = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(
        vcvtq_s32_f32(n),
        vdupq_n_s32(127),
    )));
    let y = vdivq_f32(a, vfmaq_f32(f(1.), pow, p));
    vbslq_f32(vcltq_f32(x, f(-87.)), f(0.), y)
}

fn dense<const P: usize, const V: usize>(
    c: Conv,
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    dst: &mut [f32],
) {
    let [_, h, width, ic] = c.input;
    let [_, oh, ow, oc] = c.output;
    let [kh, kw] = c.kernel;
    static ZERO: [f32; 4096] = [0.; 4096];
    dst.par_chunks_mut(P * oc)
        .with_min_len(4)
        .enumerate()
        .for_each(|(tile, out)| {
            let start = tile * P;
            let mut taps = [[ZERO.as_ptr(); P]; 9];
            for (p, _) in out.chunks_exact(oc).enumerate() {
                let pixel = start + p;
                let y0 = (pixel / ow % oh) * c.stride[0];
                let x0 = (pixel % ow) * c.stride[1];
                for r in 0..kh {
                    let y = (y0 + r).wrapping_sub(c.pad[0]);
                    if y >= h {
                        continue;
                    }
                    for s in 0..kw {
                        let u = (x0 + s).wrapping_sub(c.pad[1]);
                        if u < width {
                            let base = ((pixel / ow / oh * h + y) * width + u) * ic;
                            taps[r * kw + s][p] = x[base..base + ic].as_ptr();
                        }
                    }
                }
            }
            // SAFETY: every tap refers to ic input values or the static zero row.
            // Each panel contains V full vectors. run checked the buffer lengths
            // and oc is divisible by 4*V. Store only the live pixels of this tile.
            unsafe {
                for j in (0..oc).step_by(4 * V) {
                    let init: [_; V] =
                        std::array::from_fn(|v| vld1q_f32(bias.as_ptr().add(j + v * 4)));
                    let mut sums = [init; P];
                    for (i, tap) in taps[..kh * kw].iter().enumerate() {
                        let filter = w.as_ptr().add(j * kh * kw * ic + i * ic * 4 * V);
                        for k in 0..ic {
                            let weights: [_; V] =
                                std::array::from_fn(|v| vld1q_f32(filter.add(k * 4 * V + 4 * v)));
                            for p in 0..P {
                                let a = *tap[p].add(k);
                                for (sum, &weight) in sums[p].iter_mut().zip(&weights) {
                                    *sum = vfmaq_n_f32(*sum, weight, a);
                                }
                            }
                        }
                    }
                    for (row, acc) in out.chunks_exact_mut(oc).zip(sums) {
                        for (v, a) in acc.into_iter().enumerate() {
                            vst1q_f32(row.as_mut_ptr().add(j + v * 4), finish(a, c.activation));
                        }
                    }
                }
            }
        });
}

fn depth(c: Conv, x: &[f32], w: &[f32], bias: &[f32], dst: &mut [f32]) {
    let [_, h, width, ic] = c.input;
    let [_, oh, ow, _] = c.output;
    let [kh, kw] = c.kernel;
    dst.par_chunks_mut(ow * ic)
        .enumerate()
        .for_each(|(i, row)| {
            for (j, pixel) in row.chunks_exact_mut(ic).enumerate() {
                pixel.copy_from_slice(&bias[..ic]);
                for r in 0..kh {
                    let y = (i % oh * c.stride[0] + r).wrapping_sub(c.pad[0]);
                    if y >= h {
                        continue;
                    }
                    for s in 0..kw {
                        let u = (j * c.stride[1] + s).wrapping_sub(c.pad[1]);
                        if u >= width {
                            continue;
                        }
                        let base = ((i / oh * h + y) * width + u) * ic;
                        let off = (r * kw + s) * ic;
                        for ((o, &a), &b) in pixel
                            .iter_mut()
                            .zip(&x[base..base + ic])
                            .zip(&w[off..off + ic])
                        {
                            *o = a.mul_add(b, *o);
                        }
                    }
                }
                for v in pixel.as_chunks_mut::<4>().0 {
                    // SAFETY: v has exactly four readable and writable values.
                    unsafe {
                        vst1q_f32(v.as_mut_ptr(), finish(vld1q_f32(v.as_ptr()), c.activation))
                    };
                }
            }
        });
}
