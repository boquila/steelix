//! AVX-512 spatial microkernel. Keep eight output pixels and one or two
//! channel vectors live across the whole reduction. Skip im2col.
use super::*;
use std::arch::x86_64::*;

#[target_feature(enable = "avx512f")]
fn finish(x: __m512, act: Activation) -> __m512 {
    if matches!(act, Activation::Identity) {
        return x;
    }
    // exp(-x) = 2^n exp(r), |r| <= ln(2)/2. Split ln(2) for range reduction.
    let f = _mm512_set1_ps;
    let v = _mm512_sub_ps(_mm512_setzero_ps(), x);
    // Outside this range FP32 SiLU is already saturated. Keep the range
    // reduction finite even when x * log2(e) would overflow.
    let v = _mm512_max_ps(f(-100.), _mm512_min_ps(f(100.), v));
    let n = _mm512_roundscale_ps::<0>(_mm512_mul_ps(v, f(std::f32::consts::LOG2_E)));
    let r = _mm512_fnmadd_ps(n, f(0.6933594), v);
    let r = _mm512_fnmadd_ps(n, f(-0.00021219444), r);
    let mut p = f(1. / 5040.);
    for a in [1. / 720., 1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
        p = _mm512_fmadd_ps(r, p, f(a));
    }
    _mm512_div_ps(x, _mm512_add_ps(f(1.), _mm512_scalef_ps(p, n)))
}

#[target_feature(enable = "avx512f")]
pub(super) fn conv(c: Conv, x: &[f32], weights: &[f32], bias: &[f32], dst: &mut [f32]) {
    let oc = c.output[3];
    let ic = c.input[3];
    // Check bounds before entering the pointer-based loops.
    assert!((oc.is_multiple_of(16) || oc == 8 && c.groups == 1) && oc > 0 && ic > 0);
    assert!(c.groups == 1 || c.groups == ic && ic == oc);
    let len = |s: [usize; 4]| s.into_iter().try_fold(1usize, usize::checked_mul).unwrap();
    assert_eq!(c.input[0], c.output[0]);
    assert!(x.len() >= len(c.input) && dst.len() == len(c.output) && bias.len() >= oc);
    assert!(weights.len() >= len([c.kernel[0], c.kernel[1], ic / c.groups, oc]));
    dst.par_chunks_mut(oc * 8)
        .with_min_len(2)
        .enumerate()
        .for_each(|(i, out)| {
            // SAFETY: all Rayon workers run on the same AVX-512-capable host.
            unsafe {
                if c.groups != 1 {
                    depthwise(c, x, weights, bias, out, i * 8)
                } else if oc == 8 && out.len() == 64 {
                    tile::<8, 1, true>(c, x, weights, bias, out, i * 8)
                } else if oc == 8 {
                    for (j, p) in out.chunks_exact_mut(oc).enumerate() {
                        tile::<1, 1, true>(c, x, weights, bias, p, i * 8 + j)
                    }
                } else if out.len() == oc * 8 && oc.is_multiple_of(32) {
                    tile::<8, 2, false>(c, x, weights, bias, out, i * 8)
                } else if out.len() == oc * 8 {
                    tile::<8, 1, false>(c, x, weights, bias, out, i * 8)
                } else {
                    for (j, p) in out.chunks_exact_mut(oc).enumerate() {
                        tile::<1, 1, false>(c, x, weights, bias, p, i * 8 + j)
                    }
                }
            }
        });
}

#[inline(always)]
fn pixel(c: Conv, i: usize, r: usize, s: usize) -> Option<usize> {
    let [_, h, w, ic] = c.input;
    let [_, oh, ow, _] = c.output;
    let y = (i / ow % oh * c.stride[0] + r).wrapping_sub(c.pad[0]);
    let u = (i % ow * c.stride[1] + s).wrapping_sub(c.pad[1]);
    if y < h && u < w {
        Some(((i / (ow * oh) * h + y) * w + u) * ic)
    } else {
        None
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn tile<const P: usize, const V: usize, const HALF: bool>(
    c: Conv,
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    start: usize,
) {
    let ic = c.input[3];
    let oc = c.output[3];
    let [kh, kw] = c.kernel;
    // SAFETY: conv validated storage lengths. Each pixel supplies ic scalars,
    // each weight row and output pixel has oc floats, in V*16 blocks or a masked half vector.
    let mask = if HALF { 0xff } else { 0xffff };
    unsafe {
        for j in (0..oc).step_by(V * 16) {
            let mut acc = [[_mm512_setzero_ps(); V]; P];
            for v in 0..V {
                let b = _mm512_maskz_loadu_ps(mask, bias.as_ptr().add(j + v * 16));
                for a in &mut acc {
                    a[v] = b
                }
            }
            for r in 0..kh {
                for s in 0..kw {
                    let offsets: [_; P] = std::array::from_fn(|p| pixel(c, start + p, r, s));
                    let full = offsets.iter().all(Option::is_some);
                    let ptrs: [_; P] = offsets.map(|i| x.as_ptr().add(i.unwrap_or(0)));
                    for k in 0..ic {
                        let base = ((r * kw + s) * ic + k) * oc + j;
                        let weights: [_; V] = std::array::from_fn(|v| {
                            _mm512_maskz_loadu_ps(mask, w.as_ptr().add(base + v * 16))
                        });
                        for p in 0..P {
                            let a = _mm512_set1_ps(if full || offsets[p].is_some() {
                                *ptrs[p].add(k)
                            } else {
                                0.
                            });
                            for v in 0..V {
                                acc[p][v] = _mm512_fmadd_ps(a, weights[v], acc[p][v]);
                            }
                        }
                    }
                }
            }
            for (p, a) in acc.iter().enumerate() {
                for (v, &z) in a.iter().enumerate() {
                    _mm512_mask_storeu_ps(
                        out.as_mut_ptr().add(p * oc + j + v * 16),
                        mask,
                        finish(z, c.activation),
                    )
                }
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn depthwise(c: Conv, x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], start: usize) {
    let oc = c.output[3];
    let [kh, kw] = c.kernel;
    // SAFETY: oc == ic, lengths checked in conv, pixel bounds checked per tap.
    unsafe {
        for (i, p) in out.chunks_exact_mut(oc).enumerate() {
            for j in (0..oc).step_by(16) {
                let mut a = _mm512_loadu_ps(bias.as_ptr().add(j));
                for r in 0..kh {
                    for s in 0..kw {
                        if let Some(k) = pixel(c, start + i, r, s) {
                            let v = _mm512_loadu_ps(x.as_ptr().add(k + j));
                            let weight = _mm512_loadu_ps(w.as_ptr().add((r * kw + s) * oc + j));
                            a = _mm512_fmadd_ps(v, weight, a);
                        }
                    }
                }
                _mm512_storeu_ps(p.as_mut_ptr().add(j), finish(a, c.activation));
            }
        }
    }
}
