//! Wasm SIMD128. Keep four rows by sixteen channels in registers and reuse
//! each weight vector across rows. No packing, extra buffers or threads.
use super::{Activation, Conv, Op, activate};
use std::arch::wasm32::*;

pub(super) fn run<'a>(
    op: &Op,
    x: &[f32],
    src: &dyn Fn(usize) -> &'a [f32],
    dst: &mut [f32],
) -> bool {
    match *op {
        // Keep the compiler-vectorized streaming loop for wide products
        // with too few rows to reuse a weight vector across a full tile.
        Op::MatMul { m, k, n } if m > 0 && k > 0 && n >= 4 && (m >= 4 || n < 16) => {
            let weights = src(1);
            for (b, out) in dst.chunks_exact_mut(m * n).enumerate() {
                rows(k, n, &x[b * m * k..], &weights[b * k * n..], None, out);
            }
        }
        Op::Conv(c) if c.output[3] >= 4 => {
            let [_, h, w, k] = c.input;
            let [_, oh, ow, n] = c.output;
            let depthwise = c.groups == k && k == n;
            if c.groups != 1 && !depthwise {
                return false;
            }
            let (weights, bias) = (src(1), src(2));
            if depthwise {
                spatial::<true>(c, x, weights, bias, dst);
            } else if c.kernel == [1, 1]
                && c.pad == [0, 0]
                && c.stride == [1, 1]
                && (h, w) == (oh, ow)
            {
                rows(k, n, x, weights, Some(bias), dst);
            } else {
                spatial::<false>(c, x, weights, bias, dst);
            }
            if !matches!(c.activation, Activation::Identity) {
                for v in dst {
                    *v = activate(c.activation, *v);
                }
            }
        }
        _ => return false,
    }
    true
}

#[inline]
fn load(data: &[f32]) -> v128 {
    // SAFETY: exactly four floats, with no alignment requirement.
    unsafe { v128_load(data.first_chunk::<4>().unwrap().as_ptr().cast()) }
}

#[inline]
fn store(data: &mut [f32], value: v128) {
    // SAFETY: exactly four writable floats.
    unsafe {
        v128_store(
            data.first_chunk_mut::<4>().unwrap().as_mut_ptr().cast(),
            value,
        )
    }
}

#[inline]
fn accumulate<const R: usize, const V: usize>(
    sums: &mut [[v128; V]; R],
    x: &[f32],
    stride: usize,
    w: &[f32],
    k: usize,
    n: usize,
) {
    // Preserve scalar reduction order and separate rounding. Relaxed SIMD
    // multiply-add may fuse on some browsers and produce different results.
    for d in 0..k {
        let weights: [_; V] = std::array::from_fn(|j| load(&w[d * n + 4 * j..]));
        for r in 0..R {
            let a = f32x4_splat(x[r * stride + d]);
            for (sum, &v) in sums[r].iter_mut().zip(&weights) {
                *sum = f32x4_add(*sum, f32x4_mul(a, v));
            }
        }
    }
}

// Recompute a few columns in the last vector instead of reading past a row.
#[inline]
fn tile<const R: usize, const V: usize>(
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    mut compute: impl FnMut(usize, &mut [[v128; V]; R]),
) {
    for start in (0..n).step_by(4 * V) {
        let col = start.min(n - 4 * V);
        let init =
            std::array::from_fn(|j| bias.map_or(f32x4_splat(0.), |b| load(&b[col + 4 * j..])));
        let mut sums = [init; R];
        compute(col, &mut sums);
        for (r, row) in sums.into_iter().enumerate() {
            for (j, v) in row.into_iter().enumerate() {
                store(&mut out[r * n + col + j * 4..], v);
            }
        }
    }
}

fn rows(k: usize, n: usize, x: &[f32], w: &[f32], bias: Option<&[f32]>, dst: &mut [f32]) {
    for (i, out) in dst.chunks_mut(4 * n).enumerate() {
        let a = &x[i * 4 * k..];
        if out.len() == 4 * n && n >= 16 {
            tile::<4, 4>(n, bias, out, |col, sums| {
                accumulate(sums, a, k, &w[col..], k, n)
            });
        } else {
            for (r, row) in out.chunks_exact_mut(n).enumerate() {
                let input = &a[r * k..];
                if n >= 16 {
                    tile::<1, 4>(n, bias, row, |col, sums| {
                        accumulate(sums, input, 0, &w[col..], k, n)
                    });
                } else {
                    tile::<1, 1>(n, bias, row, |col, sums| {
                        accumulate(sums, input, 0, &w[col..], k, n)
                    });
                }
            }
        }
    }
}

fn spatial<const DEPTHWISE: bool>(
    c: Conv,
    x: &[f32],
    weights: &[f32],
    bias: &[f32],
    dst: &mut [f32],
) {
    let [_, h, w, k] = c.input;
    let [_, oh, ow, n] = c.output;
    let [kh, kw] = c.kernel;
    let [sy, sx] = c.stride;
    let [py, px] = c.pad;
    for (i, line) in dst.chunks_exact_mut(ow * n).enumerate() {
        let mut j = 0;
        while j < ow {
            let left = (j * sx).wrapping_sub(px);
            let out = &mut line[j * n..];
            // Four adjacent windows fit entirely between the left and right
            // edges. Each filter row is then a contiguous kw*k dot product.
            if !DEPTHWISE && n >= 16 && ow - j >= 4 && left < w && left + 3 * sx + kw <= w {
                tile::<4, 4>(n, Some(bias), out, |col, sums| {
                    for r in 0..kh {
                        let y = (i % oh * sy + r).wrapping_sub(py);
                        if y >= h {
                            continue;
                        }
                        let base = ((i / oh * h + y) * w + left) * k;
                        accumulate(
                            sums,
                            &x[base..],
                            sx * k,
                            &weights[r * kw * k * n + col..],
                            kw * k,
                            n,
                        );
                    }
                });
                j += 4;
            } else {
                // Clip the horizontal range before loading either tensor.
                // Skipping padded taps matters for non-finite coefficients.
                let skip = px.saturating_sub(j * sx).min(kw);
                let u = (j * sx).saturating_sub(px);
                let taps = (kw - skip).min(w.saturating_sub(u));
                tile::<1, 1>(n, Some(bias), out, |col, sums| {
                    for r in 0..kh {
                        let y = (i % oh * sy + r).wrapping_sub(py);
                        if y >= h || taps == 0 {
                            continue;
                        }
                        let base = ((i / oh * h + y) * w + u) * k;
                        let tap = r * kw + skip;
                        if DEPTHWISE {
                            for t in 0..taps {
                                let v = load(&x[base + t * n + col..]);
                                let f = load(&weights[(tap + t) * n + col..]);
                                sums[0][0] = f32x4_add(sums[0][0], f32x4_mul(v, f));
                            }
                        } else {
                            accumulate(
                                sums,
                                &x[base..],
                                0,
                                &weights[tap * k * n + col..],
                                taps * k,
                                n,
                            );
                        }
                    }
                });
                j += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

    fn values(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i % 23) as f32 * 0.1 - 1.).collect()
    }

    #[wasm_bindgen_test]
    fn batched_matmul() {
        for (m, k, n) in [(1, 7, 4), (4, 5, 16), (7, 31, 19), (9, 17, 33)] {
            let x = values(2 * m * k);
            let weights = values(2 * k * n);
            let mut out = vec![f32::NAN; 2 * m * n];
            assert!(run(&Op::MatMul { m, k, n }, &x, &|_| &weights, &mut out));
            for (i, row) in out.chunks_exact(n).enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    let expected = (0..k).fold(0., |sum, t| {
                        sum + x[i * k + t] * weights[(i / m * k + t) * n + j]
                    });
                    assert_eq!(value.to_bits(), expected.to_bits());
                }
            }
        }
        // Constant folding can multiply empty tensors while loading a model.
        let mut out = [f32::NAN; 5];
        super::super::execute(&Op::MatMul { m: 1, k: 0, n: 5 }, |_| &[], &mut out);
        assert_eq!(out, [0.; 5]);

        // The narrow and streaming fallbacks must not read weights here.
        for (m, n) in [(4, 3), (1, 32)] {
            assert!(!run(
                &Op::MatMul { m, k: 1, n },
                &[],
                &|_| unreachable!(),
                &mut []
            ));
        }
    }

    #[wasm_bindgen_test]
    fn convolutions_match_scalar() {
        // Pointwise, interior and edge windows, strides and depthwise tails.
        for (k, n, kernel, stride, groups) in [
            (7, 17, 1, 1, 1),
            (3, 16, 3, 1, 1),
            (5, 21, 3, 2, 1),
            (7, 7, 3, 1, 7),
        ] {
            let c = Conv {
                input: [2, 5, 13, k],
                output: [2, 5usize.div_ceil(stride), 13usize.div_ceil(stride), n],
                kernel: [kernel; 2],
                stride: [stride; 2],
                pad: [kernel / 2; 2],
                groups,
                activation: if stride == 2 {
                    Activation::Relu
                } else {
                    Activation::Identity
                },
            };
            let x = values(c.input.iter().product());
            let mut weights = values(kernel * kernel * (k / groups) * n);
            let bias = values(n);
            if kernel > 1 {
                weights[0] = f32::INFINITY;
            }
            let mut expected = vec![0.; c.output.iter().product()];
            let mut out = vec![f32::NAN; expected.len()];
            super::super::conv(c, &x, &weights, &bias, &mut expected);
            assert!(run(
                &Op::Conv(c),
                &x,
                &|i| [&x, &weights, &bias][i],
                &mut out
            ));
            for (a, b) in out.iter().zip(expected) {
                assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
            }
        }
    }
}
