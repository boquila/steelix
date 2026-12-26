//! Evaluate four adjacent depthwise windows together, reusing input
//! columns. Regular padded edges omit out-of-bounds taps in the same strip.
use super::*;

const STRIP: usize = 4;

// SAFETY: conv checks all input spans, equal input and output channel
// counts, and that each group contains one input channel.
vectorized! {
    pub(super) unsafe fn run(
        c: Conv,
        x: &[f32],
        weights: &[f32],
        bias: &[f32],
        dst: &mut [f32],
    ) -> bool {
        if dst.is_empty() || c.output[3] < 8 || c.pad.iter().any(|&p| p > 5) {
            return false;
        }
        // SAFETY: each specialization matches the kernel and horizontal stride.
        // pixel() computes row offsets using the actual vertical stride.
        unsafe {
            match (c.kernel, c.stride) {
                ([1, 1], [_, 1]) => rows::<1, 1>(c, x, weights, bias, dst),
                ([3, 3], [_, 1]) => rows::<3, 1>(c, x, weights, bias, dst),
                ([3, 3], [_, 2]) => rows::<3, 2>(c, x, weights, bias, dst),
                ([5, 5], [_, 1]) => rows::<5, 1>(c, x, weights, bias, dst),
                ([5, 5], [_, 2]) => rows::<5, 2>(c, x, weights, bias, dst),
                _ => false,
            }
        }
    }
}

unsafe fn rows<const K: usize, const SX: usize>(
    c: Conv,
    x: &[f32],
    weights: &[f32],
    bias: &[f32],
    dst: &mut [f32],
) -> bool {
    let [_, h, width, _] = c.input;
    let [_, _, ow, oc] = c.output;
    // On regular, same-padded rows the edge masks are constant. Group
    // the first and last four pixels, even if every window hits padding.
    if ow.is_multiple_of(STRIP) && width == ow * SX && c.pad[1] == (K - SX) / 2 {
        dst.par_chunks_exact_mut(ow * oc)
            .enumerate()
            .for_each(|(i, row)| {
                let start = i * ow;
                // SAFETY: the left and right specializations skip exactly
                // the padded columns. Every middle strip is entirely real.
                unsafe {
                    if ow == STRIP {
                        depth_strip::<K, SX, true, true>(c, x, weights, bias, row, start);
                    } else {
                        let (first, rest) = row.split_at_mut(STRIP * oc);
                        let (middle, last) = rest.split_at_mut((ow - 2 * STRIP) * oc);
                        depth_strip::<K, SX, true, false>(c, x, weights, bias, first, start);
                        if !middle.is_empty() {
                            depth_strip::<K, SX, false, false>(
                                c,
                                x,
                                weights,
                                bias,
                                middle,
                                start + STRIP,
                            );
                        }
                        depth_strip::<K, SX, false, true>(
                            c,
                            x,
                            weights,
                            bias,
                            last,
                            start + ow - STRIP,
                        );
                    }
                }
            });
        return true;
    }
    if h == 0 || width < K {
        return false;
    }
    // Stop at the last complete window, even with asymmetric padding
    // or an output cropped before the right edge.
    let first = c.pad[1].div_ceil(SX);
    let stop = ow.min((width - K + c.pad[1]) / SX + 1);
    let strips = stop.saturating_sub(first) / STRIP;
    if strips == 0 {
        return false;
    }
    let end = first + strips * STRIP;
    dst.par_chunks_exact_mut(ow * oc)
        .enumerate()
        .for_each(|(i, row)| {
            let (pixels, tail) = row.split_at_mut(end * oc);
            let (prefix, middle) = pixels.split_at_mut(first * oc);
            let start = i * ow;
            // SAFETY: workers own complete, disjoint rows. The strip
            // range above keeps every horizontal tap in bounds.
            unsafe {
                depthwise(c, x, weights, bias, prefix, start);
                depth_strip::<K, SX, false, false>(c, x, weights, bias, middle, start + first);
                depthwise(c, x, weights, bias, tail, start + end);
            }
        });
    true
}

// Adjacent depthwise windows share both weights and input columns. Keep one
// accumulator per output and visit taps in the original row-major FMA order.
// Caller checks tensor spans, exact square kernel, stride and horizontal range.
vectorized! {
    unsafe fn depth_strip<const K: usize, const SX: usize, const LEFT: bool, const RIGHT: bool>(
        c: Conv,
        x: &[f32],
        weights: &[f32],
        bias: &[f32],
        out: &mut [f32],
        start: usize,
    ) {
        let channels = c.input[3];
        let left = if LEFT { (K - SX) / 2 } else { 0 };
        let right = if RIGHT { (K - SX).div_ceil(2) } else { 0 };
        let row_bases: [_; K] = std::array::from_fn(|r| pixel(c, start, r, left));
        let span = (STRIP - 1) * SX + K - left - right;
        for (tile, dst) in out.chunks_exact_mut(STRIP * channels).enumerate() {
            let offset = tile * STRIP * SX * channels;
            for j in (0..channels).step_by(16) {
                let mask = ((1u32 << (channels - j).min(16)) - 1) as u16;
                // SAFETY: pixel rejects vertically padded rows. The loaded
                // span excludes both padded edges. Each window is within
                // one sample and one input row. Every masked
                // load and store touches exactly min(16, channels - j) lanes.
                unsafe {
                    let mut sums = [v::maskz_load(mask, bias.as_ptr().add(j)); STRIP];
                    for (r, &base) in row_bases.iter().enumerate() {
                        let Some(base) = base else { continue };
                        let input = x.as_ptr().add(base + offset + j);
                        let mut line = [v::zero(); (STRIP - 1) * 2 + 5];
                        for (i, v) in line[..span].iter_mut().enumerate() {
                            *v = v::maskz_load(mask, input.add(i * channels));
                        }
                        for s in 0..K {
                            let w = v::maskz_load(
                                mask,
                                weights.as_ptr().add((r * K + s) * channels + j),
                            );
                            for (p, sum) in sums.iter_mut().enumerate() {
                                let col = (p * SX + s).wrapping_sub(left);
                                if col < span {
                                    *sum = v::fmadd(line[col], w, *sum);
                                }
                            }
                        }
                    }
                    for (p, sum) in sums.into_iter().enumerate() {
                        v::mask_store(
                            dst.as_mut_ptr().add(p * channels + j),
                            mask,
                            finish(sum, c.activation),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn depth_strips_respect_asymmetric_padding_and_partial_channels() {
    if !v::enabled() {
        return;
    }
    for (width, channels, k, stride, pad, oh, ow) in [
        (8, 35, 5, [2, 2], [2, 1], 3, 4),
        (16, 24, 3, [2, 2], [1, 0], 3, 8),
        (24, 17, 5, [2, 2], [4, 1], 4, 12),
        // A noncanonical horizontal pad and a cropped output.
        (8, 33, 5, [1, 1], [1, 3], 3, 8),
        (12, 32, 3, [1, 1], [1, 1], 5, 8),
        // The last lane of the second strip reads the last input column.
        (20, 17, 5, [2, 2], [4, 5], 4, 11),
        // A wide left pad with a three-pixel right tail.
        (24, 31, 3, [2, 2], [0, 4], 2, 13),
        // The vertical stride differs from the horizontal stride.
        (17, 33, 3, [1, 2], [1, 1], 5, 9),
        (16, 8, 3, [2, 1], [1, 1], 3, 16),
        (20, 13, 5, [3, 1], [2, 2], 2, 20),
        (32, 8, 1, [1, 1], [0, 0], 5, 32),
        (13, 23, 1, [2, 1], [1, 1], 4, 15),
    ] {
        let c = Conv {
            input: [2, 5, width, channels],
            output: [2, oh, ow, channels],
            kernel: [k, k],
            stride,
            pad,
            groups: channels,
            activation: Activation::Identity,
        };
        let values = |length| {
            (0..length)
                .map(|i| (i % 101) as f32 * 0.015 - 0.72)
                .collect::<Vec<_>>()
        };
        let x = values(2 * 5 * width * channels);
        let weights = values(k * k * channels);
        let bias = values(channels);
        let mut y = vec![f32::NAN; 2 * oh * ow * channels];
        // SAFETY: all tensor spans are exact. SIMD was detected.
        unsafe { conv(c, &x, &weights, (&bias, None), &mut y) };
        for (i, &v) in y.iter().enumerate() {
            let (sample, row, col, ch) = (
                i / channels / ow / oh,
                i / channels / ow % oh,
                i / channels % ow,
                i % channels,
            );
            let mut reference = bias[ch];
            for dy in 0..k {
                for dx in 0..k {
                    let r = (row * stride[0] + dy).wrapping_sub(pad[0]);
                    let s = (col * stride[1] + dx).wrapping_sub(pad[1]);
                    if r < 5 && s < width {
                        let j = ((sample * 5 + r) * width + s) * channels + ch;
                        reference = x[j].mul_add(weights[(dy * k + dx) * channels + ch], reference);
                    }
                }
            }
            assert_eq!(v.to_bits(), reference.to_bits(), "{c:?} value {i}");
        }
    }
}

#[test]
fn depth_strips_match_individual_windows_and_preserve_padding() {
    if !v::enabled() {
        return;
    }
    let data = |len: usize, seed: usize| {
        (0..len)
            .map(|i| ((i * seed + i / 11) % 97) as f32 * 0.013 - 0.61)
            .collect::<Vec<_>>()
    };
    for (input, k, stride, pad, activation) in [
        ([1, 5, 6, 16], 3, 1, [1, 0], Activation::Identity),
        ([2, 2, 19, 24], 3, 1, [1, 1], Activation::Silu),
        ([4, 7, 37, 144], 3, 2, [1, 1], Activation::Silu),
        ([2, 5, 27, 128], 5, 1, [2, 2], Activation::Sigmoid),
        ([3, 8, 29, 40], 5, 2, [0, 0], Activation::Relu),
        ([8, 3, 15, 320], 3, 1, [1, 1], Activation::Identity),
        ([2, 3, 8, 33], 5, 1, [2, 2], Activation::Identity),
        // Whole-width strips. Include odd image heights, partial channel
        // vectors, asymmetric stride-two padding and vertical clipping.
        ([3, 6, 4, 17], 3, 1, [1, 1], Activation::Silu),
        ([2, 1, 4, 65], 5, 1, [4, 2], Activation::Identity),
        ([3, 6, 8, 24], 5, 1, [2, 2], Activation::Sigmoid),
        ([2, 4, 8, 96], 3, 1, [1, 1], Activation::Identity),
        ([2, 8, 12, 31], 5, 1, [2, 2], Activation::Silu),
        ([1, 5, 32, 63], 3, 1, [1, 1], Activation::Identity),
        // Entirely padded rows, a map narrower than its kernel, and an
        // unsupported kernel must match the independent scalar path too.
        ([2, 1, 17, 49], 3, 1, [3, 1], Activation::Identity),
        ([4, 4, 4, 64], 5, 1, [2, 2], Activation::Identity),
        ([2, 6, 13, 64], 7, 1, [3, 3], Activation::Identity),
    ] {
        let [b, h, w, c] = input;
        let oh = (h + 2 * pad[0] - k) / stride + 1;
        let ow = (w + 2 * pad[1] - k) / stride + 1;
        let plan = Conv {
            input,
            output: [b, oh, ow, c],
            kernel: [k, k],
            stride: [stride; 2],
            pad,
            groups: c,
            activation,
        };
        let x = data(b * h * w * c, 5);
        let weights = data(k * k * c, 7);
        let bias = data(c, 11);
        let n = b * oh * ow * c;
        let mut actual = vec![f32::NAN; n + 2];
        let mut expected = vec![0.; n];
        // SAFETY: all slices have exact lengths, all workers support SIMD.
        unsafe {
            conv(plan, &x, &weights, (&bias, None), &mut actual[1..=n]);
            depthwise(plan, &x, &weights, &bias, &mut expected, 0);
        }
        assert!(actual[0].is_nan() && actual[n + 1].is_nan());
        for (i, (&a, e)) in actual[1..=n].iter().zip(expected).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "{plan:?} value {i}");
            if matches!(activation, Activation::Identity) {
                let (sample, y, u, j) = (i / c / ow / oh, i / c / ow % oh, i / c % ow, i % c);
                let mut reference = bias[j];
                for r in 0..k {
                    for s in 0..k {
                        let yy = (y * stride + r).wrapping_sub(pad[0]);
                        let xx = (u * stride + s).wrapping_sub(pad[1]);
                        if yy < h && xx < w {
                            reference = x[((sample * h + yy) * w + xx) * c + j]
                                .mul_add(weights[(r * k + s) * c + j], reference);
                        }
                    }
                }
                assert_eq!(a.to_bits(), reference.to_bits(), "{plan:?} value {i}");
            }
        }
    }
}

#[test]
fn depth_strips_skip_out_of_bounds_taps_even_for_infinite_weights() {
    if !v::enabled() {
        return;
    }
    let c = Conv {
        input: [2, 1, 16, 24],
        output: [2, 1, 16, 24],
        kernel: [3, 3],
        stride: [1, 1],
        pad: [1, 1],
        groups: 24,
        activation: Activation::Identity,
    };
    let mut weights = [f32::INFINITY; 9 * 24];
    weights[3 * 24..6 * 24].fill(-0.);
    let mut result = [f32::NAN; 2 * 16 * 24];
    // SAFETY: detected SIMD, all input and output lengths match.
    unsafe {
        conv(
            c,
            &[1.; 2 * 16 * 24],
            &weights,
            (&[-0.; 24], None),
            &mut result,
        )
    };
    assert!(result.iter().all(|v| v.to_bits() == (-0f32).to_bits()));
}

#[test]
fn narrow_strips_skip_horizontal_padding_instead_of_multiplying_it() {
    if !v::enabled() {
        return;
    }
    for width in [4, 8, 12] {
        let c = Conv {
            input: [2, 2, width, 17],
            output: [2, 2, width, 17],
            kernel: [5, 5],
            stride: [1, 1],
            pad: [2, 2],
            groups: 17,
            activation: Activation::Identity,
        };
        let mut weights = [-0.; 25 * 17];
        weights[10 * 17..11 * 17].fill(f32::INFINITY);
        let x = vec![1.; 4 * width * 17];
        let mut result = vec![f32::NAN; x.len()];
        // SAFETY: all input and output lengths match and SIMD was detected.
        unsafe { conv(c, &x, &weights, (&[-0.; 17], None), &mut result) };
        for (i, &v) in result.iter().enumerate() {
            let expected = if i / 17 % width < 2 {
                -0.
            } else {
                f32::INFINITY
            };
            assert_eq!(v.to_bits(), expected.to_bits());
        }
    }
}
