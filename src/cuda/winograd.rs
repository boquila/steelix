//! Precompute the sixteen filter planes of an F(2×2, 3×3) convolution.
use super::schedule::Launch;
use crate::backend::Plan;

// Bound the total size of transformed filters, including their original
// nine planes. At most 14 MiB of this is extra storage in a session.
const FILTER_BUDGET: usize = 32 * 1024 * 1024 / size_of::<f32>();

// The range check below limits the exponent spread of nonzero taps to
// 23 bits. FP64 can sum all nine FP32 terms exactly across both transforms.
// Round once when storing each scaled coefficient for the GPU.
fn transform([a, b, c]: [f64; 3]) -> [f64; 4] {
    [a, ((a + c) + b) * 0.5, ((a + c) - b) * 0.5, c]
}

fn expand(weights: &mut Vec<f32>, pairs: usize, k: u32) -> bool {
    // Two transforms amplify a tap by at most 2.25. Bound coefficients
    // below 1024/k so the nine-term inverse stays in range after scaling.
    // Taps >= 2^-80 have spacing >= 2^-103. Two halvings and the 2^-14
    // scale leave even a cancellation residue above the subnormal range.
    let min = f32::from_bits((127 - 80) << 23);
    let max = 448. / k as f32;
    for i in 0..pairs {
        let mut smallest = f32::INFINITY;
        let mut largest = 0.0f32;
        for tap in 0..9 {
            let v = weights[tap * pairs + i].abs();
            if v != 0. {
                if !(min..=max).contains(&v) {
                    return false;
                }
                smallest = smallest.min(v);
                largest = largest.max(v);
            }
        }
        // A small tap can disappear from both sums when storing FP32
        // coefficients. Check dynamic range independently per channel pair.
        if smallest <= largest * f32::EPSILON {
            return false;
        }
    }
    if weights.try_reserve_exact(7 * pairs).is_err() {
        return false;
    }

    // Read all nine taps of one channel pair before replacing them.
    // Each plane retains the original contiguous [input, output] order.
    weights.resize(16 * pairs, 0.);
    for i in 0..pairs {
        let rows: [[f64; 4]; 3] = std::array::from_fn(|r| {
            transform(std::array::from_fn(|c| {
                f64::from(weights[(r * 3 + c) * pairs + i])
            }))
        });
        for x in 0..4 {
            let column = transform([rows[0][x], rows[1][x], rows[2][x]]);
            for (y, value) in column.into_iter().enumerate() {
                weights[(y * 4 + x) * pairs + i] = (value / 16_384.) as f32;
            }
        }
    }
    true
}

// Only imported plans own their filters. Retained outputs count as uses.
pub(super) fn pack(uses: &[usize], plan: &mut Plan, launches: &mut [Launch]) {
    let mut remaining = FILTER_BUDGET;
    for op in launches {
        if !matches!(
            op.entry,
            "conv"
                | "conv_tiled"
                | "conv_pipeline"
                | "conv_pipeline_narrow"
                | "conv_fast3"
                | "conv_spatial_split"
        ) {
            continue;
        }
        let &[pixels, h, w, k, oh, ow, n, 3, 3, 1, 1, 1, 1, 1, kind] = op.params.as_slice() else {
            continue;
        };
        let pairs = k as usize * n as usize;
        let id = op.buffers[1];
        if h < 2
            || w < 2
            || (oh, ow) != (h, w)
            || !k.is_multiple_of(8)
            || !n.is_multiple_of(16)
            || pairs > remaining / 16
            || uses[id] != 1
            || plan.slots[op.buffers[2]]
                .initial
                .as_deref()
                .is_none_or(|bias| {
                    bias.iter()
                        .any(|v| !v.is_finite() || v.to_bits() == (-0.0f32).to_bits())
                })
        {
            continue;
        }
        let slot = &mut plan.slots[id];
        let Some(weights) = &mut slot.initial else {
            continue;
        };
        if slot.size != 9 * pairs || weights.len() != slot.size || !expand(weights, pairs, k) {
            continue;
        }
        slot.size = weights.len();
        remaining -= slot.size;
        let tiles = pixels / (h * w) * h.div_ceil(2) * w.div_ceil(2);
        let (entry, width) = if k.is_multiple_of(32)
            && n.is_multiple_of(64)
            && tiles.div_ceil(8) * (n / 64) >= 128
        {
            ("wino_wide", 64)
        } else if k.is_multiple_of(16) && n.is_multiple_of(32) {
            ("wino_fused", 32)
        } else {
            ("wino_short", 16)
        };
        op.entry = entry;
        op.blocks = tiles.div_ceil(8) * (n / width);
        op.threads = 4 * width;
        op.params.clear();
        op.params.extend([tiles, h, w, k, n, kind]);
    }
}

// A four-tile block needs twice as many input channels per step. It
// exposes more parallel work on short grids, but reloads the filters
// twice as often. Keep eight tiles when a large grid can amortize those
// loads over a longer reduction.
pub(super) fn tune(op: &mut Launch, processors: u32) {
    let &[tiles, _, _, k, n, _] = op.params.as_slice() else {
        return;
    };
    let width = match op.entry {
        "wino_fused" | "wino_wide"
            if k.is_multiple_of(32)
                && (k <= 32 || tiles.div_ceil(8) * (n / 32) <= 5 * processors) =>
        {
            op.entry = "wino_small";
            32
        }
        "wino_short" if k.is_multiple_of(16) && (k <= 32 || op.blocks <= 3 * processors) => {
            op.entry = "wino_small_short";
            16
        }
        _ => return,
    };
    op.blocks = tiles.div_ceil(4) * (n / width);
    op.threads = 4 * width;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result, Tensor,
        backend::{Activation, Backend, Conv, ImportedPlan, Op, Slot, Step},
        cpu::Cpu,
        cuda::{Cuda, schedule, storage},
    };

    const INPUT: [usize; 4] = [3, 5, 9, 48];
    const NARROW: [usize; 4] = [3, 7, 9, 24];

    fn data(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 43 % 193) as f32 - 96.) / 512.)
            .collect()
    }

    fn convolution(input: [usize; 4], channels: usize) -> Plan {
        let [batch, h, w, k] = input;
        let output = [batch, h, w, channels];
        let len = output.iter().product();
        let empty = |size| Slot {
            size,
            initial: None,
        };
        let constant = |size| Slot {
            size,
            initial: Some(data(size)),
        };
        Plan {
            slots: vec![
                empty(input.iter().product()),
                constant(9 * k * channels),
                constant(channels),
                empty(len),
            ],
            input: 0,
            input_shape: input.to_vec(),
            outputs: vec![3],
            output_shapes: vec![output.to_vec()],
            steps: vec![Step {
                op: Op::Conv(Conv {
                    input,
                    output,
                    kernel: [3, 3],
                    stride: [1, 1],
                    pad: [1, 1],
                    groups: 1,
                    activation: Activation::Silu,
                }),
                src: vec![0, 1, 2],
                dst: 3,
                len,
            }],
        }
    }

    #[test]
    fn strided_convolution_keeps_untransformed_taps() -> Result<()> {
        let mut p = convolution(INPUT, 64);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        c.stride = [2, 2];
        c.input = [3, 9, 17, 48];
        p.slots[0].size = c.input.iter().product();
        p.input_shape = c.input.to_vec();
        let mut p = storage::prepare(ImportedPlan(p))?;
        let (mut ops, _) = schedule::lower(&p, &[])?;
        let entry = ops[0].entry;
        pack(&p.uses(), &mut p, &mut ops);
        assert_eq!(ops[0].entry, entry);
        assert_eq!(p.slots[ops[0].buffers[1]].size, 9 * 48 * 64);
        Ok(())
    }

    #[test]
    fn filter_planes_are_row_major_and_tiles_cover_odd_edges() -> Result<()> {
        let mut p = convolution(INPUT, 64);
        let weights = p.slots[1].initial.as_mut().unwrap();
        weights.fill(0.);
        // A single tap at the top right distinguishes a transposed transform.
        let pairs = 48 * 64;
        weights[2 * pairs + 13] = 4.;
        let mut p = storage::prepare(ImportedPlan(p))?;
        let (mut ops, _) = schedule::lower(&p, &[])?;
        pack(&p.uses(), &mut p, &mut ops);
        assert_eq!(ops[0].entry, "wino_fused");
        assert_eq!(ops[0].params, [45, 5, 9, 48, 64, 1]);
        assert_eq!((ops[0].blocks, ops[0].threads), (12, 128));
        let slot = &p.slots[ops[0].buffers[1]];
        let weights = slot.initial.as_deref().unwrap();
        assert_eq!(slot.size, 16 * pairs);
        for (i, &v) in weights.iter().enumerate() {
            let plane = i / pairs;
            let expected = if i % pairs == 13 {
                [2., 1., 1., 0.][plane / 4] * [0., 1., 1., 2.][plane % 4]
            } else {
                0.
            };
            assert_eq!(v * 16_384., expected);
        }
        Ok(())
    }

    #[test]
    fn narrow_filter_launch_covers_a_partial_tile_group() -> Result<()> {
        let mut p = storage::prepare(ImportedPlan(convolution(NARROW, 16)))?;
        let (mut ops, _) = schedule::lower(&p, &[])?;
        pack(&p.uses(), &mut p, &mut ops);
        assert_eq!(ops[0].entry, "wino_short");
        assert_eq!(ops[0].params, [60, 7, 9, 24, 16, 1]);
        assert_eq!((ops[0].blocks, ops[0].threads), (8, 64));
        Ok(())
    }

    #[test]
    fn large_grid_can_share_input_tiles_between_more_filters() -> Result<()> {
        for (height, k, n, entry, width) in [
            (39, 96, 64, "wino_wide", 64),
            (5, 96, 64, "wino_fused", 32),
            (39, 48, 64, "wino_fused", 32),
            (39, 96, 96, "wino_fused", 32),
            (39, 16, 32, "wino_fused", 32),
        ] {
            let mut p = convolution([3, height, 35, k], n);
            let (mut ops, _) = schedule::lower(&p, &[])?;
            if n == 32 {
                assert_eq!(ops[0].entry, "conv_pipeline_narrow");
            }
            pack(&p.uses(), &mut p, &mut ops);
            assert_eq!(ops[0].entry, entry);
            let tiles = 3 * height.div_ceil(2) * 18;
            assert_eq!(ops[0].blocks as usize, tiles.div_ceil(8) * (n / width));
            assert_eq!(ops[0].threads as usize, 4 * width);
        }
        Ok(())
    }

    #[test]
    fn four_tile_launches_cover_tail_tiles_and_respect_grid_limits() -> Result<()> {
        for (shape, n, processors, entry, blocks, threads) in [
            ([3, 5, 5, 96], 32, 1, "wino_small", 7, 128),
            ([2, 5, 5, 48], 16, 1, "wino_small_short", 5, 64),
            ([3, 5, 9, 64], 32, 1, "wino_fused", 6, 128),
            ([3, 5, 9, 32], 32, 1, "wino_small", 12, 128),
            ([3, 5, 9, 48], 48, 6, "wino_small_short", 36, 64),
            ([3, 5, 9, 48], 48, 5, "wino_short", 18, 64),
            ([3, 37, 37, 96], 64, 55, "wino_small", 542, 128),
            ([3, 37, 37, 96], 64, 54, "wino_wide", 136, 256),
            ([3, 5, 5, 112], 32, 8, "wino_fused", 4, 128),
            ([2, 5, 5, 56], 16, 8, "wino_short", 3, 64),
        ] {
            let mut p = convolution(shape, n);
            let (mut ops, _) = schedule::lower(&p, &[])?;
            pack(&p.uses(), &mut p, &mut ops);
            let (ops, scratch) = crate::cuda::matrix::split(ops, p.slots.len(), processors);
            crate::cuda::abi::verify(&[crate::cuda::KERNELS], &ops)?;
            let op = &ops[0];
            assert_eq!((op.entry, op.blocks, op.threads), (entry, blocks, threads));
            assert_eq!(scratch, 0);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn four_tile_inverse_matches_eight_tiles_bit_for_bit() -> Result<()> {
        fn padded(rows: usize, width: usize, pitch: usize) -> Vec<f32> {
            let mut out = vec![0.; rows * pitch];
            let source = data(rows * width);
            for (dst, src) in out.chunks_exact_mut(pitch).zip(source.chunks_exact(width)) {
                dst[..width].copy_from_slice(src);
            }
            out
        }

        // Each image has nine tiles. Blocks cross image boundaries, end
        // mid-group and reuse both shared stages on the third input panel.
        for (batch, k, n, extra) in [(3, 96, 32, 16), (2, 48, 16, 8)] {
            let run = |channels| -> Result<_> {
                let mut p = convolution([batch, 5, 5, channels], n);
                p.slots[1].initial = Some(padded(9, k * n, channels * n));
                let input = padded(batch * 25, k, channels);
                let target = ([batch, 5, 5, n], vec![f32::NAN; batch * 25 * n]);
                let mut out = [Tensor::from_array(target)?];
                Cuda.compile_imported(ImportedPlan(p))?
                    .run(&input, &mut out)?;
                let [output] = out;
                Ok(output)
            };
            // Zero channels force the original eight-tile kernel while
            // preserving the input terms of each convolution.
            let small = run(k)?;
            let large = run(k + extra)?;
            for (a, b) in small.as_slice().iter().zip(large.as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn filter_transform_preserves_cancellation_residue() {
        // In FP32 the outer taps sum to the negated center tap after rounding.
        for (stride, plane) in [(1, 1), (3, 4)] {
            let mut weights = vec![0.; 9];
            weights[0] = 1.;
            weights[stride] = -(1. + 2. * f32::EPSILON);
            weights[2 * stride] = 1.5 * f32::EPSILON;
            assert!(expand(&mut weights, 1, 8));
            assert_eq!(weights[plane] * 16_384., -0.25 * f32::EPSILON);
        }
    }

    #[test]
    fn small_taps_must_survive_the_filter_transform() {
        let mut weights = vec![0.; 9 * 2];
        let tiny = 2.0_f32.powi(-30);
        weights[4 * 2] = tiny;
        weights[5 * 2] = 1.;
        let original = weights.clone();
        assert!(!expand(&mut weights, 2, 8));
        assert_eq!(weights, original);
        // Independent channel pairs can safely have different scales.
        weights[5 * 2] = 0.;
        weights[5 * 2 + 1] = 1.;
        assert!(expand(&mut weights, 2, 8));
    }

    #[test]
    fn unsafe_or_shared_filters_keep_the_original_launch() -> Result<()> {
        for (id, value) in [
            (1, f32::NAN),
            (1, f32::MAX),
            (1, f32::MIN_POSITIVE),
            (2, -0.),
            (0, 0.),
        ] {
            let mut p = convolution(INPUT, 64);
            if id == 0 {
                p.outputs.push(1);
                p.output_shapes.push(vec![3, 3, 48, 64]);
            } else {
                *p.slots[id].initial.as_mut().unwrap().last_mut().unwrap() = value;
            }
            let mut p = storage::prepare(ImportedPlan(p))?;
            let (mut ops, _) = schedule::lower(&p, &[])?;
            let entry = ops[0].entry;
            pack(&p.uses(), &mut p, &mut ops);
            assert_eq!(ops[0].entry, entry);
            assert_eq!(p.slots[ops[0].buffers[1]].size, 9 * 48 * 64);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn odd_sizes_and_partial_tiles_match_cpu() -> Result<()> {
        for (shape, channels) in [
            (INPUT, 64),
            (NARROW, 16),
            ([3, 5, 11, 32], 48),
            ([3, 39, 35, 96], 64),
            ([3, 39, 35, 64], 256),
            ([2, 27, 25, 32], 192),
        ] {
            let plan = convolution(shape, channels);
            let output = plan.output_shapes[0].clone();
            let len = output.iter().product();
            let mut cpu = Cpu { threads: 1 }.compile(&plan)?;
            let mut cuda = Cuda.compile_imported(ImportedPlan(plan))?;
            let mut expected = [Tensor::from_array((output.clone(), vec![0.; len]))?];
            let mut actual = [Tensor::from_array((output, vec![f32::NAN; len]))?];
            let input = data(shape.iter().product());
            cpu.run(&input, &mut expected)?;
            cuda.run(&input, &mut actual)?;
            for (&x, &y) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
                assert!(
                    (x - y).abs() <= 2e-5 * (1. + x.abs()),
                    "{shape:?} to {channels} channels, CPU {x}, CUDA {y}"
                );
            }
        }
        Ok(())
    }
}
