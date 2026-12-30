use super::matrix;
use crate::backend::{Op, Step};

mod convolution {
    use super::*;
    use crate::{
        Result, Tensor,
        backend::{Activation, Backend, Conv, Plan, Slot},
        cuda::{Cuda, KERNELS, abi, schedule},
    };

    fn plan(k: usize, n: usize, stride: usize, pad: usize) -> Plan {
        let input = [2, 13, 17, k];
        let dim = |size| (size + 2 * pad - 3) / stride + 1;
        let output = [2, dim(13), dim(17), n];
        let len = output.iter().product();
        let empty = |size| Slot {
            size,
            initial: None,
        };
        // Extending a filter row leaves the first n channels unchanged.
        let constant = |size| Slot {
            size,
            initial: Some(
                (0..size)
                    .map(|i| ((i / n * 37 + i % n * 13) % 97) as f32 / 83. - 0.6)
                    .collect(),
            ),
        };
        Plan {
            slots: vec![
                empty(input.iter().product()),
                constant(9 * k * n),
                constant(n),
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
                    stride: [stride; 2],
                    pad: [pad; 2],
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
    fn narrow_pipeline_covers_partial_tiles_and_preserves_other_dispatches() -> Result<()> {
        for (k, n, entry) in [
            (16, 20, "conv"),
            (16, 24, "conv_pipeline_narrow"),
            (32, 28, "conv_pipeline_narrow"),
            (48, 32, "conv_pipeline_narrow"),
            (16, 36, "conv_pipeline"),
            (32, 32, "conv_spatial_split"),
        ] {
            let (ops, _) = schedule::lower(&plan(k, n, 2, 1), &[])?;
            abi::verify(&[KERNELS], &ops)?;
            assert_eq!(ops[0].entry, entry);
            if entry == "conv_pipeline_narrow" {
                // Two images of 7 by 9 pixels cross a block boundary.
                assert_eq!((ops[0].blocks, ops[0].threads), (2, 128));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn split_convolution_preserves_sum_order_and_excludes_padding() -> Result<()> {
        let mut p = plan(96, 32, 1, 1);
        let Op::Conv(conv) = &mut p.steps[0].op else {
            unreachable!()
        };
        conv.activation = Activation::Identity;
        p.slots[2].initial.as_mut().unwrap().fill(0.);
        let weights = p.slots[1].initial.as_mut().unwrap();
        weights.fill(0.);
        // The warp combines channels 0 and 8 before adding channel 4.
        // A left-to-right sum would lose the 1 between the two large terms.
        for (k, value) in [(0, 33_554_432.), (4, 1.), (8, -33_554_432.)] {
            let start = (4 * 96 + k) * 32;
            weights[start..start + 32].fill(value);
        }
        weights[3 * 96 * 32 + 2] = f32::NAN;
        weights[5 * 96 * 32 + 31] = f32::NAN;
        let (ops, _) = schedule::lower(&p, &[])?;
        assert_eq!(ops[0].entry, "conv_spatial_split");
        let mut out = [Tensor::from_array((
            p.output_shapes[0].clone(),
            vec![0.; p.slots[3].size],
        ))?];
        Cuda.compile(&p)?
            .run(&vec![1.; p.slots[0].size], &mut out)?;
        for (i, &v) in out[0].as_slice().iter().enumerate() {
            let (x, c) = (i / 32 % 17, i % 32);
            if (c == 2 && x != 0) || (c == 31 && x != 16) {
                assert!(v.is_nan(), "x={x}, c={c}");
            } else {
                assert_eq!(v, 1., "x={x}, c={c}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn narrow_pipeline_matches_wide_channels_bit_for_bit() -> Result<()> {
        for (k, n, stride, pad) in [(16, 24, 1, 0), (32, 28, 2, 0), (48, 32, 2, 1)] {
            let input: Vec<_> = (0..2 * 13 * 17 * k)
                .map(|i| (i % 79) as f32 / 73. - 0.5)
                .collect();
            let run = |channels| -> Result<_> {
                let p = plan(k, channels, stride, pad);
                let shape = p.output_shapes[0].clone();
                let mut out = [Tensor::from_array((shape, vec![f32::NAN; p.steps[0].len]))?];
                Cuda.compile(&p)?.run(&input, &mut out)?;
                let [output] = out;
                Ok(output)
            };
            let narrow = run(n)?;
            let wide = run(36)?;
            let (rows, tail) = wide.as_slice().as_chunks::<36>();
            assert!(tail.is_empty());
            assert_eq!(narrow.as_slice().len(), rows.len() * n);
            for (a, b) in narrow.as_slice().chunks_exact(n).zip(rows) {
                for (x, y) in a.iter().zip(b) {
                    assert!(y.is_finite());
                    assert_eq!(x.to_bits(), y.to_bits());
                }
            }
        }
        Ok(())
    }
}

#[test]
fn short_products_tile_each_batch_separately() -> crate::Result<()> {
    let m = 35;
    for (k, n, processors, entry, blocks) in [
        // Three original blocks. Cross the quarter-wave and 128-term cutoffs.
        (112, 36, 12, "matmul_short", 18),
        (128, 36, 13, "matmul_short", 18),
        (128, 36, 12, "matmul_half_width", 6),
        (256, 36, 3, "matmul_half_width", 6),
        (256, 36, 2, "matmul_half_width", 6),
        (256, 36, 1, "matmul_pipeline", 3),
        (272, 36, 3, "matmul_square", 12),
        (384, 36, 2, "matmul_square", 12),
        (400, 36, 5, "matmul_pipeline", 3),
        (400, 36, 6, "matmul_square", 12),
        // At two waves a 96-column product saves a quarter of the work.
        (64, 96, 3, "matmul_half_width", 9),
        (64, 100, 3, "matmul_pipeline", 6),
    ] {
        let step = Step {
            op: Op::MatMul { m, k, n },
            src: vec![0, 1],
            dst: 2,
            len: 3 * m * n,
        };
        let launch = matrix::dense(&step, m as u32, k as u32, n as u32, None).unwrap();
        let (ops, scratch) = matrix::split(vec![launch], 3, processors);
        super::abi::verify(&[super::KERNELS], &ops)?;
        assert_eq!(
            (ops[0].entry, ops[0].blocks, ops[0].threads),
            (entry, blocks, 128),
            "k={k}, n={n}, processors={processors}"
        );
        assert_eq!(scratch, 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn half_width_preserves_batched_dot_products_bit_for_bit() -> crate::Result<()> {
    check_batched_product(16, 65, 256, 68)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn square_tiles_preserve_partial_groups_and_batched_edges() -> crate::Result<()> {
    check_batched_product(2, 65, 384, 388)
}

fn check_batched_product(batch: usize, m: usize, k: usize, n: usize) -> crate::Result<()> {
    use crate::{
        Tensor,
        backend::{Backend, Plan, Slot},
        cuda::Cuda,
    };

    // Both axes end in partial tiles. Each batch has a different right matrix.
    let len = batch * m * n;
    let values = |count: usize, seed: usize| -> Vec<f32> {
        (0..count)
            .map(|i| ((i * seed) % 103) as f32 / 89. - 0.5)
            .collect()
    };
    let mut input = values(batch * m * k, 19);
    let mut weights = values(batch * k * n, 37);
    // The final multiply-add rounds to -0. Adding the first group to
    // +0 must still produce +0, just as on the full-width path.
    input[..k - 1].fill(0.);
    input[k - 1] = -f32::MIN_POSITIVE;
    weights[(k - 1) * n] = f32::MIN_POSITIVE;
    if k > 257 {
        // The second group loses its unit term before adding the first
        // group. Accumulating one flat dot product would instead return 1.
        input[k..2 * k].fill(0.);
        input[k + 255..k + 258].fill(1.);
        weights[255 * n + 1] = 33_554_432.;
        weights[256 * n + 1] = -33_554_432.;
        weights[257 * n + 1] = 1.;
    }
    let plan = Plan {
        slots: vec![
            Slot {
                size: input.len(),
                initial: None,
            },
            Slot {
                size: batch * k * n,
                initial: Some(weights),
            },
            Slot {
                size: len,
                initial: None,
            },
        ],
        input: 0,
        input_shape: vec![batch, m, k],
        outputs: vec![2],
        output_shapes: vec![vec![batch, m, n]],
        steps: vec![Step {
            op: Op::MatMul { m, k, n },
            src: vec![0, 1],
            dst: 2,
            len,
        }],
    };
    let mut out = [Tensor::from_array(([batch, m, n], vec![f32::NAN; len]))?];
    Cuda.compile(&plan)?.run(&input, &mut out)?;
    let weights = plan.slots[1].initial.as_ref().unwrap();
    for (i, &actual) in out[0].as_slice().iter().enumerate() {
        let row = i / n;
        let base = row / m * k * n + i % n;
        let mut expected = 0.0f32;
        for start in (0..k).step_by(256) {
            expected += (start..(start + 256).min(k)).fold(0.0f32, |sum, j| {
                input[row * k + j].mul_add(weights[base + j * n], sum)
            });
        }
        assert_eq!(actual.to_bits(), expected.to_bits(), "element {i}");
    }
    Ok(())
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
mod attention {
    use super::*;
    use crate::{
        Result, Tensor,
        backend::{Backend, Plan, Slot},
        cuda::{Cuda, schedule},
    };

    // Both the final 16-query tile and the last group of four keys are partial.
    const B: usize = 64;
    const Q: usize = 129;
    const T: usize = 259;
    const LEN: usize = B * Q * 64;

    fn plan() -> Plan {
        let mut keys = vec![0.; B * T * 64];
        let mut values = vec![0.; B * T * 64];
        for b in 0..B {
            keys[(b + 1) * 64 * T - 1] = 1.;
            for c in 0..64 {
                values[((b + 1) * T - 1) * 64 + c] = (b + c + 1) as f32;
            }
        }
        let constant = |data: Vec<f32>| Slot {
            size: data.len(),
            initial: Some(data),
        };
        let empty = || Slot {
            size: LEN,
            initial: None,
        };
        Plan {
            slots: vec![empty(), constant(keys), constant(values), empty()],
            input: 0,
            input_shape: vec![B, Q, 64],
            outputs: vec![3],
            output_shapes: vec![vec![B, Q, 64]],
            steps: vec![Step {
                op: Op::Attention64 {
                    tokens: T,
                    queries: Q,
                    scale: 0.125,
                },
                src: vec![0, 1, 2],
                dst: 3,
                len: LEN,
            }],
        }
    }

    #[test]
    fn wide_tiles_require_enough_blocks() -> Result<()> {
        let p = plan();
        // 64 batches times 17 regular tiles reaches the four-wave threshold.
        for (processors, entry, tiles) in [(272, "attention64_wide", 9), (273, "attention64", 17)] {
            let (ops, _) = schedule::lower(&p, &[])?;
            let (ops, scratch) = matrix::split(ops, p.slots.len(), processors);
            assert_eq!(
                (ops[0].entry, ops[0].blocks, ops[0].threads),
                (entry, B as u32 * tiles, 256)
            );
            assert_eq!(scratch, 0);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn wide_tiles_include_the_last_key_and_query() -> Result<()> {
        let mut x = vec![0.; LEN];
        for (i, row) in x.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            row[63] = (i % 31) as f32 - 15.;
        }
        let mut out = [Tensor::from_array(([B, Q, 64], vec![f32::NAN; LEN]))?];
        Cuda.compile(&plan())?.run(&x, &mut out)?;
        for (i, row) in out[0].as_slice().as_chunks::<64>().0.iter().enumerate() {
            // Only the last key has a nonzero score and contributes a value.
            let weight = (0.125 * x[i * 64 + 63]).exp();
            let probability = weight / ((T - 1) as f32 + weight);
            for (c, &v) in row.iter().enumerate() {
                let expected = probability * (i / Q + c + 1) as f32;
                assert!(
                    (v - expected).abs() <= 2e-6 * (1. + expected),
                    "row {i}, channel {c}"
                );
            }
        }
        Ok(())
    }
}
