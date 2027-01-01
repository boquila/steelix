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

    fn padded_image() -> Plan {
        let [b, h, w, c] = [2, 13, 17, 12];
        let len = b * h * w * c;
        let row = w * c;
        let wide = row + c;
        let image = h * wide;
        let padded = image + wide;
        let frame = |src, signal, len, count| Step {
            op: Op::Frames {
                signal,
                frames: 1,
                len,
                hop: len,
                left: 0,
            },
            src: vec![src],
            dst: src + 1,
            len: count,
        };
        Plan {
            slots: [len, b * image, b * padded, len]
                .map(|size| Slot {
                    size,
                    initial: None,
                })
                .to_vec(),
            input: 0,
            input_shape: vec![b, h, w, c],
            outputs: vec![3],
            output_shapes: vec![vec![b, h, w, c]],
            steps: vec![
                frame(0, row, wide, b * image),
                frame(1, image, padded, b * padded),
                Step {
                    op: Op::MaxPool {
                        input: [b, h + 1, w + 1, c],
                        output: [b, h, w, c],
                        kernel: [2, 2],
                        stride: [1, 1],
                        pad: [0; 2],
                        average: false,
                    },
                    src: vec![2],
                    dst: 3,
                    len,
                },
            ],
        }
    }

    #[test]
    fn pool_requires_both_private_trailing_zero_pads() -> Result<()> {
        use crate::cuda::fuse;
        let plan = padded_image();
        let lower = || schedule::lower(&plan, &[]).map(|p| p.0);
        let counts = [1, 1, 1];
        let ops = fuse::fuse(&counts, lower()?);
        abi::verify(&[KERNELS], &ops)?;
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].entry, "pool_trailing");
        assert_eq!(ops[0].buffers, [0, 3]);
        for i in [0, 1] {
            let mut retained = counts;
            retained[i] += 1;
            assert_eq!(fuse::fuse(&retained, lower()?).len(), 3);
            let mut ops = lower()?;
            ops[i].params[5] = 1;
            assert_eq!(fuse::fuse(&counts, ops).len(), 3);
        }
        let mut ops = lower()?;
        ops[2].params[12] = 1;
        assert_eq!(fuse::fuse(&counts, ops).len(), 3);
        let mut ops = lower()?;
        let mut branch = lower()?.remove(0);
        branch.buffers[1] = 4;
        ops.insert(2, branch);
        let ops = fuse::fuse(&[1; 4], ops);
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[0].buffers, [0, 4]);
        assert_eq!(ops[1].entry, "pool_trailing");
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn trailing_pool_matches_padded_max_for_nan_and_zero() -> Result<()> {
        use crate::backend::ImportedPlan;
        let p = padded_image();
        let mut control = p.clone();
        control.outputs.push(2);
        control.output_shapes.push(vec![2, 14, 18, 12]);
        let tensor = |p: &Plan, i: usize| {
            Tensor::from_array((
                p.output_shapes[i].clone(),
                vec![0.; p.slots[p.outputs[i]].size],
            ))
        };
        let mut expected = [tensor(&control, 0)?, tensor(&control, 1)?];
        let mut actual = [tensor(&p, 0)?];
        let mut a = Cuda.compile_imported(ImportedPlan(control))?;
        let mut b = Cuda.compile_imported(ImportedPlan(p))?;
        for shift in [0, 5] {
            let x: Vec<_> = (0..expected[0].as_slice().len())
                .map(|i| [f32::NAN, -0., 0., -3., 2., f32::NEG_INFINITY, 1.][(i + shift) % 7])
                .collect();
            a.run(&x, &mut expected)?;
            b.run(&x, &mut actual)?;
            for (u, v) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
                assert_eq!(u.to_bits(), v.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn pool_preserves_an_independent_activated_branch() -> Result<()> {
        use crate::cuda::fuse;
        let make = || -> Result<_> {
            let mut ops = schedule::lower(&padded_image(), &[])?.0;
            let mut branch = schedule::lower(&activated_image(12, 12, 1), &[])?.0;
            branch[0].buffers = vec![0, 4, 5, 6];
            branch[1].buffers = vec![6, 7];
            ops.insert(2, branch.remove(0));
            ops.extend(branch);
            Ok(ops)
        };
        let ops = fuse::fuse(&[1; 5], make()?);
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[0].buffers, [0, 4, 5, 7]);
        assert_eq!(ops[0].params[14], 4);
        assert_eq!(ops[1].entry, "pool_trailing");
        let retained = fuse::fuse(&[1, 1, 2, 1, 1], make()?);
        assert_eq!(retained.len(), 3);
        assert_eq!(retained[2].entry, "activation");
        let mut overlap = make()?;
        overlap[4].buffers[1] = 3;
        assert_eq!(fuse::fuse(&[1; 5], overlap).len(), 3);
        Ok(())
    }

    fn activated_image(k: usize, n: usize, stride: usize) -> Plan {
        let mut p = plan(k, n, stride, 1);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        c.activation = Activation::Identity;
        let len = p.steps[0].len;
        p.slots.push(Slot {
            size: len,
            initial: None,
        });
        p.steps.push(Step {
            op: Op::Unary(Activation::Relu),
            src: vec![3],
            dst: 4,
            len,
        });
        p.outputs[0] = 4;
        p
    }

    #[test]
    fn image_activation_requires_a_private_complete_result() -> Result<()> {
        use crate::cuda::fuse;
        let p = activated_image(32, 32, 2);
        let lower = || schedule::lower(&p, &[]).map(|v| v.0);
        let ops = fuse::fuse(&[1, 1], lower()?);
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].params[14], 4);
        assert_eq!(ops[0].buffers, [0, 1, 2, 4]);
        assert_eq!(fuse::fuse(&[2, 1], lower()?).len(), 2);
        let mut v = lower()?;
        v[0].params[14] = 1;
        assert_eq!(fuse::fuse(&[1, 1], v).len(), 2);
        let mut v = lower()?;
        v[1].params[0] -= 1;
        assert_eq!(fuse::fuse(&[1, 1], v).len(), 2);
        let mut v = lower()?;
        v[1].buffers[1] = 0;
        assert_eq!(fuse::fuse(&[1, 1], v).len(), 2);
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn image_activation_matches_separate_readback_on_partial_tiles() -> Result<()> {
        use crate::backend::ImportedPlan;
        for (k, n, stride) in [(7, 13, 1), (32, 32, 2), (64, 64, 1), (48, 96, 1)] {
            let p = activated_image(k, n, stride);
            let shape = p.output_shapes[0].clone();
            let out = || Tensor::from_array((shape.clone(), vec![f32::NAN; p.slots[4].size]));
            let mut reference = p.clone();
            // Keep the same filter selection. Exposing the pre-activation
            // requires a separate ReLU launch.
            reference.outputs.push(3);
            reference.output_shapes.push(shape.clone());
            let mut expected = [out()?, out()?];
            let mut actual = [out()?];
            let mut a = Cuda.compile_imported(ImportedPlan(reference))?;
            let mut b = Cuda.compile_imported(ImportedPlan(p))?;
            for shift in [0, 39] {
                let x: Vec<_> = (0..2 * 13 * 17 * k)
                    .map(|i| ((i * 3 + shift) % 79) as f32 / 49. - 0.9)
                    .collect();
                a.run(&x, &mut expected)?;
                b.run(&x, &mut actual)?;
                for (&u, &v) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
                    assert!(u.is_finite());
                    assert_eq!(u.to_bits(), v.to_bits());
                }
            }
        }
        Ok(())
    }

    fn line(
        k: usize,
        n: usize,
        width: usize,
        stride: usize,
        post: Option<crate::backend::Map>,
    ) -> Plan {
        let mut p = plan(k, n, 1, 1);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        let h = if width == 3 { 1 } else { 3 };
        let input = [2, h, 71, k];
        let output = [2, h, 71usize.div_ceil(stride), n];
        c.input = input;
        c.output = output;
        c.kernel = [1, width];
        c.pad = [0, width / 2];
        c.stride = [1, stride];
        c.activation = Activation::Identity;
        p.input_shape = input.to_vec();
        p.output_shapes[0] = output.to_vec();
        p.slots[0].size = input.iter().product();
        p.slots[1].size = width * k * n;
        p.slots[1].initial.as_mut().unwrap().truncate(width * k * n);
        let len = output.iter().product();
        p.slots[3].size = len;
        p.steps[0].len = len;
        if let Some(kind) = post {
            p.slots.push(Slot {
                size: len,
                initial: None,
            });
            p.steps.push(Step {
                op: Op::Map(kind),
                src: vec![3],
                dst: 4,
                len,
            });
            p.outputs[0] = 4;
        }
        p
    }

    fn transpose_line(p: &mut Plan, valid: bool) {
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        if valid {
            // Fold independent rows into the batch and keep only full windows.
            let [b, rows, w, k] = c.input;
            c.input = [b * rows, 1, w, k];
            c.pad = [0; 2];
            c.output = [b * rows, 1, w + 1 - c.kernel[1], c.output[3]];
            p.slots[3].size = c.output.iter().product();
        }
        c.input.swap(1, 2);
        c.output.swap(1, 2);
        c.kernel.swap(0, 1);
        c.pad.swap(0, 1);
        c.stride.swap(0, 1);
        p.input_shape = c.input.to_vec();
        p.output_shapes[0] = c.output.to_vec();
        p.steps[0].len = p.slots[3].size;
    }

    #[test]
    fn column_dispatch_requires_one_contiguous_signal_per_image() -> Result<()> {
        for (taps, stride, expected) in [
            (3, 1, "conv_line"),
            (3, 2, "conv_line"),
            (3, 3, "conv_tiled"),
            (5, 1, "conv_tiled"), // Three columns per image.
        ] {
            let mut p = line(32, 68, taps, stride, None);
            let rows = schedule::lower(&p, &[])?.0;
            transpose_line(&mut p, false);
            let columns = schedule::lower(&p, &[])?.0;
            assert_eq!(columns[0].entry, expected);
            if expected == "conv_line" {
                assert_eq!(columns[0].params, rows[0].params);
                assert_eq!(columns[0].blocks, rows[0].blocks);
            }
        }
        let mut p = line(32, 36, 5, 1, None);
        transpose_line(&mut p, true);
        let ops = schedule::lower(&p, &[])?.0;
        assert_eq!(ops[0].entry, "conv_line");
        assert_eq!(ops[0].params, [402, 71, 32, 67, 36, 5, 1, 0, 0]);
        Ok(())
    }

    #[test]
    fn line_dispatch_checks_alignment_and_bounds() -> Result<()> {
        for (k, n, stride, expected) in [
            (16, 32, 1, "conv_line"),
            (48, 68, 2, "conv_line"),
            (24, 64, 1, "conv_tiled"),
            (48, 69, 2, "conv_tiled"),
            (16, 32, 3, "conv_tiled"),
        ] {
            let p = line(k, n, 3, stride, None);
            let ops = schedule::lower(&p, &[])?.0;
            abi::verify(&[KERNELS], &ops)?;
            assert_eq!(ops[0].entry, expected);
            if expected == "conv_line" {
                let tiles = (p.steps[0].len / n).div_ceil(64) * n.div_ceil(64);
                assert_eq!((ops[0].blocks, ops[0].threads), (tiles as u32, 128));
            }
        }
        Ok(())
    }

    #[test]
    fn line_gelu_requires_an_unactivated_private_result() -> Result<()> {
        use crate::{backend::Map, cuda::fuse};
        let mut p = line(32, 68, 5, 1, Some(Map::ErfGelu));
        let (_, counts) = fuse::consumers(&p);
        let fused = fuse::fuse(&counts, schedule::lower(&p, &[])?.0);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].entry, "conv_line");
        assert_eq!(fused[0].buffers, [0, 1, 2, 4]);
        assert_eq!(fused[0].params[8], schedule::ERF_GELU);
        abi::verify(&[KERNELS], &fused)?;
        assert_eq!(fuse::fuse(&[2, 1], schedule::lower(&p, &[])?.0).len(), 2);
        let mut alias = schedule::lower(&p, &[])?.0;
        alias[1].buffers[1] = 0;
        assert_eq!(fuse::fuse(&counts, alias).len(), 2);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        c.activation = Activation::Silu;
        assert_eq!(fuse::fuse(&counts, schedule::lower(&p, &[])?.0).len(), 2);
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn line_matches_conv_tiled_for_crossing_rows_and_padded_nonfinite_taps() -> Result<()> {
        use crate::backend::{ImportedPlan, Map};
        for (k, n, width, stride, post) in [
            (16, 32, 3, 1, None),
            (48, 68, 3, 2, None),
            (32, 36, 5, 1, None),
            (64, 64, 7, 2, None),
            (32, 68, 3, 1, Some(Map::ErfGelu)),
            (48, 36, 3, 2, Some(Map::TanhGelu)),
            (16, 32, 5, 1, Some(Map::Gelu)),
        ] {
            let run = |channels, column| -> Result<_> {
                let mut p = line(k, channels, width, stride, post);
                if column {
                    transpose_line(&mut p, width == 5);
                }
                let input: Vec<_> = (0..p.slots[0].size)
                    .map(|i| {
                        if i % k < 2 {
                            1.
                        } else {
                            (i % 79 + 1) as f32 / 73.
                        }
                    })
                    .collect();
                // Bias-first FMA loses 1 before cancellation. A per-tap partial
                // sum would instead return 1. Also preserve negative zero.
                let weights = p.slots[1].initial.as_mut().unwrap();
                for row in weights.chunks_exact_mut(channels) {
                    row[..4].fill(-0.);
                }
                let center = width / 2 * k * channels;
                weights[center] = 33_554_432.;
                weights[center + channels] = -33_554_432.;
                weights[2] = f32::NAN;
                weights[(width - 1) * k * channels + 3] = f32::INFINITY;
                p.slots[2].initial.as_mut().unwrap()[..2].copy_from_slice(&[1., -0.]);
                let shape = p.output_shapes[0].clone();
                let mut out = [Tensor::from_array((shape, vec![f32::NAN; p.steps[0].len]))?];
                Cuda.compile_imported(ImportedPlan(p))?
                    .run(&input, &mut out)?;
                let [output] = out;
                Ok(output)
            };
            let actual = run(n, false)?;
            if width == 3 {
                let column = run(n, true)?;
                for (x, y) in actual.as_slice().iter().zip(column.as_slice()) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
            } else if width == 5 && stride == 1 && post.is_none() {
                let column = run(n, true)?;
                let center = actual
                    .as_slice()
                    .chunks_exact(71 * n)
                    .flat_map(|row| &row[2 * n..69 * n]);
                assert_eq!(column.as_slice().len(), 6 * 67 * n);
                for (x, y) in center.zip(column.as_slice()) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
            }
            let reference = run(n + 1, false)?; // Extra channel forces conv_tiled.
            let rows = actual.as_slice().chunks_exact(n);
            for (i, (a, b)) in rows
                .zip(reference.as_slice().chunks_exact(n + 1))
                .enumerate()
            {
                let col = i % 71usize.div_ceil(stride) * stride;
                assert_eq!(a[0], 0.);
                assert_eq!(a[1].to_bits(), (-0.0f32).to_bits());
                assert_eq!(a[2].is_nan(), col >= width / 2);
                assert_eq!(a[3].is_finite(), col + width / 2 >= 71);
                for (x, y) in a.iter().zip(b) {
                    assert!(x.is_nan() && y.is_nan() || x.to_bits() == y.to_bits());
                }
            }
        }
        Ok(())
    }

    fn pointwise(k: usize, n: usize) -> Plan {
        let mut p = plan(k, n, 1, 1);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        c.kernel = [1, 1];
        c.pad = [0, 0];
        p.slots[1].size = k * n;
        p.slots[1].initial.as_mut().unwrap().truncate(k * n);
        p
    }

    fn planar_product(w: usize) -> Plan {
        let (batch, h, k, n) = (3, 31, 48, 84);
        let mut p = pointwise(k, n);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        c.input = [batch, h, w, k];
        c.output = [batch, h, w, n];
        p.input_shape = c.input.to_vec();
        let len = batch * h * w * n;
        p.slots[0].size = batch * h * w * k;
        p.slots[3].size = len;
        p.steps[0].len = len;
        p.slots.push(Slot {
            size: len,
            initial: None,
        });
        p.outputs[0] = 4;
        p.output_shapes[0] = vec![batch, n, h, w];
        p.steps.push(Step {
            op: Op::Permute {
                shape: p.output_shapes[0].clone(),
                strides: vec![h * w * n, 1, w * n, n],
            },
            src: vec![3],
            dst: 4,
            len,
        });
        p
    }

    #[test]
    fn only_a_private_aligned_product_can_write_the_transpose() -> Result<()> {
        use crate::cuda::fuse;

        for (w, retain, expected) in [(108, false, true), (107, false, false), (108, true, false)] {
            let mut p = planar_product(w);
            if retain {
                p.outputs.push(3);
                p.output_shapes.push(vec![3, 31, w, 84]);
            }
            // Leave unrelated work between producer and consumer.
            let len = p.slots[0].size;
            p.slots.push(Slot {
                size: len,
                initial: None,
            });
            p.steps.insert(
                1,
                Step {
                    op: Op::Unary(Activation::Sigmoid),
                    src: vec![0],
                    dst: 5,
                    len,
                },
            );
            let lower = || -> Result<_> {
                Ok(matrix::split(schedule::lower(&p, &[])?.0, p.slots.len(), 84).0)
            };
            let mut ops = lower()?;
            assert_eq!(ops[0].entry, "matmul_half_width");
            let uses = p.uses();
            fuse::transpose_products(&uses, &mut ops);
            abi::verify(&[KERNELS], &ops)?;
            assert_eq!(ops[1].buffers, [0, 5]);
            if expected {
                assert_eq!(ops.len(), 2);
                assert_eq!(ops[0].entry, "matmul_half_transpose");
                assert_eq!(ops[0].params, [3 * 31 * 108, 48, 84, 1, 31 * 108]);
                assert_eq!(ops[0].buffers, [0, 1, 2, 4]);
                for case in 0..4 {
                    let mut ops = lower()?;
                    match case {
                        0 => ops[0].blocks *= 2,
                        1 => ops[1].buffers[0] = 3,
                        2 => ops[2].buffers[1] = 0,
                        _ => ops[2].params[1] = 80,
                    }
                    fuse::transpose_products(&uses, &mut ops);
                    assert_eq!(ops.len(), 3);
                }
            } else {
                assert_eq!(ops.len(), 3);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn planar_product_matches_separate_transpose_bitwise() -> Result<()> {
        use crate::backend::ImportedPlan;

        // Odd sample count, partial channel and row tiles. Each 64-row
        // block that crosses a sample boundary must change output planes.
        let p = planar_product(108);
        let blank =
            || Tensor::from_array((p.output_shapes[0].clone(), vec![f32::NAN; p.slots[4].size]));
        let (mut expected, mut actual) = ([blank()?], [blank()?]);
        let mut input: Vec<_> = (0..p.slots[0].size)
            .map(|i| (i % 251) as f32 / 256. - 0.5)
            .collect();
        let mut separate = Cuda.compile(&p)?;
        let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
        for _ in 0..2 {
            separate.run(&input, &mut expected)?;
            fused.run(&input, &mut actual)?;
            for (a, b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
            input.reverse();
        }
        Ok(())
    }

    #[test]
    fn four_channel_tail_is_specific_to_pointwise_convolutions() -> Result<()> {
        for (k, n, entry) in [
            (4, 36, "conv"),
            (12, 32, "conv_tiled"),
            (28, 32, "matmul_pointwise"),
            (268, 68, "matmul_pointwise"),
            (268, 69, "conv_tiled"),
            (268, 28, "conv"),
            (264, 36, "matmul_narrow"),
            (272, 36, "matmul_pipeline"),
        ] {
            let p = pointwise(k, n);
            let (ops, _) = schedule::lower(&p, &[])?;
            abi::verify(&[KERNELS], &ops)?;
            assert_eq!(ops[0].entry, entry);
            if entry == "matmul_pointwise" {
                assert_eq!(
                    (ops[0].blocks, ops[0].threads),
                    (7 * (n as u32).div_ceil(64), 128)
                );
                assert!(matrix::dense(&p.steps[0], 442, k as u32, n as u32, None).is_none());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn pointwise_tail_matches_conv_tiled_bit_for_bit() -> Result<()> {
        for (k, n) in [(28, 32), (44, 36), (284, 68), (268, 64)] {
            let input: Vec<_> = (0..442 * k).map(|i| (i % 79) as f32 / 73. - 0.5).collect();
            let run = |channels| -> Result<_> {
                let p = pointwise(k, channels);
                let shape = p.output_shapes[0].clone();
                let mut out = [Tensor::from_array((shape, vec![f32::NAN; p.steps[0].len]))?];
                Cuda.compile(&p)?.run(&input, &mut out)?;
                let [output] = out;
                Ok(output)
            };
            // The extra column forces conv_tiled without changing any
            // input, filter or bias for the original channels.
            let actual = run(n)?;
            let reference = run(n + 1)?;
            for (a, b) in actual
                .as_slice()
                .chunks_exact(n)
                .zip(reference.as_slice().chunks_exact(n + 1))
            {
                for (x, y) in a.iter().zip(b) {
                    assert!(y.is_finite());
                    assert_eq!(x.to_bits(), y.to_bits());
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn pointwise_panel_masks_next_pixel_and_preserves_bias_order() -> Result<()> {
        const K: usize = 28;
        const N: usize = 32;
        let mut p = pointwise(K, N);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        c.activation = Activation::Identity;
        assert_eq!(schedule::lower(&p, &[])?.0[0].entry, "matmul_pointwise");
        let w = p.slots[1].initial.as_mut().unwrap();
        w.fill(-0.);
        w[0] = 33_554_432.;
        w[(K - 1) * N] = -33_554_432.;
        w[(K - 1) * N + 2] = 7.;
        let bias = p.slots[2].initial.as_mut().unwrap();
        bias.fill(-0.);
        bias[0] = 1.;
        let mut input = vec![1.; p.slots[0].size];
        for row in input.as_chunks_mut::<K>().0.iter_mut().skip(1).step_by(2) {
            row[..4].fill(f32::INFINITY);
        }
        let shape = p.output_shapes[0].clone();
        let mut out = [Tensor::from_array((shape, vec![f32::NAN; p.steps[0].len]))?];
        Cuda.compile(&p)?.run(&input, &mut out)?;
        for v in out[0].as_slice().as_chunks::<N>().0.iter().step_by(2) {
            assert_eq!(v[0].to_bits(), 0); // Bias added before the cancelling pair.
            assert_eq!(v[1].to_bits(), 0); // Padded terms add +0 to -0.
            assert_eq!(v[2], 7.); // Last real channel.
        }
        Ok(())
    }

    // Exercise both the two-pixel halo and a tail shorter than four pixels.
    fn large_filter(side: usize, h: usize, w: usize, n: usize) -> Plan {
        let (k, stride, pad, groups) = if side == 3 {
            (3, 2, 0, 1)
        } else if side == 6 {
            (3, 2, 2, 1)
        } else {
            (n, 1, 3, n)
        };
        let input = [2, h, w, k];
        let output = [2, h / stride, w / stride, n];
        let mut p = plan(k, n, 1, 1);
        p.input_shape = input.to_vec();
        p.output_shapes[0] = output.to_vec();
        p.slots[0].size = input.iter().product();
        let size = side * side * (k / groups) * n;
        p.slots[1] = Slot {
            size,
            initial: Some(
                (0..size)
                    .map(|i| ((i * 3 % 67) as f32 - 33.) / 128.)
                    .collect(),
            ),
        };
        p.slots[3].size = output.iter().product();
        p.steps[0].len = p.slots[3].size;
        p.steps[0].op = Op::Conv(Conv {
            input,
            output,
            kernel: [side; 2],
            stride: [stride; 2],
            pad: [pad; 2],
            groups,
            activation: Activation::Silu,
        });
        p
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn planar_rgb_mixed_padding_matches_scalar_at_both_halos() -> Result<()> {
        use crate::backend::ImportedPlan;
        const H: usize = 10;
        const W: usize = 24;
        let x: Vec<_> = (0..6 * H * W).map(|i| (i % 103 + 1) as f32 / 71.).collect();
        for (side, pad) in [(3, [1, 0]), (3, [0, 1]), (6, [2, 2])] {
            let run = |n| -> Result<_> {
                let mut p = large_filter(side, H, W, n);
                let Op::Conv(c) = &mut p.steps[0].op else {
                    unreachable!()
                };
                c.pad = pad;
                c.activation = Activation::Identity;
                // Keep the first eight channels identical when widening the control.
                let weights = p.slots[1].initial.as_mut().unwrap();
                for (i, row) in weights.chunks_exact_mut(n).enumerate() {
                    row.fill(i as f32 / 31. - 0.4);
                }
                weights[0] = f32::NAN;
                weights[(side * side * 3 - 1) * n + 1] = f32::INFINITY;
                p.slots.push(Slot {
                    size: x.len(),
                    initial: None,
                });
                p.steps[0].src[0] = 4;
                p.steps.insert(
                    0,
                    Step {
                        op: Op::Permute {
                            shape: std::mem::replace(&mut p.input_shape, vec![2, 3, H, W]),
                            strides: vec![3 * H * W, W, 1, H * W],
                        },
                        src: vec![0],
                        dst: 4,
                        len: x.len(),
                    },
                );
                let ops = schedule::lower(&p, &[])?.0;
                let rgb = if side == 3 { "conv_rgb" } else { "conv_rgb6" };
                assert_eq!(ops[1].entry, if n == 8 { rgb } else { "conv" });
                let mut out = [Tensor::from_array((
                    p.output_shapes[0].clone(),
                    vec![f32::NAN; p.slots[3].size],
                ))?];
                Cuda.compile_imported(ImportedPlan(p))?.run(&x, &mut out)?;
                let [result] = out;
                Ok(result)
            };
            let actual = run(8)?;
            let control = run(9)?; // The ninth channel forces scalar convolution.
            for (a, b) in actual
                .as_slice()
                .as_chunks::<8>()
                .0
                .iter()
                .zip(control.as_slice().as_chunks::<9>().0)
            {
                assert!(a[2].is_finite());
                for (&x, &y) in a.iter().zip(b) {
                    assert!(x.is_nan() && y.is_nan() || x.to_bits() == y.to_bits());
                }
            }
        }
        Ok(())
    }

    fn gray(side: usize, h: usize, w: usize, n: usize, pad: [usize; 2]) -> Plan {
        let mut p = plan(1, n, 2, pad[0]);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        c.input = [2, h, w, 1];
        let dim = |d, p| (d + 2 * p - side) / 2 + 1;
        c.output = [2, dim(h, pad[0]), dim(w, pad[1]), n];
        c.pad = pad;
        c.kernel = [side; 2];
        c.activation = Activation::Identity;
        p.input_shape = c.input.to_vec();
        p.output_shapes[0] = c.output.to_vec();
        p.slots[0].size = c.input.iter().product();
        p.slots[3].size = c.output.iter().product();
        p.steps[0].len = p.slots[3].size;
        let mut weights = vec![-0.; side * side * n];
        for (tap, row) in weights.chunks_exact_mut(n).enumerate() {
            for (j, v) in row[4..].iter_mut().enumerate() {
                *v = ((tap * 37 + j * 7) % 97) as f32 / 83. - 0.6;
            }
        }
        // The middle and next tap cancel on the first output row.
        let row = side / 2 * side;
        let center = row + side / 2;
        weights[center * n] = 33_554_432.;
        weights[(center + 1) * n] = -33_554_432.;
        weights[row * n + 2] = f32::NAN;
        weights[(row + side - 1) * n + 3] = f32::INFINITY;
        p.slots[1] = Slot {
            size: weights.len(),
            initial: Some(weights),
        };
        p.slots[2].initial.as_mut().unwrap()[..2].copy_from_slice(&[1., -0.]);
        p
    }

    #[test]
    fn gray7_dispatch_covers_partial_strips_and_checks_channels() -> Result<()> {
        for (h, w, n, blocks) in [
            (1, 253, 4, 0),  // 1016 outputs, keep the scalar kernel.
            (1, 255, 4, 1),  // Exactly 1024 outputs.
            (19, 34, 20, 4), // 2 images, 10 rows, 5 strips, 5 channel vectors.
            (19, 34, 21, 0),
        ] {
            let p = gray(7, h, w, n, [3, 3]);
            let ops = schedule::lower(&p, &[])?.0;
            abi::verify(&[KERNELS], &ops)?;
            if blocks == 0 {
                assert_eq!(ops[0].entry, "conv");
            } else {
                assert_eq!(ops[0].entry, "conv_gray7");
                assert_eq!((ops[0].blocks, ops[0].threads), (blocks, 128));
            }
        }
        Ok(())
    }

    #[test]
    fn gray3_requires_a_large_output_and_complete_channel_vectors() -> Result<()> {
        for (h, n, entry) in [
            (125, 16, "conv"),
            (127, 16, "conv_gray3"), // Two 64x64 outputs of 16 channels.
            (127, 17, "conv"),
        ] {
            let p = gray(3, h, 127, n, [1, 1]);
            let ops = schedule::lower(&p, &[])?.0;
            abi::verify(&[KERNELS], &ops)?;
            assert_eq!(ops[0].entry, entry);
            if entry == "conv_gray3" {
                assert_eq!((ops[0].blocks, ops[0].threads), (64, 128));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn gray_strips_match_scalar_conv_at_all_borders_and_tails() -> Result<()> {
        use crate::backend::ImportedPlan;
        for (side, h, w, n, pad) in [
            (7, 1, 31, 32, [3, 3]),
            (7, 31, 1, 32, [3, 3]),
            (7, 17, 11, 12, [3, 3]),
            (7, 13, 14, 20, [3, 3]),
            (7, 19, 34, 28, [3, 3]),
            (3, 95, 113, 28, [1, 1]),
            (3, 109, 134, 20, [0, 0]),
            (3, 127, 99, 24, [0, 1]),
            (3, 85, 129, 28, [1, 0]),
        ] {
            let run = |channels| -> Result<_> {
                let p = gray(side, h, w, channels, pad);
                let expected = match (channels == n, side) {
                    (false, _) => "conv",
                    (true, 3) => "conv_gray3",
                    _ => "conv_gray7",
                };
                assert_eq!(schedule::lower(&p, &[])?.0[0].entry, expected);
                let shape = p.output_shapes[0].clone();
                let mut out = [Tensor::from_array((shape, vec![0.; p.steps[0].len]))?];
                let x: Vec<_> = (0..2 * h * w)
                    .map(|i| {
                        if i < 2 * w {
                            1.
                        } else {
                            (i % 103 + 1) as f32 / 71.
                        }
                    })
                    .collect();
                Cuda.compile_imported(ImportedPlan(p))?.run(&x, &mut out)?;
                let [result] = out;
                Ok(result)
            };
            let actual = run(n)?;
            let control = run(n + 1)?;
            if w > 1 {
                assert_eq!(actual.as_slice()[0], 0.);
            }
            for (i, (a, b)) in actual
                .as_slice()
                .chunks_exact(n)
                .zip(control.as_slice().chunks_exact(n + 1))
                .enumerate()
            {
                let origin = i % actual.shape()[2] * 2;
                assert_eq!(a[1].to_bits(), (-0.0f32).to_bits());
                assert_eq!(a[2].is_nan(), origin >= pad[1]);
                assert_eq!(a[3].is_infinite(), origin + side - 1 < w + pad[1]);
                for (&x, &y) in a.iter().zip(b) {
                    assert!(x.is_nan() && y.is_nan() || x.to_bits() == y.to_bits());
                }
            }
        }
        Ok(())
    }

    fn rgb7(h: usize, w: usize, n: usize, planar: bool) -> Plan {
        let mut p = large_filter(7, h, w, n);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        c.groups = 1;
        c.activation = Activation::Identity;
        c.input[3] = 3;
        p.input_shape = c.input.to_vec();
        let size = 2 * h * w * 3;
        p.slots[0].size = size;
        let mut weights = vec![0.; 147 * n];
        for (tap, row) in weights.chunks_exact_mut(n).enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = if j < 4 {
                    -0.
                } else {
                    ((tap * 37 + j * 7) % 97) as f32 / 83. - 0.6
                };
            }
        }
        // Bias-first cancellation, signed zero, and both clipped borders.
        weights[72 * n] = 33_554_432.;
        weights[73 * n] = -33_554_432.;
        weights[63 * n + 2] = f32::NAN;
        weights[81 * n + 3] = f32::INFINITY;
        p.slots[1] = Slot {
            size: weights.len(),
            initial: Some(weights),
        };
        p.slots[2].initial.as_mut().unwrap()[..2].copy_from_slice(&[1., -0.]);
        if planar {
            p.slots.push(Slot {
                size,
                initial: None,
            });
            p.steps[0].src[0] = 4;
            p.steps.insert(
                0,
                Step {
                    op: Op::Permute {
                        shape: p.input_shape.clone(),
                        strides: vec![3 * h * w, w, 1, h * w],
                    },
                    src: vec![0],
                    dst: 4,
                    len: size,
                },
            );
            p.input_shape = vec![2, 3, h, w];
        }
        p
    }

    #[test]
    fn rgb7_requires_full_quartets_and_consumes_planar_input() -> Result<()> {
        for (w, n, entry) in [(20, 12, "conv_rgb7"), (19, 12, "conv"), (20, 13, "conv")] {
            let mut p = rgb7(11, w, n, true);
            let mut ops = schedule::lower(&p, &[])?.0;
            crate::cuda::fuse::planar_rgb(&mut p, &mut ops);
            abi::verify(&[KERNELS], &ops)?;
            assert_eq!(ops.last().unwrap().entry, entry);
            if entry == "conv_rgb7" {
                assert_eq!((ops.len(), p.input, ops[0].params[3]), (1, 4, 1));
                assert_eq!((ops[0].blocks, ops[0].threads), (3, 128));
            } else {
                assert_eq!(ops.len(), 2);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn rgb7_matches_scalar_conv_at_all_borders_in_both_layouts() -> Result<()> {
        use crate::backend::ImportedPlan;
        for (h, w, n) in [(1, 4, 4), (7, 8, 8), (11, 20, 12)] {
            for planar in [false, true] {
                let run = |channels| -> Result<_> {
                    let p = rgb7(h, w, channels, planar);
                    let shape = p.output_shapes[0].clone();
                    let mut out = [Tensor::from_array((shape, vec![0.; 2 * h * w * channels]))?];
                    let x: Vec<_> = (0..2 * h * w * 3)
                        .map(|i| {
                            let c = if planar { i / (h * w) % 3 } else { i % 3 };
                            if c < 2 {
                                1.
                            } else {
                                (i % 103 + 1) as f32 / 71.
                            }
                        })
                        .collect();
                    Cuda.compile_imported(ImportedPlan(p))?.run(&x, &mut out)?;
                    let [result] = out;
                    Ok(result)
                };
                let actual = run(n)?;
                let control = run(n + 1)?; // An extra channel forces scalar conv.
                for (i, (a, b)) in actual
                    .as_slice()
                    .chunks_exact(n)
                    .zip(control.as_slice().chunks_exact(n + 1))
                    .enumerate()
                {
                    assert_eq!(a[0], 0.);
                    assert_eq!(a[1].to_bits(), (-0.0f32).to_bits());
                    assert_eq!(a[2].is_nan(), i % w >= 3);
                    assert_eq!(a[3].is_infinite(), i % w + 3 < w);
                    for (&x, &y) in a.iter().zip(b) {
                        assert!(x.is_nan() && y.is_nan() || x.to_bits() == y.to_bits());
                    }
                }
            }
        }
        Ok(())
    }

    fn depthwise3(h: usize, w: usize, n: usize) -> Plan {
        let mut p = large_filter(7, h, w, n);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        c.kernel = [3; 2];
        c.pad = [1; 2];
        p.slots[1].size = 9 * n;
        p.slots[1].initial.as_mut().unwrap().truncate(9 * n);
        p
    }

    #[test]
    fn depthwise_tiles_require_enough_blocks_and_valid_halos() -> Result<()> {
        // Full patches need two blocks per processor and partial ones three.
        // Short images keep the horizontal path, including partial strips.
        for (h, w, c, units, entry, blocks) in [
            (24, 24, 192, 48, "conv_depthwise_box", 96),
            (24, 24, 192, 49, "conv_depthwise", 216),
            (59, 55, 192, 190, "conv_depthwise_box", 570),
            (59, 55, 192, 191, "conv_depthwise", 1239),
            (4, 933, 192, 175, "conv_depthwise4", 702),
            (4, 933, 192, 176, "conv_depthwise", 1401),
            (4, 933, 188, 60, "conv_depthwise", 1372),
        ] {
            let p = depthwise3(h, w, c);
            let ops = schedule::lower(&p, &[])?.0;
            let (ops, scratch) = matrix::split(ops, p.slots.len(), units);
            abi::verify(&[KERNELS], &ops)?;
            assert_eq!(scratch, 0);
            assert_eq!(
                (ops[0].entry, ops[0].blocks, ops[0].threads),
                (entry, blocks, 128)
            );
        }
        let p = depthwise3(59, 55, 192);
        let mut ops = schedule::lower(&p, &[])?.0;
        ops[0].params[11] = 0;
        let (ops, _) = matrix::split(ops, p.slots.len(), 190);
        assert_eq!(ops[0].entry, "conv_depthwise");
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn depthwise_tiles_match_scalar_at_borders_and_partial_rows() -> Result<()> {
        let run = |h, w, channels| -> Result<_> {
            let mut p = depthwise3(h, w, channels);
            let weights = p.slots[1].initial.as_mut().unwrap();
            for (tap, row) in weights.chunks_exact_mut(channels).enumerate() {
                row.fill((tap as f32 - 4.) / 31.);
            }
            weights[0] = f32::NAN;
            weights[8 * channels + 1] = f32::INFINITY;
            let x: Vec<_> = (0..p.slots[0].size)
                .map(|i| ((i / channels + i % channels) % 31) as f32 / 29.)
                .collect();
            let mut out = [Tensor::from_array((
                p.output_shapes[0].clone(),
                vec![0.; x.len()],
            ))?];
            Cuda.compile(&p)?.run(&x, &mut out)?;
            let [y] = out;
            Ok(y)
        };
        for (h, w, n) in [(4, 933, 188), (4, 933, 192), (59, 55, 192)] {
            let tiled = run(h, w, n)?;
            let scalar = run(h, w, n + 1)?; // An extra channel forces scalar convolution.
            for (a, b) in tiled
                .as_slice()
                .chunks_exact(n)
                .zip(scalar.as_slice().chunks_exact(n + 1))
            {
                for (u, v) in a.iter().zip(b) {
                    assert!(u.is_nan() && v.is_nan() || u.to_bits() == v.to_bits());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn large_filters_require_complete_vectors() -> Result<()> {
        for (side, w, n, entry) in [
            (3, 24, 12, "conv_rgb"),
            (3, 23, 12, "conv"),
            (6, 24, 12, "conv_rgb6"),
            (6, 23, 12, "conv"),
            (6, 24, 9, "conv"),
            (7, 17, 12, "conv_depthwise7"),
            (7, 17, 13, "conv"),
        ] {
            let p = large_filter(side, 11, w, n);
            let launches = schedule::lower(&p, &[])?.0;
            assert_eq!(launches[0].entry, entry);
            abi::verify(&[KERNELS], &launches)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn large_filters_match_cpu_at_both_padded_borders() -> Result<()> {
        use crate::cpu::Cpu;
        for (side, h, w, n) in [
            (3, 11, 24, 12),
            (3, 2, 8, 4),
            (6, 11, 24, 12),
            (6, 2, 8, 4),
            (7, 13, 17, 12),
            (7, 2, 3, 8),
        ] {
            let plan = large_filter(side, h, w, n);
            let mut cpu = Cpu { threads: 1 }.compile(&plan)?;
            let mut gpu = Cuda.compile(&plan)?;
            for shift in [0, 5] {
                let input: Vec<_> = (0..plan.slots[0].size)
                    .map(|i| ((i * 7 + shift) % 39) as f32 / 64.)
                    .collect();
                let output = || {
                    Tensor::from_array((plan.output_shapes[0].clone(), vec![0.; plan.steps[0].len]))
                };
                let mut expected = [output()?];
                let mut actual = [output()?];
                cpu.run(&input, &mut expected)?;
                gpu.run(&input, &mut actual)?;
                for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                    assert!((a - b).abs() < 2e-5, "{side}x{side} {a} differs from {b}");
                }
            }
        }
        Ok(())
    }

    fn square2(k: usize, n: usize, pad: usize) -> Plan {
        let mut p = plan(k, n, 1, 1);
        let Op::Conv(c) = &mut p.steps[0].op else {
            unreachable!()
        };
        // Padding can be entirely on the leading or trailing edges.
        c.pad = [pad; 2];
        c.kernel = [2; 2];
        p.slots[1].size = 4 * k * n;
        p.slots[1].initial.as_mut().unwrap().truncate(4 * k * n);
        p
    }

    #[test]
    fn four_tap_dispatch_requires_aligned_narrow_filters() -> Result<()> {
        for (k, n, expected) in [
            (16, 16, "conv_square2"),
            (48, 28, "conv_square2"),
            (32, 32, "conv_square2"),
            (24, 32, "conv_tiled"),
            (32, 36, "conv_tiled"),
            (16, 19, "conv"),
        ] {
            let ops = schedule::lower(&square2(k, n, 0), &[])?.0;
            abi::verify(&[KERNELS], &ops)?;
            assert_eq!(ops[0].entry, expected);
            if expected == "conv_square2" {
                assert_eq!((ops[0].blocks, ops[0].threads), (7, 128));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn strided_channels_preserve_tap_order_and_skip_nonfinite_padding() -> Result<()> {
        for (side, k, n, pad) in [
            (3, 8, 36, 1),
            (3, 24, 68, 0),
            (3, 40, 96, 1),
            (2, 16, 32, 0),
            (2, 48, 20, 1),
        ] {
            let run = |channels| -> Result<_> {
                let mut p = if side == 2 {
                    square2(k, channels, pad)
                } else {
                    plan(k, channels, 2, pad)
                };
                let Op::Conv(c) = &mut p.steps[0].op else {
                    unreachable!()
                };
                c.activation = Activation::Identity;
                let weights = p.slots[1].initial.as_mut().unwrap();
                for row in weights.chunks_exact_mut(channels) {
                    row[..2].fill(-0.);
                }
                let center = if side == 2 { pad * 3 } else { 4 };
                weights[center * k * channels] = 33_554_432.;
                weights[(center * k + 1) * channels] = -33_554_432.;
                weights[2] = f32::NAN;
                weights[(side * side - 1) * k * channels + 3] = f32::INFINITY;
                p.slots[2].initial.as_mut().unwrap()[..2].copy_from_slice(&[1., -0.]);
                let shape = p.output_shapes[0].clone();
                let mut out = [Tensor::from_array((shape, vec![f32::NAN; p.steps[0].len]))?];
                let x: Vec<_> = (0..p.slots[0].size)
                    .map(|i| {
                        if i % k < 2 {
                            1.
                        } else {
                            (i % 79 + 1) as f32 / 73.
                        }
                    })
                    .collect();
                Cuda.compile(&p)?.run(&x, &mut out)?;
                let [result] = out;
                Ok(result)
            };
            let actual = run(n)?;
            let control = run(n + 1)?; // Extra column selects conv or conv_tiled.
            for (a, b) in actual
                .as_slice()
                .chunks_exact(n)
                .zip(control.as_slice().chunks_exact(n + 1))
            {
                assert_eq!(a[0], 0.);
                assert_eq!(a[1].to_bits(), (-0.0f32).to_bits());
                for (&x, &y) in a.iter().zip(b) {
                    assert!(x.is_nan() && y.is_nan() || x.to_bits() == y.to_bits());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn narrow_pipeline_covers_partial_tiles_and_preserves_other_dispatches() -> Result<()> {
        for (k, n, entry) in [
            (8, 32, "conv_pipeline8"),
            (24, 68, "conv_pipeline8"),
            (24, 69, "conv_tiled"),
            (12, 36, "conv_tiled"),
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
        // Eight full-width blocks per processor, at most one 256-term group.
        (256, 448, 3, "matmul_pipeline", 21),
        (16, 452, 3, "matmul_one_group", 24),
        (256, 452, 3, "matmul_one_group", 24),
        (272, 452, 3, "matmul_pipeline", 24),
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
    // Equal grids on either side of the full-width cutoff.
    for (n, entry) in [(124, "matmul_pipeline"), (128, "matmul_one_group")] {
        let step = Step {
            op: Op::MatMul { m: 65, k: 64, n },
            src: vec![0, 1],
            dst: 2,
            len: 4 * 65 * n,
        };
        let product = matrix::dense(&step, 65, 64, n as u32, None).unwrap();
        let (ops, _) = matrix::split(vec![product], 3, 2);
        assert_eq!((ops[0].entry, ops[0].blocks), (entry, 16));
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
fn full_width_single_group_preserves_batched_edges_and_signed_zero() -> crate::Result<()> {
    // Both axes end in partial tiles. 1,344 blocks cover up to 168 processors.
    check_batched_product(48, 65, 16, 836)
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

    // The final 16-query tile is partial.
    const B: usize = 64;
    const Q: usize = 129;
    const LEN: usize = B * Q * 64;

    fn plan(tokens: usize) -> Plan {
        let mut keys = vec![0.; B * tokens * 64];
        let mut values = vec![0.; B * tokens * 64];
        for b in 0..B {
            keys[(b + 1) * 64 * tokens - 1] = 1.;
            for c in 0..64 {
                values[((b + 1) * tokens - 1) * 64 + c] = (b + c + 1) as f32;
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
                    tokens,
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
        for (tokens, threads) in [(256, 256), (257, 288), (288, 288), (289, 320), (320, 320)] {
            let p = plan(tokens);
            // 64 batches times 17 regular tiles reaches the four-wave threshold.
            for (processors, entry, tiles) in
                [(272, "attention64_wide", 9), (273, "attention64", 17)]
            {
                let (ops, _) = schedule::lower(&p, &[])?;
                let (ops, scratch) = matrix::split(ops, p.slots.len(), processors);
                assert_eq!(
                    (ops[0].entry, ops[0].blocks, ops[0].threads),
                    (entry, B as u32 * tiles, threads)
                );
                assert_eq!(scratch, 0);
            }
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
        for tokens in [257, 259, 320] {
            Cuda.compile(&plan(tokens))?.run(&x, &mut out)?;
            for (i, row) in out[0].as_slice().as_chunks::<64>().0.iter().enumerate() {
                // Only the last key has a nonzero score and contributes a value.
                let weight = (0.125 * x[i * 64 + 63]).exp();
                let probability = weight / ((tokens - 1) as f32 + weight);
                for (c, &v) in row.iter().enumerate() {
                    let expected = probability * (i / Q + c + 1) as f32;
                    assert!(
                        (v - expected).abs() <= 2e-6 * (1. + expected),
                        "tokens {tokens}, row {i}, channel {c}"
                    );
                }
            }
        }
        Ok(())
    }
}

#[test]
fn packed_projection_launch_uses_word_strides_and_optional_zero_points() -> crate::Result<()> {
    use super::{KERNELS, abi, schedule};
    use crate::backend::{Plan, Slot};
    let (k, n) = (37usize, 5usize);
    for (bits, block, shift, zero_points) in [(2, 16, 0, true), (4, 32, 2, false), (8, 64, 4, true)]
    {
        let groups = n * k.div_ceil(block);
        let sizes = [3 * k, groups * block * bits / 32, groups, groups, 3 * n];
        let p = Plan {
            slots: sizes
                .into_iter()
                .enumerate()
                .map(|(i, size)| Slot {
                    size,
                    initial: (1..=3).contains(&i).then(|| vec![0.; size]),
                })
                .collect(),
            input: 0,
            input_shape: vec![3, k],
            outputs: vec![4],
            output_shapes: vec![vec![3, n]],
            steps: vec![Step {
                op: Op::MatMulNBits {
                    k,
                    n,
                    bits,
                    block,
                    zero_points,
                },
                src: if zero_points {
                    vec![0, 1, 2, 3]
                } else {
                    vec![0, 1, 2]
                },
                dst: 4,
                len: 3 * n,
            }],
        };
        let (_, lookups) = p.direct_io()?;
        let (ops, _) = schedule::lower(&p, &lookups)?;
        abi::verify(&[KERNELS], &ops)?;
        let op = &ops[0];
        assert_eq!(op.entry, "matmul_nbits");
        assert_eq!((op.blocks, op.threads), (4, 128));
        assert_eq!(op.buffers, [0, 1, 2, if zero_points { 3 } else { 2 }, 4]);
        assert_eq!(
            op.params,
            [15, 37, 5, bits as u32, shift, u32::from(zero_points)]
        );
    }
    Ok(())
}

#[test]
fn shared_table_launches_check_dynamic_indices_and_cover_partial_panels() -> crate::Result<()> {
    use super::{KERNELS, abi, dynamic_indices, schedule};
    use crate::backend::{Plan, Slot, TableFormat};

    let (m, k, n) = (3, 5, 69usize);
    let plan = Plan {
        slots: [m, n.div_ceil(32) * k * 16, m * k, m * n]
            .into_iter()
            .enumerate()
            .map(|(i, size)| Slot {
                size,
                initial: (i == 1).then(|| vec![0.; size]),
            })
            .collect(),
        input: 0,
        input_shape: vec![m],
        outputs: vec![3],
        output_shapes: vec![vec![m, n]],
        steps: vec![
            Step {
                op: Op::PackedGather {
                    width: n,
                    inner: k,
                    format: TableFormat::Half { fp16: true },
                },
                src: vec![1, 0],
                dst: 2,
                len: m * k,
            },
            Step {
                op: Op::HalfProjection { k, n, fp16: true },
                src: vec![2, 1],
                dst: 3,
                len: m * n,
            },
        ],
    };
    let (_, checks) = plan.direct_io()?;
    let (ops, _) = schedule::lower(&plan, &checks)?;
    abi::verify(&[KERNELS], &ops)?;
    assert!(dynamic_indices(&plan, &ops));
    assert_eq!(ops[0].params, [15, 69, 5, 1]);
    assert_eq!(ops[1].params, [3, 5, 69, 1]);
    assert_eq!((ops[1].blocks, ops[1].threads), (2, 128));
    Ok(())
}

mod integer_products {
    use super::*;
    use crate::{
        Result, Tensor,
        backend::{Backend, Plan, Slot},
        cpu::Cpu,
        cuda::{Cuda, KERNELS, abi, schedule},
    };

    // Two batches with different right operands and independent zero points.
    // The packed projection shares one matrix and has a partial warp on both axes.
    const K: usize = 132;
    const N: usize = 35;
    fn plan() -> Plan {
        let empty = |size| Slot {
            size,
            initial: None,
        };
        let constant = |v: Vec<f32>| Slot {
            size: v.len(),
            initial: Some(v),
        };
        let weights = (0..2 * K * N).map(|i| (i * 53 % 251) as i32 - 125);
        let mut packed = vec![0u32; (K / 4 + 1) * N];
        for (i, w) in weights.clone().take(K * N).enumerate() {
            let (r, c) = (i / N, i % N);
            packed[r / 4 * N + c] |= (w as u8 as u32) << (8 * (r % 4));
            let total = &mut packed[K / 4 * N + c];
            *total = total.wrapping_add(w as u32);
        }
        let step = |op, src, dst| Step {
            op,
            src,
            dst,
            len: 6 * N,
        };
        Plan {
            slots: vec![
                empty(6 * K),
                constant(weights.map(|v| v as f32).collect()),
                constant(vec![7., 19., 239.]),
                constant((0..N).map(|c| (c % 5) as f32 - 2.).collect()),
                constant(packed.into_iter().map(f32::from_bits).collect()),
                constant(vec![203.]),
                empty(6 * N),
                empty(6 * N),
            ],
            input: 0,
            input_shape: vec![2, 3, K],
            outputs: vec![6, 7],
            output_shapes: vec![vec![2, 3, N]; 2],
            steps: vec![
                step(
                    Op::MatMulInteger {
                        m: 3,
                        k: K,
                        n: N,
                        row_zero: true,
                        column_zero: true,
                    },
                    vec![0, 1, 2, 3],
                    6,
                ),
                step(Op::PackedMatMulInteger { k: K, n: N }, vec![0, 4, 5], 7),
            ],
        }
    }

    #[test]
    fn integer_dispatch_preserves_row_and_column_extents() -> Result<()> {
        let p = plan();
        let (_, lookups) = p.direct_io()?;
        let (ops, _) = schedule::lower(&p, &lookups)?;
        abi::verify(&[KERNELS], &ops)?;
        assert_eq!(ops[0].entry, "matmul_integer");
        assert_eq!(ops[0].params, [210, 3, 132, 35, 3]);
        assert_eq!(ops[1].entry, "packed_matmul_integer");
        assert_eq!(ops[1].params, [6, 132, 35]);
        assert_eq!((ops[1].blocks, ops[1].threads), (3, 128));
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn integer_products_match_cpu_across_byte_and_warp_boundaries() -> Result<()> {
        let p = plan();
        let mut cpu = Cpu { threads: 1 }.compile(&p)?;
        let mut cuda = Cuda.compile(&p)?;
        let empty = || Tensor::from_array(([2, 3, N], vec![f32::NAN; 6 * N]));
        let mut expected = [empty()?, empty()?];
        let mut actual = [empty()?, empty()?];
        for seed in [3, 107] {
            let x: Vec<_> = (0..6 * K).map(|i| ((i * seed) % 256) as f32).collect();
            cpu.run(&x, &mut expected)?;
            cuda.run(&x, &mut actual)?;
            for (a, b) in actual.iter().zip(&expected) {
                assert_eq!(a.as_slice(), b.as_slice());
            }
        }
        Ok(())
    }
}

mod packed_indices {
    use super::{Op, Step};
    use crate::{
        Result, Tensor,
        backend::{Backend, Plan, Slot, TableFormat},
        cuda::{Cuda, KERNELS, abi, dynamic_indices, schedule},
    };

    fn plan() -> Plan {
        Plan {
            slots: vec![
                Slot {
                    size: 2,
                    initial: None,
                },
                Slot {
                    size: 3,
                    initial: Some((1..=3).map(|b| f32::from_le_bytes([b; 4])).collect()),
                },
                Slot {
                    size: 8,
                    initial: None,
                },
            ],
            input: 0,
            input_shape: vec![2],
            outputs: vec![2],
            output_shapes: vec![vec![2, 4]],
            steps: vec![Step {
                op: Op::PackedGather {
                    width: 3,
                    inner: 4,
                    format: TableFormat::Byte { signed: false },
                },
                src: vec![1, 0],
                dst: 2,
                len: 8,
            }],
        }
    }

    #[test]
    fn direct_packed_indices_and_table_bounds_are_checked() -> Result<()> {
        let mut p = plan();
        let checked = |p: &Plan| -> Result<bool> {
            let (_, checks) = p.direct_io()?;
            let (ops, _) = schedule::lower(p, &checks)?;
            abi::verify(&[KERNELS], &ops)?;
            Ok(dynamic_indices(p, &ops))
        };
        assert!(checked(&p)?);
        p.input = 1;
        p.input_shape = vec![3];
        p.slots[1].initial = None;
        p.slots[0].initial = Some(vec![-3., 2.]);
        assert!(!checked(&p)?);
        for bad in [0.5, f32::NAN, f32::INFINITY, -4., 3.] {
            p.slots[0].initial = Some(vec![0., bad]);
            assert!(p.direct_io().is_err());
        }
        p.slots[0].initial = Some(vec![0., 1.]);
        p.input_shape = vec![2];
        assert!(p.direct_io().is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn direct_packed_indices_recover_after_invalid_floats() -> Result<()> {
        let mut exec = Cuda.compile(&plan())?;
        let mut out = [Tensor::from_array(([2, 4], vec![0.; 8]))?];
        for bad in [0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -4., 3.] {
            let error = exec.run(&[0., bad], &mut out).unwrap_err();
            assert!(format!("{error:#}").contains("CUDA gather"), "{error:#}");
            exec.run(&[-1., -3.], &mut out)?;
            assert_eq!(out[0].as_slice(), [3., 3., 3., 3., 1., 1., 1., 1.]);
        }
        Ok(())
    }
}
