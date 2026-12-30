//! Exercise CUDA with physical plans independent of the ONNX importer.
#![cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]

use steelix::{
    Result, Tensor,
    backend::{Activation, Backend, Binary, Conv, Op, Plan, Reduction, Slot, Step},
    cpu::Cpu,
    cuda::Cuda,
};

fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 13 + seed * 7) % 53) as f32 - 26.) / 32.)
        .collect()
}

fn empty(size: usize) -> Slot {
    Slot {
        size,
        initial: None,
    }
}

fn compare(plan: &Plan) -> Result<()> {
    let mut cpu = Cpu { threads: 1 }.compile(plan)?;
    let mut cuda = Cuda.compile(plan)?;
    let outputs = || {
        plan.output_shapes
            .iter()
            .map(|s| Tensor::from_array((s.clone(), vec![f32::NAN; s.iter().product()])))
            .collect::<Result<Vec<_>>>()
    };
    let (mut reference, mut actual) = (outputs()?, outputs()?);
    for seed in [11, 23] {
        let input = data(plan.input_shape.iter().product(), seed);
        cpu.run(&input, &mut reference)?;
        cuda.run(&input, &mut actual)?;
        for (out, (a, b)) in actual.iter().zip(&reference).enumerate() {
            for (i, (&x, &y)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
                assert!(
                    (x - y).abs() <= 2e-5 * (1. + y.abs()),
                    "{:?} output {out}[{i}] CUDA {x}, CPU {y}",
                    plan.steps[0].op
                );
            }
        }
    }
    Ok(())
}

fn single_plan(op: Op, input: usize, constants: &[usize], len: usize) -> Plan {
    let mut slots = vec![empty(input)];
    slots.extend(constants.iter().enumerate().map(|(i, &size)| Slot {
        size,
        initial: Some(data(size, i)),
    }));
    let dst = slots.len();
    slots.push(empty(len));
    Plan {
        slots,
        input: 0,
        input_shape: vec![input],
        outputs: vec![dst],
        output_shapes: vec![vec![len]],
        steps: vec![Step {
            op,
            src: (0..dst).collect(),
            dst,
            len,
        }],
    }
}

fn single(op: Op, input: usize, constants: &[usize], len: usize) -> Result<()> {
    compare(&single_plan(op, input, constants, len))
}

#[test]
fn invalid_operands_are_reported_before_loading_the_driver() {
    let plan = single_plan(Op::QuantizationRange { len: 4 }, 3, &[], 2);
    let Err(error) = Cuda.compile(&plan) else {
        panic!("CUDA accepted a range larger than the input");
    };
    assert!(
        error.to_string().contains("invalid operands for step 0"),
        "{error}"
    );
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn quantization_range_matches_cpu_across_block_boundaries() -> Result<()> {
    for len in [3, 1024, 1025, 65_543] {
        single(Op::QuantizationRange { len }, len, &[], 2)?;
    }
    Ok(())
}

#[test]
#[ignore = "isolated CI run with CUDA_VISIBLE_DEVICES=-1"]
fn valid_plan_reports_unavailable_cuda() {
    // The hardware suite also runs ignored tests. Leave its GPU visible.
    if std::env::var("CUDA_VISIBLE_DEVICES").as_deref() != Ok("-1") {
        return;
    }
    let plan = single_plan(Op::Unary(Activation::Identity), 3, &[], 3);
    let Err(error) = Cuda.compile(&plan) else {
        panic!("CUDA unexpectedly compiled with all devices hidden");
    };
    let pinned_error = steelix::cuda::PinnedInput::new(1).err().unwrap();
    // Also cover the public builder, which opens the driver on a worker.
    let Err(session_error) = steelix::Session::builder()
        .with_backend(Cuda)
        .commit_from_file("tests/fixtures/linear.onnx")
    else {
        panic!("CUDA unexpectedly opened a session with all devices hidden");
    };
    for err in [error, session_error, pinned_error] {
        let detail = format!("{err:#}");
        assert!(
            detail.contains("CUDA driver not found")
                || detail.contains("could not initialize CUDA device 0"),
            "{detail}"
        );
    }
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn identity_and_captured_graph_can_move_between_threads() -> Result<()> {
    let mut plan = single_plan(Op::Unary(Activation::Identity), 3, &[], 3);
    for passthrough in [false, true] {
        if passthrough {
            // An input passed straight through has no graph to capture.
            plan.steps.clear();
            plan.outputs[0] = plan.input;
        }
        let mut program = Cuda.compile(&plan)?;
        let mut outputs = [Tensor::from_array(([3], vec![0.; 3]))?];
        program.run(&[1., 2., 3.], &mut outputs)?;
        assert_eq!(outputs[0].as_slice(), [1., 2., 3.]);
        std::thread::spawn(move || -> Result<()> {
            program.run(&[-4., 5., 6.], &mut outputs)?;
            assert_eq!(outputs[0].as_slice(), [-4., 5., 6.]);
            Ok(())
        })
        .join()
        .unwrap()?;
    }
    Ok(())
}

fn lookup(op: Op) -> Plan {
    let mut plan = single_plan(op, 2, &[4], 4);
    plan.slots[1].initial = Some(vec![11., 12., 21., 22.]);
    plan.steps[0].src = vec![1, 0];
    plan
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn gather_recovers_after_invalid_runtime_indices() -> Result<()> {
    let plan = lookup(Op::Gather {
        width: 2,
        inner: 2,
        indices: 2,
    });
    let mut program = Cuda.compile(&plan)?;
    let mut outputs = [Tensor::from_array(([4], vec![0.; 4]))?];
    for bad in [-3., 2., 0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = program.run(&[0., bad], &mut outputs).unwrap_err();
        assert!(
            error.to_string().contains("index out of bounds"),
            "{bad}: {error}"
        );
        program.run(&[-1., -2.], &mut outputs)?;
        assert_eq!(outputs[0].as_slice(), [21., 22., 11., 12.]);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn remap_checks_only_the_filled_prefix_of_a_partial_copy() -> Result<()> {
    let mut plan = lookup(Op::Remap { inner: 2 });
    // The slot holds four pairs, but only two were written.
    plan.slots.push(empty(8));
    plan.steps[0].src[0] = 3;
    plan.steps.insert(
        0,
        Step {
            op: Op::Copy {
                rows: 1,
                width: 4,
                from: 0,
                to: 0,
                src_pitch: 4,
                dst_pitch: 8,
            },
            src: vec![1],
            dst: 3,
            len: 8,
        },
    );
    let mut program = Cuda.compile(&plan)?;
    let mut outputs = [Tensor::from_array(([4], vec![0.; 4]))?];
    assert!(program.run(&[0., 2.], &mut outputs).is_err());
    program.run(&[-1., 1.], &mut outputs)?;
    assert_eq!(outputs[0].as_slice(), [0., 0., 21., 22.]);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn topk_handles_full_rows_nonfinite_values_and_ties() -> Result<()> {
    let values = [
        f32::NAN,
        -0.0,
        f32::NEG_INFINITY,
        0.0,
        3.0,
        f32::INFINITY,
        3.0,
        2.0,
        0.0,
    ];
    let order = [5., 4., 6., 7., 1., 3., 8., 0., 2.];
    for k in [1, 5, 8, 9] {
        let p = single_plan(Op::TopK { width: 9, k }, 9, &[], k);
        let mut exec = Cuda.compile(&p)?;
        let mut out = [Tensor::from_array(([k], vec![f32::NAN; k]))?];
        exec.run(&values, &mut out)?;
        assert_eq!(out[0].as_slice(), &order[..k]);
        exec.run(&[f32::NAN; 9], &mut out)?;
        for (i, &j) in out[0].as_slice().iter().enumerate() {
            assert_eq!(j, i as f32);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn topk_compacts_multiple_rows_and_preserves_cutoff_order() -> Result<()> {
    for (width, k) in [
        (131, 128),
        (509, 173),
        (513, 512),
        (1379, 127),
        (2197, 289),
        (65535, 300),
        (65536, 300),
    ] {
        let p = single_plan(Op::TopK { width, k }, 3 * width, &[], 3 * k);
        let mut exec = Cuda.compile(&p)?;
        let mut out = [Tensor::from_array(([3 * k], vec![f32::NAN; 3 * k]))?];
        for seed in [11usize, 23] {
            let mut input = data(width, seed);
            input.extend((0..width).map(|i| match (i + seed) % 7 {
                0 => f32::NAN,
                1 => f32::NEG_INFINITY,
                2 => -0.,
                3 => 0.,
                4 => f32::INFINITY,
                _ => -1.,
            }));
            // Carry the rank through the score bits into the index tie-breaker.
            input.extend((0..width).map(|_| -f32::from_bits(1)));
            exec.run(&input, &mut out)?;
            for (row, values) in input.chunks_exact(width).enumerate() {
                let score = |j: usize| values[j].max(f32::NEG_INFINITY);
                let mut expected: Vec<_> = (0..width).collect();
                expected.sort_by(|&a, &b| score(b).partial_cmp(&score(a)).unwrap());
                for (i, &column) in expected[..k].iter().enumerate() {
                    assert_eq!(
                        out[0].as_slice()[row * k + i],
                        column as f32,
                        "width {width}, k {k}, row {row}, rank {i}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn topk_merges_partial_runs_across_thread_strides() -> Result<()> {
    let width = 773;
    let mut values = data(width, 11);
    values[..3].copy_from_slice(&[f32::NAN, -0.0, f32::NEG_INFINITY]);
    values[256] = f32::INFINITY;
    values[512] = 0.0;
    values[768] = f32::INFINITY;

    // Stable ordering breaks ties by column, including the tie across rank 515.
    let score = |i: usize| values[i].max(f32::NEG_INFINITY);
    let mut order: Vec<_> = (0..width).collect();
    order.sort_by(|&a, &b| score(b).partial_cmp(&score(a)).unwrap());
    assert_eq!(score(order[514]), score(order[515]));
    for k in [515, width] {
        let mut p = single_plan(Op::TopK { width, k }, width, &[], k);
        p.slots.push(empty(k));
        p.steps.push(Step {
            op: Op::GatherElements {
                width,
                inner: 1,
                count: k,
            },
            src: vec![0, 1],
            dst: 2,
            len: k,
        });
        p.outputs.push(2);
        p.output_shapes.push(vec![k]);
        let mut out = [
            Tensor::from_array(([k], vec![f32::NAN; k]))?,
            Tensor::from_array(([k], vec![f32::NAN; k]))?,
        ];
        Cuda.compile(&p)?.run(&values, &mut out)?;
        for (i, &j) in order[..k].iter().enumerate() {
            assert_eq!(out[0].as_slice()[i], j as f32, "k={k}, rank {i}");
            assert_eq!(
                out[1].as_slice()[i].to_bits(),
                values[j].to_bits(),
                "k={k}, rank {i}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn grid_sample_single_pixel_and_invalid_points() -> Result<()> {
    for align_corners in [false, true] {
        let mut p = single_plan(
            Op::GridSample {
                image: [1, 1, 1],
                points: 4,
                align_corners,
            },
            1,
            &[8],
            4,
        );
        p.slots[1].initial = Some(vec![0., 0., 1., -1., f32::INFINITY, 0., 0., f32::NAN]);
        let mut out = [Tensor::from_array(([4], vec![f32::NAN; 4]))?];
        Cuda.compile(&p)?.run(&[8.], &mut out)?;
        assert_eq!(
            out[0].as_slice(),
            &[8., if align_corners { 8. } else { 2. }, 0., 0.]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn batched_products_and_padded_convolutions() -> Result<()> {
    for (batch, m, k, n) in [
        (2, 67, 13, 71),
        (3, 1, 17, 131),
        (2, 43, 9, 3),
        (2, 65, 48, 68),
        (3, 35, 256, 36),
        (2, 37, 24, 20),
        (3, 73, 264, 28),
        (1, 21, 136, 132),
        (3, 7, 67, 13),
        (2, 65, 1040, 68),
        (1, 21, 768, 44),
    ] {
        single(
            Op::MatMul { m, k, n },
            batch * m * k,
            &[batch * k * n],
            batch * m * n,
        )?;
    }
    for (ic, oc, groups, stride, w, activation) in [
        (17, 93, 1, 2, 8, Activation::Silu),
        (6, 15, 3, 2, 8, Activation::Relu),
        (7, 7, 7, 2, 8, Activation::HardSwish),
        (32, 16, 1, 2, 9, Activation::Identity),
        (12, 24, 1, 1, 11, Activation::Silu),
        (12, 12, 12, 1, 7, Activation::HardSwish),
        (20, 20, 20, 2, 9, Activation::Sigmoid),
    ] {
        let c = Conv {
            input: [2, 5, w, ic],
            output: [2, 7_usize.div_ceil(stride), w.div_ceil(stride), oc],
            kernel: [3, 3],
            stride: [stride, stride],
            pad: [2, 1],
            groups,
            activation,
        };
        single(
            Op::Conv(c),
            c.input.iter().product(),
            &[9 * (ic / groups) * oc, oc],
            c.output.iter().product(),
        )?;
    }
    let c = Conv {
        input: [2, 1, 3, 73],
        output: [2, 1, 3, 19],
        kernel: [1, 1],
        stride: [1, 1],
        pad: [0, 0],
        groups: 1,
        activation: Activation::Silu,
    };
    single(Op::Conv(c), 6 * 73, &[73 * 19, 19], 6 * 19)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn nonoverlapping_patches_and_long_pointwise_projections() -> Result<()> {
    for (h, kh, kw, ic, oc) in [
        (15_usize, 3, 4, 3, 40),
        // Flatten each patch row into 48 channels. The tile spans both batches.
        (12, 4, 16, 3, 68),
        (10, 2, 1, 16, 28),
        // The last patch row needs implicit bottom padding and must fall back.
        (11, 4, 4, 4, 36),
        (7, 1, 4, 4, 44),
        (3, 1, 1, 1040, 36),
        (7, 1, 1, 136, 20),
        (4, 1, 1, 1024, 64),
    ] {
        let c = Conv {
            input: [2, h, 7 * kw, ic],
            output: [2, h.div_ceil(kh), 7, oc],
            kernel: [kh, kw],
            stride: [kh, kw],
            pad: [0, 0],
            groups: 1,
            activation: Activation::Silu,
        };
        single(
            Op::Conv(c),
            c.input.iter().product(),
            &[kh * kw * ic * oc, oc],
            c.output.iter().product(),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn convolution_pipeline_crosses_batches_and_partial_tiles() -> Result<()> {
    // The first two grids cross a batch boundary inside a 64-pixel tile. The first
    // also needs one final vector beyond its first 64 output channels.
    for (input, output, stride, activation) in [
        ([3, 9, 7, 48], [3, 5, 7, 68], [2, 1], Activation::Identity),
        ([3, 5, 9, 16], [3, 5, 5, 24], [1, 2], Activation::Silu),
        // The RGB kernel reads a shared pixel between adjacent four-pixel tiles.
        ([3, 5, 24, 3], [3, 3, 12, 12], [2, 2], Activation::Silu),
        // The eight-channel path ends each image with a single valid row.
        ([3, 73, 75, 12], [3, 73, 75, 8], [1, 1], Activation::Silu),
    ] {
        let c = Conv {
            input,
            output,
            kernel: [3, 3],
            stride,
            pad: [1, 1],
            groups: 1,
            activation,
        };
        single(
            Op::Conv(c),
            input.iter().product(),
            &[9 * input[3] * output[3], output[3]],
            output.iter().product(),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn padded_taps_skip_nonfinite_weights() -> Result<()> {
    for (batch, width, ic, oc, groups) in
        [(2, 9, 12, 12, 12), (3, 23, 32, 28, 1), (2, 8193, 4, 8, 1)]
    {
        let c = Conv {
            input: [batch, 1, width, ic],
            output: [batch, 1, width, oc],
            kernel: [3, 3],
            stride: [1, 1],
            pad: [1, 1],
            groups,
            activation: Activation::Identity,
        };
        let row = 3 * (ic / groups) * oc;
        let mut plan = single_plan(
            Op::Conv(c),
            c.input.iter().product(),
            &[3 * row, oc],
            c.output.iter().product(),
        );
        // Both outer filter rows always address padding on a one-row image.
        let weights = plan.slots[1].initial.as_mut().unwrap();
        weights[..row].fill(f32::NAN);
        weights[2 * row..].fill(f32::INFINITY);
        compare(&plan)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn strided_reductions_and_uneven_rows() -> Result<()> {
    single(
        Op::Reduce {
            kind: Reduction::L2,
            width: 2,
            inner: 1,
        },
        2 * 517,
        &[],
        517,
    )?;
    for (width, inner) in [(63, 19), (225, 144), (320, 49)] {
        for kind in [Reduction::Sum, Reduction::Mean] {
            single(
                Op::Reduce { kind, width, inner },
                3 * inner * width,
                &[],
                3 * inner,
            )?;
        }
    }
    // The period of 53 in data() gives equal peaks in different warp lanes.
    let (width, inner, rows) = (97, 3, 15);
    let n = rows * width;
    for kind in [
        Reduction::Sum,
        Reduction::Mean,
        Reduction::Max,
        Reduction::ArgMax,
        Reduction::L2,
    ] {
        single(Op::Reduce { kind, width, inner }, n, &[], rows)?;
    }
    single(Op::GlobalAveragePool { spatial: width }, n, &[], rows)?;
    single(Op::Softmax { axis: width, inner }, n, &[], n)?;
    let epsilon = 1e-5;
    single(Op::RmsNorm { width, epsilon }, n, &[width], n)?;
    single(Op::LayerNorm { width, epsilon }, n, &[width, width], n)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn five_by_five_depthwise_convolutions_cover_the_right_edge() -> Result<()> {
    for stride in [[1, 1], [1, 2], [2, 1], [2, 2]] {
        let c = Conv {
            input: [3, 5, 9, 20],
            output: [
                3,
                5usize.div_ceil(stride[0]),
                9usize.div_ceil(stride[1]),
                20,
            ],
            kernel: [5, 5],
            stride,
            pad: [2, 2],
            groups: 20,
            activation: Activation::Silu,
        };
        single(
            Op::Conv(c),
            c.input.iter().product(),
            &[5 * 5 * 20, 20],
            c.output.iter().product(),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn image_edges_and_integer_scales() -> Result<()> {
    let input = [2, 3, 7, 5];
    let n = input.iter().product();
    for average in [false, true] {
        let op = Op::MaxPool {
            average,
            input,
            output: [2, 3, 4, 5],
            kernel: [3, 2],
            stride: [1, 2],
            pad: [1, 1],
        };
        single(op, n, &[], 2 * 3 * 4 * 5)?;
    }
    let output = [2, 1, 4, 5];
    single(
        Op::UpsampleAligned { input, output },
        n,
        &[],
        output.iter().product(),
    )?;
    let output = [2, 5, 7, 5];
    single(
        Op::Upsample { input, output },
        n,
        &[],
        output.iter().product(),
    )?;
    let labels = Op::UpsampleArgMax {
        input,
        output: [2, 5, 7, 1],
        align_corners: false,
    };
    single(labels, n, &[], 2 * 5 * 7)?;
    let output = [2, 6, 14, 5];
    single(Op::DepthTranspose { input, output }, n, &[5 * 16], n * 4)?;
    let scale = [2, 3];
    single(Op::Resize { input, scale }, n, &[], n * 6)?;
    for sources in [2, 3] {
        let op = Op::ResizeSum {
            output: [2, 6, 21, 5],
            scales: [scale, [1, 3], [2, 1]][..sources].to_vec(),
        };
        single(op, n, &[n * 2, n * 3][..sources - 1], n * 6)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn broadcast_and_partial_copies_reuse_input_storage() -> Result<()> {
    let select = Op::Where {
        shape: vec![2, 53, 3],
        strides: [vec![0, 1, 0], vec![3, 0, 1], vec![0, 0, 1]],
    };
    single(select, 53, &[6, 3], 2 * 53 * 3)?;
    let broadcast = Op::Binary {
        kind: Binary::Sub,
        shape: vec![2, 3, 7],
        a: vec![7, 0, 1],
        b: vec![0, 1, 0],
    };
    let transpose = Op::Permute {
        shape: vec![2, 7, 3],
        strides: vec![21, 1, 7],
    };
    // Write columns out of order. Both destinations reuse larger allocations.
    let copy = |from, to| Step {
        op: Op::Copy {
            rows: 14,
            width: 1,
            from,
            to,
            src_pitch: 3,
            dst_pitch: 2,
        },
        src: vec![0],
        dst: 2,
        len: 28,
    };
    compare(&Plan {
        slots: vec![
            empty(48),
            Slot {
                size: 3,
                initial: Some(data(3, 0)),
            },
            empty(42),
        ],
        input: 0,
        input_shape: vec![2, 7],
        outputs: vec![2, 0],
        output_shapes: vec![vec![14, 2], vec![2, 7, 3]],
        steps: vec![
            Step {
                op: broadcast,
                src: vec![0, 1],
                dst: 2,
                len: 42,
            },
            Step {
                op: transpose,
                src: vec![2],
                dst: 0,
                len: 42,
            },
            copy(0, 1),
            copy(2, 0),
        ],
    })
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn max_projection_keeps_each_samples_negative_peaks() -> Result<()> {
    for (batch, k, n) in [(2, 136, 2052), (4, 144, 2180), (3, 160, 2052)] {
        let mut p = single_plan(
            Op::MaxProjection { rows: 64, k, n },
            batch * 64 * k,
            &[k * n],
            batch * n,
        );
        let weights = p.slots[1].initial.as_mut().unwrap();
        weights.fill(0.);
        for col in 0..n {
            weights[col % k * n + col] = (1 + col / k) as f32;
        }
        let mut exec = Cuda.compile(&p)?;
        let mut out = [Tensor::from_array((
            [batch * n],
            vec![f32::NAN; batch * n],
        ))?];
        for seed in [11, 42] {
            let mut input = vec![-32768.; batch * 64 * k];
            for b in 0..batch {
                for d in 0..k {
                    let row = (5 * d + 13 * b + seed) % 64;
                    input[(b * 64 + row) * k + d] = -((b * k + d + seed) as f32);
                }
            }
            exec.run(&input, &mut out)?;
            for (i, &got) in out[0].as_slice().iter().enumerate() {
                let col = i % n;
                let peak = -((i / n * k + col % k + seed) as f32);
                assert_eq!(got, peak * (1 + col / k) as f32, "k={k}, i={i}");
            }
        }
    }
    Ok(())
}
