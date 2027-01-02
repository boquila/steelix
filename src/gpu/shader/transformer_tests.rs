use crate::{backend::*, gpu::Wgpu, value::Tensor};

fn attention(tokens: usize, heads: usize, kv_heads: usize, width: usize) -> Op {
    Op::MultiHeadAttention {
        batch: 2,
        tokens,
        heads,
        kv_heads,
        width,
        scale: 0.0625,
    }
}

#[test]
fn activation_fusion_preserves_visible_and_shared_convolutions() {
    let c = Conv {
        input: [1, 1, 1, 1],
        output: [1, 1, 1, 1],
        kernel: [1, 1],
        stride: [1, 1],
        pad: [0, 0],
        groups: 1,
        activation: Activation::Identity,
    };
    let plan = Plan {
        input: 0,
        input_shape: vec![1],
        outputs: vec![4],
        output_shapes: vec![vec![1]],
        slots: vec![
            Slot {
                size: 1,
                initial: None
            };
            5
        ],
        steps: vec![
            Step {
                op: Op::Conv(c),
                src: vec![0, 1, 2],
                dst: 3,
                len: 1,
            },
            Step {
                op: Op::Unary(Activation::Relu),
                src: vec![3],
                dst: 4,
                len: 1,
            },
        ],
    };
    let mut single = plan.clone();
    super::super::fuse_stores(&mut single);
    assert_eq!(single.steps.len(), 1);
    assert_eq!(single.steps[0].dst, 4);
    assert!(matches!(
        single.steps[0].op,
        Op::Conv(Conv {
            activation: Activation::Relu,
            ..
        })
    ));
    let mut visible = plan.clone();
    visible.outputs.push(3);
    visible.output_shapes.push(vec![1]);
    super::super::fuse_stores(&mut visible);
    assert_eq!(visible.steps.len(), 2);
    let mut shared = plan;
    shared.slots.push(Slot {
        size: 1,
        initial: None,
    });
    shared.steps.push(Step {
        op: Op::Unary(Activation::Sigmoid),
        src: vec![3],
        dst: 5,
        len: 1,
    });
    super::super::fuse_stores(&mut shared);
    assert_eq!(shared.steps.len(), 3);
}

#[test]
fn rotated_heads_do_not_consume_a_previous_scale() {
    // The two permutations have identical extents after a reshape. Once
    // the inner chain has been folded, it must keep its own scale.
    let (mut p, _) = rotary::head_plan(17, 0, false);
    p.steps[0].op = p.steps[1].op.clone();
    let mut second = p.steps.last().unwrap().clone();
    second.src[0] = second.dst;
    second.dst = p.slots.len();
    p.outputs[0] = second.dst;
    p.slots.push(p.slots[8].clone());
    p.steps.push(second);
    let rotated = super::super::heads::fuse(&mut p);
    assert_eq!(rotated.len(), 1);
    assert_eq!(rotated[0].0, 1);
    assert_eq!(p.steps.len(), 3);
    assert!(matches!(
        p.steps[2].op,
        Op::Binary {
            kind: Binary::Mul,
            ..
        }
    ));
}

#[test]
fn interleaved_attention_lifetimes_and_portable_shader() {
    use super::super::{Kernel, Schedule, heads};
    for (t, q) in [(157, 11), (201, 201)] {
        let mut p = crate::backend::attention::interleaved_plan(2, 3, t, q, -0.125);
        for id in [4, 6] {
            let mut observed = p.clone();
            observed.outputs.push(id);
            assert!(heads::fuse(&mut observed).is_empty());
            assert_eq!(observed.steps.len(), 5);
        }
        let schedule = Schedule::build(&mut p);
        assert_eq!(p.steps.len(), 3);
        assert_eq!(p.steps[2].src, [5, 2, 3]);
        p.reuse();
        let commands = schedule.lower(&p.steps, &mut p.slots);
        let cmd = commands.last().unwrap();
        assert!(matches!(
            cmd.kernel,
            Kernel::Head(
                _,
                heads::Transform::Attention(heads::AttentionLayout::Interleaved(3))
            )
        ));
        assert_eq!(cmd.src[2], commands[0].dst);
        assert_eq!(cmd.dst, p.outputs[0]);
        assert!(!cmd.src.contains(&cmd.dst));
        assert_ne!(cmd.src[0], cmd.src[2]);
        let (source, grid) = cmd.kernel.program();
        assert_eq!(grid, [(6 * q.div_ceil(8)) as u32, 1]);
        validate_staged(source);
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn interleaved_attention_matches_explicit_permutations_on_wgpu() -> crate::Result<()> {
    for (batch, heads, t, q) in [(2, 3, 157, 11), (2, 6, 201, 201)] {
        let p = crate::backend::attention::interleaved_plan(batch, heads, t, q, -0.125);
        // Keep both kernels on the same backend. Exposing the original
        // attention output forces the reference to retain both permutes.
        let mut visible = p.clone();
        visible.outputs.push(6);
        visible.output_shapes.push(vec![batch, heads, q, 64]);
        let mut explicit = Wgpu.compile_imported(ImportedPlan(visible))?;
        let mut fused = Wgpu.compile_imported(ImportedPlan(p))?;
        let out =
            |shape: [usize; 4]| Tensor::from_array((shape, vec![f32::NAN; batch * q * heads * 64]));
        let mut expected = [out([batch, q, heads, 64])?, out([batch, heads, q, 64])?];
        let mut actual = [out([batch, q, heads, 64])?];
        for seed in [29, 37] {
            let input: Vec<_> = (0..batch * t * heads * 64)
                .map(|i| ((i * seed + i / 7) % 137) as f32 * 0.003 - 0.18)
                .collect();
            explicit.run(&input, &mut expected)?;
            fused.run(&input, &mut actual)?;
            for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn split_heads_preserve_all_three_inputs_after_storage_reuse() {
    use super::super::{Kernel, Schedule, heads::Transform};
    use wgpu::naga::{front::wgsl, valid};
    for (batch, heads, t) in [(1, 2, 128), (2, 3, 147), (3, 2, 320)] {
        let mut p = crate::backend::attention::split_plan(batch, heads, t);
        let schedule = Schedule::build(&mut p);
        p.reuse();
        let commands = schedule.lower(&p.steps, &mut p.slots);
        let [pack, mix] = commands.as_slice() else {
            panic!("expected two dispatches")
        };
        assert!(matches!(
            pack.kernel,
            Kernel::Head(_, Transform::SplitKeys { .. })
        ));
        assert!(matches!(
            mix.kernel,
            Kernel::Head(
                _,
                Transform::Attention(super::super::heads::AttentionLayout::Qkv(_))
            )
        ));
        assert_eq!(mix.src[1], pack.dst);
        assert_eq!(mix.dst, p.outputs[0]);
        for cmd in &commands {
            assert!(!cmd.src.contains(&cmd.dst));
            let (source, grid) = cmd.kernel.generate();
            assert!(grid.iter().all(|n| (1..=65535).contains(n)));
            let module = wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
                .validate(&module)
                .unwrap();
        }
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn split_heads_match_explicit_scaling_on_wgpu() -> crate::Result<()> {
    for (batch, heads, t) in [(1, 2, 128), (2, 3, 147), (3, 2, 320)] {
        let p = crate::backend::attention::split_plan(batch, heads, t);
        // Returning the untransposed attention result keeps the original steps.
        let mut visible = p.clone();
        visible.outputs.push(p.steps[9].dst);
        visible.output_shapes.push(vec![batch, heads, t, 64]);
        let make =
            |shape: Vec<usize>| Tensor::from_array((shape, vec![f32::NAN; batch * heads * t * 64]));
        let mut expected = [
            make(p.output_shapes[0].clone())?,
            make(vec![batch, heads, t, 64])?,
        ];
        let mut actual = [make(p.output_shapes[0].clone())?];
        let mut explicit = Wgpu.compile_imported(ImportedPlan(visible))?;
        let mut fused = Wgpu.compile_imported(ImportedPlan(p))?;
        for seed in [29, 37] {
            let input: Vec<_> = (0..batch * t * 3 * heads * 64)
                .map(|i| ((i * seed + i / 7) % 137) as f32 * 0.003 - 0.18)
                .collect();
            explicit.run(&input, &mut expected)?;
            fused.run(&input, &mut actual)?;
            for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn rotated_head_shaders_validate() {
    use super::super::{Kernel, heads, runs};
    use wgpu::naga::{front::wgsl, valid};
    for transpose in [false, true] {
        let (mut p, _) = rotary::head_plan(201, 320, transpose);
        let mut visible = p.clone();
        visible.outputs.push(5);
        assert!(heads::fuse(&mut visible).is_empty());
        assert_eq!(visible.steps.len(), p.steps.len());

        // Publishing the unscaled rotation permits only the input
        // permutation to be folded. Keep the transpose and scale.
        visible.outputs[1] = 6;
        let visible_heads = heads::fuse(&mut visible);
        assert_eq!(visible_heads.len(), 1);
        let heads::Transform::Permuted(short) = visible_heads[0].1 else {
            unreachable!()
        };
        assert_eq!(short.scale, None);
        assert!(!short.transpose);
        assert_eq!(visible.steps.len(), p.steps.len() - 1);
        assert_eq!(visible.steps[1].dst, 6);
        assert!(matches!(
            visible.steps.last().unwrap().op,
            Op::Binary {
                kind: Binary::Mul,
                ..
            }
        ));

        let rotated = heads::fuse(&mut p);
        assert_eq!(p.steps.len(), 2);
        let schedule = runs::schedule(&p);
        p.reuse();
        let commands = runs::lower(&p.steps, &mut p.slots, schedule, rotated);
        let Kernel::Head(step, heads::Transform::Permuted(layout)) = commands[1].kernel else {
            panic!("head fusion was lost during lowering")
        };
        assert_eq!(layout.transpose, transpose);
        assert_eq!(step.src[0], commands[0].dst);
        assert_eq!(step.dst, p.outputs[0]);
        let (source, grid) = commands[1].kernel.generate();
        assert_eq!(grid, [6 * 13, 1]);
        let module =
            wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn rotated_heads_on_wgpu() {
    for (p, x) in rotary::head_cases() {
        let shape = p.output_shapes[0].clone();
        let eval = |mut exec: Box<dyn Executable>| {
            let mut out = Tensor {
                typed: Default::default(),
                shape: shape.clone(),
                data: vec![f32::NAN; x.len()],
            };
            exec.run(&x, std::slice::from_mut(&mut out)).unwrap();
            out.data
        };
        let expected = eval(crate::cpu::Cpu { threads: 2 }.compile(&p).unwrap());
        let actual = eval(Wgpu.compile_imported(ImportedPlan(p)).unwrap());
        for (i, (a, b)) in actual.into_iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= 2e-5 * (1. + b.abs()),
                "index {i}: got {a}, expected {b}"
            );
        }
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn convolution_activation_paths_on_wgpu() {
    // Scalar, flat vector, four pixels, shared tile, pooled projection.
    for (m, ic, oc) in [
        (7, 4, 1),
        (24, 16, 24),
        (16384, 32, 32),
        (128, 128, 64),
        (1, 256, 32),
    ] {
        let mut c = Conv {
            input: [1, 1, m, ic],
            output: [1, 1, m, oc],
            kernel: [1, 1],
            pad: [0, 0],
            stride: [1, 1],
            groups: 1,
            activation: Activation::Identity,
        };
        let x: Vec<_> = (0..m * ic).map(|i| (i % 29) as f32 / 64. - 0.25).collect();
        let weights: Vec<_> = (0..ic * oc)
            .map(|i| (i % 13) as f32 / 32. - 0.1875)
            .collect();
        let bias: Vec<_> = (0..oc).map(|i| (i % 7) as f32 / 16. - 0.125).collect();
        let args = [&x[..], &weights[..], &bias[..]];
        for kind in [Activation::Relu, Activation::Sigmoid] {
            c.activation = kind;
            let op = Op::Conv(c);
            let mut expected = vec![0.; m * oc];
            crate::cpu::execute(&op, |i| args[i], &mut expected);
            check(op, &args, &expected);
        }
    }
}

#[test]
fn transformer_shaders_validate() {
    use wgpu::naga::{front::wgsl, valid};
    for (op, inputs, len) in [
        (
            Op::Reduce {
                kind: Reduction::Sum,
                width: 513,
                inner: 3,
            },
            1,
            6,
        ),
        (
            Op::Reduce {
                kind: Reduction::Sum,
                width: 513,
                inner: 136,
            },
            1,
            272,
        ),
        (
            Op::Reduce {
                kind: Reduction::Mean,
                width: 900,
                inner: 960,
            },
            1,
            1920,
        ),
        (
            Op::GridSample {
                image: [2, 2, 3],
                points: 4,
                align_corners: false,
            },
            2,
            16,
        ),
        (Op::GlobalAveragePool { spatial: 257 }, 1, 3),
        (Op::MatMul { m: 3, k: 385, n: 7 }, 2, 42),
        (
            Op::MaxProjection {
                rows: 64,
                k: 128,
                n: 68,
            },
            2,
            136,
        ),
        (Op::Map(Map::TanhGelu), 1, 18),
        (
            Op::BiasGelu {
                width: 384,
                kind: Map::Gelu,
            },
            2,
            804 * 384,
        ),
        (
            Op::BiasGelu {
                width: 384,
                kind: Map::ErfGelu,
            },
            2,
            804 * 384,
        ),
        (
            Op::BiasResidual {
                width: 384,
                scaled: false,
            },
            3,
            804 * 384,
        ),
        (
            Op::BiasResidual {
                width: 384,
                scaled: true,
            },
            4,
            804 * 384,
        ),
        (Op::CumSum { width: 3, inner: 2 }, 1, 18),
        (Op::Conv(narrow_case(64, 32, 3)), 3, 2 * 13 * 11 * 32),
        (Op::Conv(narrow_case(512, 16, 1)), 3, 2 * 13 * 11 * 16),
        (
            Op::RmsNorm {
                width: 768,
                epsilon: 1e-6,
            },
            2,
            768,
        ),
        (
            Op::RmsNorm {
                width: 7,
                epsilon: 1e-5,
            },
            2,
            7 * 65536,
        ),
        (
            Op::RotaryEmbedding {
                heads: 2,
                width: 6,
                positions: 3,
            },
            4,
            12,
        ),
        (
            Op::RotaryEmbedding {
                heads: 3,
                width: 256,
                positions: 2048,
            },
            4,
            768,
        ),
        (Op::Conv(depthwise_case(17, 3)), 3, 2 * 31 * 17 * 128),
        (Op::Conv(depthwise_case(24, 5)), 3, 2 * 31 * 24 * 128),
        (attention(64, 3, 1, 256), 4, 2 * 64 * 3 * 256),
        (attention(128, 3, 1, 256), 4, 2 * 128 * 3 * 256),
        (attention(129, 4, 2, 7), 4, 2 * 129 * 4 * 7),
        (attention(131, 2, 2, 516), 4, 2 * 131 * 2 * 516),
    ] {
        let (source, grid) = super::generate(&Step {
            op,
            src: (0..inputs).collect(),
            dst: inputs,
            len,
        });
        assert!(grid.iter().all(|d| (1..=65535).contains(d)));
        let module =
            wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
    }
}

// Use a single logical step to test the shader independently of importer
// rewrites. compile_imported also exercises the five-binding Vulkan layout.
fn evaluate(op: Op, inputs: &[&[f32]], len: usize) -> Tensor {
    let dst = inputs.len();
    let mut slots: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, x)| Slot {
            size: x.len(),
            initial: (i != 0).then(|| x.to_vec()),
        })
        .collect();
    slots.push(Slot {
        size: len,
        initial: None,
    });
    let plan = Plan {
        input: 0,
        input_shape: vec![inputs[0].len()],
        outputs: vec![dst],
        output_shapes: vec![vec![len]],
        slots,
        steps: vec![Step {
            op,
            src: (0..dst).collect(),
            dst,
            len,
        }],
    };
    let mut runner = Wgpu.compile_imported(ImportedPlan(plan)).unwrap();
    let mut out = [Tensor {
        typed: Default::default(),
        shape: vec![len],
        data: vec![0.; len],
    }];
    runner.run(inputs[0], &mut out).unwrap();
    let [result] = out;
    result
}

fn check(op: Op, inputs: &[&[f32]], expected: &[f32]) {
    let output = evaluate(op, inputs, expected.len());
    for (i, (&a, &b)) in output.as_slice().iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 2e-5 * (1. + b.abs()),
            "index {i}: got {a}, expected {b}"
        );
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn projection_upload_spans_two_pages_on_wgpu() {
    // At 1024 columns, row 2048 starts on the second 8 MiB upload page.
    let (k, n) = (2051, 1024);
    let mut weights = vec![0.; k * n];
    let mut expected = vec![0.; n];
    for row in [0, 2047, 2048, 2050] {
        for col in 0..n {
            let value = (row + col) as f32;
            weights[row * n + col] = value;
            expected[col] += value;
        }
    }
    check(
        Op::MatMul { m: 1, k, n },
        &[&vec![1.; k], &weights],
        &expected,
    );
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn projection_bias_and_skip_on_wgpu() {
    let values = |n: usize, seed: usize| {
        (0..n)
            .map(|i| (i * seed % 97) as f32 / 32. - 1.5)
            .collect::<Vec<_>>()
    };
    let x = values(96, 7);
    let bias = values(32, 11);
    let scale = values(32, 17);
    let skip = values(96, 23);
    let mut activated = vec![0.; 96];
    let mut residual = vec![0.; 96];
    for (i, &v) in x.iter().enumerate() {
        let y = v + bias[i % 32];
        activated[i] = 0.5 * y * (1. + libm::erff(y * std::f32::consts::FRAC_1_SQRT_2));
        residual[i] = y * scale[i % 32] + skip[i];
    }
    check(
        Op::BiasGelu {
            width: 32,
            kind: Map::Gelu,
        },
        &[&x, &bias],
        &activated,
    );
    check(
        Op::BiasResidual {
            width: 32,
            scaled: true,
        },
        &[&x, &bias, &skip, &scale],
        &residual,
    );
}

fn transform_case() -> Conv {
    Conv {
        input: [3, 6, 10, 48],
        output: [3, 6, 10, 64],
        activation: Activation::Relu,
        ..narrow_case(48, 64, 3)
    }
}

#[test]
fn transformed_filters_require_complete_private_tiles() {
    use crate::gpu::{Kernel, winograd};
    let c = transform_case();
    let kernel = Kernel::Winograd(c);
    assert_eq!(kernel.program().1, [2, 6]);
    assert_staged_projection(&kernel);
    // 15 tiles per image, two output groups. Cross both grid boundaries.
    for (batch, rows) in [(34, 64), (68, 64)] {
        let mut larger = c;
        larger.input[0] = batch;
        larger.output[0] = batch;
        let kernel = Kernel::Winograd(larger);
        assert_eq!(kernel.program().1, [2, rows]);
        assert_staged_projection(&kernel);
    }
    let len = c.output.iter().product();
    let w = 3 * 3 * 48 * 64;
    let input = c.input.iter().product();
    let p = Plan {
        input: 0,
        input_shape: c.input.to_vec(),
        outputs: vec![3],
        output_shapes: vec![c.output.to_vec()],
        steps: vec![Step {
            op: Op::Conv(c),
            src: vec![0, 1, 2],
            dst: 3,
            len,
        }],
        slots: vec![
            Slot {
                size: input,
                initial: None,
            },
            Slot {
                size: w,
                initial: Some(vec![0.25; w]),
            },
            Slot {
                size: 64,
                initial: Some(vec![0.; 64]),
            },
            Slot {
                size: len,
                initial: None,
            },
        ],
    };
    let pack = |p: &mut Plan| winograd::pack(p, &p.uses());
    for bias in [None, Some(vec![-0.; 64])] {
        let mut guarded = p.clone();
        guarded.slots[2].initial = bias;
        assert!(pack(&mut guarded).is_empty());
        let mut commands = [crate::gpu::Command::new(&guarded.steps[0])];
        crate::gpu::preserve_padding(&mut commands, &guarded.slots);
        assert!(matches!(commands[0].kernel, Kernel::SkipPadding(_)));
    }
    let mut regular = p.clone();
    assert_eq!(pack(&mut regular), [0]);
    assert_eq!(regular.slots[1].size, 16 * 48 * 64);
    for (h, width) in [(5, 10), (6, 9), (5, 9)] {
        let mut odd = p.clone();
        odd.steps[0].op = Op::Conv(Conv {
            input: [3, h, width, 48],
            output: [3, h, width, 64],
            ..c
        });
        odd.slots[0].size = 3 * h * width * 48;
        odd.steps[0].len = 3 * h * width * 64;
        odd.slots[3].size = odd.steps[0].len;
        odd.input_shape = vec![3, h, width, 48];
        odd.output_shapes[0] = vec![3, h, width, 64];
        assert_eq!(pack(&mut odd), [0]);
    }
    let mut visible = p.clone();
    visible.outputs.push(1);
    visible.output_shapes.push(vec![3, 3, 48, 64]);
    assert!(pack(&mut visible).is_empty());
    let mut shared = p.clone();
    shared.slots.push(Slot {
        size: len,
        initial: None,
    });
    shared.steps.push(Step {
        dst: 4,
        ..p.steps[0].clone()
    });
    assert!(pack(&mut shared).is_empty());
    let mut overflow = p.clone();
    overflow.slots[1].initial.as_mut().unwrap()[0] = f32::MAX;
    assert!(pack(&mut overflow).is_empty());
    assert_eq!(overflow.slots[1].initial.as_ref().unwrap()[0], f32::MAX);
    let mut tiny = p.clone();
    let weights = tiny.slots[1].initial.as_mut().unwrap();
    weights.fill(0.);
    // An input of 2^126 amplifies this normal center tap to 1 + 1/256.
    // Dividing the transformed tap by 16384 would erase the low bit.
    weights[4 * 48 * 64] = f32::MIN_POSITIVE * (1. + 1. / 256.);
    assert!(pack(&mut tiny).is_empty());
    let mut cancel = p.clone();
    let weights = cancel.slots[1].initial.as_mut().unwrap();
    weights.fill(0.);
    weights[0] = 65_536. * f32::MIN_POSITIVE;
    weights[48 * 64] = -weights[0] * (1. + 1. / 256.);
    assert!(pack(&mut cancel).is_empty());
    for (h, w, k, n) in [
        (2, 2, 48, 64),
        (1, 16, 48, 64),
        (16, 1, 48, 64),
        (6, 10, 40, 64),
        (6, 10, 48, 48),
    ] {
        let mut other = p.clone();
        let size = 9 * k * n;
        other.slots[1] = Slot {
            size,
            initial: Some(vec![1.; size]),
        };
        other.steps[0].op = Op::Conv(Conv {
            input: [3, h, w, k],
            output: [3, h, w, n],
            ..c
        });
        assert!(pack(&mut other).is_empty());
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn transformed_filters_handle_partial_groups_on_wgpu() {
    // The larger unaligned image exercises the 128-lane grid.
    for (h, w) in [(6, 10), (6, 9), (5, 10), (5, 9), (25, 26)] {
        check_transformed_filter(Conv {
            input: [3, h, w, 48],
            output: [3, h, w, 64],
            ..transform_case()
        });
    }
}

fn check_transformed_filter(c: Conv) {
    let [b, h, w, k] = c.input;
    let n = c.output[3];
    let x: Vec<_> = (0..b * h * w * k).map(|i| (i % 37) as f32 - 18.).collect();
    let weights: Vec<_> = (0..9 * k * n)
        .map(|i| ((i * 3 + i / 137) % 13) as f32 - 6.)
        .collect();
    let bias: Vec<_> = (0..n).map(|i| i as f32 - 26.).collect();
    let mut expected = Vec::with_capacity(b * h * w * n);
    // Exact integer products. Test all nine taps, including zeros outside
    // each image and partial 16-tile groups spanning sample boundaries.
    for sample in 0..b {
        for y in 0..h {
            for x0 in 0..w {
                for (col, &offset) in bias.iter().enumerate() {
                    let mut sum = offset;
                    for t in 0..9 {
                        let iy = (y + t / 3).wrapping_sub(1);
                        let ix = (x0 + t % 3).wrapping_sub(1);
                        if iy < h && ix < w {
                            let p = ((sample * h + iy) * w + ix) * k;
                            for d in 0..k {
                                sum += x[p + d] * weights[(t * k + d) * n + col];
                            }
                        }
                    }
                    expected.push(sum.max(0.));
                }
            }
        }
    }
    check(Op::Conv(c), &[&x, &weights, &bias], &expected);
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn transformed_filters_preserve_finite_large_and_signed_results_on_wgpu() {
    let c = Conv {
        activation: Activation::Identity,
        ..transform_case()
    };
    let [b, h, w, k] = c.input;
    let n = c.output[3];
    let mut x = vec![0.; b * h * w * k];
    let mut weights = vec![0.; 9 * k * n];
    let large = f32::from_bits(254 << 23);
    for p in [0, 1, w, w + 1] {
        x[p * k] = large;
    }
    weights[0] = 1.;
    weights[8 * k * n] = 1.;
    let bias = vec![0.; n];
    let mut expected = vec![0.; b * h * w * n];
    // Opposite corners of the filter cannot both hit the 2×2 input
    // block. The forward transform can nevertheless reach twice 2^127
    // if its products are not scaled.
    for p in [0, w + 1, w + 2, 2 * w + 1, 2 * w + 2] {
        expected[p * n] = large;
    }
    check(Op::Conv(c), &[&x, &weights, &bias], &expected);
    for (i, v) in x.iter_mut().enumerate() {
        *v = (i % 59) as f32 / 79. - 0.3;
    }
    for (i, v) in weights.iter_mut().enumerate() {
        *v = ((i + i / 101) % 43) as f32 / 211. - 0.1;
    }
    let op = Op::Conv(c);
    let inputs = [x.as_slice(), weights.as_slice(), bias.as_slice()];
    crate::cpu::execute(&op, |i| inputs[i], &mut expected);
    check(op, &inputs, &expected);
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn transformed_filter_crosses_an_upload_page_on_wgpu() {
    // The source is below 8 MiB. Its sixteen transformed coefficients
    // per channel pair cross the staging page in the last output panels.
    let (b, h, w, k, n) = (2, 5, 7, 320, 448);
    let c = Conv {
        input: [b, h, w, k],
        output: [b, h, w, n],
        activation: Activation::Identity,
        ..transform_case()
    };
    let x: Vec<_> = (0..b * h * w * k).map(|i| (i % 113) as f32 - 50.).collect();
    let mut weights = vec![0.; 9 * k * n];
    let bias: Vec<_> = (0..n).map(|j| (j % 7) as f32).collect();
    for j in 0..n {
        weights[(4 * k + j % k) * n + j] = 0.5;
    }
    let expected: Vec<_> = (0..b * h * w * n)
        .map(|i| {
            let j = i % n;
            x[i / n * k + j % k] * 0.5 + bias[j]
        })
        .collect();
    check(Op::Conv(c), &[&x, &weights, &bias], &expected);
}

fn narrow_case(ic: usize, oc: usize, k: usize) -> Conv {
    Conv {
        input: [2, 13, 11, ic],
        output: [2, 13, 11, oc],
        kernel: [k, k],
        stride: [1, 1],
        pad: [k / 2, k / 2],
        groups: 1,
        activation: Activation::Silu,
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn unaligned_convolution_does_not_accumulate_zero_after_the_final_channel() {
    let c = Conv {
        activation: Activation::Identity,
        ..narrow_case(65, 17, 1)
    };
    let x = vec![-0.; c.input.iter().product()];
    let out = evaluate(
        Op::Conv(c),
        &[&x, &[1.; 65 * 17], &[-0.; 17]],
        c.output.iter().product(),
    );
    assert!(
        out.as_slice()
            .iter()
            .all(|v| v.to_bits() == (-0.0f32).to_bits())
    );
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn narrow_convolutions_on_wgpu() {
    // Include all three possible vec4 tails of a 16-channel panel.
    for (ic, oc, k) in [
        (3, 24, 3),
        (3, 32, 5),
        (16, 16, 3),
        (20, 28, 3),
        (24, 24, 3),
        (28, 68, 3),
        // Odd output channels and incomplete row, input and weight tiles.
        (28, 19, 3),
        (16, 33, 3),
        (23, 30, 3),
        (69, 43, 1),
        (64, 32, 3),
        (256, 128, 1),
        (128, 256, 3),
        (192, 32, 1),
        (512, 16, 1),
        (512, 32, 1),
    ] {
        let mut c = narrow_case(ic, oc, k);
        if ic == 28 {
            c.stride = [2, 2];
            c.output = [2, 7, 6, oc];
        } else if oc >= 128 {
            // Cover both an image boundary inside a tile and a partial last tile.
            // The strided case bypasses the Winograd transform for 3×3 filters.
            let stride = if k == 3 { 2 } else { 1 };
            c.stride = [stride; 2];
            c.input = [2, 4 * stride + 1, 4 * stride + 1, ic];
            c.output = [2, 5, 5, oc];
        }
        let values = |n: usize, seed: usize| {
            (0..n)
                .map(|i| ((i * seed + i / 11) % 37) as f32 / 64. - 0.25)
                .collect::<Vec<_>>()
        };
        let x = values(c.input.iter().product(), 7);
        let weights = values(k * k * ic * oc, 13);
        let bias = values(oc, 19);
        let mut expected = vec![0.; c.output.iter().product()];
        let args = [&x[..], &weights[..], &bias[..]];
        let op = Op::Conv(c);
        crate::cpu::execute(&op, |i| args[i], &mut expected);
        check(op, &args, &expected);
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn padded_convolution_skips_infinite_taps_outside_the_image() {
    for ic in [20, 32] {
        let oc = 32;
        let c = Conv {
            activation: Activation::Sigmoid,
            ..narrow_case(ic, oc, 3)
        };
        let [b, h, w, _] = c.input;
        let x = vec![1.; b * h * w * ic];
        let mut weights = vec![0.; 9 * ic * oc];
        weights[..oc].fill(f32::INFINITY);
        let bias = vec![0.; oc];
        // The upper-left tap misses the image along two edges. Every
        // other pixel sees infinity before the sigmoid.
        let expected: Vec<_> = (0..b * h * w * oc)
            .map(|i| {
                let p = i / oc;
                if p.is_multiple_of(w) || (p / w).is_multiple_of(h) {
                    0.5
                } else {
                    1.
                }
            })
            .collect();
        check(Op::Conv(c), &[&x, &weights, &bias], &expected);
    }
}

fn tall_case() -> Conv {
    Conv {
        input: [2, 89, 89, 16],
        output: [2, 89, 89, 68],
        activation: Activation::Relu,
        ..narrow_case(16, 68, 3)
    }
}

#[test]
fn tiled_convolution_covers_partial_tiles() {
    use super::super::Kernel;
    for (side, inputs, outputs, columns, tile) in [
        (5, 128, 256, 8, 8),
        (87, 16, 68, 2, 32),
        (89, 16, 68, 2, 64),
        (45, 36, 76, 2, 32),
        (47, 36, 64, 1, 32),
        (47, 36, 76, 3, 64),
        (47, 36, 96, 3, 64),
        (47, 36, 100, 2, 32),
    ] {
        let c = Conv {
            input: [2, side, side, inputs],
            output: [2, side, side, outputs],
            ..tall_case()
        };
        let step = Step {
            op: Op::Conv(c),
            src: vec![0, 1, 2],
            dst: 3,
            len: c.output.iter().product(),
        };
        let kernel = Kernel::Standard(&step);
        let rows = (2 * side * side).div_ceil(tile) as u32;
        assert_eq!(kernel.program().1, [columns, rows]);
        assert_staged_projection(&kernel);
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn tall_convolution_on_wgpu() {
    check_tall_convolution(tall_case());
    // Cross images and finish partial row, column and depth panels.
    check_tall_convolution(Conv {
        input: [2, 47, 45, 36],
        output: [2, 47, 45, 76],
        ..tall_case()
    });
    check_tall_convolution(Conv {
        input: [2, 131, 171, 24],
        output: [2, 131, 171, 24],
        ..tall_case()
    });
}

fn check_tall_convolution(c: Conv) {
    let [batch, h, w, ic] = c.input;
    let n = c.output[3];
    let x: Vec<_> = (0..batch * h * w * ic)
        .map(|i| (i % 79) as f32 - 40.)
        .collect();
    let bias: Vec<_> = (0..n).map(|i| i as f32 - 20.).collect();
    let mut weights = vec![0.; 9 * ic * n];
    // Center and upper-left taps exercise both axes of padding and
    // verify that the second image never pulls pixels from the first.
    // The bottom-right tap also exercises the final depth panel.
    for j in 0..n {
        weights[(4 * ic + j % ic) * n + j] = 2.;
        weights[(j % ic) * n + j] = -1.;
        weights[(8 * ic + j % ic) * n + j] = 3.;
    }
    let mut expected = Vec::with_capacity(batch * h * w * n);
    for row in 0..batch * h * w {
        for (j, b) in bias.iter().enumerate() {
            let p = row * ic + j % ic;
            let mut y = 2. * x[p] + b;
            if !(row / w).is_multiple_of(h) && !row.is_multiple_of(w) {
                y -= x[p - (w + 1) * ic];
            }
            if row / w % h + 1 < h && row % w + 1 < w {
                y += 3. * x[p + (w + 1) * ic];
            }
            expected.push(y.max(0.));
        }
    }
    check(Op::Conv(c), &[&x, &weights, &bias], &expected);
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn transformer_ops_on_wgpu() {
    let xs = [-100., -2., -1e-8, 0., 1e-8, 0.00025, 2., 100.];
    let y = evaluate(Op::Map(Map::Tanh), &[&xs], xs.len());
    for (x, &value) in xs.into_iter().zip(y.as_slice()) {
        assert!((value - x.tanh()).abs() < 1e-6);
    }
    let x = [-1., 2., 3., 4., 1., 6., 0., -1., 1., 1., 2., 2.];
    check(
        Op::CumSum { width: 3, inner: 2 },
        &[&x],
        &[-1., 2., 2., 6., 3., 12., 0., -1., 1., 0., 3., 2.],
    );
    let gelu = x.map(|v| 0.5 * v * (1. + (0.797_884_6 * (v + 0.044715 * v.powi(3))).tanh()));
    check(Op::Map(Map::TanhGelu), &[&x], &gelu);
    for width in [6, 8] {
        let x: Vec<_> = (0..12 * width).map(|i| (i as f32 - 24.) / 8.).collect();
        let scale: Vec<_> = (0..width).map(|i| i as f32 / 4. - 1.).collect();
        let mut expected = Vec::new();
        for row in x.chunks_exact(width) {
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + 1e-6).sqrt();
            expected.extend(row.iter().zip(&scale).map(|(v, s)| v / rms * s));
        }
        check(
            Op::RmsNorm {
                width,
                epsilon: 1e-6,
            },
            &[&x, &scale],
            &expected,
        );
        let pos: [f32; 6] = [1., -1., 0., 2., 4., 1.];
        let half = width / 2;
        let cos: Vec<_> = (0..3 * half).map(|i| (i as f32).cos()).collect();
        let sin: Vec<_> = (0..3 * half).map(|i| (i as f32).sin()).collect();
        for (r, row) in x.chunks_exact(width).enumerate() {
            for j in 0..half {
                let i = pos[r / 2].clamp(0., 2.) as usize * half + j;
                expected[r * width + j] = row[j] * cos[i] - row[j + half] * sin[i];
                expected[r * width + j + half] = row[j + half] * cos[i] + row[j] * sin[i];
            }
        }
        check(
            Op::RotaryEmbedding {
                heads: 2,
                width,
                positions: 3,
            },
            &[&x, &pos, &cos, &sin],
            &expected,
        );
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn spatial_reduction_order_on_wgpu() {
    let (width, inner) = (513, 136);
    let len = 2 * inner;
    let x: Vec<_> = (0..len * width)
        .map(|i| match i / inner % width {
            0 => 33554432.,
            256 => -33554432.,
            _ => (i % 43) as f32 / 128. - 0.125,
        })
        .collect();
    for kind in [Reduction::Sum, Reduction::Mean] {
        let expected: Vec<_> = (0..len)
            .map(|idx| {
                let mut partial = [0f32; 256];
                for j in 0..width {
                    partial[j % 256] += x[(idx / inner * width + j) * inner + idx % inner];
                }
                let mut stride = 128;
                while stride != 0 {
                    for i in 0..stride {
                        partial[i] += partial[i + stride];
                    }
                    stride /= 2;
                }
                match kind {
                    Reduction::Mean => partial[0] / width as f32,
                    _ => partial[0],
                }
            })
            .collect();
        check(Op::Reduce { kind, width, inner }, &[&x], &expected);
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn paired_reductions_preserve_the_layer_norm_sum_on_wgpu() {
    // At 2^25, adding 1 before cancellation would lose the entire mean.
    // The original tree combines lanes 0 and 64 before adding lane 32.
    let width = 128;
    let mut input = vec![0.0; 2 * width];
    let mut scale = vec![0.0; width];
    let mut expected = vec![0.0; input.len()];
    // Two entries of magnitude 2^25 give a standard deviation of 2^22.
    // Read the negated mean back at a zero lane in each row.
    scale[1] = 4_194_304.0;
    for (offset, value) in [(0, 1.0), (width, -1.0)] {
        input[offset] = 33_554_432.0;
        input[offset + 32] = value;
        input[offset + 64] = -33_554_432.0;
        expected[offset + 1] = -value / width as f32;
    }
    check(
        Op::LayerNorm {
            width,
            epsilon: 1e-5,
        },
        &[&input, &scale, &vec![0.0; width]],
        &expected,
    );
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn grouped_attention_on_wgpu() {
    for (t, h, kh, w) in [
        (64, 3, 1, 256),
        (65, 2, 1, 256),
        (85, 4, 2, 256),
        (128, 1, 1, 256),
        (129, 2, 1, 256),
        (129, 4, 2, 7),
        (7, 2, 2, 12),
        (5, 2, 1, 67),
    ] {
        let data = |n: usize, seed: usize| {
            (0..n)
                .map(|i| ((i * seed + i / 17) % 29) as f32 / 32. - 0.5)
                .collect::<Vec<_>>()
        };
        let q = data(2 * t * h * w, 7);
        let k = data(2 * t * kh * w, 9);
        let v = data(2 * t * kh * w, 13);
        let mut bias = data(2 * h * t * t, 19);
        for (i, x) in bias.iter_mut().enumerate() {
            if (t..2 * t).contains(&i) {
                *x = f32::NEG_INFINITY;
            } else if i < t || i % 11 == 0 {
                *x = f32::MIN;
            } else if i % t == 128 {
                *x += 5.;
            }
        }
        let mut out = vec![0.; q.len()];
        for r in 0..2 * t * h {
            let (batch, token, head) = (r / t / h, r / h % t, r % h);
            let kv = |j| ((batch * t + j) * kh + head / (h / kh)) * w;
            let mut scores: Vec<_> = (0..t)
                .map(|j| {
                    let dot = (0..w).map(|d| q[r * w + d] * k[kv(j) + d]).sum::<f32>();
                    dot * 0.0625 + bias[((batch * h + head) * t + token) * t + j]
                })
                .collect();
            let peak = scores.iter().copied().fold(f32::MIN, f32::max);
            scores.iter_mut().for_each(|s| *s = (*s - peak).exp());
            let denom = scores.iter().sum::<f32>();
            if denom == 0. {
                continue;
            }
            for d in 0..w {
                out[r * w + d] = (0..t)
                    .map(|j| scores[j] / denom * v[kv(j) + d])
                    .sum::<f32>();
            }
        }
        check(attention(t, h, kh, w), &[&q, &k, &v, &bias], &out);
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn long_parallel_reductions_and_independent_matrices_on_wgpu() {
    // Uneven reduction lengths and striding across three output channels.
    let x: Vec<_> = (0..6 * 513).map(|i| (i % 37) as f32 - 18.).collect();
    let sums: Vec<f32> = (0..6)
        .map(|i| (0..513).map(|j| x[(i / 3 * 513 + j) * 3 + i % 3]).sum())
        .collect();
    check(
        Op::Reduce {
            kind: Reduction::Sum,
            width: 513,
            inner: 3,
        },
        &[&x],
        &sums,
    );
    check(
        Op::Reduce {
            kind: Reduction::Mean,
            width: 513,
            inner: 3,
        },
        &[&x],
        &sums.iter().map(|n| n / 513.).collect::<Vec<_>>(),
    );
    let avg: Vec<_> = x
        .as_chunks::<513>()
        .0
        .iter()
        .map(|v| v.iter().sum::<f32>() / 513.)
        .collect();
    check(Op::GlobalAveragePool { spatial: 513 }, &[&x], &avg);
    let b: Vec<_> = (0..2 * 513 * 7).map(|i| (i % 11) as f32 - 5.).collect();
    let expected: Vec<f32> = (0..42)
        .map(|i| {
            (0..513)
                .map(|k| x[i / 7 * 513 + k] * b[(i / 21 * 513 + k) * 7 + i % 7])
                .sum()
        })
        .collect();
    check(Op::MatMul { m: 3, k: 513, n: 7 }, &[&x, &b], &expected);
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn adjacent_wide_projections_pool_separately_on_wgpu() {
    // Cover both panel depths and a partial final column tile.
    // Every sample peaks at opposite ends in even and odd columns.
    for (k, n) in [(128, 4100), (144, 4096), (160, 4100)] {
        let x: Vec<_> = (0..3 * 64 * k).map(|i| (i / k) as f32).collect();
        let b: Vec<_> = (0..k * n)
            .map(|i| if i % 2 == 0 { 1. } else { -1. })
            .collect();
        let expected: Vec<_> = (0..3 * n)
            .map(|i| {
                let start = (i / n * 64) as f32;
                if i % 2 == 0 {
                    k as f32 * (start + 63.)
                } else {
                    -(k as f32) * start
                }
            })
            .collect();
        check(Op::MaxProjection { rows: 64, k, n }, &[&x, &b], &expected);
    }
}

fn depthwise_case(w: usize, k: usize) -> Conv {
    let shape = [2, 31, w, 128];
    Conv {
        input: shape,
        output: shape,
        kernel: [k, k],
        stride: [1, 1],
        pad: [k / 2, k / 2],
        groups: 128,
        activation: Activation::Silu,
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn depthwise_strips_on_wgpu() {
    // Odd widths, both halo sizes, a partial tile and independent samples.
    for (w, k, channels) in [
        (17, 3, 128),
        (24, 5, 128),
        (19, 5, 128),
        (35, 3, 8),
        (9, 5, 32),
    ] {
        let mut c = depthwise_case(w, k);
        c.input[3] = channels;
        c.output[3] = channels;
        c.groups = channels;
        let [b, h, _, ch] = c.input;
        let values = |n: usize, seed: usize| {
            (0..n)
                .map(|i| ((i * seed + i / 7) % 47) as f32 / 64. - 0.375)
                .collect::<Vec<_>>()
        };
        let x = values(b * h * w * ch, 17);
        let weights = values(k * k * ch, 11);
        let bias = values(ch, 29);
        let mut out = vec![0.; x.len()];
        for (i, d) in out.iter_mut().enumerate() {
            let j = i % ch;
            let col = i / ch % w;
            let row = i / ch / w % h;
            let sample = i / ch / w / h;
            let mut s = bias[j];
            for ky in 0..k {
                for kx in 0..k {
                    let y = (row + ky).wrapping_sub(k / 2);
                    let x0 = (col + kx).wrapping_sub(k / 2);
                    if y < h && x0 < w {
                        s = x[((sample * h + y) * w + x0) * ch + j]
                            .mul_add(weights[(ky * k + kx) * ch + j], s);
                    }
                }
            }
            *d = s / (1. + (-s).exp());
        }
        check(Op::Conv(c), &[&x, &weights, &bias], &out);
    }
}

#[test]
fn attention32_shaders_validate() {
    for t in (32..=1024).step_by(32) {
        let heads = if t == 32 { 8192 } else { 3 };
        let step = Step {
            op: Op::Attention32 { tokens: t },
            src: vec![0, 1, 2, 3],
            dst: 4,
            len: heads * t * 32,
        };
        let (source, grid) = crate::gpu::Kernel::Standard(&step).program();
        let groups = heads * t / 4;
        let gx = groups.min(65535);
        assert_eq!(grid, [gx as u32, groups.div_ceil(gx) as u32]);
        validate_staged(source);
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn attention32_on_wgpu() {
    for (t, factor) in [(32, 0f32), (96, -0.25), (160, 0.125), (1024, 0.25)] {
        let len = 2 * t * 32;
        // Repeat query rows to keep the independent scalar reference cheap.
        // Distinct heads, channels and keys catch output layout mistakes.
        const PERIOD: usize = 13;
        let data = |n: usize, seed: usize| {
            (0..n)
                .map(|i| ((i * seed + i / 11) % 113) as f32 / 64. - 0.75)
                .collect::<Vec<_>>()
        };
        let mut q = data(len, 17);
        let mut k = data(len, 31);
        let v = data(len, 47);
        let mut expected = vec![0.; len];
        for h in 0..2 {
            let base = h * t * 32;
            for r in PERIOD..t {
                q.copy_within(
                    base + (r % PERIOD) * 32..base + (r % PERIOD + 1) * 32,
                    base + r * 32,
                );
            }
            k[base + t - 1] = 16.;
            let mut scores = vec![0.; t];
            for r in 0..PERIOD {
                for (j, p) in scores.iter_mut().enumerate() {
                    let mut dot = 0.;
                    for d in 0..32 {
                        dot = q[base + r * 32 + d].mul_add(k[base + d * t + j], dot);
                    }
                    *p = dot * factor;
                }
                let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                scores.iter_mut().for_each(|p| *p = (*p - peak).exp());
                let sum = scores.iter().sum::<f32>();
                for d in 0..32 {
                    let start = base + d * t;
                    let mut value = 0.;
                    for (j, p) in scores.iter().enumerate() {
                        value = v[start + j].mul_add(*p / sum, value);
                    }
                    for row in (r..t).step_by(PERIOD) {
                        expected[start + row] = value;
                    }
                }
            }
        }
        check(
            Op::Attention32 { tokens: t },
            &[&q, &k, &v, &[factor]],
            &expected,
        );
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn projection_tiles_do_not_cross_batch_edges() {
    // Short rows end mid-workgroup. The larger matrices have one final row per tile.
    for (m, k, n) in [
        (1, 256, 12),
        (7, 288, 68),
        (4097, 32, 64),
        (129, 384, 256),
        (513, 384, 1024),
        (833, 384, 640),
    ] {
        let x: Vec<_> = (0..2 * m * k).map(|i| (i / k) as f32).collect();
        let w: Vec<_> = (0..2 * k * n)
            .map(|i| (1 + i % n % 3) as f32 * if i < k * n { 1. } else { -2. })
            .collect();
        let expected: Vec<_> = (0..2 * m * n)
            .map(|i| (i / n * k * (1 + i % n % 3)) as f32 * if i < m * n { 1. } else { -2. })
            .collect();
        check(Op::MatMul { m, k, n }, &[&x, &w], &expected);
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn dense_projections_preserve_cancellation_across_depth_tiles() {
    // Reducing four depth ranges independently loses the small terms
    // in even rows and overflows the middle range in odd rows.
    let (m, k, n) = (129, 1024, 256);
    let mut x = vec![0.; m * k];
    let mut expected = vec![0.; m * n];
    for (i, (row, out)) in x
        .chunks_exact_mut(k)
        .zip(expected.chunks_exact_mut(n))
        .enumerate()
    {
        if i % 2 == 0 {
            row[0] = 16.;
            row[256] = -16.;
            row[257..512].fill(-1. / 1_048_576.);
            out.fill(-255. / 1_048_576.);
        } else {
            row[0] = -f32::MAX;
            row[256] = f32::MAX;
            row[257] = f32::MAX;
            row[512] = -f32::MAX;
        }
    }
    let mut w = vec![1.; k * n];
    check(Op::MatMul { m, k, n }, &[&x, &w], &expected);
    // A weight on a zero input forces full FP32 storage as well.
    w[n] = f32::from_bits(1f32.to_bits() + 1);
    check(Op::MatMul { m, k, n }, &[&x, &w], &expected);
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn projection_stages_each_depth_slice_in_order() {
    // Every output column selects one input element. Cover every depth
    // slice, including the last prefetch, with different rows and batches.
    for (m, k, n) in [
        (97, 384, 384),
        (341, 416, 320),
        (513, 384, 1024),
        (833, 384, 640),
        (1553, 384, 256),
        (1553, 512, 384),
        (2071, 512, 256),
        (4103, 64, 128),
    ] {
        let x: Vec<_> = (1..=2 * m * k).map(|i| i as f32).collect();
        let mut w = vec![0.0; 2 * k * n];
        let mut expected = Vec::with_capacity(2 * m * n);
        for b in 0..2 {
            // The two half-depth offsets cover every tile even when n < k.
            let select = |j| (j + b * (k / 2)) % k;
            for j in 0..n {
                w[(b * k + select(j)) * n + j] = 1.0;
            }
            for row in b * m..(b + 1) * m {
                expected.extend((0..n).map(|j| x[row * k + select(j)]));
            }
        }
        check(Op::MatMul { m, k, n }, &[&x, &w], &expected);
    }
}

fn channel_gate_plan(k: usize, n: usize, residual: bool, flat: bool) -> Plan {
    let (b, h, w) = (3, 5, 7);
    let rows = b * h * w;
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let constant = |size, seed: usize| Slot {
        size,
        initial: Some(
            (0..size)
                .map(|i| ((i * seed + i / 7) % 31) as f32 / 64. - 0.125)
                .collect(),
        ),
    };
    let (shape, a, scale) = if flat {
        (vec![b, h * w, k], vec![h * w * k, k, 1], vec![k, 0, 1])
    } else {
        (
            vec![b, h, w, k],
            vec![h * w * k, w * k, k, 1],
            vec![k, 0, 0, 1],
        )
    };
    let mut steps = vec![
        Step {
            op: Op::Binary {
                kind: Binary::Mul,
                shape,
                a,
                b: scale,
            },
            src: vec![0, 1],
            dst: 2,
            len: rows * k,
        },
        Step {
            op: Op::Conv(Conv {
                input: [b, h, w, k],
                output: [b, h, w, n],
                kernel: [1, 1],
                stride: [1, 1],
                pad: [0, 0],
                groups: 1,
                activation: Activation::Identity,
            }),
            src: vec![2, 3, 4],
            dst: 5,
            len: rows * n,
        },
    ];
    if residual {
        steps.push(Step {
            op: Op::Binary {
                kind: Binary::Add,
                shape: vec![rows, n],
                a: vec![n, 1],
                b: vec![n, 1],
            },
            src: vec![5, 6],
            dst: 7,
            len: rows * n,
        });
    }
    Plan {
        input: 0,
        input_shape: vec![b, h, w, k],
        outputs: vec![if residual { 7 } else { 5 }],
        output_shapes: vec![vec![b, h, w, n]],
        slots: vec![
            empty(rows * k),
            constant(b * k, 17),
            empty(rows * k),
            constant(k * n, 11),
            constant(n, 5),
            empty(rows * n),
            constant(rows * n, 3),
            empty(rows * n),
        ],
        steps,
    }
}

#[test]
fn channel_gate_respects_observers_and_layout() {
    use super::super::gate;
    let p = channel_gate_plan(144, 32, true, false);
    for id in [2, 5] {
        let mut visible = p.clone();
        visible.outputs.push(id);
        visible.output_shapes.push(vec![visible.slots[id].size]);
        gate::fuse(&mut visible);
        assert!(visible.steps.iter().any(|s| s.dst == id));
        assert_eq!(visible.steps.len(), if id == 2 { 3 } else { 2 });
    }
    let mut shared = p.clone();
    shared.slots.push(shared.slots[2].clone());
    shared.steps.push(Step {
        op: Op::Unary(Activation::Relu),
        src: vec![2],
        dst: 8,
        len: shared.slots[2].size,
    });
    gate::fuse(&mut shared);
    assert_eq!(shared.steps.len(), 4);
    let mut wrong = p.clone();
    if let Op::Binary { b, .. } = &mut wrong.steps[0].op {
        *b = vec![0, 0, 0, 1];
    }
    gate::fuse(&mut wrong);
    assert_eq!(wrong.steps.len(), 3);
    let mut activated = p.clone();
    if let Op::Conv(c) = &mut activated.steps[1].op {
        c.activation = Activation::Silu;
    }
    gate::fuse(&mut activated);
    assert_eq!(activated.steps.len(), 3);
    let mut broadcast = p;
    if let Op::Binary { b, .. } = &mut broadcast.steps[2].op {
        b[0] = 0;
    }
    gate::fuse(&mut broadcast);
    assert_eq!(broadcast.steps.len(), 2);
    assert_eq!(broadcast.steps[0].src, [0, 3, 4, 1]);
}

#[test]
fn channel_gate_bindings_validate() {
    use super::super::{Kernel, gate, runs};
    use wgpu::naga::{front::wgsl, valid};
    for (k, n, residual, flat) in [
        (128, 16, false, true),
        (144, 32, false, false),
        (128, 68, true, false),
        (192, 100, true, false),
        (256, 96, false, false),
        (320, 100, false, true),
        (512, 128, true, true),
    ] {
        let mut p = channel_gate_plan(k, n, residual, flat);
        gate::fuse(&mut p);
        assert_eq!(p.steps.len(), 1);
        p.reuse();
        let commands = runs::lower(&p.steps, &mut p.slots, None, Vec::new());
        let cmd = &commands[0];
        assert!(matches!(cmd.kernel, Kernel::Gated(..)));
        assert_eq!(cmd.src.len(), if residual { 5 } else { 4 });
        assert!(!cmd.src.contains(&cmd.dst));
        assert_eq!(cmd.dst, p.outputs[0]);
        let (source, _) = cmd.kernel.generate();
        let module =
            wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn pointwise_tiles_cover_partial_rows_and_channels_on_wgpu() {
    use crate::gpu::Kernel;
    let (b, k) = (3, 256);
    // Each image ends inside a tile. Select one channel per output,
    // including the last depth panel, and vary the scale by image.
    for (h, w, n, gated, rows, columns) in [
        (31, 35, 176, true, 32, 64),
        (39, 41, 176, true, 48, 64),
        (39, 41, 148, true, 64, 32),
        (39, 41, 512, false, 96, 64),
    ] {
        let c = Conv {
            input: [b, h, w, k],
            output: [b, h, w, n],
            kernel: [1, 1],
            stride: [1, 1],
            pad: [0, 0],
            groups: 1,
            activation: Activation::Identity,
        };
        let m = b * h * w;
        let s = Step {
            op: Op::Conv(c),
            src: vec![0, 1, 2],
            dst: 3,
            len: m * n,
        };
        let kernel = if gated {
            Kernel::Gated(&c, 4)
        } else {
            Kernel::Standard(&s)
        };
        assert_eq!(
            kernel.program().1,
            [n.div_ceil(columns) as u32, m.div_ceil(rows) as u32]
        );
        let x: Vec<_> = (0..m * k).map(|p| (p % 127) as f32 - 60.).collect();
        let scale: Vec<_> = (0..b * k)
            .map(|p| if gated { (p % 11) as f32 - 4. } else { 1. })
            .collect();
        let bias: Vec<_> = (0..n).map(|j| j as f32).collect();
        let mut weights = vec![0.; k * n];
        let select = |j| (j * 17 + k - 1) % k;
        for j in 0..n {
            weights[select(j) * n + j] = -2.;
        }
        let expected: Vec<_> = (0..m * n)
            .map(|i| {
                let (p, j) = (i / n, i % n);
                let d = select(j);
                bias[j] - 2. * x[p * k + d] * scale[p / (h * w) * k + d]
            })
            .collect();
        let mut inputs = vec![x.as_slice(), &weights, &bias];
        if gated {
            inputs.push(&scale);
        }
        check(s.op, &inputs, &expected);
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn channel_gate_on_wgpu() {
    // Every sample has 35 pixels. Both tile sizes cross sample boundaries.
    for (k, n, residual, flat) in [
        (128, 16, false, true),
        (144, 32, false, false),
        (128, 68, true, false),
        (192, 100, true, false),
        (256, 96, false, false),
        (320, 100, false, true),
        (512, 128, true, true),
    ] {
        let p = channel_gate_plan(k, n, residual, flat);
        let mut runner = Wgpu.compile_imported(ImportedPlan(p.clone())).unwrap();
        let constant = |i: usize| p.slots[i].initial.as_deref().unwrap();
        let mut out = Tensor {
            typed: Default::default(),
            shape: p.output_shapes[0].clone(),
            data: vec![f32::NAN; 105 * n],
        };
        for seed in [11, 19] {
            let input: Vec<_> = (0..105 * k)
                .map(|i| ((i * seed + i / 3) % 61) as f32 / 128. - 0.25)
                .collect();
            runner.run(&input, std::slice::from_mut(&mut out)).unwrap();
            for (i, &v) in out.as_slice().iter().enumerate() {
                let (row, channel) = (i / n, i % n);
                let mut z = constant(4)[channel];
                for j in 0..k {
                    let scaled = input[row * k + j] * constant(1)[row / 35 * k + j];
                    z = scaled.mul_add(constant(3)[j * n + channel], z);
                }
                if residual {
                    z += constant(6)[i];
                }
                assert!((v - z).abs() <= 2e-5 * (1. + z.abs()), "{i}: {v} vs {z}");
            }
        }
    }
}

// Reuse the projection input as the residual. Its lifetime must extend
// through the last store even when both bindings name one physical slot.
fn projection_residual_plan(scaled: bool) -> Plan {
    let (m, n) = (69, 384);
    let len = m * n;
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let constant = |data: Vec<f32>| Slot {
        size: data.len(),
        initial: Some(data),
    };
    let mut weights = vec![0.; n * n];
    // Dot product #2 cancels two large values. Seeding it with the bias
    // instead of adding bias after the last FMA loses a full unit.
    weights[2] = 1.;
    weights[n + 2] = 1.;
    for i in 3..n {
        weights[i * n + i] = 1.;
    }
    let add = |src, dst, kind, row| Step {
        op: Op::Binary {
            kind,
            shape: vec![m, n],
            a: vec![n, 1],
            b: vec![if row { 0 } else { n }, 1],
        },
        src,
        dst,
        len,
    };
    let mut steps = vec![
        Step {
            op: Op::MatMul { m, k: n, n },
            src: vec![0, 1],
            dst: 2,
            len,
        },
        add(vec![2, 3], 4, Binary::Add, true),
    ];
    if scaled {
        steps.push(add(vec![4, 5], 6, Binary::Mul, true));
    }
    steps.push(add(
        vec![if scaled { 6 } else { 4 }, 0],
        7,
        Binary::Add,
        false,
    ));
    Plan {
        input: 0,
        input_shape: vec![m, n],
        outputs: vec![7],
        output_shapes: vec![vec![m, n]],
        slots: vec![
            empty(len),
            constant(weights),
            empty(len),
            constant((0..n).map(|i| (i % 7) as f32 * 0.5).collect()),
            empty(len),
            constant((0..n).map(|i| (i % 5) as f32 - 1.).collect()),
            empty(len),
            empty(len),
        ],
        steps,
    }
}

#[test]
fn projection_residual_preserves_observers_and_layout() {
    use super::super::projection::{Store, fuse};
    let p = projection_residual_plan(true);
    for id in [2, 4, 6] {
        let mut visible = p.clone();
        visible.outputs.push(id);
        visible.output_shapes.push(visible.input_shape.clone());
        post::fuse(&mut visible);
        let stores = fuse(&mut visible, &mut []);
        assert!(
            !stores
                .iter()
                .any(|(_, s)| matches!(s, Store::Residual { .. }))
        );
        assert!(visible.steps.iter().any(|s| s.dst == id));
    }
    let mut shared = p.clone();
    shared.slots.push(shared.slots[2].clone());
    shared.steps.push(Step {
        op: Op::Unary(Activation::Relu),
        src: vec![2],
        dst: 8,
        len: shared.slots[2].size,
    });
    post::fuse(&mut shared);
    assert!(fuse(&mut shared, &mut []).is_empty());

    for i in [2, 3] {
        let mut invalid = p.clone();
        if let Op::Binary { b, .. } = &mut invalid.steps[i].op {
            *b = if i == 2 { vec![1, 0] } else { vec![0, 1] };
        }
        post::fuse(&mut invalid);
        assert!(
            fuse(&mut invalid, &mut [])
                .iter()
                .all(|(_, s)| !matches!(s, Store::Residual { .. }))
        );
    }
    let mut separate = p;
    post::fuse(&mut separate);
    if let Op::MatMul { m, .. } = &mut separate.steps[0].op {
        *m = 23;
    }
    assert!(fuse(&mut separate, &mut []).is_empty());
}

fn validate_projection_store(mut p: Plan) {
    use super::super::{Kernel, heads, projection, runs};
    post::fuse(&mut p);
    // Keep an unrelated head annotation in the schedule. Its step index
    // changes when the projection consumes the following instructions.
    for size in [23 * 64, 23 * 64, 69 * 384] {
        p.slots.push(Slot {
            size,
            initial: (size == 23 * 64).then(|| vec![1.; size]),
        });
    }
    let mut rotated = vec![(
        p.steps.len(),
        heads::Transform::Permuted(rotary::Layout {
            heads: 6,
            transpose: false,
            scale: Some(1.),
        }),
    )];
    p.steps.push(Step {
        op: Op::Rotary {
            width: 64,
            prefix: 0,
            period: 23 * 64,
        },
        src: vec![7, 8, 9],
        dst: 10,
        len: 69 * 384,
    });
    let stores = projection::fuse(&mut p, &mut rotated);
    assert_eq!(stores.len(), 1);
    assert_eq!(stores[0].0, 0);
    assert_eq!(rotated[0].0, 1);
    assert_eq!(p.steps.len(), 2);
    p.reuse();
    let mut cmds = runs::lower(&p.steps, &mut p.slots, None, rotated);
    cmds[0].kernel = Kernel::Projection(&p.steps[0], stores[0].1);
    assert!(matches!(
        cmds[1].kernel,
        Kernel::Head(_, heads::Transform::Permuted(_))
    ));
    assert_eq!(cmds[0].src[0], cmds[0].src[3]);
    assert!(!cmds[0].src.contains(&cmds[0].dst));
    assert_eq!(cmds[0].dst, p.outputs[0]);
    assert_staged_projection(&cmds[0].kernel);
}

fn assert_staged_projection(kernel: &super::super::Kernel<'_>) {
    validate_staged(kernel.program().0);
}

fn validate_staged(program: super::Source) {
    use wgpu::naga::{front::wgsl, valid};
    assert!(!program.clear_workgroup);
    assert!(program.text.contains("workgroupBarrier()"));
    let source = program.text;
    let module =
        wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
        .validate(&module)
        .unwrap();
}

#[test]
fn expanding_tiles_respect_workgroup_limits_and_compact_grids() {
    use super::{LARGE_TILE_BYTES, Target};
    use crate::gpu::{Kernel, projection::Store};
    let (p, _) = post::swiglu_plan(385, 416, 896);
    let s = &p.steps[0];
    for (kernel, wide) in [
        (Kernel::Standard(s), [7, 7]),
        (Kernel::Bfloat(s, Store::Dense), [7, 7]),
        (Kernel::Projection(s, Store::SwiGlu), [14, 7]),
        (Kernel::Compact(s), [14, 13]),
        (Kernel::Bfloat(s, Store::PackedGate), [14, 13]),
    ] {
        for (workgroup_bytes, expected) in
            [(LARGE_TILE_BYTES - 1, [14, 13]), (LARGE_TILE_BYTES, wide)]
        {
            let (program, grid) = kernel.program_for(Target {
                widths: &[896],
                workgroup_bytes,
            });
            assert_eq!(grid, expected);
            validate_staged(program);
        }
    }
}

#[test]
fn swiglu_projection_stages_private_panels_and_binds_both_biases() {
    use super::super::{Kernel, Schedule, bfloat, projection::Store};
    let (mut p, _) = post::swiglu_plan(67, 384, 320);
    post::fuse(&mut p);
    let schedule = Schedule::build(&mut p);
    assert_eq!(p.steps.len(), 1);
    assert_eq!(p.steps[0].src, [0, 1, 2, 3, 4]);
    assert_eq!(p.steps[0].dst, 11);
    let uses = p.uses();
    assert!(bfloat::pack(&mut p, &uses, &schedule.stores).is_empty());
    p.reuse();
    let commands = schedule.lower(&p.steps, &mut p.slots);
    assert_eq!(commands.len(), 1);
    let cmd = &commands[0];
    assert!(matches!(cmd.kernel, Kernel::Projection(_, Store::SwiGlu)));
    assert_eq!(cmd.src.len(), 5);
    assert!(!cmd.src.contains(&cmd.dst));
    assert_eq!(cmd.dst, p.outputs[0]);
    assert_staged_projection(&cmd.kernel);
}

#[test]
fn swiglu_preserves_independent_lossless_packing() {
    use super::super::{bfloat, projection};
    for compressed in 1..=3 {
        let (mut plan, _) = post::swiglu_plan(67, 384, 320);
        for (id, slot) in [1, 2].into_iter().zip(&mut plan.slots[1..3]) {
            if compressed & id != 0 {
                slot.initial.as_mut().unwrap().fill(0.5);
            }
        }
        let mut resized = plan.clone();
        let mut resident = bfloat::Resident::default();
        for id in [1, 2] {
            resized.slots[id].initial = Some(Vec::new());
            if compressed & id != 0 {
                resident.insert(id, [384, 320]);
            }
        }
        assert!(projection::fuse_with(&mut resized, &mut [], &resident).is_empty());
        assert!(projection::fuse(&mut plan, &mut []).is_empty());
        let uses = plan.uses();
        assert_eq!(
            bfloat::pack_with(&mut resized, &uses, &[], &resident),
            bfloat::pack(&mut plan, &uses, &[])
        );
        for (id, slot) in [1, 2].into_iter().zip(&plan.slots[1..3]) {
            let words = if compressed & id != 0 {
                384 * 160
            } else {
                384 * 320
            };
            assert_eq!(slot.size, words);
            assert_eq!(resized.slots[id].size, words);
        }
    }
}

#[test]
fn swiglu_projection_requires_dense_tiles_and_unclaimed_steps() {
    use super::super::{heads::Transform, projection};
    for (m, k, n) in [
        (63, 384, 320),
        (67, 352, 320),
        (67, 400, 320),
        (67, 384, 304),
    ] {
        let (mut p, _) = post::swiglu_plan(m, k, n);
        assert!(projection::fuse(&mut p, &mut []).is_empty());
        assert_eq!(p.steps.len(), 7);
    }
    let (mut p, _) = post::swiglu_plan(67, 384, 320);
    let mut annotation = [(6, Transform::Normalized { epsilon: 1e-5 })];
    assert!(projection::fuse(&mut p, &mut annotation).is_empty());
    assert_eq!(p.steps.len(), 7);
    assert_eq!(annotation[0].0, 6);
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn swiglu_projection_matches_unfused_on_wgpu() -> crate::Result<()> {
    // Uneven row tiles, distinct weights and biases, repeated submissions.
    check_swiglu(67, 384, 320)?;
    check_swiglu(385, 416, 896)
}

fn check_swiglu(m: usize, k: usize, n: usize) -> crate::Result<()> {
    let (p, mut x) = post::swiglu_plan(m, k, n);
    let mut reference = Wgpu.compile(&p)?;
    let mut fused = Wgpu.compile_imported(ImportedPlan(p))?;
    let make = || Tensor::from_array(([m, n], vec![f32::NAN; m * n]));
    let mut expected = [make()?];
    let mut actual = [make()?];
    for _ in 0..2 {
        reference.run(&x, &mut expected)?;
        fused.run(&x, &mut actual)?;
        for (i, (&a, &b)) in actual[0]
            .as_slice()
            .iter()
            .zip(expected[0].as_slice())
            .enumerate()
        {
            assert!(
                (a - b).abs() <= 2e-6 * (1. + b.abs()),
                "element {i}: {a} versus {b}"
            );
        }
        x.reverse();
    }
    Ok(())
}

#[test]
fn lossless_packing_skips_fused_bias_scale_and_residual() {
    use super::super::{Kernel, Schedule, bfloat};
    let mut bias = projection_residual_plan(false);
    bias.steps.truncate(2);
    bias.outputs[0] = 4;
    let mut gelu = projection_residual_plan(false);
    gelu.steps[2].op = Op::Map(Map::Gelu);
    gelu.steps[2].src = vec![4];
    for mut p in [
        bias,
        gelu,
        projection_residual_plan(false),
        projection_residual_plan(true),
    ] {
        let constants = [3, 5].map(|id| p.slots[id].initial.clone());
        post::fuse(&mut p);
        let mut schedule = Schedule::build(&mut p);
        assert_eq!(schedule.stores.len(), 1);
        p.outputs.push(1);
        let uses = p.uses();
        assert!(bfloat::pack(&mut p, &uses, &schedule.stores).is_empty());
        p.outputs.pop();
        let uses = p.uses();
        p.slots[1].initial.as_mut().unwrap()[77] = f32::from_bits(1);
        assert!(bfloat::pack(&mut p, &uses, &schedule.stores).is_empty());
        p.slots[1].initial.as_mut().unwrap()[77] = 0.;
        schedule.bfloat = bfloat::pack(&mut p, &uses, &schedule.stores);
        assert_eq!(schedule.bfloat, [0]);
        assert_eq!(p.slots[1].size, 384 * 384 / 2);
        assert_eq!(constants, [3, 5].map(|id| p.slots[id].initial.clone()));
        let commands = schedule.lower(&p.steps, &mut p.slots);
        assert!(matches!(commands[0].kernel, Kernel::Bfloat(..)));
        assert_staged_projection(&commands[0].kernel);
    }
}

#[test]
fn projection_residual_shaders_validate() {
    for scaled in [false, true] {
        validate_projection_store(projection_residual_plan(scaled));
    }
}

fn check_projection_store(p: Plan, scaled: bool) {
    let mut runner = Wgpu.compile_imported(ImportedPlan(p.clone())).unwrap();
    let mut out = Tensor {
        typed: Default::default(),
        shape: p.output_shapes[0].clone(),
        data: vec![f32::NAN; 69 * 384],
    };
    for seed in [11usize, 23] {
        let mut x: Vec<_> = (0..69 * 384)
            .map(|i| ((i * seed + i / 3) % 103) as f32 / 64. - 0.75)
            .collect();
        for row in x.as_chunks_mut::<384>().0 {
            row[0] = 33_554_432.;
            row[1] = -33_554_432.;
        }
        runner.run(&x, std::slice::from_mut(&mut out)).unwrap();
        for (i, &v) in out.as_slice().iter().enumerate() {
            let c = i % 384;
            let dot = if c < 3 { 0. } else { x[i] };
            let value = dot + (c % 7) as f32 * 0.5;
            let gain = if scaled { (c % 5) as f32 - 1. } else { 1. };
            assert_eq!(v, value * gain + x[i], "output index {i}");
        }
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn projection_residual_on_wgpu() {
    for scaled in [false, true] {
        check_projection_store(projection_residual_plan(scaled), scaled);
    }
}

#[test]
fn projection_residual_keeps_normalized_rotation() {
    use super::super::{Kernel, heads, projection, runs};
    let mut p = projection_residual_plan(true);
    let mut norm = normalized_plan();
    let offset = p.slots.len();
    let size = norm.slots[norm.input].size;
    norm.slots[norm.input].initial = Some(vec![0.; size]);
    p.outputs.push(offset + norm.outputs[0]);
    p.output_shapes.extend(norm.output_shapes);
    p.slots.extend(norm.slots);
    for mut step in norm.steps {
        step.dst += offset;
        for id in &mut step.src {
            *id += offset;
        }
        p.steps.push(step);
    }
    post::fuse(&mut p);
    let mut rotated = heads::fuse(&mut p);
    assert!(matches!(
        rotated.as_slice(),
        [(2, heads::Transform::Normalized { .. })]
    ));
    let stores = projection::fuse(&mut p, &mut rotated);
    assert_eq!(stores.len(), 1);
    assert_eq!(rotated[0].0, 1);
    p.reuse();
    let commands = runs::lower(&p.steps, &mut p.slots, None, rotated);
    assert!(matches!(
        commands[1].kernel,
        Kernel::Head(_, heads::Transform::Normalized { .. })
    ));
    assert_eq!(commands[1].src.len(), 5);
    assert_eq!(commands[1].dst, p.outputs[1]);
    assert!(commands[1].kernel.program().0.clear_workgroup);
}

#[test]
fn projection_bias_and_gelu_shaders_validate() {
    use super::super::{Kernel, projection};
    for activation in [None, Some(Map::Gelu), Some(Map::ErfGelu)] {
        let mut p = projection_residual_plan(false);
        p.steps.truncate(2);
        p.outputs[0] = 4;
        if let Some(kind) = activation {
            p.steps.push(Step {
                op: Op::Map(kind),
                src: vec![4],
                dst: 7,
                len: 69 * 384,
            });
            p.outputs[0] = 7;
        }
        post::fuse(&mut p);
        let stores = projection::fuse(&mut p, &mut []);
        assert_eq!(p.steps.len(), 1);
        assert_eq!(stores.len(), 1);
        p.reuse();
        assert_staged_projection(&Kernel::Projection(&p.steps[0], stores[0].1));
    }
}

fn row_plan() -> Plan {
    row_plan_width(128)
}

fn row_plan_width(w: usize) -> Plan {
    row_plan_batch(w, 3)
}

fn row_plan_batch(w: usize, b: usize) -> Plan {
    let (t, h) = (128, 3);
    let (m, d) = (b * t, h * w);
    let len = m * d;
    let mut p = Plan {
        slots: vec![Slot {
            size: len,
            initial: None,
        }],
        steps: Vec::new(),
        input: 0,
        input_shape: vec![m, d],
        outputs: vec![],
        output_shapes: vec![],
    };
    let mut constant = |v: Vec<f32>| {
        let id = p.slots.len();
        p.slots.push(Slot {
            size: v.len(),
            initial: Some(v),
        });
        id
    };
    let positions = constant((0..m).map(|i| if i % t == 39 { 1. } else { 0. }).collect());
    let cos = constant(vec![1.; w]);
    let sin = constant((0..w).map(|i| if i >= w / 2 { 1. } else { 0. }).collect());
    let mut mask = vec![0.; m * h * t];
    for batch in 0..b {
        mask[((batch * h + 2) * t + 41) * t + 7] = 15.;
    }
    let mask = constant(mask);
    let zero = constant(vec![0.]);
    let mut weights = vec![0.; d * d];
    for j in 0..d {
        weights[j * d + j] = 1.;
    }
    let weights = constant(weights);
    let scale = constant(vec![1.; w]);
    let mut emit = |op, src| {
        let dst = p.slots.len();
        p.slots.push(Slot {
            size: len,
            initial: None,
        });
        p.steps.push(Step { op, src, dst, len });
        dst
    };
    let rotary = || Op::RotaryEmbedding {
        heads: h,
        width: w,
        positions: 2,
    };
    let attention = || Op::MultiHeadAttention {
        batch: b,
        tokens: t,
        heads: h,
        kv_heads: h,
        width: w,
        scale: 0.125,
    };
    let q = emit(rotary(), vec![0, positions, cos, sin]);
    emit(attention(), vec![q, 0, 0, mask]);
    let mut x = emit(
        Op::Binary {
            kind: Binary::Add,
            shape: vec![m, d],
            a: vec![d, 1],
            b: vec![0, 0],
        },
        vec![0, zero],
    );
    for _ in 0..8 {
        x = emit(Op::MatMul { m, k: d, n: d }, vec![x, weights]);
    }
    let q = emit(rotary(), vec![x, positions, cos, sin]);
    let out = emit(attention(), vec![q, 0, 0, mask]);
    // Verify that the proof survives sub-row normalization, unary functions
    // and a residual whose other operand was proved independently.
    let y = emit(
        Op::RmsNorm {
            width: w,
            epsilon: 1e-6,
        },
        vec![out, scale],
    );
    let y = emit(Op::Map(Map::TanhGelu), vec![y]);
    let y = emit(Op::Unary(Activation::Relu), vec![y]);
    let y = emit(
        Op::Binary {
            kind: Binary::Add,
            shape: vec![m, d],
            a: vec![d, 1],
            b: vec![d, 1],
        },
        vec![x, y],
    );
    let y = emit(Op::MatMul { m, k: d, n: d }, vec![y, weights]);
    p.outputs = vec![x, q, out, y];
    p.output_shapes = vec![vec![m, d]; 4];
    p
}

#[test]
fn row_compaction_guards_and_shaders() {
    use super::super::{Kernel, runs};
    use wgpu::naga::{front::wgsl, valid};
    let count = |mut p: Plan| {
        let schedule = runs::schedule(&p);
        p.reuse();
        runs::lower(&p.steps, &mut p.slots, schedule, Vec::new())
            .iter()
            .filter(|s| matches!(s.kernel, Kernel::Compact(_)))
            .count()
    };
    let mut p = row_plan();
    assert_eq!(count(p.clone()), 10);
    let schedule = runs::schedule(&p);
    p.reuse();
    let storage = |p: &Plan| p.slots.iter().map(|s| s.size).sum::<usize>();
    let original = storage(&p);
    let commands = runs::lower(&p.steps, &mut p.slots, schedule, Vec::new());
    assert_eq!(storage(&p), original + 3 * 384 + 3 + 3);
    for s in &commands {
        let (source, _) = s.kernel.generate();
        let module =
            wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
    }
    for (i, operand) in [(11, 1), (12, 3)] {
        let mut p = row_plan();
        let other = p.steps[i].src[operand];
        p.steps[i].src[operand] = p.slots.len();
        p.slots.push(p.slots[other].clone());
        assert_eq!(count(p.clone()), 8);
        // An expired temporary would alias unrelated data after arena reuse.
        p.slots[other].initial = None;
        assert!(runs::schedule(&p).is_none());
    }
    let mut p = row_plan();
    // An unproved residual operand breaks the proof for its consumer.
    let residual = p.steps.len() - 2;
    p.steps[residual].src[1] = p.input;
    assert_eq!(count(p), 9);
}

fn packed_gate_plan() -> Plan {
    packed_gate_batch(3)
}

fn packed_gate_batch(batch: usize) -> Plan {
    let mut p = row_plan_batch(128, batch);
    let (m, k, n) = (batch * 128, 384, 512);
    let mut weight = |rows: usize, cols: usize, seed: usize| {
        let id = p.slots.len();
        let mut data = vec![0.; rows * cols];
        for i in 0..cols {
            data[(i * seed % rows) * cols + i] = 0.5625;
            data[((i * seed + 17) % rows) * cols + i] = -0.3125;
        }
        p.slots.push(Slot {
            size: data.len(),
            initial: Some(data),
        });
        id
    };
    let a = weight(k, n, 3);
    let b = weight(k, n, 7);
    let c = weight(n, k, 11);
    let mut emit = |op, src, len| {
        let dst = p.slots.len();
        p.slots.push(Slot {
            size: len,
            initial: None,
        });
        p.steps.push(Step { op, src, dst, len });
        dst
    };
    let x = p.outputs[3];
    let gate = emit(Op::MatMul { m, k, n }, vec![x, a], m * n);
    let up = emit(Op::MatMul { m, k, n }, vec![x, b], m * n);
    let act = emit(Op::Map(Map::TanhGelu), vec![gate], m * n);
    let mul = emit(
        Op::Binary {
            kind: Binary::Mul,
            shape: vec![m, n],
            a: vec![n, 1],
            b: vec![n, 1],
        },
        vec![act, up],
        m * n,
    );
    p.outputs[3] = emit(Op::MatMul { m, k: n, n: k }, vec![mul, c], m * k);
    p
}

#[test]
fn compact_gate_preserves_resident_formats() {
    use super::super::{Schedule, bfloat};
    for mask in [1, 2, 3] {
        let mut p = packed_gate_plan();
        let gate = p.steps.len() - 5;
        let weights = [gate, gate + 1].map(|i| p.steps[i].src[1]);
        let mut resident = bfloat::Resident::default();
        for (i, id) in weights.into_iter().enumerate() {
            p.slots[id].initial = Some(Vec::new());
            if mask & (1 << i) != 0 {
                resident.insert(id, [384, 512]);
            }
        }
        let schedule = Schedule::build_with(&mut p, &resident);
        assert!(schedule.rows.is_some());
        // Two packed weights can still share one gate dispatch.
        assert_eq!(p.steps.len(), gate + if mask == 3 { 2 } else { 5 });
        let uses = p.uses();
        let packed = bfloat::pack_with(&mut p, &uses, &schedule.stores, &resident);
        assert_eq!(packed.len(), 2); // Gate or up, plus the output projection.
        for id in weights {
            let columns = if resident.contains_key(&id) { 256 } else { 512 };
            assert_eq!(p.slots[id].size, 384 * columns);
        }
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn resize_mixed_gate_across_row_compaction_on_wgpu() -> crate::Result<()> {
    let compile = |batch, previous: &BatchState| -> crate::Result<_> {
        let mut plan = packed_gate_batch(batch);
        plan.input_shape = vec![batch, 128, 384];
        let gate = plan.steps.len() - 5;
        let slots = [
            (7, plan.steps[gate].src[1]),
            (9, plan.steps[gate + 1].src[1]),
        ];
        // A single low bit forces the second projection to stay FP32.
        let up = plan.slots[slots[1].1].initial.as_mut().unwrap();
        up[0] = f32::from_bits(up[0].to_bits() | 1);
        if !previous.reused.is_empty() {
            for (_, id) in slots {
                plan.slots[id].initial = Some(Vec::new());
            }
        }
        let mut next = BatchState::default();
        let runner = Wgpu.compile_batch(
            ImportedPlan(plan),
            &mut BatchWeights {
                batch,
                slots: &slots,
                previous,
                next: &mut next,
            },
        )?;
        Ok((runner, next))
    };
    let (_initial, previous) = compile(1, &BatchState::default())?;
    assert_eq!(previous.reused.len(), 2);
    let (mut runner, next) = compile(3, &previous)?;
    assert_eq!(next.reused.len(), 2);
    let (mut fresh, _) = compile(3, &BatchState::default())?;
    let input: Vec<_> = (0..384 * 384)
        .map(|i| (i % 19) as f32 / 32. - 0.25)
        .collect();
    let outputs = || {
        (0..4)
            .map(|_| Tensor::from_array(([384, 384], vec![0.; input.len()])))
            .collect::<crate::Result<Vec<_>>>()
    };
    let (mut actual, mut expected) = (outputs()?, outputs()?);
    runner.run(&input, &mut actual)?;
    fresh.run(&input, &mut expected)?;
    for (a, b) in actual[3].as_slice().iter().zip(expected[3].as_slice()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    Ok(())
}

#[test]
fn row_compaction_private_gate() {
    use super::super::{Kernel, projection::Store, runs};
    let p = packed_gate_plan();
    let first = p.steps.len() - 5;
    let reject = |mut p: Plan| {
        let mut s = runs::schedule(&p).unwrap();
        s.pack(&mut p, &mut []);
        assert_eq!(p.steps.len(), first + 5);
    };
    for i in first..first + 4 {
        let mut retained = p.clone();
        retained.outputs.push(p.steps[i].dst);
        retained.output_shapes.push(vec![384, 512]);
        reject(retained);
    }
    let mut shared = p.clone();
    shared.slots.push(shared.slots[p.steps[first].dst].clone());
    shared.steps.push(Step {
        op: Op::Map(Map::Abs),
        src: vec![p.steps[first].dst],
        dst: shared.slots.len() - 1,
        len: 384 * 512,
    });
    let mut s = runs::schedule(&shared).unwrap();
    s.pack(&mut shared, &mut []);
    assert_eq!(shared.steps.len(), first + 6);
    let mut broadcast = p.clone();
    if let Op::Binary { b, .. } = &mut broadcast.steps[first + 3].op {
        b[0] = 0;
    }
    reject(broadcast);
    let mut mixed = p.clone();
    mixed.steps[first + 1].src[0] = p.outputs[0];
    reject(mixed);
    let mut reversed = p.clone();
    reversed.steps[first + 3].src.swap(0, 1);
    reject(reversed);
    let mut different = p.clone();
    different.steps[first + 2].op = Op::Map(Map::Gelu);
    reject(different);
    let mut p = p;
    let mut s = runs::schedule(&p).unwrap();
    s.pack(&mut p, &mut []);
    assert_eq!(p.steps.len(), first + 2);
    p.reuse();
    let commands = runs::lower(&p.steps, &mut p.slots, Some(s), vec![]);
    let final_index = commands.len() - 1;
    let gate = &commands[final_index - 1];
    let down = &commands[final_index];
    assert!(matches!(
        gate.kernel,
        Kernel::Projection(_, Store::PackedGate)
    ));
    assert!(matches!(
        down.kernel,
        Kernel::Projection(_, Store::PackedInput)
    ));
    assert_eq!(gate.src.len(), 4);
    assert_eq!(gate.src.last(), down.src.last());
    assert_eq!(gate.dst, down.src[0]);
    assert_eq!(down.dst, p.outputs[3]);
    for cmd in &commands[first + 2..] {
        assert!(!cmd.src.contains(&cmd.dst));
        assert_staged_projection(&cmd.kernel);
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn row_compaction_packed_gate_on_wgpu() {
    check_row_compaction(packed_gate_plan());
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn row_compaction_on_wgpu() {
    check_row_compaction(row_plan());
    check_row_compaction(row_plan_width(256));
}

// The smallest schedulable row count. The last projection may read
// either a complete matrix or the compact output of a gated product.
fn row_residual_plan(width: usize, first: bool, gated: bool) -> Plan {
    let mut p = if gated {
        packed_gate_plan()
    } else {
        row_plan()
    };
    let projection = p.steps.last_mut().unwrap();
    let Op::MatMul { m, k, .. } = projection.op else {
        unreachable!()
    };
    let len = m * width;
    let mut constant = |data: Vec<f32>| {
        let id = p.slots.len();
        p.slots.push(Slot {
            size: data.len(),
            initial: Some(data),
        });
        id
    };
    let mut weights = vec![0.; k * width];
    // Column zero is +0 before normalization. Its negative scale and
    // -0 residual exercise the sign of a rounded zero product.
    for j in 1..width {
        weights[(j * 11 % k) * width + j] = 0.625;
        weights[((j * 7 + 1) % k) * width + j] = -0.375;
    }
    projection.op = Op::MatMul { m, k, n: width };
    projection.src[1] = constant(weights);
    projection.len = len;
    let scale = constant((0..width).map(|j| (j % 17) as f32 / 8. - 0.75).collect());
    // Each original row has its own residual, even when the projection
    // input repeats. A run index must never replace this row offset.
    let skip = constant(
        (0..len)
            .map(|i| {
                if i % width == 0 {
                    -0.0
                } else {
                    (i / width) as f32 / 512. + (i % width % 5) as f32 / 16.
                }
            })
            .collect(),
    );
    p.slots[projection.dst].size = len;
    let norm = p.slots.len();
    let sum = norm + 1;
    p.slots.extend([
        Slot {
            size: len,
            initial: None,
        },
        Slot {
            size: len,
            initial: None,
        },
    ]);
    let input = projection.dst;
    p.steps.push(Step {
        op: Op::RmsNorm {
            width,
            epsilon: 0.00029,
        },
        src: vec![input, scale],
        dst: norm,
        len,
    });
    let shape = vec![3, 128, width];
    let strides = vec![128 * width, width, 1];
    p.steps.push(Step {
        op: Op::Binary {
            kind: Binary::Add,
            shape: shape.clone(),
            a: strides.clone(),
            b: strides,
        },
        src: if first {
            vec![skip, norm]
        } else {
            vec![norm, skip]
        },
        dst: sum,
        len,
    });
    p.outputs[3] = sum;
    p.output_shapes[3] = shape;
    p
}

#[test]
fn row_compaction_normalized_residual() {
    use super::super::{Kernel, projection::Store, runs};
    for (width, first, gated) in [
        (256, false, false),
        (320, true, false),
        (448, false, true),
        (576, true, true),
    ] {
        let mut p = row_residual_plan(width, first, gated);
        let mut schedule = runs::schedule(&p).unwrap();
        schedule.pack(&mut p, &mut []);
        p.reuse();
        let commands = runs::lower(&p.steps, &mut p.slots, Some(schedule), vec![]);
        let tail = &commands[commands.len() - 2..];
        let (mat, sum) = (&tail[0], &tail[1]);
        assert!(matches!(
            (&mat.kernel, gated),
            (Kernel::Projection(_, Store::PackedOutput), false)
                | (Kernel::Projection(_, Store::PackedBoth), true)
        ));
        let expected = if first {
            runs::Residual::Left
        } else {
            runs::Residual::Right
        };
        assert!(matches!(sum.kernel, Kernel::NormResidual(_, side) if side == expected));
        assert_eq!(mat.dst, sum.src[0]);
        assert_eq!(sum.src.len(), 4);
        assert_eq!(mat.src.last(), sum.src.last());
        assert_eq!(sum.dst, p.outputs[3]);
        assert_eq!(p.slots[sum.src[2]].size, 384 * width);
        for cmd in tail {
            assert!(!cmd.src.contains(&cmd.dst));
            assert_staged_projection(&cmd.kernel);
        }
        let (shader, grid) = sum.kernel.program();
        let source = shader.text;
        assert_eq!(grid, [384, 1]);
        assert_eq!(p.slots[sum.src[3]].size, 2 * 384 + 3 + 3);
        assert!(source.contains(if first { "skip[o]+y" } else { "y+skip[o]" }));
    }
}

#[test]
fn row_compaction_residual_requires_private_full_rows() {
    use super::super::{Kernel, runs};
    let p = row_residual_plan(320, false, false);
    let add = p.steps.len() - 1;
    let reject = |mut p: Plan| {
        let mut schedule = runs::schedule(&p).unwrap();
        let len = p.steps.len();
        schedule.pack(&mut p, &mut []);
        assert_eq!(p.steps.len(), len);
        p.reuse();
        let commands = runs::lower(&p.steps, &mut p.slots, Some(schedule), vec![]);
        assert!(
            !commands
                .iter()
                .any(|c| matches!(c.kernel, Kernel::NormResidual(..)))
        );
    };
    for i in [add - 2, add - 1] {
        let id = p.steps[i].dst;
        let mut visible = p.clone();
        visible.outputs.push(id);
        visible.output_shapes.push(vec![384, 320]);
        reject(visible);
        let mut shared = p.clone();
        let dst = shared.slots.len();
        shared.slots.push(p.slots[id].clone());
        shared.steps.push(Step {
            op: Op::Map(Map::Abs),
            src: vec![id],
            dst,
            len: p.slots[id].size,
        });
        reject(shared);
    }
    for i in [add - 1, add] {
        let mut short = p.clone();
        short.steps[i].len -= 1;
        reject(short);
    }
    let mut parts = p.clone();
    if let Op::RmsNorm { width, .. } = &mut parts.steps[add - 1].op {
        *width = 160;
    }
    reject(parts);
    let mut broadcast = p.clone();
    if let Op::Binary { b, .. } = &mut broadcast.steps[add].op {
        b[0] = 0;
    }
    reject(broadcast);
    let mut short = p;
    let skip = short.steps[add].src[1];
    short.slots[skip].size -= 1;
    reject(short);
}

#[test]
fn row_compaction_stops_after_unproved_residual() {
    use super::super::{Kernel, runs};
    let mut p = row_residual_plan(384, true, false);
    let mut last = p.steps[p.steps.len() - 3].clone();
    last.src[0] = p.outputs[3];
    last.dst = p.slots.len();
    p.slots.push(Slot {
        size: last.len,
        initial: None,
    });
    p.outputs.push(last.dst);
    p.output_shapes.push(vec![384, 384]);
    p.steps.push(last);
    let mut schedule = runs::schedule(&p).unwrap();
    schedule.pack(&mut p, &mut []);
    p.reuse();
    let commands = runs::lower(&p.steps, &mut p.slots, Some(schedule), vec![]);
    let sum = &commands[commands.len() - 2];
    let next = commands.last().unwrap();
    assert!(matches!(
        sum.kernel,
        Kernel::NormResidual(_, runs::Residual::Left)
    ));
    assert!(matches!(next.kernel, Kernel::Standard(_)));
    assert_eq!(sum.dst, p.outputs[3]);
    assert_eq!(next.src[0], sum.dst);
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn row_compaction_normalized_residual_on_wgpu() {
    // Compare every result bitwise to the unfused graph, alternating
    // repeated, all-distinct and repeated inputs on the same sessions.
    check_row_compaction(row_residual_plan(256, false, false));
    check_row_compaction(row_residual_plan(512, true, true));
    check_row_compaction(row_residual_plan(320, false, false));
    check_row_compaction(row_residual_plan(576, true, true));
}

#[test]
fn compact_weights_require_private_lossless_constants() {
    use super::super::{Kernel, Schedule, projection::Store};
    let packed = |mut p: Plan| {
        let mut schedule = Schedule::build(&mut p);
        let uses = p.uses();
        schedule.bfloat = super::super::bfloat::pack(&mut p, &uses, &schedule.stores);
        p.reuse();
        let commands = schedule.lower(&p.steps, &mut p.slots);
        let mut count = 0;
        for c in commands {
            if let Kernel::Bfloat(step, store) = c.kernel {
                let Op::MatMul { k, n, .. } = step.op else {
                    unreachable!()
                };
                let panels = if matches!(store, Store::PackedGate) {
                    2
                } else {
                    1
                };
                for &w in &step.src[1..=panels] {
                    assert_eq!(p.slots[w].size, k * n / 2);
                    assert_eq!(p.slots[w].initial.as_ref().unwrap().len(), k * n / 2);
                }
                assert_staged_projection(&c.kernel);
                count += panels;
            }
        }
        count
    };
    let p = packed_gate_plan();
    // The repeated projections share a matrix. Only the two gated
    // projections and their private output matrix own their constants.
    assert_eq!(packed(p.clone()), 3);
    let last = p.steps.len() - 1;
    let down = p.steps[last].src[1];
    let up = p.steps[last - 3].src[1];
    let mut visible = p.clone();
    visible.outputs.push(down);
    visible.output_shapes.push(vec![512, 384]);
    assert_eq!(packed(visible), 2);
    // One bit in the last element prevents packing both gate weights.
    let mut mixed = p;
    *mixed.slots[up]
        .initial
        .as_mut()
        .unwrap()
        .last_mut()
        .unwrap() = f32::from_bits(1.0f32.to_bits() + 1);
    assert_eq!(packed(mixed), 1);
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn compact_weights_preserve_every_component_on_wgpu() {
    // Exercise decoding during the shared-memory read and during prefetch.
    for m in [67, 257] {
        let (k, n) = (384, 256);
        let x: Vec<_> = (0..m * k).map(|i| (i % 29) as f32 - 14.0).collect();
        let w: Vec<_> = (0..k * n)
            .map(|i| ((i * 11 + i / 7) % 47) as f32 / 64.0 - 0.25)
            .collect();
        let mut expected = vec![0.0; m * n];
        for r in 0..m {
            for p in 0..k {
                for j in 0..n {
                    expected[r * n + j] += x[r * k + p] * w[p * n + j];
                }
            }
        }
        check(Op::MatMul { m, k, n }, &[&x, &w], &expected);
    }
}

fn check_row_compaction(p: Plan) {
    let shapes = p.output_shapes.clone();
    let width = p.input_shape[1];
    let schedule = super::super::runs::schedule(&p);
    assert!(schedule.is_some());
    let mut dense = p.clone();
    // Remove only the unused leading attention to disable scheduling.
    // Keep every operation contributing to an output identical, including
    // the seed addition (x + 0 can change the sign of a negative zero).
    dense.steps.remove(1);
    let mut baseline = Wgpu.compile_imported(ImportedPlan(dense)).unwrap();
    let mut compact = Wgpu.compile_imported(ImportedPlan(p)).unwrap();
    // Unequal run counts, complete sequences, then a short final tile.
    for lengths in [[33, 42, 87], [128, 128, 128], [0, 3, 4]] {
        let x: Vec<_> = (0..384 * width)
            .map(|i| {
                let r = i / width;
                let col = i % width;
                let key = if r % 128 >= lengths[r / 128] { 0 } else { r };
                ((key * 7 + col * 3 + key / 13) % 29) as f32 / 32. - 0.5
            })
            .collect();
        let outputs = || {
            shapes
                .iter()
                .map(|shape| Tensor {
                    typed: Default::default(),
                    shape: shape.clone(),
                    data: vec![f32::NAN; shape.iter().product()],
                })
                .collect::<Vec<_>>()
        };
        let mut expected = outputs();
        let mut actual = outputs();
        baseline.run(&x, &mut expected).unwrap();
        compact.run(&x, &mut actual).unwrap();
        for (lhs, rhs) in actual.iter().zip(&expected) {
            for (a, b) in lhs.as_slice().iter().zip(rhs.as_slice()) {
                assert!(a.is_finite() && b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn row_compaction_distinguishes_signed_zero_on_wgpu() {
    // Read the integer map back directly. A later FP32 projection could
    // erase the sign and hide an incorrectly merged pair of rows.
    let (rows, t, heads, hidden) = (384, 128, 3, 4);
    let len = 2 * rows + 3 + rows / t;
    let mut pos = vec![0.; rows];
    let mut bias = vec![0.; rows * heads * t];
    pos[t + 29] = -0.;
    bias[((2 * heads + 2) * t + 93) * t + t - 1] = -0.;
    let slot = |size| Slot {
        size,
        initial: None,
    };
    let p = Plan {
        slots: vec![
            slot(rows * hidden),
            Slot {
                size: rows,
                initial: Some(pos),
            },
            Slot {
                size: bias.len(),
                initial: Some(bias),
            },
            slot(rows),
            slot(len),
        ],
        steps: vec![],
        input: 0,
        input_shape: vec![rows, hidden],
        outputs: vec![4],
        output_shapes: vec![vec![len]],
    };
    let commands = super::super::runs::map([0, 1, 2], 3, rows, t, heads, hidden);
    let (adapter, device, queue) = Wgpu::open().unwrap();
    let mut exec =
        Wgpu::portable(&p, &commands, adapter, device, queue, &Default::default()).unwrap();
    let mut out = Tensor {
        typed: Default::default(),
        shape: vec![len],
        data: vec![0.; len],
    };
    let mut data = vec![0.; rows * hidden];
    data[15 * hidden + hidden - 1] = -0.;
    exec.run(&data, std::slice::from_mut(&mut out)).unwrap();
    let get = |i: usize| out.data[i].to_bits() as usize;
    let starts = [0, 15, 16, 128, 157, 158, 256, 349, 350, rows];
    assert_eq!(get(0), starts.len() - 1);
    for (i, offset) in [0, 3, 6, 9].into_iter().enumerate() {
        assert_eq!(get(2 * rows + 2 + i), offset);
    }
    for (i, &start) in starts.iter().enumerate() {
        assert_eq!(get(1 + i), start);
    }
    for (run, span) in starts.windows(2).enumerate() {
        for row in span[0]..span[1] {
            assert_eq!(get(rows + 2 + row), run, "inverse row {row}");
        }
    }
}

fn normalized_plan() -> Plan {
    let len = 2 * 17 * 3 * 256;
    let empty = Slot {
        size: len,
        initial: None,
    };
    let constant = |v: Vec<f32>| Slot {
        size: v.len(),
        initial: Some(v),
    };
    let values = |n, seed: usize| (0..n).map(|i| (i * seed % 97) as f32 / 64. - 0.5).collect();
    Plan {
        slots: vec![
            empty.clone(),
            constant(values(256, 5)),
            empty.clone(),
            constant((0..34).map(|i| (i % 5) as f32 - 1.).collect()),
            constant(values(3 * 128, 11)),
            constant(values(3 * 128, 13)),
            empty,
        ],
        input: 0,
        input_shape: vec![2, 17, 3, 256],
        outputs: vec![6],
        output_shapes: vec![vec![2, 17, 3, 256]],
        steps: vec![
            Step {
                op: Op::RmsNorm {
                    width: 256,
                    epsilon: 0.000317,
                },
                src: vec![0, 1],
                dst: 2,
                len,
            },
            Step {
                op: Op::RotaryEmbedding {
                    heads: 3,
                    width: 256,
                    positions: 3,
                },
                src: vec![2, 3, 4, 5],
                dst: 6,
                len,
            },
        ],
    }
}

#[test]
fn normalized_heads_require_a_private_intermediate() {
    use super::super::{heads, runs};
    use wgpu::naga::{front::wgsl, valid};
    let mut p = normalized_plan();
    p.outputs.push(2);
    assert!(heads::fuse(&mut p).is_empty());
    p.outputs.pop();
    let rotated = heads::fuse(&mut p);
    assert!(matches!(
        rotated.as_slice(),
        [(0, heads::Transform::Normalized { .. })]
    ));
    assert_eq!(p.steps[0].src, [0, 3, 4, 5, 1]);
    p.reuse();
    let commands = runs::lower(&p.steps, &mut p.slots, None, rotated);
    let (source, grid) = commands[0].kernel.generate();
    assert_eq!(grid, [102, 1]);
    let module =
        wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
        .validate(&module)
        .unwrap();
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn normalized_heads_on_wgpu() {
    let p = normalized_plan();
    let x: Vec<_> = (0..p.slots[0].size)
        .map(|i| (i % 113) as f32 / 64. - 0.625)
        .collect();
    let eval = |mut runner: Box<dyn Executable>| {
        let mut out = Tensor {
            typed: Default::default(),
            shape: vec![2, 17, 3, 256],
            data: vec![f32::NAN; x.len()],
        };
        runner.run(&x, std::slice::from_mut(&mut out)).unwrap();
        out.data
    };
    let expected = eval(Wgpu.compile(&p).unwrap());
    let actual = eval(Wgpu.compile_imported(ImportedPlan(p)).unwrap());
    for (a, b) in actual.into_iter().zip(expected) {
        assert!((a - b).abs() <= 2e-6 * (1. + b.abs()), "{a} vs {b}");
    }
}

#[test]
fn normalization_fusion_keeps_dependencies_and_shared_results() {
    use super::super::heads;
    let mut p = normalized_plan();
    let len = p.steps[0].len;
    p.slots.push(Slot {
        size: len,
        initial: None,
    });
    p.steps.insert(
        1,
        Step {
            op: Op::Map(Map::Abs),
            src: vec![2],
            dst: 7,
            len,
        },
    );
    assert!(heads::fuse(&mut p).is_empty());
    assert_eq!(p.steps.len(), 3);
    // A separate node may produce positions between normalization
    // and rotation. The fused operation must run after that node.
    p.slots[7].size = 34;
    p.steps[1].src[0] = 3;
    p.steps[1].len = 34;
    p.steps[2].src[1] = 7;
    let fused = heads::fuse(&mut p);
    assert!(matches!(
        fused.as_slice(),
        [(1, heads::Transform::Normalized { .. })]
    ));
    assert_eq!(p.steps[0].dst, 7);
    assert_eq!(p.steps[1].src, [0, 7, 4, 5, 1]);
}

#[test]
fn square_projection_preserves_the_batched_grid() {
    use super::super::Kernel;
    let (m, k, n) = (833usize, 384, 640);
    let step = Step {
        op: Op::MatMul { m, k, n },
        src: vec![0, 1],
        dst: 2,
        len: 3 * m * n,
    };
    let kernel = Kernel::Standard(&step);
    let (_, grid) = kernel.program();
    assert_eq!(grid, [10, 3 * 14]);
    assert_staged_projection(&kernel);
}

#[test]
fn only_fully_staged_tiles_omit_the_workgroup_clear() {
    use super::super::Kernel;
    let project = |m: usize, k: usize, n: usize| Step {
        op: Op::MatMul { m, k, n },
        src: vec![0, 1],
        dst: 2,
        len: m * n,
    };
    for (m, k, n) in [
        (65, 128, 68),
        (201, 384, 384),
        (514, 768, 1024),
        (129, 384, 4096),
        (1537, 1536, 256),
    ] {
        let step = project(m, k, n);
        assert_staged_projection(&Kernel::Standard(&step));
    }
    let step = project(7, 128, 64);
    assert!(Kernel::Standard(&step).program().0.clear_workgroup);
    let reduction = Step {
        op: Op::LayerNorm {
            width: 384,
            epsilon: 1e-6,
        },
        src: vec![0, 1, 2],
        dst: 3,
        len: 384 * 33,
    };
    assert!(Kernel::Standard(&reduction).program().0.clear_workgroup);
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn short_matrices_preserve_batches_tails_and_cancellation_on_wgpu() {
    for (m, k, n) in [(1, 256, 64), (5, 513, 80), (2, 319, 128), (3, 512, 512)] {
        let x: Vec<_> = (0..2 * m * k).map(|i| (i % 31) as f32 - 15.).collect();
        let b: Vec<_> = (0..2 * k * n)
            .map(|i| ((i * 3 + i / 5) % 17) as f32 - 8.)
            .collect();
        let expected: Vec<f32> = (0..2 * m * n)
            .map(|i| {
                let row = i / n;
                (0..k)
                    .map(|j| x[row * k + j] * b[(row / m * k + j) * n + i % n])
                    .sum()
            })
            .collect();
        check(Op::MatMul { m, k, n }, &[&x, &b], &expected);
    }
    // Pair lane 0 with lane 128 before adding lane 64. The other
    // order loses the small term in every output column.
    let mut x = vec![0.; 256];
    x[0] = 33_554_432.;
    x[64] = 1.;
    x[128] = -33_554_432.;
    check(
        Op::MatMul {
            m: 1,
            k: 256,
            n: 64,
        },
        &[&x, &vec![1.; 256 * 64]],
        &[1.; 64],
    );
}

fn short_activation(m: usize, k: usize, n: usize, activation: Activation) -> Plan {
    let len = m * n;
    let mut slots = [m * k, k * n, len, n, len, len].map(|size| Slot {
        size,
        initial: None,
    });
    let bias = [-90.0f32, -1.00001, -1., -0.99999, 0., 1., 90.];
    slots[1].initial = Some((0..k * n).map(|i| 1. + (i % n % 3) as f32).collect());
    slots[3].initial = Some(bias.into_iter().cycle().take(n).collect());
    Plan {
        input: 0,
        input_shape: vec![m, k],
        outputs: vec![5],
        output_shapes: vec![vec![m, n]],
        slots: slots.into(),
        steps: vec![
            Step {
                op: Op::MatMul { m, k, n },
                src: vec![0, 1],
                dst: 2,
                len,
            },
            Step {
                op: Op::Binary {
                    kind: Binary::Add,
                    shape: vec![m, n],
                    a: vec![n, 1],
                    b: vec![0, 1],
                },
                src: vec![2, 3],
                dst: 4,
                len,
            },
            Step {
                op: Op::Unary(activation),
                src: vec![4],
                dst: 5,
                len,
            },
        ],
    }
}

fn sum_then_divide(width: usize, inner: usize) -> Plan {
    let mut slots = [width * inner, inner, 1, inner].map(|size| Slot {
        size,
        initial: None,
    });
    slots[2].initial = Some(vec![width as f32]);
    Plan {
        input: 0,
        input_shape: vec![width, inner],
        outputs: vec![3],
        output_shapes: vec![vec![inner]],
        slots: slots.into(),
        steps: vec![
            Step {
                op: Op::Reduce {
                    kind: Reduction::Sum,
                    width,
                    inner,
                },
                src: vec![0],
                dst: 1,
                len: inner,
            },
            Step {
                op: Op::Binary {
                    kind: Binary::Div,
                    shape: vec![inner],
                    a: vec![1],
                    b: vec![0],
                },
                src: vec![1, 2],
                dst: 3,
                len: inner,
            },
        ],
    }
}

#[test]
fn short_activation_and_mean_grids_validate_after_reuse() {
    use super::super::Schedule;
    use wgpu::naga::{front::wgsl, valid};
    let check = |mut p: Plan, groups: u32| {
        super::super::fuse_stores(&mut p);
        let schedule = Schedule::build(&mut p);
        p.reuse();
        let commands = schedule.lower(&p.steps, &mut p.slots);
        assert_eq!(commands.len(), 1);
        let c = &commands[0];
        assert!(!c.src.contains(&c.dst));
        assert_eq!(c.dst, p.outputs[0]);
        let (source, grid) = c.kernel.generate();
        assert_eq!(grid, [groups, 1]);
        let module =
            wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
    };
    check(short_activation(1, 1, 1, Activation::Identity), 1);
    check(short_activation(3, 127, 43, Activation::Silu), 2);
    check(short_activation(1, 1, 65535, Activation::Relu), 512);
    check(short_activation(16, 128, 512, Activation::Sigmoid), 8192);
    check(short_activation(5, 259, 65, Activation::Relu), 325);
    check(sum_then_divide(256, 7), 7);
    check(sum_then_divide(259, 256), 64);
}

#[test]
fn short_activation_and_mean_require_exact_private_edges() {
    use super::super::projection;
    for (m, k, n) in [(17, 127, 16), (2, 128, 513), (16, 1, 4096)] {
        let mut p = short_activation(m, k, n, Activation::Relu);
        assert!(projection::fuse(&mut p, &mut []).is_empty());
    }
    for case in 0..6 {
        let mut p = short_activation(3, 127, 7, Activation::Silu);
        match case {
            0 => p.outputs.push(2),
            1 => p.outputs.push(4),
            2 => p.slots[3].initial = None,
            3 => p.slots[1].initial = None,
            4 => {
                p.steps[1].src.reverse();
                if let Op::Binary { a, b, .. } = &mut p.steps[1].op {
                    std::mem::swap(a, b);
                }
            }
            _ => p.steps[0].op = Op::MatMul { m: 1, k: 127, n: 7 },
        }
        assert!(projection::fuse(&mut p, &mut []).is_empty());
        assert_eq!(p.steps.len(), 3);
    }
    for case in 0..5 {
        let mut p = sum_then_divide(257, 3);
        match case {
            0 => p = sum_then_divide(255, 3),
            1 => p = sum_then_divide(256, 65536),
            2 => p.outputs.push(1),
            3 => p.slots[2].initial = Some(vec![256.]),
            _ => p.steps[1].src.reverse(),
        }
        super::super::fuse_stores(&mut p);
        assert_eq!(p.steps.len(), 2);
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn short_activation_and_mean_match_unfused_on_wgpu() -> crate::Result<()> {
    for p in [
        short_activation(3, 127, 17, Activation::Relu),
        short_activation(1, 128, 17, Activation::Sigmoid),
        short_activation(5, 259, 64, Activation::Silu),
        sum_then_divide(259, 256),
    ] {
        let mut x = vec![0.; p.slots[0].size];
        let (width, stride) = match p.steps[0].op {
            Op::MatMul { k, .. } => (k, 1),
            Op::Reduce { width, inner, .. } => (width, inner),
            _ => unreachable!(),
        };
        // The long tree pairs lanes 0 and 128 before lane 64. Adding the
        // bias before the tree would round it away on the first row.
        x[0] = 1.;
        if width >= 256 {
            x[0] = 33_554_432.;
            x[64 * stride] = 1.;
            x[128 * stride] = -33_554_432.;
        }
        if x.len() > width {
            *x.last_mut().unwrap() = -2.;
        }
        let shape = &p.output_shapes[0];
        let make = || Tensor::from_array((shape.clone(), vec![f32::NAN; shape.iter().product()]));
        let mut actual = [make()?];
        let mut expected = [make()?];
        let mut reference = Wgpu.compile(&p)?;
        let mut fused = Wgpu.compile_imported(ImportedPlan(p))?;
        for _ in 0..2 {
            reference.run(&x, &mut expected)?;
            fused.run(&x, &mut actual)?;
            for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!((a - b).abs() <= 2e-6 * (1. + b.abs()), "{a} versus {b}");
            }
            x.reverse();
        }
    }
    Ok(())
}

#[test]
fn fully_covered_dispatches_share_pipelines_across_batch_sizes() {
    use crate::gpu::Kernel;
    let map = |len| {
        super::generate(&Step {
            op: Op::Map(Map::Neg),
            len,
            src: vec![0],
            dst: 1,
        })
    };
    assert_eq!(map(512).0, map(1024).0);
    assert_ne!(map(512).1, map(1024).1);
    assert_ne!(map(511).0, map(512).0);
    assert_ne!(map(512).0, map(128 * 65_536).0);

    let filter = |b, w, side| {
        let c = Conv {
            input: [b, 64, w, 128],
            output: [b, 64, w, 128],
            stride: [1, 1],
            pad: [side / 2; 2],
            groups: 1,
            activation: Activation::Silu,
            kernel: [side; 2],
        };
        if side == 3 {
            Kernel::Winograd(c).generate()
        } else {
            super::generate(&Step {
                op: Op::Conv(c),
                len: c.output.iter().product(),
                src: vec![0, 1, 2],
                dst: 3,
            })
        }
    };
    for side in [1, 3] {
        let (source, grid) = filter(4, 64, side);
        let (other, larger) = filter(8, 64, side);
        assert_eq!(source, other);
        assert_ne!(grid, larger);
    }
}
