use super::*;

const B: usize = 8;
const H: usize = 64;
const W: usize = 128;
const ROWS: usize = B * H * W;

fn graph() -> Plan {
    let buf = |n| Slot {
        size: n,
        initial: None,
    };
    let constant = |x: Vec<f32>| Slot {
        size: x.len(),
        initial: Some(x),
    };
    let conv = |ic, oc| {
        Op::Conv(Conv {
            input: [B, H, W, ic],
            output: [B, H, W, oc],
            kernel: [1, 1],
            stride: [1, 1],
            pad: [0, 0],
            groups: 1,
            activation: Activation::Identity,
        })
    };
    let piece = |from, to| Step {
        op: Op::Copy {
            rows: ROWS,
            width: 1,
            from,
            to,
            src_pitch: 64,
            dst_pitch: 2,
        },
        src: vec![3],
        dst: 4,
        len: 2 * ROWS,
    };
    Plan {
        slots: vec![
            buf(ROWS),
            constant((1..=64).map(|i| i as f32).collect()),
            constant(vec![0.; 64]),
            buf(ROWS * 64),
            buf(2 * ROWS),
            constant(vec![1.; 16]),
            constant(vec![0.; 8]),
            buf(8 * ROWS),
            constant(vec![1.]),
            buf(8 * ROWS),
            buf(B * 8),
        ],
        input: 0,
        input_shape: vec![B, H, W, 1],
        steps: vec![
            Step {
                op: conv(1, 64),
                src: vec![0, 1, 2],
                dst: 3,
                len: ROWS * 64,
            },
            piece(0, 0),
            piece(63, 1),
            Step {
                op: conv(2, 8),
                src: vec![4, 5, 6],
                dst: 7,
                len: ROWS * 8,
            },
            Step {
                op: Op::Binary {
                    kind: Binary::Add,
                    shape: vec![B, H, W, 8],
                    a: vec![H * W * 8, W * 8, 8, 1],
                    b: vec![0; 4],
                },
                src: vec![7, 8],
                dst: 9,
                len: ROWS * 8,
            },
            Step {
                op: Op::Reduce {
                    kind: Reduction::Sum,
                    width: H * W,
                    inner: 8,
                },
                src: vec![9],
                dst: 10,
                len: B * 8,
            },
        ],
        outputs: vec![4, 10],
        output_shapes: vec![vec![B, H, W, 2], vec![B, 8]],
    }
}

#[test]
fn tiles_preserve_multipart_outputs_and_rejoin_before_reduction() -> Result<()> {
    let p = graph();
    let mut planned = p.clone();
    let mut kernels = vec![Kernel::Generic; p.steps.len()];
    let layout = memory::Layout::imported(&mut planned, &kernels, vec![])?;
    assert_eq!(planned.steps[0].len, ROWS * 64 / B);
    assert_eq!(planned.slots[4].size, 2 * ROWS);
    let (_, commands) = layout.lower(&mut planned, &mut kernels)?;
    assert_eq!(commands.len(), 5 * B + 1);
    assert_eq!(kernels.len(), commands.len());
    assert_eq!(commands.last().unwrap().len, B * 8);
    let mut runner = Cpu { threads: 2 }.compile_imported(ImportedPlan(p))?;
    let mut output = [
        Tensor::from_array(([B, H, W, 2], vec![f32::NAN; ROWS * 2]))?,
        Tensor::from_array(([B, 8], vec![f32::NAN; B * 8]))?,
    ];
    for scale in [1., -1.] {
        let input: Vec<_> = (0..ROWS)
            .map(|i| scale * ((i / (H * W) + i % 3 + 1) as f32))
            .collect();
        runner.run(&input, &mut output)?;
        for (&x, row) in input.iter().zip(output[0].as_slice().as_chunks::<2>().0) {
            assert_eq!(*row, [x, 64. * x]);
        }
        for (image, row) in input
            .as_chunks::<{ H * W }>()
            .0
            .iter()
            .zip(output[1].as_slice().as_chunks::<8>().0)
        {
            let sum = image.iter().map(|&x| 65. * x + 1.).sum::<f32>();
            assert_eq!(*row, [sum; 8]);
        }
    }
    Ok(())
}

#[test]
fn reject_shared_dynamic_broadcast_and_cross_sample_copies() {
    let mut p = graph();
    p.steps[4].src[1] = 0;
    assert!(!independent(&p.steps[4], Kernel::Generic, &p.slots, B));
    let Op::Copy { rows, .. } = &mut p.steps[1].op else {
        unreachable!()
    };
    *rows = 1;
    assert!(!independent(&p.steps[1], Kernel::Generic, &p.slots, B));
}

#[test]
fn exposed_activations_without_private_savings_stay_full_size() -> Result<()> {
    let mut p = graph();
    p.outputs.push(3);
    p.output_shapes.push(vec![B, H, W, 64]);
    let kernels = vec![Kernel::Generic; p.steps.len()];
    let _ = memory::Layout::imported(&mut p, &kernels, vec![])?;
    assert_eq!(p.steps[0].len, ROWS * 64);
    Ok(())
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn joined_needs_complete_pixel_tiles_in_each_part() {
    // Both batches fit eight-pixel tiles. Only the second still fits
    // when the scheduler divides those rows among the parts.
    let mut p = graph();
    p.slots[1] = Slot {
        size: 128,
        initial: Some(vec![1.; 128]),
    };
    let step = &mut p.steps[0];
    step.src.push(0); // Two equal fragments from the same input.
    for (width, eligible) in [(91, false), (96, true)] {
        let pixels = B * 91 * width;
        assert!(pixels.is_multiple_of(8));
        let Op::Conv(c) = &mut step.op else {
            unreachable!()
        };
        c.input = [B, 91, width, 2];
        c.output = [B, 91, width, 64];
        p.slots[0].size = pixels;
        step.len = pixels * 64;
        p.slots[3].size = step.len;
        assert_eq!(independent(step, Kernel::Joined, &p.slots, B), eligible);
    }
}

fn branched() -> Plan {
    let mut p = graph();
    p.steps.truncate(4);
    p.steps.remove(2);
    p.slots[4].size = ROWS;
    p.slots[5] = Slot {
        size: 64 * 8,
        initial: Some(vec![1.; 64 * 8]),
    };
    p.steps[1] = Step {
        op: Op::Map(Map::Neg),
        src: vec![0],
        dst: 4,
        len: ROWS,
    };
    p.steps[2].src[0] = 3;
    let Op::Conv(c) = &mut p.steps[2].op else {
        unreachable!()
    };
    c.input[3] = 64;
    p.outputs = vec![4, 7];
    p.output_shapes = vec![vec![B, H, W, 1], vec![B, H, W, 8]];
    p
}

#[test]
fn private_convolutions_cross_an_independent_branch() -> Result<()> {
    let p = branched();
    let mut planned = p.clone();
    let mut kernels = vec![Kernel::Generic; planned.steps.len()];
    group(&mut planned, &mut kernels);
    assert_eq!(planned.steps[1].dst, 7);
    assert_eq!(planned.steps[2].dst, 4);
    let _ = memory::Layout::imported(&mut planned, &kernels, vec![])?;
    assert_eq!(planned.steps[0].len, ROWS * 64 / B);
    let mut runner = Cpu { threads: 2 }.compile_imported(ImportedPlan(p))?;
    let mut out = [
        Tensor::from_array(([B, H, W, 1], vec![f32::NAN; ROWS]))?,
        Tensor::from_array(([B, H, W, 8], vec![f32::NAN; ROWS * 8]))?,
    ];
    let input: Vec<_> = (0..ROWS).map(|i| (i / (H * W) + i % 5) as f32).collect();
    runner.run(&input, &mut out)?;
    for (i, &x) in input.iter().enumerate() {
        assert_eq!(out[0].as_slice()[i], -x);
        assert_eq!(&out[1].as_slice()[8 * i..][..8], &[2080. * x; 8]);
    }
    Ok(())
}

#[test]
fn preserve_observed_multipart_and_dynamic_edges() {
    let check = |mut p: Plan| {
        let mut kernels = vec![Kernel::Generic; p.steps.len()];
        group(&mut p, &mut kernels);
        assert_eq!(p.steps[1].dst, 4);
    };
    let mut p = branched();
    p.outputs.push(3);
    check(p);
    for id in [5, 6] {
        let mut p = branched();
        p.slots[id].initial = None;
        check(p);
    }
    // A second writer prevents reordering even when the last write
    // looks like a complete convolution.
    let mut p = branched();
    p.steps.push(p.steps[2].clone());
    check(p);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn reordered_steps_keep_their_kernel_and_sample_boundaries() -> Result<()> {
    let mut p = branched();
    // The subpixel convolution maps pairs of 32-channel runs to
    // adjacent output rows. The consumer writes planar channels.
    let Op::Conv(c) = &mut p.steps[2].op else {
        unreachable!()
    };
    c.input = [B, 2 * H, W, 32];
    c.output = c.input;
    p.steps[2].len = ROWS * 64;
    p.slots[5] = Slot {
        size: 1024,
        initial: Some(vec![1.; 1024]),
    };
    p.slots[6] = Slot {
        size: 32,
        initial: Some(vec![0.; 32]),
    };
    p.slots[7].size = ROWS * 64;
    p.output_shapes[1] = vec![B, 32, 2 * H, W];
    let mut kernels = vec![Kernel::Subpixel(2), Kernel::Generic, Kernel::ChannelsFirst];
    group(&mut p, &mut kernels);
    assert!(matches!(
        kernels.as_slice(),
        [Kernel::Subpixel(2), Kernel::ChannelsFirst, Kernel::Generic]
    ));
    let layout = memory::Layout::imported(&mut p, &kernels, vec![])?;
    let (input, commands) = layout.lower(&mut p, &mut kernels)?;
    assert_eq!(commands.len(), B * 2 + 1);
    let mut slots: Vec<_> = p.slots.iter().map(|s| vec![0.; s.size]).collect();
    let pixels = H * W;
    let width = pixels * 64;
    let start = slots[input.owner][input.range].as_ptr();
    let output = slots[p.outputs[1]].as_ptr();
    let mut scratch = None;
    for (i, pair) in kernels.as_chunks::<2>().0.iter().enumerate() {
        assert!(matches!(pair, [Kernel::Subpixel(2), Kernel::ChannelsFirst]));
        {
            let (dst, src) = commands[2 * i].split(&mut slots, &[], &[]);
            assert_eq!(src(0).as_ptr(), start.wrapping_add(i * pixels));
            assert_eq!(src(0).len(), pixels);
            assert_eq!(dst.len(), width);
            assert_eq!(dst.as_ptr(), *scratch.get_or_insert(dst.as_ptr()));
        }
        let (dst, src) = commands[2 * i + 1].split(&mut slots, &[], &[]);
        assert_eq!(Some(src(0).as_ptr()), scratch);
        assert_eq!(src(0).len(), width);
        assert_eq!(dst.as_ptr(), output.wrapping_add(i * width));
        assert_eq!(dst.len(), width);
    }
    Ok(())
}

#[test]
fn permutations_and_normalization_must_fit_complete_samples() {
    let mut p = graph();
    let mut s = Step {
        op: Op::Permute {
            shape: vec![B * 2, 64, 64],
            strides: vec![4096, 1, 64],
        },
        src: vec![0],
        dst: 4,
        len: ROWS,
    };
    p.slots[s.dst].size = ROWS;
    let accepts = |s: &Step, p: &Plan| independent(s, Kernel::Generic, &p.slots, B);
    assert!(accepts(&s, &p));
    // Same total size, but this valid transpose moves the batch axis.
    s.op = Op::Permute {
        shape: vec![B * 2, 64, 64],
        strides: vec![1, B * 2, B * 2 * 64],
    };
    assert!(!accepts(&s, &p));
    s.src.extend([1, 2]);
    for width in [64, H * W * 2] {
        for slot in &mut p.slots[1..3] {
            slot.size = width;
            slot.initial = Some(vec![1.; width]);
        }
        // Both divide the whole buffer. The larger one joins two images.
        s.op = Op::LayerNorm {
            width,
            epsilon: 1e-5,
        };
        assert_eq!(accepts(&s, &p), width == 64);
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn window_group() -> (Plan, Vec<Kernel>) {
    // One large, private convolution activates the memory threshold.
    // The following projection folds the batch into m. Window attention
    // stores the per-head token count there instead.
    let mut p = graph();
    p.steps.truncate(1);
    p.slots.truncate(4);
    let mut push = |size: usize, seed: usize| {
        let id = p.slots.len();
        let initial = (seed != 0).then(|| {
            (0..size)
                .map(|i| ((i * seed + 5) % 79) as f32 / 128. - 0.25)
                .collect()
        });
        p.slots.push(Slot { size, initial });
        id
    };
    let [gain, bias, weights] = [push(32, 5), push(32, 7), push(192, 11)];
    let [shift, scale, relative, mask] = [
        push(192, 13),
        push(1, 17),
        push(2 * 16 * 16, 19),
        push(32 * 16 * 16, 23),
    ];
    let mut add = |op, src, len| {
        let dst = push(len, 0);
        p.steps.push(Step { op, src, dst, len });
        dst
    };
    let x = add(
        Op::Copy {
            rows: B,
            width: 2048,
            from: 0,
            to: 0,
            src_pitch: H * W * 64,
            dst_pitch: 2048,
        },
        vec![3],
        B * 2048,
    );
    let x = add(
        Op::Permute {
            shape: vec![2 * B, 32, 32],
            strides: vec![1024, 1, 32],
        },
        vec![x],
        B * 2048,
    );
    let x = add(
        Op::LayerNorm {
            width: 32,
            epsilon: 1e-5,
        },
        vec![x, gain, bias],
        B * 2048,
    );
    let x = add(
        Op::MatMul {
            m: B * 1024,
            k: 2,
            n: 96,
        },
        vec![x, weights],
        B * 1024 * 96,
    );
    let dst = add(
        Op::MatMul {
            m: 16,
            k: 16,
            n: 32,
        },
        vec![x, shift, scale, relative, mask],
        B * 1024 * 32,
    );
    p.outputs = vec![dst];
    p.output_shapes = vec![vec![B, 32, 2, 16, 32]];
    let mut kernels = vec![Kernel::Generic; 5];
    kernels.push(Kernel::Window {
        groups: 32,
        heads: 2,
    });
    (p, kernels)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn windows_require_a_complete_cycle_of_constant_masks() {
    let (mut p, kernels) = window_group();
    let s = &mut p.steps[5];
    assert!(independent(s, kernels[5], &p.slots, B));
    // A flattened window axis spanning the batch cannot restart at zero.
    let flat = Kernel::Window {
        groups: 32 * B,
        heads: 2,
    };
    assert!(!independent(s, flat, &p.slots, B));
    p.slots[s.src[4]].initial = None;
    assert!(!independent(s, kernels[5], &p.slots, B));
    s.src.pop();
    assert!(independent(s, kernels[5], &p.slots, B));
    p.slots[s.src[3]].initial = None;
    assert!(!independent(s, kernels[5], &p.slots, B));
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn split_window_pipeline_matches_full_batch_after_reuse() -> Result<()> {
    let (mut p, kernels) = window_group();
    let whole = p.clone();
    let layout = memory::Layout::imported(&mut p, &kernels, vec![])?;
    assert_eq!(p.steps[0].len, H * W * 64);
    assert!(matches!(&p.steps[2].op, Op::Permute { shape, .. } if shape[0] == 2));
    assert!(matches!(p.steps[4].op, Op::MatMul { m: 1024, .. }));
    assert!(matches!(p.steps[5].op, Op::MatMul { m: 16, .. }));
    if !v::enabled() {
        return Ok(());
    }
    // Both runners use the window kernel. Only the second splits the
    // batch, avoiding dependence on the unfused implementation's rounding.
    let cpu = Cpu { threads: 2 };
    let mut reference = cpu.build(
        whole,
        Entry::Copy,
        kernels.clone(),
        memory::Layout::default(),
        &mut Packing::default(),
    )?;
    let mut split = cpu.build(p, Entry::Copy, kernels, layout, &mut Packing::default())?;
    let output = || Tensor::from_array(([B, 32, 2, 16, 32], vec![f32::NAN; B * 1024 * 32]));
    let mut a = [output()?];
    let mut b = [output()?];
    for seed in [11, 23] {
        let x: Vec<_> = (0..ROWS).map(|i| (i * seed % 97) as f32 - 40.).collect();
        reference.run(&x, &mut a)?;
        split.run(&x, &mut b)?;
        for (&v, &w) in a[0].as_slice().iter().zip(b[0].as_slice()) {
            assert!(v.is_finite());
            assert_eq!(v.to_bits(), w.to_bits());
        }
    }
    Ok(())
}
