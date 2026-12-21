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
    let layout = memory::Layout::imported(&mut planned, &kernels)?;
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
    let _ = memory::Layout::imported(&mut p, &kernels)?;
    assert_eq!(p.steps[0].len, ROWS * 64);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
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
