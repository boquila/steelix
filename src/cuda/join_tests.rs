use super::{Cuda, KERNELS, TENSOR, abi, fuse, layout, matrix, schedule, storage};
use crate::{
    Result, Tensor,
    backend::{Activation, Backend, Conv, ImportedPlan, Op, Plan, Slot, Step},
    cpu::Cpu,
};

const ROWS: usize = 2 * 7 * 11;
const CASES: &[(&[usize], usize)] = &[
    (&[16, 32], 20),
    (&[16, 32, 208], 68),
    (&[192, 112], 36),
    (&[64, 112, 96], 100),
    (&[16, 240, 16], 68),
    (&[256, 256, 240], 16),
    (&[80, 160, 144], 228),
];

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * seed + i / 7) % 61) as f32 / 128. - 0.25)
        .collect()
}

// Split a live input and join its channel groups in reverse order. Every
// source changes on replay. Both the sample boundary and last tile are partial.
fn graph(parts: &[usize], n: usize) -> Plan {
    let k: usize = parts.iter().sum();
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let constant = |size, seed| Slot {
        size,
        initial: Some(values(size, seed)),
    };
    let mut slots = vec![
        empty(ROWS * k),
        empty(ROWS * k),
        constant(k * n, 13),
        constant(n, 17),
        empty(ROWS * n),
    ];
    let mut steps = Vec::new();
    let mut copies = Vec::new();
    let mut offset = 0;
    for &width in parts {
        let id = slots.len();
        slots.push(empty(ROWS * width));
        let copy = |src, dst, from, to, src_pitch, dst_pitch| Step {
            op: Op::Copy {
                rows: ROWS,
                width,
                from,
                to,
                src_pitch,
                dst_pitch,
            },
            src: vec![src],
            dst,
            len: ROWS * dst_pitch,
        };
        steps.push(copy(0, id, k - offset - width, 0, k, width));
        copies.push(copy(id, 1, 0, offset, width, k));
        offset += width;
    }
    steps.extend(copies);
    steps.push(Step {
        op: Op::Conv(Conv {
            input: [2, 7, 11, k],
            output: [2, 7, 11, n],
            kernel: [1, 1],
            stride: [1, 1],
            pad: [0, 0],
            groups: 1,
            activation: Activation::Silu,
        }),
        src: vec![1, 2, 3],
        dst: 4,
        len: ROWS * n,
    });
    Plan {
        slots,
        steps,
        input: 0,
        input_shape: vec![2, 7, 11, k],
        outputs: vec![4],
        output_shapes: vec![vec![2, 7, 11, n]],
    }
}

#[test]
fn joined_convolution_requires_a_private_complete_partition() {
    let reject = |mut p: Plan| {
        let count = p.steps.len();
        assert!(layout::fuse(&mut p).is_empty());
        assert_eq!(p.steps.len(), count);
    };
    let p = graph(&[16, 32], 64);
    let mut visible = p.clone();
    visible.outputs.push(1);
    visible.output_shapes.push(visible.input_shape.clone());
    reject(visible);
    let mut shared = p.clone();
    shared.steps.push(Step {
        op: Op::Unary(Activation::Relu),
        src: vec![1],
        dst: shared.slots.len(),
        len: ROWS * 48,
    });
    shared.slots.push(shared.slots[1].clone());
    reject(shared);
    for offset in [0, 15, 17] {
        let mut bad = p.clone();
        let Op::Copy { to, .. } = &mut bad.steps[3].op else {
            unreachable!()
        };
        *to = offset;
        reject(bad);
    }
    let mut strided = p;
    let Op::Copy { src_pitch, .. } = &mut strided.steps[2].op else {
        unreachable!()
    };
    *src_pitch = 32;
    reject(strided);
    let mut aliased = graph(&[64, 32], 64);
    aliased.steps[4].dst = 5;
    reject(aliased);
    reject(graph(&[8, 24], 64));
    reject(graph(&[16; 4], 64));
    reject(graph(&[16, 32], 63));
    reject(graph(&[384, 384], 64));
    let mut near_limit = graph(&[384, 368], 64);
    assert_eq!(layout::fuse(&mut near_limit).len(), 1);
}

#[test]
fn removing_join_copies_remaps_later_attention() -> Result<()> {
    let mut p = graph(&[16, 32], 128);
    let attention = crate::backend::attention::interleaved_plan(2, 2, 77, 77, 0.125);
    let offset = p.slots.len() - 1;
    let remap = |id| if id == 0 { 4 } else { id + offset };
    p.slots.extend(attention.slots.into_iter().skip(1));
    for mut step in attention.steps {
        step.src.iter_mut().for_each(|id| *id = remap(*id));
        step.dst = remap(step.dst);
        p.steps.push(step);
    }
    p.outputs[0] = remap(attention.outputs[0]);
    p.output_shapes = attention.output_shapes;
    let layouts = layout::fuse(&mut p);
    let p = storage::prepare(ImportedPlan(p))?;
    let (mut ops, _) = schedule::lower(&p, &[])?;
    layout::apply(&p, &mut ops, layouts);
    assert_eq!(ops[2].entry, "matmul_join");
    let last = ops.last().unwrap();
    assert_eq!((last.entry, last.params[2]), ("attention64", 2));
    Ok(())
}

#[test]
fn joined_tiles_keep_live_inputs_and_match_the_kernel_signatures() -> Result<()> {
    for &(parts, n) in CASES {
        let k: usize = parts.iter().sum();
        let mut p = graph(parts, n);
        let joins = layout::fuse(&mut p);
        let widths = [parts[0] as u32, parts[1] as u32];
        assert_eq!(joins.len(), 1);
        let (_, counts) = fuse::consumers(&p);
        let p = storage::prepare(ImportedPlan(p))?;
        let step = &p.steps[parts.len()];
        assert!(!step.src.contains(&step.dst));
        for processors in [1, 32] {
            let (mut ops, _) = schedule::lower(&p, &[])?;
            layout::apply(&p, &mut ops, joins.clone());
            let ops = fuse::fuse(&counts, ops);
            let (ops, scratch) = matrix::split(ops, p.slots.len(), processors);
            abi::verify(&[KERNELS, TENSOR], &ops)?;
            assert_eq!(scratch, 0);
            assert_eq!(ops.len(), parts.len() + 1);
            let op = &ops[parts.len()];
            let (entry, rows, cols) = if processors == 32 && k <= 256 {
                ("matmul_join_short", 16, 32)
            } else if processors == 32 {
                ("matmul_join_square", 32, 32)
            } else {
                ("matmul_join", 64, 64)
            };
            assert_eq!((op.entry, op.threads), (entry, 128));
            assert_eq!(op.blocks as usize, ROWS.div_ceil(rows) * n.div_ceil(cols));
            let s = &step.src;
            assert_eq!(
                op.buffers,
                [s[0], s[3], *s.get(4).unwrap_or(&s[0]), s[1], s[2], step.dst]
            );
            assert_eq!(
                op.params,
                [ROWS as u32, k as u32, n as u32, 1, widths[0], widths[1]]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn joined_convolutions_replay_against_cpu_and_unfused_cuda() -> Result<()> {
    for &(parts, n) in CASES {
        let p = graph(parts, n);
        let len = p.slots[p.input].size;
        let mut cpu = Cpu { threads: 1 }.compile(&p)?;
        let mut direct = Cuda.compile(&p)?;
        let mut joined = Cuda.compile_imported(ImportedPlan(p))?;
        let out = || Tensor::from_array(([2, 7, 11, n], vec![f32::NAN; ROWS * n]));
        let (mut reference, mut plain, mut actual) = ([out()?], [out()?], [out()?]);
        for seed in [11, 23, 11] {
            let x = values(len, seed);
            cpu.run(&x, &mut reference)?;
            direct.run(&x, &mut plain)?;
            joined.run(&x, &mut actual)?;
            let fused = actual[0].as_slice().iter().map(|v| v.to_bits());
            let unfused = plain[0].as_slice().iter().map(|v| v.to_bits());
            assert!(fused.eq(unfused), "{parts:?} seed={seed}");
            for (i, (&a, &b)) in actual[0]
                .as_slice()
                .iter()
                .zip(reference[0].as_slice())
                .enumerate()
            {
                assert!(
                    (a - b).abs() <= 2e-5 * (1. + b.abs()),
                    "{parts:?} seed={seed} output[{i}] CUDA {a}, CPU {b}"
                );
            }
        }
    }
    Ok(())
}

// the same live input as a reshape, with a different number of channels.
fn resized_graph() -> Plan {
    let input = [3, 13, 19, 64];
    let output = [3, 26, 38, 132];
    let rows = 3 * 26 * 38;
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let filled = |size| Slot {
        size,
        initial: Some(values(size, 17)),
    };
    let copy = |id, width, to| Step {
        op: Op::Copy {
            rows,
            width,
            from: 0,
            to,
            src_pitch: width,
            dst_pitch: 80,
        },
        src: vec![id],
        dst: 2,
        len: rows * 80,
    };
    Plan {
        slots: vec![
            empty(rows * 16),
            empty(rows * 64),
            empty(rows * 80),
            filled(80 * 132),
            filled(132),
            empty(rows * 132),
        ],
        steps: vec![
            Step {
                op: Op::Resize {
                    input,
                    scale: [2, 2],
                },
                src: vec![0],
                dst: 1,
                len: rows * 64,
            },
            copy(1, 64, 0),
            copy(0, 16, 64),
            Step {
                op: Op::Conv(Conv {
                    input: [3, 26, 38, 80],
                    output,
                    kernel: [1, 1],
                    stride: [1, 1],
                    pad: [0, 0],
                    groups: 1,
                    activation: Activation::Silu,
                }),
                src: vec![2, 3, 4],
                dst: 5,
                len: rows * 132,
            },
        ],
        input: 0,
        input_shape: input.to_vec(),
        outputs: vec![5],
        output_shapes: vec![output.to_vec()],
    }
}

#[test]
fn resized_join_matches_private_twofold_expansions() -> Result<()> {
    let lower = |mut p: Plan| -> Result<_> {
        let layouts = layout::fuse(&mut p);
        let (_, counts) = fuse::consumers(&p);
        let p = storage::prepare(ImportedPlan(p))?;
        let (mut ops, _) = schedule::lower(&p, &[])?;
        layout::apply(&p, &mut ops, layouts);
        let (ops, _) = matrix::split(fuse::fuse(&counts, ops), p.slots.len(), 80);
        abi::verify(&[KERNELS, TENSOR], &ops)?;
        Ok(ops)
    };
    let ops = lower(resized_graph())?;
    assert_eq!(ops.len(), 1);
    let op = &ops[0];
    assert_eq!(
        (op.entry, op.threads, op.blocks),
        ("matmul_join_resize", 128, 141)
    );
    assert_eq!(op.buffers, [0, 0, 3, 4, 5]);
    assert_eq!(op.params, [2964, 80, 132, 1, 64, 38]);

    let mut retained = resized_graph();
    retained.outputs.push(1);
    retained.output_shapes.push(vec![3, 26, 38, 64]);
    assert_eq!(lower(retained)?[0].entry, "resize");
    // Same flattened lengths after a no-copy reshape, different sampling.
    for (input, scale) in [([3, 13, 19, 64], [1, 4]), ([3, 13, 38, 32], [2, 2])] {
        let mut p = resized_graph();
        p.steps[0].op = Op::Resize { input, scale };
        assert_eq!(lower(p)?[0].entry, "resize");
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn resized_join_matches_separate_cuda_on_partial_image_and_channel_tiles() -> Result<()> {
    let p = resized_graph();
    let len = p.slots[0].size;
    let out = || Tensor::from_array(([3, 26, 38, 132], vec![f32::NAN; 2964 * 132]));
    let (mut expected, mut actual) = ([out()?], [out()?]);
    let mut original = Cuda.compile(&p)?;
    let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
    for seed in [11, 23, 11] {
        let x = values(len, seed);
        original.run(&x, &mut expected)?;
        fused.run(&x, &mut actual)?;
        for (&a, &b) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
            assert!(a.is_finite());
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    Ok(())
}
