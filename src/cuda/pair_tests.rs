use super::{Cuda, KERNELS, abi, fuse, schedule};
use crate::{
    Result, Tensor,
    backend::{Activation, Backend, Conv, ImportedPlan, Op, Plan, Slot, Step},
};

// The final tile has one row. A group boundary can cross a four-row store.
const W: usize = 41;
const M: usize = 3 * 51 * W;
const CASES: [(usize, usize, bool); 5] = [
    (32, 32, false),
    (32, 128, false),
    (32, 32, true),
    (32, 128, true),
    (304, 344, true),
];

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * seed + i / 7) % 97) as f32 / 103. - 0.45)
        .collect()
}

fn graph(k: usize, n: usize, transpose: bool) -> Plan {
    let c = n / 2;
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let constant = |size, seed| Slot {
        size,
        initial: Some(values(size, seed)),
    };
    let input = [3, 51, W, k];
    let mut p = Plan {
        slots: vec![
            empty(M * k),
            constant(k * n, 13),
            constant(n, 29),
            empty(M * n),
        ],
        input: 0,
        input_shape: input.to_vec(),
        outputs: vec![],
        output_shapes: vec![],
        steps: vec![Step {
            op: Op::Conv(Conv {
                input,
                output: [3, 51, W, n],
                kernel: [1, 1],
                stride: [1, 1],
                pad: [0, 0],
                groups: 1,
                activation: Activation::Silu,
            }),
            src: vec![0, 1, 2],
            dst: 3,
            len: M * n,
        }],
    };
    let mut output = |op, shape: Vec<usize>| {
        let dst = p.slots.len();
        let len = shape.iter().product();
        p.slots.push(empty(len));
        p.steps.push(Step {
            op,
            src: vec![3],
            dst,
            len,
        });
        p.outputs.push(dst);
        p.output_shapes.push(shape);
    };
    if transpose {
        let shape = vec![M / W, 2, W, c];
        output(
            Op::Permute {
                shape: shape.clone(),
                strides: vec![W * n, c, n, 1],
            },
            shape,
        );
    } else {
        for from in [0, c] {
            output(
                Op::Copy {
                    rows: M,
                    width: c,
                    from,
                    to: 0,
                    src_pitch: n,
                    dst_pitch: c,
                },
                vec![M, c],
            );
        }
    }
    p
}

fn lower(p: &Plan) -> Result<Vec<schedule::Launch>> {
    let (ops, _) = schedule::lower(p, &[])?;
    Ok(fuse::fuse(&fuse::consumers(p).1, ops))
}

#[test]
fn paired_outputs_require_a_private_complete_partition() -> Result<()> {
    for (k, n, transpose) in CASES {
        let mut p = graph(k, n, transpose);
        let ops = lower(&p)?;
        abi::verify(&[KERNELS], &ops)?;
        assert_eq!(ops.len(), 1);
        let op = &ops[0];
        assert_eq!(op.entry, "matmul_pair");
        let (right, w) = if transpose { (4, W as u32) } else { (5, 0) };
        assert_eq!(op.buffers, [0, 1, 2, 4, right]);
        assert_eq!(op.params, [M as u32, k as u32, n as u32, 1, w]);
        assert_eq!(op.blocks as usize, M.div_ceil(64) * n.div_ceil(64));
        assert_eq!(op.threads, 128);

        p.outputs.push(3);
        p.output_shapes.push(vec![M, n]);
        assert_eq!(lower(&p)?.len(), p.steps.len());
    }
    Ok(())
}

#[test]
fn paired_outputs_reject_aliases_and_incompatible_layouts() -> Result<()> {
    let reject = |p: &Plan, edit: fn(&mut [schedule::Launch])| -> Result<()> {
        let (mut ops, _) = schedule::lower(p, &[])?;
        edit(&mut ops);
        assert_eq!(fuse::fuse(&fuse::consumers(p).1, ops).len(), p.steps.len());
        Ok(())
    };
    let split = graph(32, 128, false);
    reject(&split, |ops| ops.swap(1, 2))?;
    reject(&split, |ops| ops[2].params[4] += 4)?;
    reject(&split, |ops| ops[2].params[2] -= 4)?;
    reject(&split, |ops| ops[2].buffers[1] = 4)?;
    reject(&split, |ops| ops[1].buffers[1] = 0)?;
    let transpose = graph(32, 32, true);
    reject(&transpose, |ops| ops[1].params[0] = 0)?;
    reject(&transpose, |ops| ops[1].params[0] += 1)?;
    reject(&transpose, |ops| ops[1].params[2] *= 2)?;
    reject(&transpose, |ops| ops[0].blocks = 95)?;
    // Leave compact grids, split-K candidates and long copies unchanged.
    for (k, n, transpose) in [(304, 256, true), (768, 344, true), (304, 344, false)] {
        let p = graph(k, n, transpose);
        assert_eq!(lower(&p)?.len(), p.steps.len());
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn paired_outputs_replay_like_separate_cuda_launches() -> Result<()> {
    for (k, n, transpose) in CASES {
        let p = graph(k, n, transpose);
        let outputs = || {
            p.output_shapes
                .iter()
                .map(|shape| {
                    Tensor::from_array((shape.clone(), vec![f32::NAN; shape.iter().product()]))
                })
                .collect::<Result<Vec<_>>>()
        };
        let (mut expected, mut actual) = (outputs()?, outputs()?);
        let mut plain = Cuda.compile(&p)?;
        let mut paired = Cuda.compile_imported(ImportedPlan(p))?;
        for seed in [11, 23] {
            let x = values(M * k, seed);
            plain.run(&x, &mut expected)?;
            paired.run(&x, &mut actual)?;
            for (j, (a, b)) in expected.iter().zip(&actual).enumerate() {
                for (i, (&x, &y)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
                    assert!(x.is_finite());
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "n={n} transpose={transpose} output {j}[{i}]"
                    );
                }
            }
        }
    }
    Ok(())
}
