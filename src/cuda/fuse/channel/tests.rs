use crate::{
    Result, Tensor,
    backend::{Activation, Backend, Binary, ImportedPlan, Op, Plan, Slot, Step},
    cuda::{Cuda, KERNELS, abi, fuse, schedule},
};

// Three independent heads. A separate branch reads the original V and
// must survive fusion without changing either of the returned tensors.
fn graph(q: usize, t: usize) -> Plan {
    let scores = 3 * q * t;
    let input = 3 * q * 32;
    let values = 3 * 32 * t;
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let constant = |seed| Slot {
        size: values,
        initial: Some(
            (0..values)
                .map(|i| (i * seed % 79) as f32 / 73. - 0.5)
                .collect(),
        ),
    };
    let step = |op, src, dst, len| Step { op, src, dst, len };
    let transpose = |m, n| Op::Permute {
        shape: vec![3, n, m],
        strides: vec![m * n, 1, n],
    };
    Plan {
        slots: vec![
            empty(input),
            constant(17),
            constant(5),
            Slot {
                size: 1,
                initial: Some(vec![-0.3125]),
            },
            empty(scores),
            empty(scores),
            empty(scores),
            empty(scores),
            empty(input),
            empty(values),
            empty(values),
        ],
        input: 0,
        input_shape: vec![3, q, 32],
        outputs: vec![8, 10],
        output_shapes: vec![vec![3, 32, q], vec![3, t, 32]],
        steps: vec![
            step(Op::MatMul { m: q, k: 32, n: t }, vec![0, 1], 4, scores),
            step(transpose(32, t), vec![2], 9, values),
            step(
                Op::Binary {
                    kind: Binary::Mul,
                    shape: vec![scores],
                    a: vec![1],
                    b: vec![0],
                },
                vec![4, 3],
                5,
                scores,
            ),
            step(Op::Softmax { axis: t, inner: 1 }, vec![5], 6, scores),
            step(Op::Unary(Activation::Relu), vec![9], 10, values),
            step(transpose(q, t), vec![6], 7, scores),
            step(Op::MatMul { m: 32, k: t, n: q }, vec![2, 7], 8, input),
        ],
    }
}

#[test]
fn channel_attention_keeps_branches_and_requires_private_scores() -> Result<()> {
    let p = graph(24, 768);
    let (_, counts) = fuse::consumers(&p);
    let lower = || schedule::lower(&p, &[]).map(|(ops, _)| ops);
    let ops = fuse::fuse(&counts, lower()?);
    abi::verify(&[KERNELS], &ops)?;
    assert_eq!(ops.len(), 3);
    assert_eq!(ops[0].buffers, [2, 9]);
    assert_eq!(ops[1].buffers, [9, 10]);
    assert_eq!(ops[2].entry, "channel_attention32");
    assert_eq!((ops[2].blocks, ops[2].threads), (9, 256));
    assert_eq!(ops[2].buffers, [0, 1, 2, 3, 8]);
    assert_eq!(ops[2].params, [24, 768]);
    for i in [0, 2, 3, 5] {
        let mut visible = counts.clone();
        visible[i] += 1;
        assert_eq!(fuse::fuse(&visible, lower()?).len(), 7);
    }
    for (i, j, slot) in [(1, 1, 0), (4, 1, 3), (6, 3, 1), (6, 1, 6), (3, 1, 4)] {
        let mut ops = lower()?;
        ops[i].buffers[j] = slot;
        assert_eq!(fuse::fuse(&counts, ops).len(), 7);
    }
    for (i, j, value) in [(2, 3, 2), (3, 2, 2), (5, 0, 32), (6, 1, 256)] {
        let mut ops = lower()?;
        ops[i].params[j] = value;
        assert_eq!(fuse::fuse(&counts, ops).len(), 7);
    }
    for p in [graph(20, 256), graph(32, 272)] {
        let (_, counts) = fuse::consumers(&p);
        assert_eq!(fuse::fuse(&counts, schedule::lower(&p, &[])?.0).len(), 7);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn channel_attention_matches_unfused_cuda_in_all_key_groups() -> Result<()> {
    for (q, t) in [(24, 256), (56, 512), (40, 768), (72, 1024)] {
        let p = graph(q, t);
        let make = || -> Result<Vec<_>> {
            p.output_shapes
                .iter()
                .map(|shape| {
                    Tensor::from_array((shape.clone(), vec![f32::NAN; shape.iter().product()]))
                })
                .collect()
        };
        let (mut reference, mut actual) = (make()?, make()?);
        let input: Vec<_> = (0..p.slots[0].size)
            .map(|i| (i % 41) as f32 / 31. - 0.5)
            .collect();
        Cuda.compile(&p)?.run(&input, &mut reference)?;
        Cuda.compile_imported(ImportedPlan(p))?
            .run(&input, &mut actual)?;
        for (a, b) in actual.iter().zip(reference.iter()) {
            for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
                assert!(y.is_finite());
                assert_eq!(x.to_bits(), y.to_bits(), "queries={q}, tokens={t}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn channel_attention_replays_with_changed_scalar_and_independent_heads() -> Result<()> {
    const Q: usize = 16;
    const T: usize = 256;
    let mut p = graph(Q, T);
    p.input = 3;
    p.input_shape = vec![1];
    p.slots[3].initial = None;
    let mut query = vec![0.; p.slots[0].size];
    for row in query.as_chunks_mut::<32>().0 {
        row[0] = 1.;
    }
    p.slots[0].initial = Some(query);
    for id in [1, 2] {
        let data = p.slots[id].initial.as_mut().unwrap();
        data.fill(0.);
        for (h, head) in data.as_chunks_mut::<{ 32 * T }>().0.iter_mut().enumerate() {
            head[if id == 1 { h } else { h * T + h }] = 1.;
        }
    }
    p.outputs.truncate(1);
    p.output_shapes.truncate(1);
    let (_, counts) = fuse::consumers(&p);
    let ops = fuse::fuse(&counts, schedule::lower(&p, &[])?.0);
    assert_eq!(ops.last().unwrap().entry, "channel_attention32");
    let mut out = [Tensor::from_array((
        vec![3, 32, Q],
        vec![f32::NAN; 3 * 32 * Q],
    ))?];
    let mut session = Cuda.compile_imported(ImportedPlan(p))?;
    for scale in [0_f32, 8., -1.] {
        session.run(&[scale], &mut out)?;
        let probability = 1. / (1. + 255. * (-scale).exp());
        for (h, head) in out[0]
            .as_slice()
            .as_chunks::<{ 32 * Q }>()
            .0
            .iter()
            .enumerate()
        {
            for (i, &v) in head.iter().enumerate() {
                let expected = if i / Q == h { probability } else { 0. };
                assert!((v - expected).abs() < 1e-6);
            }
        }
    }
    Ok(())
}
