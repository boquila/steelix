use crate::{
    Result, Tensor,
    backend::{Backend, ImportedPlan, Op, Plan, Slot, Step},
    cuda::{Cuda, KERNELS, abi, fuse, schedule},
};

// Two independent heads. Every Q, K and V changes on replay.
fn graph(q: usize, t: usize) -> Plan {
    let queries = 2 * q * 64;
    let keys = 2 * t * 64;
    let scores = 2 * q * t;
    let len = queries + 2 * keys;
    let copy = |dst, from, width| Step {
        op: Op::Copy {
            rows: 1,
            width,
            from,
            to: 0,
            src_pitch: len,
            dst_pitch: width,
        },
        src: vec![0],
        dst,
        len: width,
    };
    Plan {
        slots: [len, queries, keys, keys, scores, scores, queries]
            .into_iter()
            .map(|size| Slot {
                size,
                initial: None,
            })
            .collect(),
        input: 0,
        input_shape: vec![len],
        outputs: vec![6],
        output_shapes: vec![vec![2, q, 64]],
        steps: vec![
            copy(1, 0, queries),
            copy(2, queries, keys),
            copy(3, queries + keys, keys),
            Step {
                op: Op::MatMul { m: q, k: 64, n: t },
                src: vec![1, 2],
                dst: 4,
                len: scores,
            },
            Step {
                op: Op::Softmax { axis: t, inner: 1 },
                src: vec![4],
                dst: 5,
                len: scores,
            },
            Step {
                op: Op::MatMul { m: q, k: t, n: 64 },
                src: vec![5, 3],
                dst: 6,
                len: queries,
            },
        ],
    }
}

#[test]
fn long_attention_requires_six_private_contiguous_groups() -> Result<()> {
    let p = graph(57, 1340);
    let (_, counts) = fuse::consumers(&p);
    let lower = || schedule::lower(&p, &[]).map(|(ops, _)| ops);
    let ops = fuse::fuse(&counts, lower()?);
    abi::verify(&[KERNELS], &ops)?;
    assert_eq!(ops.len(), 4);
    assert_eq!(ops[3].entry, "attention64_long");
    assert_eq!(ops[3].buffers, [1, 2, 3, 6]);
    assert_eq!(ops[3].params, [57, 1340]);
    assert_eq!((ops[3].blocks, ops[3].threads), (16, 384));
    for i in [3, 4] {
        let mut visible = counts.clone();
        visible[i] += 1;
        assert_eq!(fuse::fuse(&visible, lower()?).len(), 6);
    }
    for (i, j, value) in [(3, 3, 0), (4, 2, 2), (4, 0, 57), (5, 1, 1344)] {
        let mut ops = lower()?;
        ops[i].params[j] = value;
        assert_eq!(fuse::fuse(&counts, ops).len(), 6);
    }
    for i in [3, 5] {
        let mut ops = lower()?;
        ops[i].blocks += 1;
        assert_eq!(fuse::fuse(&counts, ops).len(), 6);
    }
    for id in 1..=5 {
        let mut ops = lower()?;
        *ops[5].buffers.last_mut().unwrap() = id;
        assert_eq!(fuse::fuse(&counts, ops).len(), 6);
    }
    for t in [1280, 1351, 1540] {
        let p = graph(57, t);
        assert_eq!(fuse::fuse(&counts, schedule::lower(&p, &[])?.0).len(), 6);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn long_attention_replays_like_separate_products_bit_for_bit() -> Result<()> {
    for (q, t) in [(16, 1288), (17, 1284), (32, 1320), (77, 1452), (67, 1536)] {
        let p = graph(q, t);
        let len = p.slots[0].size;
        let (_, counts) = fuse::consumers(&p);
        let ops = fuse::fuse(&counts, schedule::lower(&p, &[])?.0);
        assert_eq!(ops[3].entry, "attention64_long");
        let mut separate = Cuda.compile(&p)?;
        let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
        let output = || Tensor::from_array(([2, q, 64], vec![f32::NAN; 2 * q * 64]));
        let (mut reference, mut actual) = ([output()?], [output()?]);
        for seed in [11, 23] {
            let x: Vec<_> = (0..len)
                .map(|i| ((i * seed + i / 7) % 97) as f32 / 101. - 0.5)
                .collect();
            separate.run(&x, &mut reference)?;
            fused.run(&x, &mut actual)?;
            for (a, b) in actual[0].as_slice().iter().zip(reference[0].as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits(), "queries={q}, tokens={t}");
            }
        }
    }
    Ok(())
}
