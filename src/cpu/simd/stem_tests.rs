use super::*;

fn graph([batch, h, w]: [usize; 3], k: usize, mid: usize, oc: usize) -> Plan {
    let a = Conv {
        input: [batch, h, w, 3],
        output: [batch, h / 2, w / 2, mid],
        kernel: [k; 2],
        stride: [2; 2],
        pad: [if k == 3 { 1 } else { 2 }; 2],
        activation: Activation::Silu,
        groups: 1,
    };
    let b = Conv {
        input: a.output,
        output: [batch, h / 4, w / 4, oc],
        kernel: [3; 2],
        stride: [2; 2],
        pad: [1; 2],
        activation: Activation::Identity,
        groups: 1,
    };
    let slot = |size| Slot {
        size,
        initial: None,
    };
    let parameter = |size, seed| Slot {
        size,
        initial: Some(values(size, seed)),
    };
    let input = batch * h * w * 3;
    let first = a.output.iter().product();
    let last = b.output.iter().product();
    Plan {
        slots: vec![
            slot(input),
            slot(input),
            parameter(k * k * 3 * mid, 11),
            parameter(mid, 13),
            slot(first),
            parameter(9 * mid * oc, 17),
            parameter(oc, 19),
            slot(last),
        ],
        steps: vec![
            Step {
                op: Op::Permute {
                    shape: a.input.to_vec(),
                    strides: vec![3 * h * w, w, 1, h * w],
                },
                src: vec![0],
                dst: 1,
                len: input,
            },
            Step {
                op: Op::Conv(a),
                src: vec![1, 2, 3],
                dst: 4,
                len: first,
            },
            Step {
                op: Op::Conv(b),
                src: vec![4, 5, 6],
                dst: 7,
                len: last,
            },
        ],
        input: 0,
        input_shape: vec![batch, 3, h, w],
        outputs: vec![7],
        output_shapes: vec![b.output.to_vec()],
    }
}

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * seed + i / 7) % 113) as f32 * 0.0031 - 0.17)
        .collect()
}

fn take(p: &mut Plan) -> Option<stem::Planar> {
    let transform = p.steps.remove(0);
    p.input = transform.dst;
    stem::Planar::take(p, &transform.op)
}

#[test]
fn planar_pairs_keep_batch_edges_and_tile_order() {
    let cpu = Cpu { threads: 2 };
    for (dims, k, mid, oc) in [
        ([1, 8, 32], 3, 16, 32),
        ([2, 4, 32], 3, 32, 64),
        ([3, 12, 64], 3, 48, 96),
        ([2, 12, 32], 3, 64, 128),
        ([1, 8, 64], 3, 96, 192),
        ([4, 4, 32], 6, 80, 160),
        ([3, 12, 64], 6, 32, 64),
        ([2, 8, 32], 6, 16, 32),
    ] {
        let p = graph(dims, k, mid, oc);
        let mut candidate = p.clone();
        let stem = take(&mut candidate).unwrap();
        assert_eq!(candidate.input, p.outputs[0]);
        assert!(candidate.steps.is_empty());
        assert!(stem.scratch_len(64) > 0 && stem.scratch_len(64) <= p.slots[4].size);
        if !v::enabled() {
            continue;
        }
        // Direct compile keeps the permutation and both conventional kernels.
        // Imported compile uses the three-row ring. Nine rows on two workers
        // split the second sample and restart with a nonzero halo.
        let mut direct = cpu.compile(&p).unwrap();
        let outlet = crate::value::Outlet::typed(
            String::new(),
            p.output_shapes[0].clone(),
            crate::value::ElementType::Float32,
        );
        let mut fused = cpu.compile_imported(ImportedPlan(p.clone())).unwrap();
        let mut expected = [Tensor::buffer(&outlet)];
        let mut actual = [Tensor::buffer(&outlet)];
        for seed in [29, 37] {
            let input = values(p.slots[0].size, seed);
            direct.run(&input, &mut expected).unwrap();
            fused.run(&input, &mut actual).unwrap();
            for (i, (a, b)) in actual[0]
                .as_slice()
                .iter()
                .zip(expected[0].as_slice())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{dims:?} kernel {k} channels {mid}/{oc} at {i}"
                );
            }
        }
    }
}

#[test]
fn planar_pairs_require_private_complete_layers() {
    for mut p in [
        graph([1, 4, 32], 3, 32, 64),
        graph([2, 8, 48], 3, 32, 64),
        graph([2, 8, 32], 3, 24, 64),
        graph([2, 8, 32], 6, 32, 80),
        graph([2, 8, 32], 5, 32, 64),
    ] {
        assert!(take(&mut p).is_none());
    }
    let base = graph([2, 8, 32], 6, 80, 160);
    for id in [1, 4] {
        let mut p = base.clone();
        p.outputs.push(id);
        assert!(take(&mut p).is_none());
    }
    for id in [2, 3, 5, 6] {
        let mut p = base.clone();
        p.slots[id].initial.as_mut().unwrap().pop();
        assert!(take(&mut p).is_none());
        p.slots[id].initial = None;
        assert!(take(&mut p).is_none());
    }
    let mut p = base.clone();
    if let Op::Conv(c) = &mut p.steps[1].op {
        c.pad = [1, 1];
    }
    assert!(take(&mut p).is_none());
    let mut p = base.clone();
    if let Op::Permute { strides, .. } = &mut p.steps[0].op {
        strides.swap(1, 2);
    }
    assert!(take(&mut p).is_none());
    let mut p = base.clone();
    p.steps[2].src.push(0);
    assert!(take(&mut p).is_none());
    let mut p = base;
    p.steps[1].len -= 1;
    assert!(take(&mut p).is_none());
}
