use crate::{backend::*, cpu::Cpu, value::Tensor};

const ROWS: usize = 16;
const K: usize = 200;
const H: usize = 208;
const C: usize = 192;
const SELECTED: usize = 6;

fn values(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 17 + (i % 31) * (i % 79)) % 127) as f32 * 0.002 - 0.125)
        .collect()
}

fn tensor(p: &mut Plan, len: usize, initial: Option<Vec<f32>>) -> usize {
    let id = p.slots.len();
    p.slots.push(Slot { size: len, initial });
    id
}

fn emit(p: &mut Plan, op: Op, src: &[usize], len: usize) -> usize {
    let dst = tensor(p, len, None);
    p.steps.push(Step {
        op,
        src: src.to_vec(),
        dst,
        len,
    });
    dst
}

fn mat(p: &mut Plan, input: usize, k: usize, n: usize) -> usize {
    let w = tensor(p, k * n, Some(values(k * n)));
    emit(p, Op::MatMul { m: ROWS, k, n }, &[input, w], ROWS * n)
}

fn binary(p: &mut Plan, x: usize, n: usize, kind: Binary, skip: Option<usize>) -> usize {
    let y = skip.unwrap_or_else(|| tensor(p, n, Some(values(n))));
    let op = Op::Binary {
        kind,
        shape: vec![ROWS, n],
        a: vec![n, 1],
        b: vec![if skip.is_some() { n } else { 0 }, 1],
    };
    emit(p, op, &[x, y], ROWS * n)
}

fn retain(p: &mut Plan, id: usize) {
    p.outputs.push(id);
    p.output_shapes.push(vec![2, 8, C]);
}

// Two samples with eight rows each. Both projections see the same input,
// but the residual branch is shorter and has a different channel width.
// Start with ordinary operators so Cpu::compile is an unfused reference.
fn graph() -> Plan {
    let mut p = Plan {
        slots: vec![],
        steps: vec![],
        input: 0,
        input_shape: vec![2, 8, K],
        outputs: vec![],
        output_shapes: vec![vec![2, 3, C]],
    };
    let x = tensor(&mut p, ROWS * K, None);
    let skip = mat(&mut p, x, K, C);
    let up = mat(&mut p, x, K, H);
    let up = binary(&mut p, up, H, Binary::Add, None);
    let up = emit(&mut p, Op::Map(Map::Gelu), &[up], ROWS * H);
    let down = mat(&mut p, up, H, C);
    let down = binary(&mut p, down, C, Binary::Add, None);
    let down = binary(&mut p, down, C, Binary::Mul, None);
    let y = binary(&mut p, down, C, Binary::Add, Some(skip));
    let width = C / 2;
    let scale = tensor(&mut p, width, Some(values(width)));
    let bias = tensor(&mut p, width, Some(values(width)));
    let y = emit(
        &mut p,
        Op::LayerNorm {
            width,
            epsilon: 1e-5,
        },
        &[y, scale, bias],
        ROWS * C,
    );
    let gain = tensor(&mut p, C, Some(values(C)));
    let y = emit(
        &mut p,
        Op::RmsNorm {
            width: C,
            epsilon: 1e-5,
        },
        &[y, gain],
        ROWS * C,
    );
    let y = emit(&mut p, Op::Unary(Activation::Relu), &[y], ROWS * C);
    let ix = tensor(&mut p, 3, Some(vec![-1., 2., -1.]));
    let output = emit(
        &mut p,
        Op::Gather {
            width: 8,
            inner: C,
            indices: 3,
        },
        &[y, ix],
        SELECTED * C,
    );
    p.outputs.push(output);
    p
}

fn gathers(p: &Plan) -> Vec<(usize, usize)> {
    p.steps
        .iter()
        .filter_map(|s| match s.op {
            Op::Gather {
                inner,
                width: 8,
                indices: 3,
            } => {
                assert_eq!(s.len, SELECTED * inner);
                assert_eq!(p.slots[s.dst].size, s.len);
                assert_eq!(
                    p.slots[s.src[1]].initial.as_deref(),
                    Some(&[-1., 2., -1.][..])
                );
                Some((s.src[0], inner))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn shared_boundary_is_gathered_once_after_post_fusion() {
    let mut p = graph();
    let outputs = p.outputs.clone();
    post::fuse(&mut p);
    assert_eq!(gathers(&p), [(p.input, K)]);
    let first = &p.steps[0];
    assert!(matches!(first.op, Op::Gather { .. }));
    assert_eq!(p.steps[1].src[0], first.dst);
    assert_eq!(p.steps[2].src[0], first.dst);
    assert_eq!(p.outputs, outputs);
    assert_eq!(p.steps.last().unwrap().dst, outputs[0]);
    assert!(
        p.steps
            .iter()
            .any(|s| matches!(s.op, Op::BiasGelu { width: H, .. }))
    );
    assert!(p.steps.iter().any(
        |s| matches!(s.op, Op::BiasResidual { scaled: true, .. }) && s.src[2] == p.steps[1].dst
    ));
    for s in &p.steps[1..] {
        assert_eq!(p.slots[s.dst].size, s.len);
        if let Op::MatMul { m, n, .. } = s.op {
            assert_eq!((m, s.len), (SELECTED, SELECTED * n));
        }
    }
}

#[test]
fn visible_branch_keeps_all_rows_and_gets_a_separate_gather() {
    for outside_consumer in [false, true] {
        let mut p = graph();
        let skip = p.steps[0].dst;
        if outside_consumer {
            let extra = emit(&mut p, Op::Map(Map::Neg), &[skip], ROWS * C);
            retain(&mut p, extra);
        } else {
            retain(&mut p, skip);
        }
        let mut rewritten = p.clone();
        post::fuse(&mut rewritten);
        assert_eq!(rewritten.slots[skip].size, ROWS * C);
        assert!(matches!(rewritten.steps[0].op, Op::MatMul { m: ROWS, .. }));
        let mut got = gathers(&rewritten);
        got.sort_unstable();
        assert_eq!(got, [(p.input, K), (skip, C)]);
        check(&p, &Cpu { threads: 2 });
    }
}

#[test]
fn retained_result_and_dynamic_indices_stop_selection() {
    let mut p = graph();
    let root = p.steps.last().unwrap().src[0];
    retain(&mut p, root);
    check(&p, &Cpu { threads: 2 });
    post::fuse(&mut p);
    assert_eq!(gathers(&p), [(root, C)]);

    let mut p = graph();
    let index = p.steps.last().unwrap().src[1];
    p.slots[index].initial = None;
    post::fuse(&mut p);
    assert!(matches!(p.steps.last().unwrap().op, Op::Gather { .. }));
}

#[test]
fn rejects_mismatched_skips_cross_row_norms_and_batched_matrices() {
    // Isolate each guard on the already fused suffix.
    let mut original = graph();
    let gather = original.steps.pop().unwrap();
    post::fuse(&mut original);
    original.steps.push(gather);
    let root = original.steps.last().unwrap().src[0];
    let unchanged = |mut p: Plan| {
        super::push_gathers(&mut p);
        assert_eq!(gathers(&p), [(root, C)]);
    };
    let residual = original
        .steps
        .iter()
        .position(|s| matches!(s.op, Op::BiasResidual { .. }))
        .unwrap();
    let mut p = original.clone();
    p.slots[p.steps[residual].src[2]].size -= 1;
    unchanged(p);
    let mut p = original.clone();
    p.steps[residual].op = Op::BiasResidual {
        width: C / 2,
        scaled: true,
    };
    unchanged(p);

    let mut p = original.clone();
    let gain = tensor(&mut p, 2 * C, Some(values(2 * C)));
    let norm = p
        .steps
        .iter_mut()
        .find(|s| matches!(s.op, Op::RmsNorm { .. }))
        .unwrap();
    norm.op = Op::RmsNorm {
        width: 2 * C,
        epsilon: 1e-5,
    };
    norm.src[1] = gain;
    unchanged(p);

    let mut p = original;
    let w = tensor(&mut p, 2 * H * C, Some(values(2 * H * C)));
    let mat = &mut p.steps[residual - 1];
    mat.op = Op::MatMul {
        m: ROWS / 2,
        k: H,
        n: C,
    };
    mat.src[1] = w;
    unchanged(p);
}

fn check(p: &Plan, backend: &dyn Backend) {
    let mut reference = Cpu { threads: 2 }.compile(p).unwrap();
    let mut selected = backend.compile_imported(ImportedPlan(p.clone())).unwrap();
    let mut input = values(ROWS * K);
    for _ in 0..2 {
        let run = |exec: &mut dyn Executable| {
            let mut out: Vec<_> = p
                .output_shapes
                .iter()
                .map(|shape| Tensor {
                    data: vec![f32::NAN; shape.iter().product()],
                    shape: shape.clone(),
                    typed: Default::default(),
                })
                .collect();
            exec.run(&input, &mut out).unwrap();
            out
        };
        let expected = run(reference.as_mut());
        let actual = run(selected.as_mut());
        for sample in expected[0].data.as_chunks::<{ 3 * C }>().0 {
            assert_eq!(&sample[..C], &sample[2 * C..]);
            assert_ne!(&sample[..C], &sample[C..2 * C]);
        }
        assert_ne!(&expected[0].data[..C], &expected[0].data[3 * C..4 * C]);
        for (a, b) in actual.iter().zip(&expected) {
            for (&x, &y) in a.data.iter().zip(&b.data) {
                assert!(
                    (x - y).abs() <= 1e-4 * (1. + y.abs()),
                    "got {x}, expected {y}"
                );
            }
        }
        input.reverse();
    }
}

#[test]
fn selected_rows_match_unfused_cpu() {
    check(&graph(), &Cpu { threads: 2 });
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn selected_rows_match_unfused_cpu_on_wgpu() {
    check(&graph(), &crate::gpu::Wgpu);
}

#[test]
fn malformed_constant_indices_do_not_move() {
    let original = graph();
    let last = original.steps.last().unwrap();
    let index = last.src[1];
    for ids in [
        vec![0., 1.],
        vec![0., 1., 2., 3.],
        vec![0., f32::NAN, 1.],
        vec![0., f32::INFINITY, 1.],
        vec![0., 1.5, 1.],
        vec![0., -9., 1.],
        vec![0., 8., 1.],
    ] {
        let mut p = original.clone();
        p.slots[index] = Slot {
            size: ids.len(),
            initial: Some(ids),
        };
        post::fuse(&mut p);
        assert_eq!(p.steps.last().unwrap().src, last.src);
        assert!(matches!(p.steps[0].op, Op::MatMul { m: ROWS, .. }));
    }
    let mut p = original.clone();
    p.slots[index].initial = Some(vec![-8., 0., 7.]);
    post::fuse(&mut p);
    assert!(matches!(p.steps[0].op, Op::Gather { inner: K, .. }));
}
