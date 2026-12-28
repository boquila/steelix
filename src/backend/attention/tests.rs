use super::*;
use crate::{
    backend::{Activation, Backend, ImportedPlan, Slot, rotary},
    cpu::Cpu,
    value::Tensor,
};

fn optimize(p: &mut Plan) {
    fuse(p);
    crate::backend::post::fuse(p);
}

const T: usize = 129;
const D: usize = 3 * 64;
const INPUT: usize = 5;
const SCALE: f32 = -0.375;

fn data(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * seed + i / 7) % 97) as f32 / 96. - 0.5)
        .collect()
}

fn constant(p: &mut Plan, values: Vec<f32>) -> usize {
    let id = p.slots.len();
    p.slots.push(Slot {
        size: values.len(),
        initial: Some(values),
    });
    id
}

fn emit(p: &mut Plan, op: Op, src: Vec<usize>, len: usize) -> usize {
    let dst = p.slots.len();
    p.slots.push(Slot {
        size: len,
        initial: None,
    });
    p.steps.push(Step { op, src, dst, len });
    dst
}

// Nonadjacent value producer and unequal query/key lengths exercise
// both the lifetimes and independent pitches of interleaved attention.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
pub(crate) fn interleaved_plan(batch: usize, heads: usize, t: usize, q: usize, scale: f32) -> Plan {
    use crate::backend::Map;
    let v = batch * heads * t * 64;
    let n = batch * heads * q * 64;
    let mut p = Plan {
        slots: vec![Slot {
            size: v,
            initial: None,
        }],
        steps: vec![],
        input: 0,
        input_shape: vec![batch, t, heads, 64],
        outputs: vec![],
        output_shapes: vec![vec![batch, q, heads, 64]],
    };
    let x = constant(&mut p, data(n, 3));
    let key = constant(&mut p, data(v, 13));
    let permute = |shape, strides| Op::Permute { shape, strides };
    let raw = emit(&mut p, Op::Map(Map::Neg), vec![0], v);
    let value = emit(
        &mut p,
        permute(
            vec![batch, heads, t, 64],
            vec![heads * t * 64, 64, heads * 64, 1],
        ),
        vec![raw],
        v,
    );
    // If raw expires too early, this write may overwrite it.
    let query = emit(&mut p, Op::Map(Map::Abs), vec![x], n);
    let a = emit(
        &mut p,
        Op::Attention64 {
            tokens: t,
            queries: q,
            scale,
        },
        vec![query, key, value],
        n,
    );
    let result = emit(
        &mut p,
        permute(
            vec![batch, q, heads, 64],
            vec![heads * q * 64, 64, q * 64, 1],
        ),
        vec![a],
        n,
    );
    p.outputs.push(result);
    p
}

// K is [heads,64,tokens] and V is [heads,tokens,64].
fn attention(p: &mut Plan, query: usize, m: usize, t: usize) -> usize {
    let len = p.slots[query].size;
    let heads = len / (m * 64);
    let key = constant(p, data(heads * t * 64, 13));
    let value = constant(p, data(heads * t * 64, 31));
    let scale = constant(p, vec![SCALE]);
    let scores = heads * m * t;
    let dots = emit(p, Op::MatMul { m, k: 64, n: t }, vec![query, key], scores);
    let mul = emit(
        p,
        Op::Binary {
            kind: Binary::Mul,
            shape: vec![heads, m, t],
            a: vec![m * t, t, 1],
            b: vec![0; 3],
        },
        vec![dots, scale],
        scores,
    );
    let softmax = emit(p, Op::Softmax { axis: t, inner: 1 }, vec![mul], scores);
    emit(p, Op::MatMul { m, k: t, n: 64 }, vec![softmax, value], len)
}

fn rectangular(m: usize, t: usize) -> Plan {
    let mut p = Plan {
        slots: vec![Slot {
            size: 2 * m * 64,
            initial: None,
        }],
        steps: vec![],
        input: 0,
        input_shape: vec![2, m, 64],
        outputs: vec![],
        output_shapes: vec![vec![2, m, 64]],
    };
    let out = attention(&mut p, 0, m, t);
    p.outputs.push(out);
    p
}

fn prefix(chosen: f32) -> Plan {
    // Replace the identity with a non-square projection. Two samples,
    // three heads and three unrotated tokens per head.
    let (mut p, _) = rotary::head_plan(T, 3 * 64, false);
    let weight = constant(&mut p, data(INPUT * D, 17));
    p.slots[0].size = 2 * T * INPUT;
    p.input_shape = vec![2, T, INPUT];
    p.steps[0].op = Op::MatMul {
        m: 2 * T,
        k: INPUT,
        n: D,
    };
    p.steps[0].src.push(weight);
    let out = attention(&mut p, 8, T, T);
    let perm = emit(
        &mut p,
        Op::Permute {
            shape: vec![2, T, 3, 64],
            strides: vec![T * D, 64, T * 64, 1],
        },
        vec![out],
        2 * T * D,
    );
    let index = constant(&mut p, vec![chosen]);
    let pick = emit(
        &mut p,
        Op::Gather {
            width: T,
            indices: 1,
            inner: D,
        },
        vec![perm, index],
        2 * D,
    );
    p.outputs = vec![pick];
    p.output_shapes = vec![vec![2, D]];
    p
}

#[test]
fn selection_crosses_a_downstream_projection_before_shrinking_attention() {
    let mut p = prefix(1.);
    let mut pick = p.steps.pop().unwrap();
    let w = constant(&mut p, data(D * D, 11));
    let out = emit(
        &mut p,
        Op::MatMul {
            m: 2 * T,
            k: D,
            n: D,
        },
        vec![pick.src[0], w],
        2 * T * D,
    );
    pick.src[0] = out;
    p.steps.push(pick);
    optimize(&mut p);
    assert!(matches!(
        p.steps.as_slice(),
        [
            Step {
                op: Op::Gather { inner: INPUT, .. },
                ..
            },
            Step {
                op: Op::MatMul { m: 2, .. },
                ..
            },
            Step {
                op: Op::Binary {
                    kind: Binary::Mul,
                    ..
                },
                ..
            },
            Step {
                op: Op::Attention64 { queries: 1, .. },
                ..
            },
            Step {
                op: Op::MatMul { m: 2, .. },
                ..
            }
        ]
    ));
    p.direct_io().unwrap();
}

#[test]
fn prefix_moves_only_the_chosen_query() {
    for index in [0., 2., -(T as f32), 2. - T as f32] {
        let mut p = prefix(index);
        let weight = p.steps[0].src[1];
        let index = p.steps[9].src[1];
        let (key, value) = (p.steps[4].src[1], p.steps[7].src[1]);
        // Read-only K, V, input and weight may have independent observers.
        for id in [key, value, p.input, weight] {
            p.outputs.push(id);
            p.output_shapes.push(vec![p.slots[id].size]);
        }
        p.direct_io().unwrap();
        optimize(&mut p);
        let [pick, mat, scale, att] = p.steps.as_slice() else {
            panic!("query was not selected")
        };
        assert!(matches!(
            pick.op,
            Op::Gather {
                width: T,
                indices: 1,
                inner: INPUT
            }
        ));
        assert_eq!(pick.src, [0, index]);
        assert_eq!(pick.len, 2 * INPUT);
        assert!(matches!(
            mat.op,
            Op::MatMul {
                m: 2,
                k: INPUT,
                n: D
            }
        ));
        assert_eq!(mat.src, [pick.dst, weight]);
        assert_eq!(scale.src, [mat.dst, 4]);
        assert_eq!(att.src, [scale.dst, key, value]);
        assert_eq!(att.dst, p.outputs[0]);
        assert!(
            matches!(att.op, Op::Attention64 { tokens: T, queries: 1, scale } if scale == SCALE)
        );
        for step in &p.steps {
            assert_eq!(p.slots[step.dst].size, step.len);
        }
        p.reuse();
        p.direct_io().unwrap();
    }
}

fn stays_full(mut p: Plan) {
    let out = p.outputs[0];
    optimize(&mut p);
    assert!(
        p.steps
            .iter()
            .any(|s| matches!(s.op, Op::Gather { inner: D, .. }) && s.dst == out)
    );
    assert!(
        !p.steps
            .iter()
            .any(|s| matches!(s.op, Op::Attention64 { queries: 1, .. }))
    );
}

#[test]
fn prefix_respects_outputs_and_extra_readers() {
    let p = prefix(1.);
    // Projection, head split, rotation, scaled Q, scores, probabilities,
    // attention and the final transpose must all remain private.
    for step in &p.steps[..9] {
        let mut visible = p.clone();
        visible.outputs.push(step.dst);
        visible.output_shapes.push(vec![step.len]);
        optimize(&mut visible);
        assert!(
            visible
                .steps
                .iter()
                .any(|s| s.dst == step.dst && s.len == step.len)
        );
        visible.direct_io().unwrap();
        let mut shared = p.clone();
        emit(
            &mut shared,
            Op::Unary(Activation::Identity),
            vec![step.dst],
            step.len,
        );
        stays_full(shared);
    }
    // A reshape can feed the same data to Q and K or V.
    for (consumer, source) in [(4, 0), (4, 1), (4, 3), (7, 3)] {
        let mut shared = p.clone();
        shared.steps[consumer].src[1] = p.steps[source].dst;
        shared.direct_io().unwrap();
        stays_full(shared);
    }
}

#[test]
fn prefix_requires_exact_layout_and_static_unrotated_index() {
    for index in [
        3.,
        3. - T as f32,
        -1.,
        T as f32,
        -1. - T as f32,
        0.5,
        f32::NAN,
    ] {
        stays_full(prefix(index));
    }
    let mut dynamic = prefix(1.);
    let id = dynamic.steps[9].src[1];
    dynamic.slots[id].initial = None;
    dynamic.steps.insert(
        9,
        Step {
            op: Op::Copy {
                rows: 1,
                width: 1,
                from: 0,
                to: 0,
                src_pitch: 1,
                dst_pitch: 1,
            },
            src: vec![0],
            dst: id,
            len: 1,
        },
    );
    dynamic.direct_io().unwrap();
    stays_full(dynamic);
    for step in [1, 8] {
        let mut rank = prefix(1.);
        rank.steps[step].op = Op::Permute {
            shape: vec![6, T, 64],
            strides: vec![T * 64, 64, 1],
        };
        stays_full(rank);
        let mut order = prefix(1.);
        let Op::Permute { strides, .. } = &mut order.steps[step].op else {
            unreachable!()
        };
        *strides = if step == 1 {
            vec![T * D, T * 64, 64, 1]
        } else {
            vec![T * D, D, 64, 1]
        };
        stays_full(order);
    }
}

#[test]
fn rectangular_attention_keeps_unmatched_products() {
    let p = rectangular(7, 145);
    // The total sizes of the products match even when a reshape
    // redistributes the same rows over a different number of heads.
    let mut reshaped = p.clone();
    if let Op::MatMul { m, .. } = &mut reshaped.steps[0].op {
        *m = 14;
    }
    reshaped.direct_io().unwrap();
    optimize(&mut reshaped);
    assert_eq!(reshaped.steps.len(), 4);
    for id in [0, 1, 2] {
        let mut wrong = p.clone();
        wrong.slots[id].size -= 1;
        optimize(&mut wrong);
        assert_eq!(wrong.steps.len(), 4);
    }
}

#[test]
fn keep_explicit_scale_when_score_strides_reorder_the_products() {
    let mut p = rectangular(7, 145);
    let Op::Binary { a, .. } = &mut p.steps[1].op else {
        unreachable!()
    };
    *a = vec![7 * 145, 1, 7];
    p.direct_io().unwrap();
    optimize(&mut p);
    assert_eq!(p.steps.len(), 4);
}

#[test]
fn rectangular_attention_validates_both_head_spans() {
    for (m, t) in [(1, 128), (7, 145), (9, 320), (320, 128)] {
        let mut p = rectangular(m, t);
        optimize(&mut p);
        assert_eq!(p.steps.len(), 1);
        assert!(
            matches!(p.steps[0].op, Op::Attention64 { queries, tokens, .. } if (queries, tokens) == (m, t))
        );
        p.direct_io().unwrap();
        let mut short = p.clone();
        short.input_shape = vec![2 * m * 64 - 1];
        assert!(short.direct_io().is_err());
        for &id in &p.steps[0].src[1..] {
            let mut short = p.clone();
            short.slots[id].size -= 1;
            short.slots[id].initial.as_mut().unwrap().pop();
            assert!(short.direct_io().is_err());
        }
        p.steps[0].len -= 1;
        p.output_shapes[0] = vec![p.steps[0].len];
        assert!(p.direct_io().is_err());
    }
    for (queries, tokens) in [(321, 128), (1, 127), (1, 321)] {
        let mut p = rectangular(queries, tokens);
        optimize(&mut p);
        assert_eq!(p.steps.len(), 4);
        let mut step = p.steps.pop().unwrap();
        step.src = vec![0, 1, 2];
        step.op = Op::Attention64 {
            queries,
            tokens,
            scale: 1.,
        };
        p.steps = vec![step];
        assert!(p.direct_io().is_err());
    }
    for (queries, tokens) in [(0, 128), (usize::MAX, 128), (1, usize::MAX)] {
        let mut p = rectangular(1, 128);
        optimize(&mut p);
        p.steps[0].op = Op::Attention64 {
            queries,
            tokens,
            scale: 1.,
        };
        assert!(p.direct_io().is_err());
    }
}

// Independent scalar attention, with each head reading all its own keys.
fn reference(q: &[f32], k: &[f32], v: &[f32], rows: usize, tokens: usize) -> Vec<f32> {
    let mut out = vec![0.; q.len()];
    let mut scores = vec![0f64; tokens];
    for (r, query) in q.as_chunks::<64>().0.iter().enumerate() {
        let start = (r / rows) * tokens * 64;
        for (j, s) in scores.iter_mut().enumerate() {
            *s = query
                .iter()
                .enumerate()
                .map(|(i, &x)| f64::from(x) * f64::from(k[start + i * tokens + j]))
                .sum::<f64>()
                * f64::from(SCALE);
        }
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for x in &mut scores {
            *x = (*x - max).exp();
        }
        let sum = scores.iter().sum::<f64>();
        for i in 0..64 {
            let total = scores
                .iter()
                .enumerate()
                .map(|(j, &s)| s * f64::from(v[start + j * 64 + i]))
                .sum::<f64>();
            out[r * 64 + i] = (total / sum) as f32;
        }
    }
    out
}

fn check(backend: &impl Backend, p: Plan, input: &[f32], expected: &[f32]) {
    let mut out =
        Tensor::from_array((p.output_shapes[0].clone(), vec![f32::NAN; expected.len()])).unwrap();
    let mut exec = backend.compile_imported(ImportedPlan(p)).unwrap();
    exec.run(input, std::slice::from_mut(&mut out)).unwrap();
    for (i, (&a, &b)) in out.as_slice().iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 2e-5, "element {i}: {a} vs {b}");
    }
}

fn compare(backend: &impl Backend) {
    // One query per head, with an explicit transpose of a long cache.
    let t = 411;
    let mut p = rectangular(1, t);
    let q = data(2 * 64, 19);
    let k = p.slots[1].initial.as_mut().unwrap();
    let original = k.clone();
    for (i, x) in k.iter_mut().enumerate() {
        let start = i / (64 * t) * (64 * t);
        *x = original[start + i % 64 * t + i / 64 % t];
    }
    let expected = reference(&q, &original, p.slots[2].initial.as_ref().unwrap(), 1, t);
    let transpose = Op::Permute {
        shape: vec![2, 64, t],
        strides: vec![64 * t, 1, 64],
    };
    let keys = emit(&mut p, transpose, vec![1], 2 * 64 * t);
    p.steps[0].src[1] = keys;
    p.steps.rotate_right(1);
    let mut fused = p.clone();
    optimize(&mut fused);
    assert_eq!(fused.steps.len(), 1);
    fused.direct_io().unwrap();
    check(backend, p.clone(), &q, &expected);
    p.outputs.push(keys);
    optimize(&mut p);
    assert_eq!(p.steps.len(), 5);

    for (m, t) in [(1, 128), (7, 145), (9, 320), (129, 128)] {
        let p = rectangular(m, t);
        let q = data(2 * m * 64, 19);
        let expected = reference(
            &q,
            p.slots[1].initial.as_ref().unwrap(),
            p.slots[2].initial.as_ref().unwrap(),
            m,
            t,
        );
        check(backend, p, &q, &expected);
    }
    let p = prefix(2. - T as f32);
    let x = data(2 * T * INPUT, 11);
    let weight = p.slots[p.steps[0].src[1]].initial.as_ref().unwrap();
    let scale = p.slots[4].initial.as_ref().unwrap()[0];
    let mut q = vec![0.; 2 * D];
    for b in 0..2 {
        for j in 0..D {
            q[b * D + j] = (0..INPUT)
                .map(|i| x[(b * T + 2) * INPUT + i] * weight[i * D + j])
                .sum::<f32>()
                * scale;
        }
    }
    let k = p.slots[p.steps[4].src[1]].initial.as_ref().unwrap();
    let v = p.slots[p.steps[7].src[1]].initial.as_ref().unwrap();
    let expected = reference(&q, k, v, 1, T);
    check(backend, p, &x, &expected);
}

#[test]
fn rectangular_and_prefix_attention_cpu() {
    compare(&Cpu { threads: 2 });
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn rectangular_and_prefix_attention_on_wgpu() {
    compare(&crate::gpu::Wgpu);
}

// Q, K and V are the three consecutive panels in each token/sample row.
// Keep both pre-dot multipliers different and a non-unit post-dot scale.
pub(crate) fn split_plan(batch: usize, heads: usize, tokens: usize) -> Plan {
    let groups = batch * heads;
    let width = heads * 64;
    let rows = batch * tokens;
    let len = rows * width;
    let stride = tokens * 64;
    let sample = heads * stride;
    let mut p = Plan {
        slots: vec![Slot {
            size: len * 3,
            initial: None,
        }],
        steps: vec![],
        input: 0,
        input_shape: vec![tokens, batch, 3, heads, 64],
        outputs: vec![],
        output_shapes: vec![vec![tokens, batch, heads, 64]],
    };
    let qs = constant(&mut p, vec![0.1875]);
    let ks = constant(&mut p, vec![-0.625]);
    let copies = [0, 1, 2].map(|j| {
        emit(
            &mut p,
            Op::Copy {
                rows,
                width,
                from: j * width,
                to: 0,
                src_pitch: 3 * width,
                dst_pitch: width,
            },
            vec![0],
            len,
        )
    });
    let [q, k, v] = copies.map(|id| {
        emit(
            &mut p,
            Op::Permute {
                shape: vec![groups, tokens, 64],
                strides: vec![64, groups * 64, 1],
            },
            vec![id],
            len,
        )
    });
    let kt = emit(
        &mut p,
        Op::Permute {
            shape: vec![batch, heads, 64, tokens],
            strides: vec![sample, stride, 1, 64],
        },
        vec![k],
        len,
    );
    let mut mul = |x: usize, factor: usize, r: usize, c: usize| {
        emit(
            &mut p,
            Op::Binary {
                kind: Binary::Mul,
                shape: vec![batch, heads, r, c],
                a: vec![if batch == 1 { 0 } else { sample }, stride, c, 1],
                b: vec![0; 4],
            },
            vec![x, factor],
            len,
        )
    };
    let q = mul(q, qs, tokens, 64);
    let k = mul(kt, ks, 64, tokens);
    let y = emit(
        &mut p,
        Op::Attention64 {
            tokens,
            queries: tokens,
            scale: SCALE,
        },
        vec![q, k, v],
        len,
    );
    let out = emit(
        &mut p,
        Op::Permute {
            shape: vec![tokens, batch, heads, 64],
            strides: vec![64, sample, stride, 1],
        },
        vec![y],
        len,
    );
    p.outputs.push(out);
    p
}

#[test]
fn split_preserves_token_order_and_independent_or_shared_scales() {
    for (batch, heads, tokens) in [(1, 3, 128), (2, 3, T), (8, 16, 257), (4, 1, 320)] {
        let mut p = split_plan(batch, heads, tokens);
        p.direct_io().unwrap();
        let layout = Split {
            groups: batch * heads,
            heads,
            tokens,
            input: 0,
            q_scale: 1,
            k_scale: 2,
        };
        assert_eq!(split(&p, 9, &p.uses()), Some(layout));
        if batch == 1 {
            for (i, d) in [(6, 0), (10, 1)] {
                let Op::Permute { shape, strides } = &mut p.steps[i].op else {
                    unreachable!()
                };
                shape.remove(d);
                strides.remove(d);
            }
            for s in &mut p.steps[7..=8] {
                let Op::Binary { shape, a, b, .. } = &mut s.op else {
                    unreachable!()
                };
                shape.remove(0);
                a.remove(0);
                b.remove(0);
            }
            assert_eq!(split(&p, 9, &p.uses()), Some(layout));
        }
        p.steps[8].src[1] = 1;
        p.direct_io().unwrap();
        assert_eq!(
            split(&p, 9, &p.uses()),
            Some(Split {
                k_scale: 1,
                ..layout
            })
        );
    }
}

#[test]
fn split_requires_private_exact_intermediates_and_ready_sources() {
    let p = split_plan(2, 3, T);
    let rejects = |bad: &Plan| assert!(split(bad, 9, &bad.uses()).is_none());
    for id in 3..=12 {
        let mut exposed = p.clone();
        exposed.outputs.push(id);
        exposed.output_shapes.push(vec![exposed.slots[id].size]);
        rejects(&exposed);
    }
    for id in 0..p.slots.len() {
        let mut bad = p.clone();
        bad.slots[id].size += 1;
        rejects(&bad);
    }
    for i in 0..p.steps.len() {
        let mut bad = p.clone();
        bad.steps[i].len -= 1;
        rejects(&bad);
        let mut bad = p.clone();
        match &mut bad.steps[i].op {
            Op::Copy { from, .. } => *from += 1,
            Op::Permute { strides, .. } => strides.swap(0, 1),
            Op::Binary { b, .. } => b[1] = 1,
            Op::Attention64 { queries, .. } => *queries -= 1,
            _ => unreachable!(),
        }
        rejects(&bad);
    }
    let mut bad = p.clone();
    bad.steps[9].src.swap(0, 1);
    rejects(&bad);
    let mut bad = p.clone();
    bad.steps[10].dst = 3;
    rejects(&bad);
    let mut dynamic = p;
    dynamic.slots[1].initial = None;
    rejects(&dynamic);
    dynamic.steps.insert(
        0,
        Step {
            op: Op::Map(crate::backend::Map::Neg),
            src: vec![2],
            dst: 1,
            len: 1,
        },
    );
    dynamic.direct_io().unwrap();
    assert!(split(&dynamic, 10, &dynamic.uses()).is_some());
    let late = dynamic.steps.remove(0);
    dynamic.steps.push(late);
    rejects(&dynamic);
}
