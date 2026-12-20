use crate::backend::{Binary, Op, Plan, Step};

// Collapse V × softmax(scale × QK)ᵀ while the importer still has a
// distinct slot for each value. Other consumers may read V, Q or K.
pub(crate) fn fuse(p: &mut Plan) {
    if !p
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::MatMul { m: 32, .. }))
    {
        return;
    }
    let mut uses = vec![0; p.slots.len()];
    let mut producer = vec![None; p.slots.len()];
    for (i, s) in p.steps.iter().enumerate() {
        producer[s.dst] = Some(i);
        for &id in &s.src {
            uses[id] += 1;
        }
    }
    for &id in &p.outputs {
        uses[id] += 1;
    }
    let mut skip = vec![false; p.steps.len()];
    for i in 0..p.steps.len() {
        let last = &p.steps[i];
        let Op::MatMul { m: 32, k: t, n } = last.op else {
            continue;
        };
        if t == 0 || t != n || !t.is_multiple_of(32) || t > 1024 {
            continue;
        }
        let heads = last.len / (32 * t);
        let source = |step: usize, operand: usize| {
            let input = *p.steps[step].src.get(operand)?;
            let index = producer[input]?;
            (uses[input] == 1 && index < step && p.steps[index].len == heads * t * t)
                .then_some(index)
        };
        let Some(perm) = source(i, 1) else { continue };
        let Some(norm) = source(perm, 0) else {
            continue;
        };
        let Some(scale) = source(norm, 0) else {
            continue;
        };
        let Some(qk) = source(scale, 0) else { continue };
        let chain = [perm, norm, scale, qk];
        let [perm, norm, scale, qk] = chain.map(|j| &p.steps[j]);
        let Op::Permute { shape, strides } = &perm.op else {
            continue;
        };
        let Op::Binary {
            kind: Binary::Mul,
            shape: d,
            a,
            b,
        } = &scale.op
        else {
            continue;
        };
        if !(matches!(norm.op, Op::Softmax { axis, inner: 1 } if axis == t)
            && matches!(qk.op, Op::MatMul { m, k: 32, n } if m == t && n == t)
            && shape.ends_with(&[t, t])
            && strides.ends_with(&[1, t])
            && contiguous(
                &shape[..shape.len() - 2],
                &strides[..strides.len() - 2],
                t * t,
            )
            && contiguous(d, a, 1)
            && b.iter().all(|&x| x == 0)
            && p.slots[scale.src[1]].size == 1)
        {
            continue;
        }
        p.steps[i] = Step {
            op: Op::Attention32 { tokens: t },
            src: vec![qk.src[0], qk.src[1], last.src[0], scale.src[1]],
            dst: last.dst,
            len: last.len,
        };
        for id in chain {
            skip[id] = true;
        }
    }
    let mut keep = skip.into_iter();
    p.steps.retain(|_| !keep.next().unwrap());
}

fn contiguous(shape: &[usize], strides: &[usize], mut step: usize) -> bool {
    shape.len() == strides.len()
        && shape.iter().zip(strides).rev().all(|(&dim, &stride)| {
            let ok = dim == 1 || stride == step;
            step *= dim;
            ok
        })
}
