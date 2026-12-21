//! Fuse softmax((Q @ K-transposed) * scale) @ V before temporary slots alias.
use super::{Binary, Op, Plan, Step};
mod query;
pub(super) use query::select as select_queries;
#[cfg(test)]
mod tests;
#[cfg(all(test, any(target_arch = "x86_64", feature = "wgpu")))]
pub(crate) use tests::interleaved_plan;

// A private transpose feeds V and the reverse transpose immediately
// consumes the result. Return the value step and head count. The caller
// checks that no earlier backend rewrite claimed any of the three steps.
#[cfg(any(target_arch = "x86_64", feature = "wgpu"))]
pub(crate) fn interleaved(
    p: &Plan,
    i: usize,
    uses: &[usize],
    producer: &[Option<usize>],
) -> Option<(usize, usize)> {
    let s = &p.steps[i];
    let Op::Attention64 {
        tokens,
        queries: count @ 8..,
        ..
    } = s.op
    else {
        return None;
    };
    let &[_, _, v] = s.src.as_slice() else {
        return None;
    };
    let j = producer[v]?;
    let value = &p.steps[j];
    let result = p.steps.get(i + 1)?;
    let (
        Op::Permute {
            shape: x,
            strides: a,
        },
        Op::Permute {
            shape: y,
            strides: b,
        },
    ) = (&value.op, &result.op)
    else {
        return None;
    };
    let &[batch, heads, t, 64] = x.as_slice() else {
        return None;
    };
    let &[input] = value.src.as_slice() else {
        return None;
    };
    let total = batch.checked_mul(heads)?;
    if j >= i
        || uses[v] != 1
        || uses[s.dst] != 1
        || result.src != [s.dst]
        || producer[input].is_some_and(|last| last >= j)
        || t != tokens
        || t == 0
        || heads < 2
        || batch == 0
        || y.as_slice() != [batch, count, heads, 64]
        || value.len != p.slots[input].size
        || result.len != s.len
        || total.checked_mul(t)?.checked_mul(64)? != value.len
        || total.checked_mul(count)?.checked_mul(64)? != s.len
        || a.as_slice() != [heads * t * 64, 64, heads * 64, 1]
        || b.as_slice() != [heads * count * 64, 64, count * 64, 1]
    {
        return None;
    }
    Some((j, heads))
}

pub(crate) fn fuse(plan: &mut Plan) {
    if !plan.steps.iter().any(|s| {
        matches!(
            s.op,
            Op::Softmax {
                axis: 128..=320,
                inner: 1
            }
        )
    }) {
        return;
    }
    let producer = plan.producers();
    let uses = plan.uses();
    let mut skip = vec![false; plan.steps.len()];
    for i in 0..plan.steps.len() {
        let out = &plan.steps[i];
        let Op::MatMul {
            m: queries,
            k: t,
            n: 64,
        } = out.op
        else {
            continue;
        };
        if !(128..=320).contains(&t)
            || !(1..=320).contains(&queries)
            || !out.len.is_multiple_of(64 * queries)
        {
            continue;
        }
        let heads = out.len / (64 * queries);
        let Some(scores_len) = heads.checked_mul(queries * t).filter(|&n| n > 0) else {
            continue;
        };
        let source = |step: usize| {
            let id = plan.steps[step].src[0];
            let j = producer[id]?;
            (j < step && uses[id] == 1 && plan.steps[j].len == scores_len).then_some(j)
        };
        let Some(norm) = source(i) else { continue };
        if !matches!(plan.steps[norm].op, Op::Softmax { axis, inner: 1 } if axis == t) {
            continue;
        }
        let Some(scores) = source(norm) else { continue };
        let score = &plan.steps[scores];
        // Keep pre-scaled queries/keys as-is. Fold only a *post*-dot
        // scalar, without moving the multiplication into the dot product.
        let (dots, scale) = if let Op::Binary {
            kind: Binary::Mul,
            shape,
            a,
            b,
        } = &score.op
        {
            let Some([factor]) = plan.slots[score.src[1]].initial.as_deref() else {
                continue;
            };
            if !factor.is_finite() || b.iter().any(|&v| v != 0) || !contiguous(shape, a, 1) {
                continue;
            }
            let Some(dots) = source(scores) else { continue };
            (dots, *factor)
        } else {
            (scores, 1.)
        };
        let qk = &plan.steps[dots];
        if !matches!(qk.op, Op::MatMul { m, k: 64, n } if m == queries && n == t) {
            continue;
        }
        let src = vec![qk.src[0], qk.src[1], out.src[1]];
        let Some(kv) = heads.checked_mul(t * 64) else {
            continue;
        };
        if plan.slots[src[0]].size != out.len
            || src[1..].iter().any(|&id| plan.slots[id].size != kv)
        {
            continue;
        }
        plan.steps[i] = Step {
            op: Op::Attention64 {
                tokens: t,
                queries,
                scale,
            },
            src,
            dst: out.dst,
            len: out.len,
        };
        for j in [norm, scores, dots] {
            skip[j] = true;
        }
    }
    let mut skip = skip.into_iter();
    plan.steps.retain(|_| !skip.next().unwrap());
}

// Collapse V × softmax(scale × QK)ᵀ while the importer still has a
// distinct slot for each value. Other consumers may read V, Q or K.
pub(crate) fn fuse_transposed(p: &mut Plan) {
    if !p
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::MatMul { m: 32, .. }))
    {
        return;
    }
    let producer = p.producers();
    let uses = p.uses();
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

pub(crate) fn contiguous(shape: &[usize], strides: &[usize], mut step: usize) -> bool {
    shape.len() == strides.len()
        && shape.iter().zip(strides).rev().all(|(&dim, &stride)| {
            let ok = dim == 1 || stride == step;
            step *= dim;
            ok
        })
}
