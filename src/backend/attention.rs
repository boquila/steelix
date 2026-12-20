//! Fuse softmax((Q @ K-transposed) * scale) @ V before temporary slots alias.
use super::{Binary, Op, Plan, Step};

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
        let Op::MatMul { m: t, k, n: 64 } = out.op else {
            continue;
        };
        if !(128..=320).contains(&t) || k != t {
            continue;
        }
        let heads = out.len / (64 * t);
        let source = |step: usize| {
            let id = plan.steps[step].src[0];
            let j = producer[id]?;
            (j < step && uses[id] == 1 && plan.steps[j].len == heads * t * t).then_some(j)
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
            if !factor.is_finite()
                || b.iter().any(|&v| v != 0)
                || shape
                    .iter()
                    .zip(a)
                    .any(|(&n, &stride)| n > 1 && stride == 0)
            {
                continue;
            }
            let Some(dots) = source(scores) else { continue };
            (dots, *factor)
        } else {
            (scores, 1.)
        };
        let qk = &plan.steps[dots];
        if !matches!(qk.op, Op::MatMul { m, k: 64, n } if m == t && n == t) {
            continue;
        }
        let src = vec![qk.src[0], qk.src[1], out.src[1]];
        if src.iter().any(|&id| plan.slots[id].size != out.len) {
            continue;
        }
        plan.steps[i] = Step {
            op: Op::Attention64 { tokens: t, scale },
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
