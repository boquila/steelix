//! If only one output token is read, the other queries cannot affect it.
//! Keep all keys and values. For an unrotated prefix we may also move the
//! choice ahead of the query projection.
use super::{Op, Plan, Step};
use crate::backend::{Binary, rotary};

pub(in crate::backend) fn select(plan: &mut Plan) {
    if !plan
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::Gather { indices: 1, .. }))
    {
        return;
    }
    let uses = plan.uses();
    let producer = plan.producers();
    let mut skip = vec![false; plan.steps.len()];
    for i in 0..plan.steps.len() {
        if let Some(steps) = shrink(plan, i, &producer, &uses) {
            for j in steps {
                skip[j] = true;
            }
        }
    }
    let mut cuts = skip.into_iter();
    plan.steps.retain(|_| !cuts.next().unwrap());
}

fn shrink(
    p: &mut Plan,
    i: usize,
    producer: &[Option<usize>],
    uses: &[usize],
) -> Option<[usize; 3]> {
    let pick = &p.steps[i];
    let Op::Gather {
        width: tokens,
        inner,
        indices: 1,
    } = pick.op
    else {
        return None;
    };
    let &[src, index] = pick.src.as_slice() else {
        return None;
    };
    let &[chosen] = p.slots[index].initial.as_deref()? else {
        return None;
    };
    if !(128..=320).contains(&tokens)
        || chosen.fract() != 0.
        || !(-(tokens as f32)..tokens as f32).contains(&chosen)
    {
        return None;
    }
    let selected = (chosen as isize).rem_euclid(tokens as isize) as usize;
    let private = |id: usize, before: usize| {
        let j = producer[id]?;
        (j < before && uses[id] == 1 && p.steps[j].len == pick.len * tokens).then_some(j)
    };

    let perm = private(src, i)?;
    let op = &p.steps[perm];
    let Op::Permute { shape, strides } = &op.op else {
        return None;
    };
    let &[batch, t, heads, 64] = shape.as_slice() else {
        return None;
    };
    if t != tokens
        || inner != heads * 64
        || pick.len != batch * inner
        || strides.as_slice() != [tokens * inner, 64, tokens * 64, 1]
    {
        return None;
    }

    let att = private(op.src[0], perm)?;
    let step = &p.steps[att];
    let Op::Attention64 {
        tokens: keys,
        queries,
        scale,
    } = step.op
    else {
        return None;
    };
    if (keys, queries) != (tokens, tokens) {
        return None;
    }
    let mul = private(step.src[0], att)?;
    let (rotate, layout, chain) = rotary::pattern(p, mul, uses, producer)?;
    let &[split, rot] = chain.as_slice() else {
        return None;
    };
    let Op::Rotary { period, prefix, .. } = rotate.op else {
        return None;
    };
    // The chosen query must be in the part copied verbatim by rotation.
    if layout.transpose
        || layout.heads != heads
        || period + prefix != 64 * tokens
        || selected * 64 >= prefix
    {
        return None;
    }
    let mat = private(rotate.src[0], split)?;
    let project = &p.steps[mat];
    let Op::MatMul { m, k, n } = project.op else {
        return None;
    };
    let &[x, w] = project.src.as_slice() else {
        return None;
    };
    if (m, n) != (batch * tokens, inner) || p.slots[x].size != m * k || p.slots[w].size != k * n {
        return None;
    }

    // Reuse the private logical IDs, before planning their physical storage.
    // The single query per head is already in [batch, head, channel] order.
    let output = pick.dst;
    let len = pick.len;
    let rows = project.dst;
    let small = p.steps[split].dst;
    p.slots[rows].size = batch * k;
    p.slots[small].size = len;
    p.slots[p.steps[mul].dst].size = len;
    p.steps[mat] = Step {
        op: Op::Gather {
            width: tokens,
            indices: 1,
            inner: k,
        },
        src: vec![x, index],
        dst: rows,
        len: batch * k,
    };
    p.steps[split] = Step {
        op: Op::MatMul { m: batch, k, n },
        src: vec![rows, w],
        dst: small,
        len,
    };
    let scaled = &mut p.steps[mul];
    scaled.src[0] = small;
    scaled.op = Op::Binary {
        kind: Binary::Mul,
        shape: vec![len],
        a: vec![1],
        b: vec![0],
    };
    scaled.len = len;
    p.steps[att].op = Op::Attention64 {
        tokens,
        queries: 1,
        scale,
    };
    p.steps[att].len = len;
    p.steps[att].dst = output;
    Some([rot, perm, i])
}
