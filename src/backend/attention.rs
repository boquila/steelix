//! Fuse softmax((Q @ K-transposed) * scale) @ V before temporary slots alias.
use super::{Binary, Op, Plan, Step};
mod query;
pub(super) use query::select as select_queries;
#[cfg(test)]
mod tests;
#[cfg(all(
    test,
    any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu")
))]
pub(crate) use tests::{interleaved_plan, split_plan};

// A private transpose feeds V and the reverse transpose immediately
// consumes the result. Return the value step and head count. The caller
// checks that no earlier backend rewrite claimed any of the three steps.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Split {
    pub groups: usize,
    pub heads: usize,
    pub tokens: usize,
    pub input: usize,
    pub q_scale: usize,
    pub k_scale: usize,
}

// Match [tokens, batch, 3, heads, 64] before slot reuse. The three
// copied panels are transposed to group-major order. Q and K are
// scaled independently before the dot, then the result returns to
// [tokens, batch, heads, 64]. Keep the post-dot scale on Attention64.
pub(crate) fn split(p: &Plan, i: usize, uses: &[usize]) -> Option<Split> {
    let att = p.steps.get(i)?;
    let Op::Attention64 {
        tokens: t @ 128..=320,
        queries,
        ..
    } = att.op
    else {
        return None;
    };
    let start = i.checked_sub(9)?;
    let chain = p.steps.get(start..=i + 1)?;
    let [q, k, v, pq, pk, pv, kt, sq, sk, _, out] = chain else {
        return None;
    };
    let Op::Copy { rows, width, .. } = q.op else {
        return None;
    };
    let &[input] = q.src.as_slice() else {
        return None;
    };
    if t != queries
        || rows == 0
        || width == 0
        || !rows.is_multiple_of(t)
        || !width.is_multiple_of(64)
    {
        return None;
    }
    let batch = rows / t;
    let heads = width / 64;
    let groups = batch.checked_mul(heads)?;
    let len = rows.checked_mul(width)?;
    let packed = len.checked_mul(3)?;
    for (j, s) in chain.iter().enumerate() {
        let slot = p.slots.get(s.dst)?;
        if s.len != len
            || slot.size != len
            || slot.initial.is_some()
            || s.dst == p.input
            || (j < 10 && *uses.get(s.dst)? != 1)
            || chain[..j].iter().any(|prev| prev.dst == s.dst)
        {
            return None;
        }
    }
    let permute = |s: &Step, source: usize, dims: &[usize], layout: &[usize]| {
        s.src == [source]
            && matches!(&s.op,Op::Permute{shape,strides} if shape == dims && strides == layout)
    };
    for (j, (copy, transpose)) in [(q, pq), (k, pk), (v, pv)].into_iter().enumerate() {
        if copy.src != [input]
            || !matches!(copy.op,
            Op::Copy{rows:r,width:w,from,to:0,src_pitch,dst_pitch}
            if r==rows && w==width && from==j*width && src_pitch==3*width && dst_pitch==width)
            || !permute(transpose, copy.dst, &[groups, t, 64], &[64, groups * 64, 1])
        {
            return None;
        }
    }
    let stride = t * 64;
    let sample = heads * stride;
    let key = permute(kt, pk.dst, &[batch, heads, 64, t], &[sample, stride, 1, 64])
        || batch == 1 && permute(kt, pk.dst, &[heads, 64, t], &[stride, 1, 64]);
    let result = permute(
        out,
        att.dst,
        &[t, batch, heads, 64],
        &[64, sample, stride, 1],
    ) || batch == 1 && permute(out, att.dst, &[t, heads, 64], &[64, stride, 1]);
    if !key || !result || att.src != [sq.dst, sk.dst, pv.dst] {
        return None;
    }
    let scalar = |s: &Step, source: usize, r: usize, c: usize| {
        let Op::Binary {
            kind: Binary::Mul,
            shape,
            a,
            b,
        } = &s.op
        else {
            return None;
        };
        let &[x, id] = s.src.as_slice() else {
            return None;
        };
        (x == source
            && (shape == &[batch, heads, r, c] || batch == 1 && shape == &[heads, r, c])
            && contiguous(shape, a, 1)
            && b.len() == shape.len()
            && b.iter().all(|&v| v == 0))
        .then_some(id)
    };
    let q_scale = scalar(sq, pq.dst, t, 64)?;
    let k_scale = scalar(sk, kt.dst, 64, t)?;
    // No source may depend on the steps being removed or a later write.
    // In particular a dynamic scalar must have been computed already.
    for (id, size) in [(input, packed), (q_scale, 1), (k_scale, 1)] {
        let slot = p.slots.get(id)?;
        if slot.size != size || p.steps[start..].iter().any(|s| s.dst == id) {
            return None;
        }
        if let Some(data) = &slot.initial {
            if data.len() != size {
                return None;
            }
        } else if id != p.input {
            let writer = p.steps[..start].iter().rev().find(|s| s.dst == id)?;
            if writer.len != size
                || matches!(writer.op,Op::Copy{width,dst_pitch,..} if width!=dst_pitch)
            {
                return None;
            }
        }
    }
    Some(Split {
        groups,
        heads,
        tokens: t,
        input,
        q_scale,
        k_scale,
    })
}

fn transposes(op: &Op, rows: usize, cols: usize) -> bool {
    let Op::Permute { shape, strides } = op else {
        return false;
    };
    shape.ends_with(&[cols, rows])
        && strides.ends_with(&[1, cols])
        && contiguous(
            &shape[..shape.len() - 2],
            &strides[..strides.len() - 2],
            rows * cols,
        )
}

pub(crate) fn fuse(plan: &mut Plan) {
    if !plan.steps.iter().any(|s| {
        matches!(
            s.op,
            Op::Softmax {
                axis: 128..=2048,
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
        if !(128..=2048).contains(&t)
            || (t > 320 && queries != 1)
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
        let mut src = vec![qk.src[0], qk.src[1], out.src[1]];
        let Some(kv) = heads.checked_mul(t * 64) else {
            continue;
        };
        if plan.slots[src[0]].size != out.len
            || src[1..].iter().any(|&id| plan.slots[id].size != kv)
        {
            continue;
        }
        let op = if t > 320 {
            // A single query sees the entire cache. Read token-major keys
            // in place instead of transposing them for every new token.
            let Some(j) = producer[src[1]] else { continue };
            let key = &plan.steps[j];
            if j >= dots
                || uses[src[1]] != 1
                || key.len != kv
                || !transposes(&key.op, t, 64)
                || plan.slots[key.src[0]].size != kv
            {
                continue;
            }
            skip[j] = true;
            src[1] = key.src[0];
            src.push(plan.slots.len());
            plan.slots.push(super::Slot {
                size: 1,
                initial: Some(vec![(t - 1) as f32]),
            });
            Op::CausalAttention {
                cache: super::KvCache {
                    total: t,
                    tokens: 1,
                    heads,
                    width: 64,
                },
                heads,
                scale,
                window: t,
                softcap: 0.,
            }
        } else {
            Op::Attention64 {
                tokens: t,
                queries,
                scale,
            }
        };
        plan.steps[i] = Step {
            op,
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
            && transposes(&perm.op, t, t)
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
