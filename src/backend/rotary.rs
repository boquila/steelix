//! Fuse split-half rotary embeddings before storage reuse.
use crate::backend::{Binary, Map, Op, Plan, Step};

pub(crate) fn fuse(p: &mut Plan) {
    if !p.steps.iter().any(|s| matches!(s.op, Op::Map(Map::Neg))) {
        return;
    }
    let producer = p.producers();
    let mut uses = p.uses();
    let mut skip = vec![false; p.steps.len()];
    for i in 0..p.steps.len() {
        if let Some((replacement, chain)) = prefix(p, i, &producer, &uses) {
            for index in chain {
                skip[index] = true;
            }
            p.steps[i] = replacement;
        } else if let Some((replacement, chain)) = rotation(p, i, &producer, &uses) {
            for index in chain {
                skip[index] = true;
            }
            // Both slices disappear. Only the single fused read remains.
            uses[replacement.src[0]] -= 2;
            p.steps[i] = replacement;
        }
    }
    let mut remove = skip.into_iter();
    p.steps.retain(|_| !remove.next().unwrap());
}

// Standard row-major data, with optional broadcasting of leading axes.
fn repeated(shape: &[usize], strides: &[usize], period: usize) -> bool {
    let mut pitch = 1;
    shape.len() == strides.len()
        && shape.iter().zip(strides).rev().all(|(&n, &stride)| {
            let ok = n == 1
                || if pitch < period {
                    pitch * n <= period && stride == pitch
                } else {
                    stride == 0
                };
            pitch *= n;
            ok
        })
}

fn copy(
    s: &Step,
    rows: usize,
    width: usize,
    from: usize,
    to: usize,
    src_pitch: usize,
    dst_pitch: usize,
) -> bool {
    matches!(s.op, Op::Copy { rows: r, width: w, from: f, to: t, src_pitch: a, dst_pitch: b }
        if (r, w, f, t, a, b) == (rows, width, from, to, src_pitch, dst_pitch))
}

// Models with unrotated prefix tokens split each head before rotation and
// concatenate the prefix again. Elide only these two exact inverse copies.
fn prefix(
    p: &Plan,
    i: usize,
    producer: &[Option<usize>],
    uses: &[usize],
) -> Option<(Step, [usize; 4])> {
    let out = &p.steps[i];
    let Op::Copy {
        rows,
        width: tail,
        to: prefix,
        dst_pitch: pitch,
        ..
    } = out.op
    else {
        return None;
    };
    let prior = i.checked_sub(1)?;
    let first = &p.steps[prior];
    if prefix == 0
        || tail + prefix != pitch
        || first.dst != out.dst
        || !copy(out, rows, tail, 0, prefix, tail, pitch)
        || !copy(first, rows, prefix, 0, 0, prefix, pitch)
    {
        return None;
    }
    let source = |s: &Step| {
        let id = s.src[0];
        (uses[id] == 1).then_some(producer[id]?)
    };
    let rot = source(out)?;
    let step = &p.steps[rot];
    let Op::Rotary {
        width,
        period,
        prefix: 0,
    } = step.op
    else {
        return None;
    };
    let head = source(first)?;
    let body = source(step)?;
    if period != tail
        || !prefix.is_multiple_of(width)
        || p.steps[head].src != p.steps[body].src
        || !copy(&p.steps[head], rows, prefix, 0, 0, pitch, prefix)
        || !copy(&p.steps[body], rows, tail, prefix, 0, pitch, tail)
    {
        return None;
    }
    let mut result = step.clone();
    result.src[0] = p.steps[head].src[0];
    result.op = Op::Rotary {
        width,
        period,
        prefix,
    };
    result.dst = out.dst;
    result.len = out.len;
    Some((result, [head, body, rot, prior]))
}

fn rotation(
    p: &Plan,
    i: usize,
    producer: &[Option<usize>],
    uses: &[usize],
) -> Option<(Step, [usize; 7])> {
    let out = &p.steps[i];
    let Op::Binary {
        kind: Binary::Add,
        shape,
        a,
        b,
    } = &out.op
    else {
        return None;
    };
    if a != b || !repeated(shape, a, out.len) {
        return None;
    }
    let src = |step: usize, operand: usize| {
        let id = *p.steps[step].src.get(operand)?;
        let idx = producer[id]?;
        (uses[id] == 1 && idx < step).then_some(idx)
    };
    let direct = src(i, 0)?;
    let scaled = src(i, 1)?;
    let mul = |index: usize| {
        let s = &p.steps[index];
        let Op::Binary {
            kind: Binary::Mul,
            shape,
            a,
            b,
        } = &s.op
        else {
            return None;
        };
        let table = s.src[1];
        let period = p.slots[table].size;
        (s.len == out.len
            && period > 0
            && out.len.is_multiple_of(period)
            && repeated(shape, a, out.len)
            && repeated(shape, b, period))
        .then_some((s.src[0], table, period))
    };
    let (x, cos, period) = mul(direct)?;
    let (_, sin, other) = mul(scaled)?;
    let second = src(scaled, 0)?;
    let first = second.checked_sub(1)?;
    let neg = src(first, 0)?;
    let high = src(neg, 0)?;
    let low = src(second, 0)?;
    let Op::Copy {
        rows, width: half, ..
    } = p.steps[first].op
    else {
        return None;
    };
    let width = half * 2;
    if period != other
        || half == 0
        || !period.is_multiple_of(width)
        || rows * width != out.len
        || !matches!(p.steps[neg].op, Op::Map(Map::Neg))
        || p.steps[first].dst != p.steps[second].dst
        || p.steps[high].src != [x]
        || p.steps[low].src != [x]
    {
        return None;
    }
    // [lo, hi] -> [-hi, lo]. Both concatenation writes must fill exactly
    // half a row and both source slices must cover the same input rows.
    if !copy(&p.steps[low], rows, half, 0, 0, width, half)
        || !copy(&p.steps[high], rows, half, half, 0, width, half)
        || !copy(&p.steps[first], rows, half, 0, 0, half, width)
        || !copy(&p.steps[second], rows, half, 0, half, half, width)
    {
        return None;
    }
    Some((
        Step {
            op: Op::Rotary {
                width,
                period,
                prefix: 0,
            },
            src: vec![x, cos, sin],
            dst: out.dst,
            len: out.len,
        },
        [direct, scaled, first, second, neg, high, low],
    ))
}

// Projected tokens -> per-head rotation -> optional key transpose and scale.
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub(crate) heads: usize,
    pub(crate) transpose: bool,
    pub(crate) scale: Option<f32>,
}

pub(crate) fn pattern(
    p: &Plan,
    i: usize,
    uses: &[usize],
    producer: &[Option<usize>],
) -> Option<(Step, Layout, Vec<usize>)> {
    let out = &p.steps[i];
    let prev = |k: usize| {
        let &id = p.steps[k].src.first()?;
        let j = producer[id]?;
        (j < k && uses[id] == 1 && p.steps[j].len == out.len).then_some(j)
    };
    let (last, scale) = match &out.op {
        Op::Binary {
            kind: Binary::Mul,
            shape,
            a,
            b,
        } => {
            let &[_, factor] = out.src.as_slice() else {
                return None;
            };
            let &[scale] = p.slots[factor].initial.as_deref()? else {
                return None;
            };
            if !scale.is_finite()
                || b.iter().any(|&v| v != 0)
                || !super::attention::contiguous(shape, a, 1)
            {
                return None;
            }
            (prev(i)?, Some(scale))
        }
        // Some graphs apply the scale after the dot product. Leave that
        // operation intact and fold just the layout changes.
        Op::Rotary { width: 64, .. } | Op::Permute { .. } => (i, None),
        _ => return None,
    };
    let transpose = matches!(p.steps[last].op, Op::Permute { .. });
    let rot = if transpose { prev(last)? } else { last };
    let Op::Rotary {
        width: 64,
        period,
        prefix,
    } = p.steps[rot].op
    else {
        return None;
    };
    let input = prev(rot)?;
    let Op::Permute { shape, strides } = &p.steps[input].op else {
        return None;
    };
    let &[batch, heads, tokens, 64] = shape.as_slice() else {
        return None;
    };
    let stride = tokens.checked_mul(64)?;
    let per_batch = heads.checked_mul(stride)?;
    if batch == 0
        || heads == 0
        || tokens == 0
        || batch.checked_mul(per_batch)? != out.len
        || strides.as_slice() != [per_batch, 64, heads * 64, 1]
        || prefix.checked_add(period)? != stride
        || !prefix.is_multiple_of(64)
        || period == 0
    {
        return None;
    }
    let mut chain = vec![input];
    if rot != i {
        chain.push(rot);
    }
    if transpose {
        let Op::Permute { shape, strides } = &p.steps[last].op else {
            return None;
        };
        let flat = shape == &[batch * heads, 64, tokens] && strides == &[stride, 1, 64];
        let split = shape == &[batch, heads, 64, tokens] && strides == &[per_batch, stride, 1, 64];
        if !flat && !split {
            return None;
        }
        if last != i {
            chain.push(last);
        }
    }
    let mut step = p.steps[rot].clone();
    step.src[0] = p.steps[input].src[0];
    step.dst = out.dst;
    Some((
        step,
        Layout {
            heads,
            transpose,
            scale,
        },
        chain,
    ))
}

#[cfg(test)]
pub(crate) fn head_plan(tokens: usize, prefix: usize, transpose: bool) -> (Plan, Vec<f32>) {
    use crate::backend::{Activation, Slot};
    let stride = tokens * 64;
    let len = 6 * stride;
    let period = stride - prefix;
    let values = |n: usize, seed: usize| {
        (0..n)
            .map(|i| (i * seed % 113) as f32 * 0.013 - 0.68)
            .collect::<Vec<_>>()
    };
    let mut slots: Vec<_> = (0..9)
        .map(|_| Slot {
            size: len,
            initial: None,
        })
        .collect();
    slots[2] = Slot {
        size: period,
        initial: Some(values(period, 5)),
    };
    slots[3] = Slot {
        size: period,
        initial: Some(values(period, 7)),
    };
    slots[4] = Slot {
        size: 1,
        initial: Some(vec![0.35355338]),
    };
    let mut steps = vec![
        Step {
            op: Op::Unary(Activation::Identity),
            src: vec![0],
            dst: 1,
            len,
        },
        Step {
            op: Op::Permute {
                shape: vec![2, 3, tokens, 64],
                strides: vec![3 * stride, 64, 192, 1],
            },
            src: vec![1],
            dst: 5,
            len,
        },
        Step {
            op: Op::Rotary {
                width: 64,
                period,
                prefix,
            },
            src: vec![5, 2, 3],
            dst: 6,
            len,
        },
    ];
    let (r, c, src) = if transpose {
        steps.push(Step {
            op: Op::Permute {
                shape: vec![6, 64, tokens],
                strides: vec![stride, 1, 64],
            },
            src: vec![6],
            dst: 7,
            len,
        });
        (64, tokens, 7)
    } else {
        (tokens, 64, 6)
    };
    steps.push(Step {
        op: Op::Binary {
            kind: Binary::Mul,
            shape: vec![2, 3, r, c],
            a: vec![3 * stride, stride, c, 1],
            b: vec![0; 4],
        },
        src: vec![src, 4],
        dst: 8,
        len,
    });
    let p = Plan {
        slots,
        steps,
        input: 0,
        input_shape: vec![2, tokens, 3, 64],
        outputs: vec![8],
        output_shapes: vec![vec![2, 3, r, c]],
    };
    (p, values(len, 19))
}

#[cfg(test)]
pub(crate) fn head_cases() -> impl Iterator<Item = (Plan, Vec<f32>)> {
    let unscaled = |transpose| {
        let tokens = 21;
        let (mut plan, x) = head_plan(tokens, 192, transpose);
        plan.outputs[0] = plan.steps.pop().unwrap().src[0];
        if transpose {
            let stride = tokens * 64;
            plan.steps.last_mut().unwrap().op = Op::Permute {
                shape: vec![2, 3, 64, tokens],
                strides: vec![3 * stride, stride, 1, 64],
            };
        }
        (plan, x)
    };
    [
        head_plan(17, 0, false),
        head_plan(17, 320, false),
        head_plan(9, 64, true),
        head_plan(201, 320, true),
        unscaled(false),
        unscaled(true),
    ]
    .into_iter()
}
