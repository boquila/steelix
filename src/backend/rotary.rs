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
