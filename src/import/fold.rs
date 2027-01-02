use super::*;

// Compare the physical permutations across reshapes. Each run of
// adjacent axes has the same order in the source and destination.
// A reshape may split or join such a run without moving the data.
pub(super) fn inverse(first: &Op, second: &Op) -> bool {
    let (
        Op::Permute {
            shape: a,
            strides: x,
        },
        Op::Permute {
            shape: b,
            strides: y,
        },
    ) = (first, second)
    else {
        return false;
    };
    // Visit fastest-changing axes first. Record extent and the two
    // strides in elements. The importer already checked both shapes.
    let runs = |shape: &[usize], strides: &[usize]| {
        let mut spans = Vec::<(usize, usize, usize)>::new();
        let mut output = 1;
        for (&extent, &input) in shape.iter().zip(strides).rev() {
            if extent == 1 {
                continue;
            }
            if let Some((len, step, _)) = spans.last_mut()
                && input == *len * *step
            {
                *len *= extent;
            } else {
                spans.push((extent, input, output));
            }
            output *= extent;
        }
        spans
    };
    let mut before = runs(a, x);
    before.sort_unstable_by_key(|&(_, input, _)| input);
    before.into_iter().eq(runs(b, y)
        .into_iter()
        .map(|(len, input, output)| (len, output, input)))
}

// A leading-axis gather from [part, ..., channel] can copy a column
// range directly from [..., part, channel]. Match the physical strides
// even across reshapes. The liveness walk retains exposed intermediates.
pub(super) fn unpack(plan: &mut Plan) {
    if !plan
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::Gather { indices: 1, .. }))
    {
        return;
    }
    let mut packed = vec![None; plan.slots.len()];
    for step in &mut plan.steps {
        if let Op::Permute {
            shape,
            strides: layout,
        } = &step.op
            && let &[parts, .., channels] = shape.as_slice()
            && layout[0] == channels
            && layout.last() == Some(&1)
        {
            let outer = strides(shape);
            if (1..shape.len() - 1).all(|d| shape[d] == 1 || layout[d] == parts * outer[d]) {
                packed[step.dst] = Some((step.src[0], parts, channels));
            }
        }
        let Op::Gather {
            width: parts,
            inner,
            indices: 1,
        } = step.op
        else {
            continue;
        };
        let Some((source, count, width)) = packed[step.src[0]] else {
            continue;
        };
        let Some(&[index]) = plan.slots[step.src[1]].initial.as_deref() else {
            continue;
        };
        if parts != count || inner != step.len || index.fract() != 0.0 {
            continue;
        }
        let index = index as isize;
        let section = if index < 0 {
            index + parts as isize
        } else {
            index
        } as usize;
        if section >= parts {
            continue;
        }
        step.src = vec![source];
        step.op = Op::Copy {
            rows: inner / width,
            width,
            from: section * width,
            to: 0,
            src_pitch: parts * width,
            dst_pitch: width,
        };
    }
}

// Recognize x * (1 + erf(x / sqrt(2))) * 0.5. Retain the original
// evaluation order and never discard a value visible outside the chain.
fn erf_gelu(previous: &[Step], scale: &Step, slots: &[Slot], uses: &[usize]) -> Option<usize> {
    let [.., div, erf, add, mul] = previous else {
        return None;
    };
    let scalar = |s: &Step, value| slots[s.src[1]].initial.as_deref() == Some(&[value]);
    use Binary::{Add, Div, Mul};
    let binary = |s: &Step| match s.op {
        Op::Binary { kind, .. } => Some(kind),
        _ => None,
    };
    (matches!(erf.op, Op::Map(Map::Erf))
        && [div, erf, add, mul]
            .iter()
            .all(|s| s.len == scale.len && uses[s.dst] == 1)
        && matches!(binary(div), Some(Div))
        && scalar(div, std::f32::consts::SQRT_2)
        && erf.src == [div.dst]
        && matches!(binary(add), Some(Add))
        && add.src[0] == erf.dst
        && scalar(add, 1.)
        && matches!(binary(mul), Some(Mul))
        && mul.src == [div.src[0], add.dst]
        && matches!(binary(scale), Some(Mul))
        && scale.src[0] == mul.dst
        && scalar(scale, 0.5))
    .then(|| div.src[0])
}

fn hard_swish(steps: &mut Vec<Step>, step: Step, uses: &mut [usize]) -> Step {
    // HardSwish is x * HardSigmoid(x) only for this exact slope and bias.
    if let Some(last) = steps.last_mut()
        && let Op::Map(Map::HardSigmoid(alpha, 0.5)) = last.op
        && alpha == 1. / 6.
        && uses[last.dst] == 1
        && last.len == step.len
        && matches!(
            step.op,
            Op::Binary {
                kind: Binary::Mul,
                ..
            }
        )
        && (step.src == [last.src[0], last.dst] || step.src == [last.dst, last.src[0]])
    {
        // The folded gate reads x once, allowing a private input scale
        // to fuse as well. Other consumers and exposed graph outputs remain.
        uses[last.src[0]] -= 1;
        last.op = Op::Map(Map::HardSwish);
        last.dst = step.dst;
        return steps.pop().unwrap();
    }
    step
}

// Comparing each label to [0, ..., k-1] makes a one-hot matrix. Its
// product with a finite table selects one row, or zero for other labels.
fn one_hot(step: &Step, slots: &[Slot], k: usize) -> Option<usize> {
    let Op::Binary {
        kind: Binary::Equal,
        shape,
        a,
        b,
    } = &step.op
    else {
        return None;
    };
    let (ids, classes) = match (a.last(), b.last()) {
        (Some(0), Some(1)) => (step.src[0], step.src[1]),
        (Some(1), Some(0)) => (step.src[1], step.src[0]),
        _ => return None,
    };
    let labels = slots[classes].initial.as_deref()?;
    (shape.last() == Some(&k)
        && k <= 1 << 24
        && labels.len() == k
        && labels.iter().enumerate().all(|(i, &x)| x == i as f32))
    .then_some(ids)
}

pub(super) fn fuse(plan: &mut Plan, scales: &mut HashMap<usize, Vec<u32>>) {
    let mut uses = plan.uses();
    let mut steps = Vec::with_capacity(plan.steps.len());
    for step in std::mem::take(&mut plan.steps) {
        let mut step = hard_swish(&mut steps, step, &mut uses);
        if let Op::MatMul { m, k, n } = step.op
            && let Some(last) = steps.last_mut()
            && step.src[0] == last.dst
            && uses[last.dst] == 1
            && let Some(ids) = one_hot(last, &plan.slots, k)
            && plan.slots[ids].size == m
            && last.len == m * k
            && step.len == m * n
            && let Some(table) = plan.slots[step.src[1]].initial.as_deref()
            && table.len() == k * n
            && table.iter().all(|v| v.is_finite())
        {
            last.op = Op::Map(Map::ClassIndex(k as u32));
            last.src = vec![ids];
            last.len = m;
            plan.slots[last.dst].size = m;
            step.op = Op::Remap { inner: n };
            step.src.swap(0, 1);
        }
        if let Some(input) = erf_gelu(&steps, &step, &plan.slots, &uses) {
            steps.truncate(steps.len() - 4);
            steps.push(Step {
                op: Op::Map(Map::ErfGelu),
                src: vec![input],
                ..step
            });
        } else if let Some(last) = steps.last_mut()
            && fold(last, &step, &mut plan.slots, &uses, scales)
        {
            last.dst = step.dst;
        } else {
            steps.push(step);
        }
    }
    plan.steps = steps;
}

fn fold(
    last: &mut Step,
    next: &Step,
    slots: &mut [Slot],
    uses: &[usize],
    scales: &mut HashMap<usize, Vec<u32>>,
) -> bool {
    // A one-sided DFT already pads the end of each signal with zeros.
    // Preserve the original row stride when removing an explicit pad.
    if let Op::Frames {
        signal,
        frames: 1,
        len: padded,
        left: 0,
        ..
    } = last.op
        && let Op::Fourier {
            len,
            hop,
            frames: 1,
            signal: stride,
            window: false,
        } = next.op
        && stride == padded
        && signal <= padded
        && next.src == [last.dst]
        && uses[last.dst] == 1
    {
        last.op = Op::Fourier {
            len,
            hop,
            frames: 1,
            signal,
            window: false,
        };
        last.len = next.len;
        return true;
    }
    // Collapse only complete, unobserved matrix results. The weighted
    // maximum is taken independently within each sample.
    if let Op::MatMul { m, k, n } = last.op
        && let Op::Reduce {
            kind: Reduction::Max,
            width,
            inner,
        } = next.op
        && last.dst == next.src[0]
        && uses[last.dst] == 1
        && width == 64
        && inner == n
        && m.is_multiple_of(width)
        && last.len == m * n
        && next.len == last.len / width
        && slots[last.src[1]].initial.is_some()
        && slots[last.src[1]].size == k * n
        && n >= 64
        && n.is_multiple_of(4)
        && k >= 128
        && k.is_multiple_of(16)
        && n.div_ceil(64) <= 65535
        && m / width <= 65535
    {
        last.op = Op::MaxProjection { rows: width, k, n };
        last.len = next.len;
        return true;
    }
    let Op::Conv(c) = &mut last.op else {
        return false;
    };
    if !matches!(c.activation, Activation::Identity)
        || last.len != next.len
        || next.src[0] != last.dst
        || uses[last.dst] != 1
    {
        return false;
    }
    if matches!(next.op, Op::Map(Map::HardSwish)) {
        c.activation = Activation::HardSwish;
        return true;
    }
    if matches!(next.op, Op::Unary(Activation::Silu)) {
        c.activation = Activation::Silu;
        return true;
    }
    let Op::Binary { kind, shape, a, b } = &next.op else {
        return false;
    };
    let channels = c.output[3];
    let (wi, bi) = (last.src[1], last.src[2]);
    if uses[wi] != 1
        || uses[bi] != 1
        || !matches!(kind, Binary::Add | Binary::Mul)
        || shape.last() != Some(&channels)
        || b.last() != Some(&1)
        || b[..b.len() - 1].iter().any(|&v| v != 0)
        || strides(shape)
            .iter()
            .zip(a)
            .zip(shape)
            .any(|((&v, &s), &n)| n != 1 && v != s)
    {
        return false;
    }
    let Some(values) = slots[next.src[1]].initial.as_deref() else {
        return false;
    };
    if values.len() != channels || !values.iter().all(|v| v.is_finite()) {
        return false;
    }
    // Reject overflow, underflow, and additions rounded away by an
    // existing bias. Cancellation in the convolution can expose a lost term.
    let is_mul = matches!(kind, Binary::Mul);
    let valid = |id: usize| {
        slots[id].initial.as_ref().is_some_and(|data| {
            data.iter().zip(values.iter().cycle()).all(|(&x, &y)| {
                if is_mul {
                    let z = x * y;
                    z.is_normal() || (z == 0. && (x == 0. || y == 0.))
                } else {
                    let z = x + y;
                    z.is_finite()
                        && (y == 0. || z != x)
                        && (x == 0. || z != y)
                        && (f64::from(z) - (f64::from(x) + f64::from(y))).abs() <= 1e-5
                }
            })
        })
    };
    if !valid(bi) {
        return false;
    }
    let resident = slots[wi].initial.as_ref().is_some_and(Vec::is_empty);
    if is_mul && resident {
        // Only replay an exact sequence of multipliers whose range checks
        // succeeded on the original filter. A rejected fold stays separate.
        let Some(expected) = scales.get_mut(&wi) else {
            return false;
        };
        if !expected
            .iter()
            .take(channels)
            .copied()
            .eq(values.iter().map(|x| x.to_bits()))
        {
            return false;
        }
        expected.drain(..channels);
    } else if is_mul {
        if !valid(wi) {
            return false;
        }
        scales
            .entry(wi)
            .or_default()
            .extend(values.iter().map(|x| x.to_bits()));
    }
    let values = values.to_vec();
    let mut update = |id: usize| {
        let data = slots[id].initial.as_mut().unwrap();
        for row in data.chunks_exact_mut(channels) {
            for (v, &scale) in row.iter_mut().zip(&values) {
                if matches!(kind, Binary::Mul) {
                    *v *= scale;
                } else {
                    *v += scale;
                }
            }
        }
    };
    if is_mul && !resident {
        update(wi);
    }
    update(bi);
    true
}
