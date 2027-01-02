use super::*;

// Inspect adjacent steps while every intermediate still has its own slot.
// Leave the projection intact, so it can still use packed weights.
pub(crate) fn fuse(plan: &mut Plan) {
    let uses = plan.uses();
    let mut skip = vec![false; plan.steps.len()];
    for i in 0..plan.steps.len() {
        if let Some((step, end)) = chain(&plan.steps[i..], &uses) {
            skip[i + 1..i + end].fill(true);
            plan.steps[i + end] = step;
        }
    }
    let mut skip = skip.into_iter();
    plan.steps.retain(|_| !skip.next().unwrap());
    super::select::push_gathers(plan);
    // Folding a projection or a residual can expose a selection directly
    // on the output of an attention head.
    super::attention::select_queries(plan);
}

fn chain(steps: &[Step], uses: &[usize]) -> Option<(Step, usize)> {
    let [mat, add, next, ..] = steps else {
        return None;
    };
    let Op::MatMul { n: width, .. } = mat.op else {
        return None;
    };
    if width == 0 || !width.is_multiple_of(16) || uses[add.dst] != 1 {
        return None;
    }
    let (bias, _) = row_bias(mat, add, width)?;
    if let Op::Map(kind @ (Map::Gelu | Map::ErfGelu)) = next.op {
        return (next.src == [add.dst] && next.len == add.len).then(|| {
            (
                Step {
                    op: Op::BiasGelu { width, kind },
                    src: vec![mat.dst, bias],
                    dst: next.dst,
                    len: next.len,
                },
                2,
            )
        });
    }
    let scaled = matches!(
        next.op,
        Op::Binary {
            kind: Binary::Mul,
            ..
        }
    );
    let (prev, last, end) = if scaled {
        (next, steps.get(3)?, 3)
    } else {
        (add, next, 2)
    };
    if uses[prev.dst] != 1 {
        return None;
    }
    let residual = other(prev, last, width, Operand::Residual)?;
    let mut src = vec![mat.dst, bias, residual];
    if scaled {
        src.push(other(add, next, width, Operand::Scale)?);
    }
    Some((
        Step {
            op: Op::BiasResidual { width, scaled },
            src,
            dst: last.dst,
            len: last.len,
        },
        end,
    ))
}

enum Operand {
    Bias,
    Scale,
    Residual,
}

// A complete matrix plus one row, preserving the original operand order.
pub(crate) fn row_bias(mat: &Step, add: &Step, width: usize) -> Option<(usize, bool)> {
    let bias = other(mat, add, width, Operand::Bias)?;
    Some((bias, add.src[0] == bias))
}

// Only the bias and scale may broadcast, both along the last axis.
fn other(prev: &Step, step: &Step, width: usize, operand: Operand) -> Option<usize> {
    let Op::Binary { kind, shape, a, b } = &step.op else {
        return None;
    };
    if step.src.len() != 2
        || step.len != prev.len
        || shape.last() != Some(&width)
        || shape.len() != a.len()
        || shape.len() != b.len()
        || shape.iter().try_fold(1usize, |x, &d| x.checked_mul(d))? != step.len
    {
        return None;
    }
    let i = step.src.iter().position(|&id| id == prev.dst)?;
    let (input, other) = if i == 0 { (a, b) } else { (b, a) };
    if !attention::contiguous(shape, input, 1) {
        return None;
    }
    let valid = match (operand, kind) {
        (Operand::Bias, Binary::Add) | (Operand::Scale, Binary::Mul) => {
            matches!(other.as_slice(), [strides @ .., 1] if strides.iter().all(|&s| s == 0))
        }
        (Operand::Residual, Binary::Add) => other == input,
        _ => false,
    };
    valid.then_some(step.src[1 - i])
}

// The skip tensor can be either operand. It must remain indexed by the
// original row even when equal projected rows are evaluated only once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Residual {
    Left,
    Right,
}

pub(crate) fn rms_residual(
    norm: &Step,
    add: &Step,
    uses: &[usize],
    slots: &[Slot],
) -> Option<(usize, Residual)> {
    let Op::RmsNorm { width, .. } = norm.op else {
        return None;
    };
    let Op::Binary {
        kind: Binary::Add,
        shape,
        a,
        b,
    } = &add.op
    else {
        return None;
    };
    let &[left, right] = add.src.as_slice() else {
        return None;
    };
    if norm.src.len() != 2
        || width == 0
        || !norm.len.is_multiple_of(width)
        || slots[norm.src[0]].size != norm.len
        || slots[norm.src[1]].size != width
        || slots[norm.dst].size != norm.len
        || uses[norm.dst] != 1
        || add.len != norm.len
        || shape.iter().try_fold(1usize, |x, &v| x.checked_mul(v))? != norm.len
        || !attention::contiguous(shape, a, 1)
        || !attention::contiguous(shape, b, 1)
    {
        return None;
    }
    let (skip, side) = if left == norm.dst {
        (right, Residual::Right)
    } else if right == norm.dst {
        (left, Residual::Left)
    } else {
        return None;
    };
    (slots[skip].size == norm.len).then_some((skip, side))
}

// Two projections share an input. The first is a gate, multiplied by
// its sigmoid and then by the other projection. Check logical values
// before slot reuse so even an exposed intermediate prevents fusion.
#[cfg(any(
    test,
    target_arch = "x86_64",
    target_arch = "aarch64",
    feature = "wgpu"
))]
pub(crate) fn swiglu(steps: &[Step], slots: &[Slot], uses: &[usize]) -> Option<[usize; 2]> {
    let [gate, up, a, b, sigmoid, scaled, out, ..] = steps else {
        return None;
    };
    let Op::MatMul { m, k, n } = gate.op else {
        return None;
    };
    let &[x, w] = gate.src.as_slice() else {
        return None;
    };
    let &[other_x, v] = up.src.as_slice() else {
        return None;
    };
    let len = m.checked_mul(n)?;
    let weights = k.checked_mul(n)?;
    let constant = |id: usize, size: usize| {
        slots[id].size == size
            && slots[id]
                .initial
                .as_ref()
                .is_some_and(|x| x.len() == size || (id == w || id == v) && x.is_empty())
    };
    if m == 0
        || k == 0
        || n == 0
        || x != other_x
        || !matches!(up.op, Op::MatMul { m: r, k: s, n: t } if (r, s, t) == (m, k, n))
        || slots[x].size != m.checked_mul(k)?
        || !constant(w, weights)
        || !constant(v, weights)
        || uses[w] != 1
        || uses[v] != 1
        || !matches!(sigmoid.op, Op::Unary(Activation::Sigmoid))
        || sigmoid.src != [a.dst]
    {
        return None;
    }
    if steps[..7]
        .iter()
        .any(|s| s.len != len || slots[s.dst].size != len)
        || uses[a.dst] != 2
        || [gate, up, b, sigmoid, scaled]
            .iter()
            .any(|s| uses[s.dst] != 1)
    {
        return None;
    }
    let left = other(gate, a, n, Operand::Bias)?;
    let right = other(up, b, n, Operand::Bias)?;
    let product = |s: &Step, first: usize, second: usize| {
        matches!(&s.op, Op::Binary { kind: Binary::Mul, shape, a, b }
            if s.src == [first, second]
                && attention::contiguous(shape, a, 1)
                && attention::contiguous(shape, b, 1))
    };
    (a.src == [gate.dst, left]
        && b.src == [up.dst, right]
        && constant(left, n)
        && constant(right, n)
        && product(scaled, a.dst, sigmoid.dst)
        && product(out, scaled.dst, b.dst))
    .then_some([left, right])
}

#[cfg(test)]
pub(crate) fn swiglu_plan(m: usize, k: usize, n: usize) -> (Plan, Vec<f32>) {
    let values = |count: usize, s: usize| {
        (0..count)
            .map(|i| ((i * s % 79) as f32 - 39.) / 157.)
            .collect::<Vec<_>>()
    };
    let mut slots: Vec<_> = (0..12)
        .map(|_| Slot {
            size: m * n,
            initial: None,
        })
        .collect();
    slots[0].size = m * k;
    for (id, len) in [(1, k * n), (2, k * n), (3, n), (4, n)] {
        slots[id] = Slot {
            size: len,
            initial: Some(values(len, 7 + id)),
        };
    }
    let step = |op, src, dst| Step {
        op,
        src,
        dst,
        len: m * n,
    };
    let mat = || Op::MatMul { m, k, n };
    let binary = |kind, stride| Op::Binary {
        kind,
        shape: vec![m, n],
        a: vec![n, 1],
        b: vec![stride, 1],
    };
    let steps = vec![
        step(mat(), vec![0, 1], 5),
        step(mat(), vec![0, 2], 6),
        step(binary(Binary::Add, 0), vec![5, 3], 7),
        step(binary(Binary::Add, 0), vec![6, 4], 8),
        step(Op::Unary(Activation::Sigmoid), vec![7], 9),
        step(binary(Binary::Mul, n), vec![7, 9], 10),
        step(binary(Binary::Mul, n), vec![10, 8], 11),
    ];
    (
        Plan {
            steps,
            slots,
            input: 0,
            input_shape: vec![m, k],
            outputs: vec![11],
            output_shapes: vec![vec![m, n]],
        },
        values(m * k, 13),
    )
}

#[test]
fn gated_projections_require_private_values_and_exact_broadcasts() {
    let (mut plan, _) = swiglu_plan(11, 7, 9);
    let biases = |p: &Plan| swiglu(&p.steps, &p.slots, &p.uses());
    assert_eq!(biases(&plan), Some([3, 4]));
    for id in 5..=10 {
        plan.outputs.push(id);
        assert!(biases(&plan).is_none());
        plan.outputs.pop();
    }
    for index in [2, 3, 5, 6] {
        let mut p = plan.clone();
        let Op::Binary { b, .. } = &mut p.steps[index].op else {
            unreachable!()
        };
        b.swap(0, 1);
        assert!(biases(&p).is_none());
    }
    plan.slots[3].initial = None;
    assert!(biases(&plan).is_none());
}
