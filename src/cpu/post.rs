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
    let bias = other(mat, add, width, Operand::Bias)?;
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

// Only the bias and scale may broadcast, both along the last axis.
fn other(prev: &Step, step: &Step, width: usize, operand: Operand) -> Option<usize> {
    let Op::Binary { kind, shape, a, b } = &step.op else {
        return None;
    };
    if step.len != prev.len || shape.last() != Some(&width) {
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

pub(super) fn residual(
    x: &[f32],
    bias: &[f32],
    skip: &[f32],
    scale: Option<&[f32]>,
    dst: &mut [f32],
) {
    let width = bias.len();
    dst.par_chunks_exact_mut(width)
        .with_min_len((4096 / width).max(1))
        .zip(x.par_chunks_exact(width))
        .zip(skip.par_chunks_exact(width))
        .for_each(|((out, row), residual)| {
            if let Some(s) = scale {
                for i in 0..width {
                    out[i] = (row[i] + bias[i]) * s[i] + residual[i];
                }
            } else {
                for i in 0..width {
                    out[i] = (row[i] + bias[i]) + residual[i];
                }
            }
        });
}
