//! Move a row selection ahead of operations that never mix rows.
//! A branch can shrink only if every use, including graph outputs, agrees.
use super::{Op, Plan, Slot, Step};

#[cfg(test)]
mod tests;

// Only these operands carry the row axis. The other inputs are shared,
// including matrix weights, channel biases, and normalization parameters.
fn row_inputs(op: &Op) -> &'static [usize] {
    match op {
        Op::BiasResidual { .. } => &[0, 2],
        _ => &[0],
    }
}

fn independent(step: &Step, slots: &[Slot], rows: usize) -> bool {
    let len = step.len;
    if slots[step.dst].size != len || !len.is_multiple_of(rows) {
        return false;
    }
    let channels = len / rows;
    let size = |i: usize| slots[step.src[i]].size;
    match step.op {
        Op::MatMul { m, k, n } => {
            m == rows
                && n == channels
                && rows.checked_mul(k) == Some(size(0))
                && k.checked_mul(n) == Some(size(1))
        }
        Op::Unary(_) | Op::Map(_) => size(0) == len,
        Op::LayerNorm { width, .. } | Op::RmsNorm { width, .. } | Op::BiasGelu { width, .. } => {
            width > 0 && channels.is_multiple_of(width) && size(0) == len
        }
        Op::BiasResidual { width, .. } => width == channels && size(0) == len && size(2) == len,
        _ => false,
    }
}

fn static_selection(index: &Slot, width: usize, count: usize) -> bool {
    index.size == count
        && index.initial.as_ref().is_some_and(|ids| {
            ids.len() == count
                && ids.iter().all(|v| {
                    v.fract() == 0.
                        && f64::from(*v) >= -(width as f64)
                        && f64::from(*v) < width as f64
                })
        })
}

pub(super) fn push_gathers(plan: &mut Plan) {
    // Match on logical slots before storage reuse. Process a contiguous
    // suffix so every new gather can run before its first consumer.
    let mut end = plan.steps.len();
    while end > 1 {
        end -= 1;
        end = push(plan, end).unwrap_or(end);
    }
}

fn push(plan: &mut Plan, end: usize) -> Option<usize> {
    let gather = &plan.steps[end];
    let Op::Gather {
        width,
        inner,
        indices,
    } = gather.op
    else {
        return None;
    };
    let &[root, index] = gather.src.as_slice() else {
        return None;
    };
    if indices == 0
        || inner == 0
        || indices > width / 2
        || plan.steps[end - 1].dst != root
        || !static_selection(&plan.slots[index], width, indices)
        || !gather.len.is_multiple_of(inner)
    {
        return None;
    }
    let selected = gather.len / inner;
    if selected == 0
        || !selected.is_multiple_of(indices)
        || !plan.slots[root].size.is_multiple_of(inner)
    {
        return None;
    }
    let rows = plan.slots[root].size / inner;
    if rows == 0 || (selected / indices).checked_mul(width) != Some(rows) {
        return None;
    }
    let uses = plan.uses();
    let mut need = vec![0usize; plan.slots.len()];
    need[root] = 1;
    let mut start = end;
    let mut dense = false;
    while start > 0 {
        let step = &plan.steps[start - 1];
        if need[step.dst] == 0 || need[step.dst] != uses[step.dst] {
            break;
        }
        if !independent(step, &plan.slots, rows) {
            break;
        }
        dense |= matches!(step.op, Op::MatMul { .. });
        need[step.dst] = 0;
        for &i in row_inputs(&step.op) {
            need[step.src[i]] += 1;
        }
        start -= 1;
    }
    if !dense {
        return None;
    }
    // Materialize each boundary once. A residual may be shared by two
    // shrunken paths or remain visible at full size elsewhere.
    // Reuse the consumer counts as a slot map. Zero means unchanged,
    // since every new destination follows the existing input slots.
    let mut replacements = need;
    let mut boundary = Vec::new();
    for (src, target) in replacements.iter_mut().enumerate() {
        if *target == 0 {
            continue;
        }
        let inner = plan.slots[src].size / rows;
        let len = selected * inner;
        let dst = plan.slots.len();
        plan.slots.push(Slot {
            size: len,
            initial: None,
        });
        boundary.push(Step {
            op: Op::Gather {
                width,
                inner,
                indices,
            },
            src: vec![src, index],
            dst,
            len,
        });
        *target = dst;
    }
    let output = gather.dst;
    for s in &mut plan.steps[start..end] {
        for &i in row_inputs(&s.op) {
            let target = replacements[s.src[i]];
            if target != 0 {
                s.src[i] = target;
            }
        }
        if let Op::MatMul { m, .. } = &mut s.op {
            *m = selected;
        }
        s.len = s.len / rows * selected;
        plan.slots[s.dst].size = s.len;
    }
    plan.steps[end - 1].dst = output;
    plan.steps.remove(end);
    plan.steps.splice(start..start, boundary);
    Some(start)
}
