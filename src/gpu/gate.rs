//! Consume a per-sample channel scale during the input load of a 1x1
//! convolution. Add an optional full-size residual at the final store.
use crate::backend::{Activation, Binary, Conv, Op, Plan, Step, attention::contiguous};

fn gate(prev: &Step, step: &Step, uses: &[usize]) -> Option<Conv> {
    let Op::Binary {
        kind: Binary::Mul,
        shape,
        a,
        b,
    } = &prev.op
    else {
        return None;
    };
    let Op::Conv(c) = step.op else {
        return None;
    };
    let [batch, h, w, k] = c.input;
    let n = c.output[3];
    let [stride, middle @ .., 1] = b.as_slice() else {
        return None;
    };
    let rows = batch.checked_mul(h)?.checked_mul(w)?;
    // Flattened spatial axes are common. Require the same row-major
    // activation and exactly one channel vector per sample.
    if prev.src.len() != 2
        || step.src.len() != 3
        || step.src[0] != prev.dst
        || uses[prev.dst] != 1
        || shape.first() != Some(&batch)
        || shape.last() != Some(&k)
        || b.len() != shape.len()
        || !middle.iter().all(|&s| s == 0)
        || !(*stride == k || (batch == 1 && *stride == 0))
        || !contiguous(shape, a, 1)
        || prev.len != rows.checked_mul(k)?
        || step.len != rows.checked_mul(n)?
        || c.input[..3] != c.output[..3]
        || c.kernel != [1, 1]
        || c.stride != [1, 1]
        || c.pad != [0, 0]
        || c.groups != 1
        || !matches!(c.activation, Activation::Identity)
        // The tiled kernel has no partial input panel on this path.
        || rows < 64
        || rows.div_ceil(16) > 65_535
        || k < 128
        || !k.is_multiple_of(16)
        || !(matches!(n, 16 | 32) || n >= 64 && n.is_multiple_of(4))
        || n.div_ceil(64) > 65_535
    {
        return None;
    }
    Some(c)
}

fn residual(s: &Step, conv: &Step, uses: &[usize]) -> bool {
    matches!(&s.op, Op::Binary { kind: Binary::Add, shape, a, b }
        if uses[conv.dst] == 1
            && s.src.len() == 2
            && s.src[0] == conv.dst
            && s.len == conv.len
            && contiguous(shape, a, 1)
            && contiguous(shape, b, 1))
}

pub(super) fn fuse(p: &mut Plan) {
    if !p.steps.iter().any(|s| matches!(s.op, Op::Conv(_))) {
        return;
    }
    let uses = p.uses();
    let mut remaining = std::mem::take(&mut p.steps).into_iter().peekable();
    let mut steps = Vec::<Step>::with_capacity(remaining.len());
    while let Some(mut s) = remaining.next() {
        if let Some(prev) = steps.last()
            && let Some(c) = gate(prev, &s, &uses)
            && p.slots[prev.src[0]].size == prev.len
            && p.slots[prev.src[1]].size == c.input[0] * c.input[3]
        {
            // Extend all source lifetimes through the combined dispatch
            // before assigning physical slots. Outputs count as observers.
            s.src[0] = prev.src[0];
            s.src.push(prev.src[1]);
            steps.pop();
            if let Some(add) = remaining.next_if(|next| residual(next, &s, &uses)) {
                s.src.push(add.src[1]);
                s.dst = add.dst;
            }
        }
        steps.push(s);
    }
    p.steps = steps;
}
