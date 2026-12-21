//! Read a private channel concatenation directly in the tiled 1x1 kernel.
//! We bind at most three sources, one weight, one bias and one output.
use super::{heads::Transform, projection::Store};
use crate::backend::{Op, Plan};
use std::ops::RangeInclusive;

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub(super) widths: [usize; 3],
    pub(super) resize: bool,
}

struct Match {
    src: Vec<usize>,
    layout: Layout,
    copies: RangeInclusive<usize>,
    resize: Option<usize>,
}

fn pattern(
    p: &Plan,
    i: usize,
    uses: &[usize],
    last: &[Option<usize>],
    writes: &[usize],
) -> Option<Match> {
    let step = &p.steps[i];
    let Op::Conv(c) = step.op else { return None };
    let &[cat, weight, bias] = step.src.as_slice() else {
        return None;
    };
    let [batch, h, w, k] = c.input;
    let rows = batch.checked_mul(h)?.checked_mul(w)?;
    let n = c.output[3];
    let count = writes[cat];
    if c.groups != 1
        || c.kernel != [1, 1]
        || c.pad != [0, 0]
        || c.stride != [1, 1]
        || c.input[..3] != c.output[..3]
        || !(2..=3).contains(&count)
        || uses[cat] != 1
        || p.slots[cat].initial.is_some()
        || rows < 64
        || rows.div_ceil(16) > 65_535
        || k < 32
        || !k.is_multiple_of(16)
        || !(matches!(n, 16 | 32) || n >= 64 && n.is_multiple_of(4))
        || n.div_ceil(64) > 65_535
        || rows.checked_mul(k)? != p.slots[cat].size
        || rows.checked_mul(n)? != step.len
        || p.slots[step.dst].size != step.len
        || p.slots[weight].size != k.checked_mul(n)?
        || p.slots[bias].size != n
    {
        return None;
    }
    // Require one complete partition. All pieces must still name their
    // original value at the later convolution, even across other branches.
    let end = last[cat]?;
    let start = (end + 1).checked_sub(count)?;
    if end >= i {
        return None;
    }
    let mut widths = [0; 3];
    let mut src = step.src.clone();
    let mut offset: usize = 0;
    for (j, s) in p.steps[start..=end].iter().enumerate() {
        let Op::Copy {
            rows: r,
            width,
            from: 0,
            to,
            src_pitch,
            dst_pitch,
        } = s.op
        else {
            return None;
        };
        let &[id] = s.src.as_slice() else { return None };
        if s.dst != cat
            || s.len != p.slots[cat].size
            || r != rows
            || width == 0
            || !width.is_multiple_of(16)
            || src_pitch != width
            || dst_pitch != k
            || to != offset
            || p.slots[id].size != rows.checked_mul(width)?
            || last[id].is_some_and(|t| t >= start + j)
            || id == step.dst
        {
            return None;
        }
        widths[j] = width;
        offset = offset.checked_add(width)?;
        if j == 0 {
            src[0] = id;
        } else {
            src.push(id);
        }
    }
    if offset != k {
        return None;
    }

    // Optionally read the first piece before its nearest-neighbor 2x resize.
    // Both spatial axes must double exactly, including at sample boundaries.
    let resize = if uses[src[0]] == 1
        && writes[src[0]] == 1
        && let Some(r) = last[src[0]]
        && r < start
        && let Op::Resize {
            input: [b, y, x, a],
            scale: [2, 2],
        } = p.steps[r].op
        && let &[id] = p.steps[r].src.as_slice()
        && b == batch
        && y.checked_mul(2) == Some(h)
        && x.checked_mul(2) == Some(w)
        && a == widths[0]
        && p.steps[r].len == p.slots[src[0]].size
        && p.slots[id].size.checked_mul(4) == Some(p.steps[r].len)
        && last[id].is_none_or(|t| t < r)
        && id != step.dst
    {
        src[0] = id;
        Some(r)
    } else {
        None
    };
    Some(Match {
        src,
        layout: Layout {
            widths,
            resize: resize.is_some(),
        },
        copies: start..=end,
        resize,
    })
}

pub(super) fn fuse(
    p: &mut Plan,
    transforms: &mut [(usize, Transform)],
    stores: &mut [(usize, Store)],
) -> Vec<(usize, Layout)> {
    if !p
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::Copy {width,dst_pitch,..} if width < dst_pitch))
    {
        return Vec::new();
    }
    let uses = p.uses();
    let last = p.producers();
    let mut writes = vec![0usize; p.slots.len()];
    for s in &p.steps {
        writes[s.dst] += 1;
    }
    let mut keep = vec![true; p.steps.len()];
    let mut joins = Vec::new();
    for i in 0..p.steps.len() {
        if let Some(m) = pattern(p, i, &uses, &last, &writes) {
            keep[m.copies].fill(false);
            if let Some(r) = m.resize {
                keep[r] = false;
            }
            p.steps[i].src = m.src;
            joins.push((i, m.layout));
        }
    }
    if joins.is_empty() {
        return joins;
    }
    // Only copies and resizes were removed. All recorded kernels survive.
    let mut next = 0;
    let remap: Vec<_> = keep
        .iter()
        .map(|&retain| {
            let i = next;
            next += usize::from(retain);
            i
        })
        .collect();
    for (i, _) in transforms {
        *i = remap[*i];
    }
    for (i, _) in stores {
        *i = remap[*i];
    }
    for (i, _) in &mut joins {
        *i = remap[*i];
    }
    let mut keep = keep.into_iter();
    p.steps.retain(|_| keep.next().unwrap());
    joins
}

#[cfg(test)]
mod tests;
