//! Keep the private intermediates in a gated feed-forward block compact.
//! Both projections read the same rows. Pointwise operations preserve
//! equality, so only the last projection needs to expand skipped rows.
//! Adjacent independent projections can also share the equality scan.
use super::{
    simd::projection::{self, Tiles},
    *,
};

#[derive(Clone, Copy)]
pub(super) enum Part {
    First,
    Next,
    Gate,
    Up,
    Down,
}

// Reserve the scan for wide products with enough full tiles to skip.
pub(super) fn eligible(m: usize, k: usize, n: usize) -> bool {
    (64..=4096).contains(&m) && m.is_multiple_of(8) && k >= 128 && n >= 256 && n.is_multiple_of(32)
}

// The weight packer installs the full dense schedule after the graph rewrite.
fn project(part: Part) -> Kernel {
    Kernel::Compact(part, Panels::Direct)
}

pub(super) fn schedule(p: &Plan, kernels: &mut [Kernel]) {
    if !p
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::MatMul { m,k,n } if eligible(m,k,n)))
    {
        return;
    }
    let uses = p.uses();
    for (i, seq) in p.steps.windows(5).enumerate() {
        let group = &mut kernels[i..i + 5];
        if group.iter().all(|k| matches!(k, Kernel::Generic))
            && let Some(width) = pattern(seq, &p.slots, &uses)
        {
            use Part::*;
            group.copy_from_slice(&[
                project(Gate),
                project(Up),
                Kernel::Prefix(width),
                Kernel::Prefix(width),
                project(Down),
            ]);
        }
    }
    // Sibling projections, including Q/K/V with differing output widths,
    // have the same row map even when their outputs are fully observable.
    let mut previous = None;
    for (i, s) in p.steps.iter().enumerate() {
        if matches!(kernels[i], Kernel::Generic)
            && let Some([m, k, _]) = product(s, &p.slots, &uses)
        {
            let key = (s.src[0], m, k);
            if previous == Some(key) {
                if matches!(kernels[i - 1], Kernel::Generic) {
                    kernels[i - 1] = project(Part::First);
                }
                kernels[i] = project(Part::Next);
            }
            previous = Some(key);
        } else {
            previous = None;
        }
    }
}

fn pattern(seq: &[Step], slots: &[Slot], uses: &[usize]) -> Option<usize> {
    let [gate, up, map, mul, down] = seq else {
        return None;
    };
    let product = |s: &Step| product(s, slots, uses);
    let [m, k, n] = product(gate)?;
    let [rows, hidden, _] = product(down)?;
    let Op::Binary {
        kind: Binary::Mul,
        shape,
        a,
        b,
    } = &mul.op
    else {
        return None;
    };
    (product(up)? == [m, k, n]
        && (m, n) == (rows, hidden)
        && matches!(map.op, Op::Map(_))
        && gate.src[0] == up.src[0]
        && map.src == [gate.dst]
        && (mul.src == [map.dst, up.dst] || mul.src == [up.dst, map.dst])
        && down.src[0] == mul.dst
        && seq[..4]
            .iter()
            .all(|s| uses[s.dst] == 1 && s.len == gate.len && slots[s.dst].size == s.len)
        && shape.iter().try_fold(1usize, |x, &v| x.checked_mul(v)) == Some(gate.len)
        && attention::contiguous(shape, a, 1)
        && attention::contiguous(shape, b, 1))
    .then_some(n)
}

#[target_feature(enable = "avx512f")]
pub(super) fn run(
    part: Part,
    tiles: &mut Option<Tiles>,
    [m, k, n]: [usize; 3],
    x: &[f32],
    weights: &[f32],
    dst: &mut [f32],
) -> bool {
    if matches!(part, Part::Gate | Part::First) {
        *tiles = Tiles::select(m, k, x);
    }
    let dims = [m, k, n];
    let Some(t) = tiles else { return false };
    match part {
        Part::First | Part::Next => projection::retained::<false, false>(t, dims, x, weights, dst),
        Part::Down => projection::retained::<true, false>(t, dims, x, weights, dst),
        Part::Gate | Part::Up => projection::retained::<false, true>(t, dims, x, weights, dst),
    }
    true
}

fn product(s: &Step, slots: &[Slot], uses: &[usize]) -> Option<[usize; 3]> {
    let Op::MatMul { m, k, n } = s.op else {
        return None;
    };
    let &[x, w] = s.src.as_slice() else {
        return None;
    };
    (eligible(m, k, n)
        && m.checked_mul(k) == Some(slots[x].size)
        && m.checked_mul(n) == Some(s.len)
        && uses[w] == 1
        && k.checked_mul(n) == Some(slots[w].initial.as_ref()?.len()))
    .then_some([m, k, n])
}

#[cfg(test)]
mod tests;
