//! Store two bfloat16 constants in one word when doing so is lossless.
//! The shader restores the FP32 operands before multiplication.
use super::{
    Command, Kernel,
    projection::{self, Store},
};
use crate::backend::{Op, Plan, Slot, Step};
use rayon::prelude::*;

fn exact(slot: &Slot, elements: usize) -> bool {
    let Some(v) = &slot.initial else {
        return false;
    };
    // Reject ordinary FP32 matrices early. Check every remaining bit
    // using an OR reduction that can be vectorized.
    v.len() == elements
        && slot.size == elements
        && v.iter().take(32).all(|x| x.to_bits() & 0xffff == 0)
        && v.iter().fold(0u32, |bits, x| bits | x.to_bits()) & 0xffff == 0
}

fn eligible(s: &Step, slots: &[Slot], uses: &[usize]) -> bool {
    let Op::MatMul { m, k, n } = s.op else {
        return false;
    };
    // Only the staged projection kernel decodes these constants. Prove
    // its dispatch limits even for the smallest tile. A gated product
    // needs both panels in the same format. Bias, residual and shared
    // operands keep their original representation.
    let Some(elements) = k.checked_mul(n) else {
        return false;
    };
    projection::dense(k, n)
        && m >= 64
        && m.div_ceil(16) <= 65_535
        && n / 64 <= 65_535
        && m.checked_mul(n) == Some(s.len)
        && (2..=3).contains(&s.src.len())
        && s.src[1..]
            .iter()
            .all(|&id| uses[id] == 1 && exact(&slots[id], elements))
}

pub(super) fn pack(p: &mut Plan, uses: &[usize]) -> Vec<usize> {
    let selected: Vec<_> = p
        .steps
        .par_iter()
        .enumerate()
        .filter_map(|(i, s)| eligible(s, &p.slots, uses).then_some(i))
        .collect();
    if selected.is_empty() {
        return selected;
    }
    let mut convert = vec![false; p.slots.len()];
    for &i in &selected {
        for &id in &p.steps[i].src[1..] {
            convert[id] = true;
        }
    }
    p.slots
        .par_iter_mut()
        .zip(convert)
        .for_each(|(slot, pack)| {
            if pack {
                let v = slot.initial.as_mut().unwrap();
                *v = v
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| f32::from_bits(p[0].to_bits() | (p[1].to_bits() >> 16)))
                    .collect();
                slot.size = v.len();
            }
        });
    selected
}

// The portable allocator renumbers slots. Track original step indices
// through lowering, skipping the two synthetic row-index commands.
pub(super) fn bind(commands: &mut [Command<'_>], selected: Vec<usize>) {
    let mut indices = selected.into_iter().peekable();
    let steps = commands
        .iter_mut()
        .filter(|c| !matches!(c.kernel, Kernel::RowStarts { .. } | Kernel::RowIndex { .. }));
    for (i, c) in steps.enumerate() {
        if indices.peek() != Some(&i) {
            continue;
        }
        let (s, store) = match c.kernel {
            Kernel::Standard(s) => (s, Store::Dense),
            Kernel::Compact(s) => (s, Store::Compact),
            Kernel::Projection(s, store) => (s, store),
            _ => unreachable!("expected a matrix projection"),
        };
        c.kernel = Kernel::Bfloat(s, store);
        indices.next();
    }
    assert!(indices.next().is_none());
}
