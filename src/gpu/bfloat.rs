//! Store two bfloat16 constants in one word when doing so is lossless.
//! The shader restores the FP32 operands before multiplication.
use super::{
    Command, Kernel,
    projection::{self, Store},
};
use crate::backend::{Op, Plan, Slot, Step};
use rayon::prelude::*;

pub(super) const MIN_ROWS: usize = 64;

// Original matrix dimensions of losslessly packed device buffers, by slot.
pub(super) type Resident = std::collections::HashMap<usize, [usize; 2]>;

pub(super) fn exact(slot: &Slot, elements: usize) -> bool {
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

pub(super) fn matrices<'a>(
    s: &'a Step,
    store: Option<Store>,
    slots: &[Slot],
    uses: &[usize],
    resident: &Resident,
) -> Option<&'a [usize]> {
    let Op::MatMul { m, k, n } = s.op else {
        return None;
    };
    // Only the staged projection kernel decodes these constants. Prove
    // its dispatch limits even for the smallest tile. A gated product
    // needs both panels in the same format. Bias, residual and shared
    // operands keep their original representation.
    let weights = match store {
        Some(Store::Bias { .. } | Store::Gelu(_) | Store::Residual { .. }) => s.src.get(1..2)?,
        None if (2..=3).contains(&s.src.len()) => &s.src[1..],
        _ => return None,
    };
    let elements = k.checked_mul(n)?;
    (projection::dense(k, n)
        && m >= MIN_ROWS
        && m.div_ceil(16) <= 65_535
        && n / 64 <= 65_535
        && m.checked_mul(n) == Some(s.len)
        && weights.iter().all(|&id| {
            let slot = &slots[id];
            uses[id] == 1
                && (exact(slot, elements)
                    || (slot.size == elements
                        && slot.initial.as_ref().is_some_and(Vec::is_empty)
                        && resident.get(&id) == Some(&[k, n])))
        }))
    .then_some(weights)
}

#[cfg(test)]
pub(super) fn pack(p: &mut Plan, uses: &[usize], stores: &[(usize, Store)]) -> Vec<usize> {
    pack_with(p, uses, stores, &Resident::default())
}

pub(super) fn pack_with(
    p: &mut Plan,
    uses: &[usize],
    stores: &[(usize, Store)],
    resident: &Resident,
) -> Vec<usize> {
    let selected: Vec<_> = p
        .steps
        .par_iter()
        .enumerate()
        .filter_map(|(i, s)| {
            if !matches!(s.op, Op::MatMul { .. }) {
                return None;
            }
            let store = stores
                .binary_search_by_key(&i, |&(id, _)| id)
                .ok()
                .map(|j| stores[j].1);
            matrices(s, store, &p.slots, uses, resident).map(|ids| (i, ids))
        })
        .collect();
    if selected.is_empty() {
        return Vec::new();
    }
    let mut convert = vec![false; p.slots.len()];
    let selected = selected
        .into_iter()
        .map(|(i, ids)| {
            for &id in ids {
                convert[id] = true;
            }
            i
        })
        .collect();
    p.slots
        .par_iter_mut()
        .zip(convert)
        .for_each(|(slot, pack)| {
            if pack {
                let v = slot.initial.as_mut().unwrap();
                if v.is_empty() {
                    // matrices() verified that the device already owns the pairs.
                    slot.size /= 2;
                    return;
                }
                // Each pair fits in the first word. Write toward the front
                // to avoid a second allocation while uploading the model.
                for i in 0..v.len() / 32 {
                    let row = &v[i * 32..][..32];
                    let packed: [f32; 16] = std::array::from_fn(|j| {
                        f32::from_bits(row[2 * j].to_bits() | (row[2 * j + 1].to_bits() >> 16))
                    });
                    v[i * 16..][..16].copy_from_slice(&packed);
                }
                v.truncate(v.len() / 2);
                v.shrink_to_fit();
                slot.size = v.len();
            }
        });
    selected
}

pub(super) fn bind(c: &mut Command<'_>) {
    let (s, store) = match c.kernel {
        Kernel::Standard(s) => (s, Store::Dense),
        Kernel::Compact(s) => (s, Store::Compact),
        Kernel::Projection(s, store) => (s, store),
        _ => unreachable!("expected a matrix projection"),
    };
    c.kernel = Kernel::Bfloat(s, store);
}
