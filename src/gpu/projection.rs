//! WGPU stores for dense projections. Work on logical values before reuse.
use super::heads::Transform;
use crate::backend::{Activation, Binary, Map, Op, Plan, Slot, Step, attention::contiguous};

#[derive(Clone, Copy)]
pub(super) enum Store {
    Dense,
    Maximum,
    Compact,
    SwiGlu,
    Activated(Activation),
    PackedInput,
    PackedOutput,
    PackedBoth,
    PackedGate,
    Bias { first: bool },
    Gelu(Map),
    Residual { scaled: bool },
}

impl Store {
    pub(super) fn compact(self) -> bool {
        matches!(
            self,
            Self::Compact
                | Self::PackedGate
                | Self::PackedInput
                | Self::PackedOutput
                | Self::PackedBoth
        )
    }
}

// Both the shader and the indirect grid writer need the same geometry.
pub(super) const ROWS: usize = 32;
pub(super) const COLUMNS: usize = 64;
pub(super) fn swizzled(n: usize) -> bool {
    n >= 4096
}

pub(super) fn dense(k: usize, n: usize) -> bool {
    k >= 384 && n >= 256 && k.is_multiple_of(32) && n.is_multiple_of(64)
}

// A contiguous matrix plus one row of bias in either operand order.
fn bias(mat: &Step, add: &Step, n: usize) -> Option<(usize, bool)> {
    let Op::Binary {
        kind: Binary::Add,
        shape,
        a,
        b,
    } = &add.op
    else {
        return None;
    };
    if add.src.len() != 2 || shape.last() != Some(&n) {
        return None;
    }
    let first = add.src[1] == mat.dst;
    let (id, row, matrix) = if first {
        (add.src[0], a, b)
    } else if add.src[0] == mat.dst {
        (add.src[1], b, a)
    } else {
        return None;
    };
    (contiguous(shape, matrix, 1)
        && row.len() == shape.len()
        && matches!(row.as_slice(), [outer @ .., 1] if outer.iter().all(|&s| s == 0)))
    .then_some((id, first))
}

fn fold(mat: &mut Step, rest: &[Step], slots: &[Slot], uses: &[usize]) -> Option<Store> {
    let Op::MatMul { m, k, n } = mat.op else {
        return None;
    };
    let next = rest.first()?;
    // Require one complete dense matrix. Returned intermediates count
    // as consumers. Keep the original dispatch for unsupported grids.
    if m < 64
        || !dense(k, n)
        || m.div_ceil(32) > 65_535
        || n / 64 > 65_535
        || m.checked_mul(n)? != mat.len
        || mat.len != next.len
        || mat.src.len() != 2
        || uses[mat.dst] != 1
        || mat.src.contains(&next.dst)
        || next.src.contains(&next.dst)
        || slots[mat.src[0]].size != m.checked_mul(k)?
        || slots[mat.src[1]].size != k.checked_mul(n)?
        || slots[mat.src[1]].initial.is_none()
    {
        return None;
    }
    // backend::post already proved the exact row broadcasts, operand
    // order and contiguous residual before forming this instruction.
    if let Op::BiasResidual { width, scaled } = next.op {
        if width != n
            || next.src.len() != 3 + usize::from(scaled)
            || next.src[0] != mat.dst
            || slots[next.src[1]].size != n
            || slots[next.src[2]].size != mat.len
            || (scaled && slots[next.src[3]].size != n)
        {
            return None;
        }
        mat.src.extend_from_slice(&next.src[1..]);
        mat.dst = next.dst;
        return Some(Store::Residual { scaled });
    }
    if let Op::BiasGelu { width, kind } = next.op
        && width == n
        && matches!(kind, Map::Gelu | Map::ErfGelu)
        && next.src.len() == 2
        && next.src[0] == mat.dst
        && slots[next.src[1]].size == n
        && slots[next.src[1]].initial.is_some()
    {
        mat.src.push(next.src[1]);
        mat.dst = next.dst;
        return Some(Store::Gelu(kind));
    }
    let (id, first) = bias(mat, next, n)?;
    if slots[id].size != n || slots[id].initial.is_none() {
        return None;
    }
    mat.src.push(id);
    mat.dst = next.dst;
    Some(Store::Bias { first })
}

// Keep the reduction order of the unfused shader. Long rows need one
// workgroup per output. Short rows use one invocation per output.
fn activated(steps: &[Step], slots: &[Slot], uses: &[usize]) -> Option<(usize, Activation)> {
    let [mat, add, act, ..] = steps else {
        return None;
    };
    let Op::MatMul { m, k, n } = mat.op else {
        return None;
    };
    let [x, w] = mat.src[..] else {
        return None;
    };
    let Op::Unary(kind) = act.op else {
        return None;
    };
    if !(1..=16).contains(&m)
        || n == 0
        || k == 0
        || mat.len > 65_535
        || (k >= 128 && n > 512)
        || uses[mat.dst] != 1
        || uses[add.dst] != 1
        || act.src != [add.dst]
        || act.len != mat.len
        || mat.len != add.len
        || mat.len != m.checked_mul(n)?
        || slots[w].size != k.checked_mul(n)?
        || slots[x].size != m.checked_mul(k)?
        || slots[w].initial.is_none()
    {
        return None;
    }
    let (b, first) = bias(mat, add, n)?;
    (!first && slots[b].size == n && slots[b].initial.is_some()).then_some((b, kind))
}

pub(super) fn fuse(p: &mut Plan, transforms: &mut [(usize, Transform)]) -> Vec<(usize, Store)> {
    if !p.steps.iter().any(|s| matches!(s.op, Op::MatMul { .. })) {
        return Vec::new();
    }
    let uses = p.uses();
    let mut old = std::mem::take(&mut p.steps).into_iter();
    let len = old.len();
    let mut steps = Vec::with_capacity(len);
    let mut stores = Vec::new();
    let mut heads = transforms.iter_mut().peekable();
    while let Some(first) = old.as_slice().first() {
        let i = len - old.len();
        if heads.peek().is_none_or(|head| head.0 >= i + 3)
            && let Some((b, act)) = activated(old.as_slice(), &p.slots, &uses)
        {
            let mut mat = old.next().unwrap();
            mat.src.push(b);
            mat.dst = old.nth(1).unwrap().dst;
            stores.push((steps.len(), Store::Activated(act)));
            steps.push(mat);
            continue;
        }
        // Keep the two projections in one dispatch. The shared matcher
        // checks private intermediates, complete matrices and bias order.
        if let Op::MatMul { m, k, n } = first.op
            && m >= 64
            && dense(k, n)
            && m.div_ceil(32) <= 65_535
            && n / 64 <= 65_535
            && let Some(chain) = old.as_slice().get(..7)
            && heads.peek().is_none_or(|head| head.0 >= i + 7)
            && let Some([gate_bias, up_bias]) = crate::backend::post::swiglu(chain, &p.slots, &uses)
            // Preserve independent lossless packing. A full-size binding
            // could otherwise exceed the device limit for either matrix.
            && !chain[..2].iter().any(|s|super::bfloat::eligible(s,&p.slots,&uses))
        {
            let up = chain[1].src[1];
            let mut gate = old.next().unwrap();
            gate.src.extend([up, gate_bias, up_bias]);
            gate.dst = old.nth(5).unwrap().dst;
            stores.push((steps.len(), Store::SwiGlu));
            steps.push(gate);
            continue;
        }
        let mut mat = old.next().unwrap();
        // Head transforms survive projection folding. Carry their indices
        // forward in the original order as earlier steps disappear.
        if let Some((index, _)) = heads.next_if(|head| head.0 == i) {
            *index = steps.len();
        }
        if let Some(store) = fold(&mut mat, old.as_slice(), &p.slots, &uses) {
            old.next();
            stores.push((steps.len(), store));
        }
        steps.push(mat);
    }
    p.steps = steps;
    stores
}
