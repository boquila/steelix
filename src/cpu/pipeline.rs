//! Run a sequence of sample-independent spatial operators on one part of
//! the batch at a time. Keep all workers on each operator and pack once.
use super::*;
use std::ops::Range;

const PIXELS: usize = 8192;
const MIN_ELEMENTS: usize = 4 << 20;

pub(super) fn group(plan: &mut Plan, kernels: &mut Vec<Kernel>) {
    let Some(batch) = batch_size(plan) else {
        return;
    };
    let uses = plan.uses();
    let mut writers = vec![(0usize, 0usize); plan.slots.len()];
    for (i, step) in plan.steps.iter().enumerate() {
        let (count, last) = &mut writers[step.dst];
        *count += 1;
        *last = i;
    }

    // Only advance a private, full tensor's sole consumer. Its weights
    // and bias are constants, so no other producer has to move with it.
    // Each chain has one root and retains the original dependency order.
    let mut root: Vec<_> = (0..plan.steps.len()).collect();
    for (i, s) in plan.steps.iter().enumerate() {
        let [input, _, _] = s.src[..] else { continue };
        let (1, j) = writers[input] else { continue };
        if j < i
            && uses[input] == 1
            && writers[s.dst].0 == 1
            && matches!(s.op, Op::Conv(_))
            && independent(s, kernels[i], &plan.slots, batch)
            && matches!(plan.steps[j].op, Op::Conv(_))
            && independent(&plan.steps[j], kernels[j], &plan.slots, batch)
        {
            root[i] = root[j];
        }
    }
    if root.is_sorted() {
        return;
    }
    let mut paired: Vec<_> = plan
        .steps
        .drain(..)
        .zip(kernels.drain(..))
        .enumerate()
        .collect();
    paired.sort_unstable_by_key(|(i, _)| (root[*i], *i));
    for (_, (s, k)) in paired {
        plan.steps.push(s);
        kernels.push(k);
    }
}

fn batch_size(p: &Plan) -> Option<usize> {
    let batch = p.input_shape.first().copied()?;
    ((2..=16).contains(&batch)
        && p.slots.iter().all(|slot| slot.size <= MAX_ELEMENTS)
        && p.steps
            .iter()
            .any(|s| matches!(s.op, Op::Conv(_)) && s.len >= MIN_ELEMENTS))
    .then_some(batch)
}

#[derive(Default)]
pub(super) struct Schedule {
    groups: Vec<Range<usize>>,
    local: Vec<bool>,
    parts: usize,
}

impl Schedule {
    pub(super) fn plan(p: &mut Plan, kernels: &[Kernel], spans: &mut [(usize, usize)]) -> Self {
        let Some(batch) = batch_size(p) else {
            return Self::default();
        };
        let parts = batch;
        let mut groups = Vec::new();
        let mut end = 0;
        while end < p.steps.len() {
            let start = end;
            let mut convs = 0;
            while end < p.steps.len() && independent(&p.steps[end], kernels[end], &p.slots, batch) {
                let s = &p.steps[end];
                convs += usize::from(matches!(s.op, Op::Conv(_) | Op::DepthTranspose { .. }));
                end += 1;
            }
            let worthwhile = convs >= 2;
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let worthwhile = worthwhile
                || kernels[start..end]
                    .iter()
                    .any(|k| matches!(k, Kernel::Window { .. }));
            if worthwhile
                && p.steps[start..end].iter().any(|s| {
                    s.len >= MIN_ELEMENTS && spans[s.dst].0 >= start && spans[s.dst].1 < end
                })
            {
                groups.push(start..end);
            }
            end += 1;
        }
        if groups.is_empty() {
            return Self::default();
        }
        let mut local = vec![false; p.slots.len()];
        for group in &groups {
            for (s, _kernel) in p.steps[group.clone()]
                .iter_mut()
                .zip(&kernels[group.clone()])
            {
                // A private slot has the same lifetime within every part.
                // Keep all external reads and writes live for the whole loop.
                for &id in s.src.iter().chain([&s.dst]) {
                    let slot = &mut p.slots[id];
                    if local[id] || slot.initial.is_some() {
                        continue;
                    }
                    let (first, last) = &mut spans[id];
                    if id != p.input && *first >= group.start && *last < group.end {
                        local[id] = true;
                        slot.size /= parts;
                    } else {
                        *first = (*first).min(group.start);
                        *last = (*last).max(group.end - 1);
                    }
                }
                s.len /= parts;
                match &mut s.op {
                    Op::Conv(Conv { input, output, .. })
                    | Op::MaxPool { input, output, .. }
                    | Op::DepthTranspose { input, output } => {
                        input[0] = 1;
                        output[0] = 1;
                    }
                    Op::Copy { rows, .. } => *rows /= parts,
                    Op::Permute { shape, .. } => shape[0] /= parts,
                    Op::LayerNorm { .. } => {}
                    // A window stores tokens per head in m. Only an
                    // ordinary projection folds its samples into m.
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    Op::MatMul { .. } if matches!(_kernel, Kernel::Window { .. }) => {}
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    Op::MatMul { m, .. } => *m /= parts,
                    Op::Binary { shape, .. } => shape[0] = 1,
                    _ => unreachable!(),
                }
            }
        }
        Self {
            groups,
            local,
            parts,
        }
    }

    // Expand only after scheduling kernels and packing weights. All copies
    // are command metadata, and the ordinary inference loop stays unchanged.
    pub(super) fn expand(
        &self,
        steps: &mut Vec<Step>,
        kernels: &mut Vec<Kernel>,
    ) -> Vec<Option<usize>> {
        if self.groups.is_empty() {
            return Vec::new();
        }
        let mut output = Vec::new();
        let mut groups = self.groups.iter().peekable();
        for (i, (s, k)) in std::mem::take(steps)
            .into_iter()
            .zip(std::mem::take(kernels))
            .enumerate()
        {
            steps.push(s);
            kernels.push(k);
            output.push(None);
            if let Some(group) = groups.next_if(|g| g.end == i + 1) {
                let range = steps.len() - group.len()..steps.len();
                output[range.clone()].fill(Some(0));
                for part in 1..self.parts {
                    steps.extend_from_within(range.clone());
                    kernels.extend_from_within(range.clone());
                    output.resize(steps.len(), Some(part));
                }
            }
        }
        output
    }

    pub(super) fn slice(&self, id: usize, part: usize, range: &mut Range<usize>) {
        if !self.local[id] {
            let width = range.len() / self.parts;
            let start = range.start + part * width;
            *range = start..start + width;
        }
    }
}

fn independent(s: &Step, kernel: Kernel, slots: &[Slot], batch: usize) -> bool {
    let size = |i: usize| slots[s.src[i]].size;
    let constant = |i: usize| slots[s.src[i]].initial.is_some();
    let len = |dims: [usize; 4]| dims.into_iter().product::<usize>();
    let generic = matches!(kernel, Kernel::Generic);
    if slots[s.dst].initial.is_some()
        || slots[s.dst].size != s.len
        || !s.len.is_multiple_of(batch)
        || s.src
            .iter()
            .any(|&id| slots[id].initial.is_none() && !slots[id].size.is_multiple_of(batch))
    {
        return false;
    }
    match &s.op {
        Op::Conv(c)
            if c.input[0] == batch
                && c.output[0] == batch
                && len(c.output) == s.len
                && ((c.input[1] * c.input[2]).max(c.output[1] * c.output[2]) >= PIXELS
                    || s.len / batch >= PIXELS * 128)
                && constant(1)
                && constant(2)
                && !constant(0) =>
        {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if matches!(kernel, Kernel::Joined) {
                // The joined kernel has no partial eight-pixel tile.
                let pixels = c.output[1] * c.output[2];
                let pieces = s.src.len() - 2;
                return pixels.is_multiple_of(8)
                    && c.input[3].is_multiple_of(pieces)
                    && std::iter::once(0)
                        .chain(3..s.src.len())
                        .all(|i| !constant(i) && size(i) == len(c.input) / pieces);
            }
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let generic = generic || matches!(kernel, Kernel::ChannelsFirst | Kernel::Subpixel(_));
            generic
                && size(0) == len(c.input)
                && (s.src.len() == 3 || s.src.len() == 4 && !constant(3) && size(3) == s.len)
        }
        Op::MaxPool { input, output, .. } => {
            // Pool channel offsets are local to a pixel and independent of the batch.
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let generic = generic || matches!(kernel, Kernel::Pool(_));
            generic
                && !constant(0)
                && input[0] == batch
                && output[0] == batch
                && len(*input) == size(0)
                && len(*output) == s.len
        }
        Op::DepthTranspose { input, output }
            if input[0] == batch
                && output[0] == batch
                && !constant(0)
                && constant(1)
                && len(*input) == size(0) =>
        {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if matches!(kernel, Kernel::Joined) {
                return !constant(2) && size(2) == len(*output) && s.len == 2 * size(2);
            }
            generic && len(*output) == s.len
        }
        Op::Copy {
            rows,
            src_pitch,
            dst_pitch,
            ..
        } => {
            generic
                && !constant(0)
                && rows.is_multiple_of(batch)
                && rows.checked_mul(*src_pitch) == Some(size(0))
                && rows.checked_mul(*dst_pitch) == Some(s.len)
        }
        Op::Permute { shape, strides } => {
            // The leading axis can contain several rows per sample.
            // Every trailing address must stay within one such row.
            generic
                && s.src.len() == 1
                && !constant(0)
                && size(0) == s.len
                && !shape.is_empty()
                && shape.len() == strides.len()
                && shape[0] > 0
                && shape[0].is_multiple_of(batch)
                && strides[0] == s.len / shape[0]
                && shape.iter().try_fold(1usize, |x, &v| x.checked_mul(v)) == Some(s.len)
                && shape[1..]
                    .iter()
                    .zip(&strides[1..])
                    .try_fold(0usize, |x, (&n, &a)| {
                        x.checked_add(n.checked_sub(1)?.checked_mul(a)?)
                    })
                    .is_some_and(|max| max < strides[0])
        }
        Op::LayerNorm { width, .. } => {
            generic
                && s.src.len() == 3
                && !constant(0)
                && size(0) == s.len
                && *width > 0
                && (s.len / batch).is_multiple_of(*width)
                && constant(1)
                && constant(2)
                && size(1) == *width
                && size(2) == *width
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        Op::MatMul { m, k, n } => {
            if let Kernel::Window { groups, heads } = kernel {
                // The mask repeats once per group of windows. Starting that
                // cycle at zero must select the same mask in every part.
                return (4..=5).contains(&s.src.len())
                    && !constant(0)
                    && (1..s.src.len()).all(constant)
                    && m == k
                    && *n == 32
                    && matches!(*m, 16 | 32 | 64)
                    && groups
                        .checked_mul(heads)
                        .and_then(|v| v.checked_mul(*m * 32))
                        .and_then(|v| v.checked_mul(batch))
                        == Some(s.len)
                    && s.len.checked_mul(3) == Some(size(0));
            }
            // post::fuse checked the broadcast widths. Only split direct
            // panels because paired panels already carry full-batch row bounds.
            (*m / batch) >= 1024
                && m.is_multiple_of(batch)
                && m.checked_mul(*n) == Some(s.len)
                && *k > 0
                && *n >= 32
                && s.src.len() >= 2
                && !constant(0)
                && m.checked_mul(*k) == Some(size(0))
                && constant(1)
                && k.checked_mul(*n) == Some(size(1))
                && match kernel {
                    Kernel::Generic => s.src.len() == 2,
                    Kernel::Projected(post::Finish::Gelu(_), Panels::Direct) => {
                        s.src.len() == 3 && constant(2)
                    }
                    Kernel::Projected(post::Finish::Residual(scaled), Panels::Direct) => {
                        s.src.len() == 4 + usize::from(scaled)
                            && constant(2)
                            && !constant(3)
                            && size(3) == s.len
                            && (!scaled || constant(4))
                    }
                    _ => false,
                }
        }
        Op::Binary { shape, a, b, .. } => {
            generic
                && shape.first() == Some(&batch)
                && [a, b].iter().enumerate().all(|(i, strides)| {
                    let pitch = if constant(i) { 0 } else { size(i) / batch };
                    strides.first() == Some(&pitch)
                })
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests;
