//! Assign aligned device ranges after all CUDA kernel fusions.
//! Graph dependencies preserve the order of every use of a shared range,
//! so an expired tensor can make room for several smaller ones.
use super::{CudaSlice, CudaStream, ImportedPlan, Launch, Plan, Result, batch};
use crate::{arena, backend::MAX_ELEMENTS};
use anyhow::{Context, ensure};
use cudarc::driver::{CudaView, CudaViewMut};
use std::{ops::Range, sync::Arc};

#[cfg(test)]
mod tests;

// Validate all live tensors before narrowing dimensions to kernel arguments.
// Dead slots can include oversized attention scores eliminated during fusion.
pub(super) fn prepare(ImportedPlan(mut plan): ImportedPlan) -> Result<Plan> {
    let mut live = plan.uses();
    live[plan.input] += 1;
    for step in &plan.steps {
        live[step.dst] += 1;
    }
    for (slot, uses) in plan.slots.iter_mut().zip(live) {
        if uses == 0 {
            slot.initial = None;
        } else {
            ensure!(slot.size <= MAX_ELEMENTS, "tensor exceeds storage limit");
        }
    }
    Ok(plan)
}

// Multi-input plans start with one whole-slot copy per live feed. Move
// these writes before replay, retaining 256-byte alignment for every slot.
// Holes in the source are unused inputs removed by the importer.
fn input_parts(plan: &Plan, ops: &[Launch]) -> Vec<(usize, Range<usize>)> {
    let input = plan.input;
    let total = plan.slots[input].size;
    if total < 1 << 20 || plan.input_shape.as_slice() != [total] || plan.outputs.contains(&input) {
        return Vec::new();
    }
    let n = ops
        .iter()
        .take_while(|op| {
            matches!(op.entry, "copy_rows" | "copy_vectors") && op.buffers.first() == Some(&input)
        })
        .count();
    // Keep small, fragmented inputs on one host-to-device transfer.
    if !(1..=64).contains(&n)
        || total < n * 65_536
        || ops[n..].iter().any(|op| op.buffers.contains(&input))
    {
        return Vec::new();
    }
    let mut parts = Vec::with_capacity(n);
    for op in &ops[..n] {
        let (&[_, dst], &[count, width, from, 0, src_pitch, dst_pitch]) =
            (op.buffers.as_slice(), op.params.as_slice())
        else {
            return Vec::new();
        };
        let slot = &plan.slots[dst];
        let start = from as usize;
        if count == 0
            || count != width
            || dst_pitch != width
            || src_pitch as usize != total
            || slot.size != count as usize
            || slot.initial.is_some()
            || start > total
            || slot.size > total - start
            || dst == input
            || parts.iter().any(|(id, _)| *id == dst)
        {
            return Vec::new();
        }
        parts.push((dst, start..start + slot.size));
    }
    parts
}

// Borrowed FP32 feeds overlay the packed buffer. Integer/scalar inputs
// and prepared embedding rows still come from that buffer. Intersect each
// source separately so slices and repeated reads need no host staging.
fn segments(
    input: &[f32],
    feeds: &[(usize, &[f32])],
    range: Range<usize>,
    mut send: impl FnMut(usize, &[f32]) -> Result<()>,
) -> Result<()> {
    let mut pos = range.start;
    for &(offset, values) in feeds {
        if offset >= range.end {
            break;
        }
        let stop = (offset + values.len()).min(range.end);
        if values.is_empty() || stop <= pos {
            continue;
        }
        if pos < offset {
            send(pos - range.start, &input[pos..offset])?;
            pos = offset;
        }
        send(pos - range.start, &values[pos - offset..stop - offset])?;
        pos = stop;
    }
    if pos < range.end {
        send(pos - range.start, &input[pos..range.end])?;
    }
    Ok(())
}

struct Packing {
    parts: Vec<(usize, Range<usize>)>,
    ranges: Vec<Option<Range<usize>>>,
    words: usize,
    constants: Vec<usize>,
}

impl Packing {
    fn new(plan: &Plan, launches: &[Launch], workspace: usize) -> Result<Self> {
        let n = plan.slots.len() + usize::from(workspace != 0);
        let mut spans = vec![(usize::MAX, 0); n];
        // Count upload and readback as separate operations. A multipart
        // write owns its entire destination starting at the first piece.
        let parts = input_parts(plan, launches);
        if parts.is_empty() {
            spans[plan.input] = (0, 0);
        } else {
            for &(id, _) in &parts {
                spans[id] = (0, 0);
            }
        }
        for (i, op) in launches.iter().enumerate().skip(parts.len()) {
            for &id in &op.buffers {
                let (first, last) = &mut spans[id];
                *first = (*first).min(i + 1);
                *last = i + 1;
            }
        }
        let end = launches.len() + 1;
        for &id in &plan.outputs {
            if plan.slots[id].size == 0 {
                continue;
            }
            let (first, last) = &mut spans[id];
            *first = (*first).min(end);
            *last = end;
        }
        let mut constants = Vec::new();
        let mut activations = Vec::new();
        let mut live = Vec::new();
        for (id, (first, last)) in spans.into_iter().enumerate() {
            if first == usize::MAX {
                continue;
            }
            let size = if let Some(slot) = plan.slots.get(id) {
                if slot
                    .initial
                    .as_ref()
                    .is_some_and(|v| slot.size != 0 || !v.is_empty())
                {
                    constants.push(id);
                    continue;
                }
                slot.size.max(1)
            } else {
                workspace
            };
            activations.push((id, size));
            live.push(arena::Lifetime {
                first,
                last,
                bytes: size as u64 * 4,
            });
        }
        let (mut offsets, mut capacity) =
            arena::place(&live, 256).context("CUDA storage overflow")?;
        // Simultaneous reads and writes have the same conflicts in reverse.
        // Breaking size ties from the output end can avoid holes between
        // long-lived results. Only the offsets change, never the schedule.
        // Cap the extra planning work at about 524K pairs per pass.
        if (3..=1024).contains(&live.len()) {
            for v in &mut live {
                (v.first, v.last) = (end - v.last, end - v.first);
            }
            if let Some((other, bytes)) = arena::place(&live, 256)
                && bytes < capacity
            {
                (offsets, capacity) = (other, bytes);
            }
        }
        let words = usize::try_from(capacity)? / size_of::<f32>();
        let mut ranges = vec![None; n];
        for ((id, size), offset) in activations.into_iter().zip(offsets) {
            let start = (offset / 4) as usize;
            ranges[id] = Some(start..start + size);
        }
        Ok(Self {
            parts,
            ranges,
            words,
            constants,
        })
    }
}

// Group consecutive uploads without copying weights into a second host
// buffer. A transformed filter has a different device size and stays separate.
const ALIGN: usize = 256 / size_of::<f32>();

fn slab_size(sizes: impl Iterator<Item = (usize, usize)>) -> (usize, usize) {
    const LIMIT: usize = 64 * 1024 * 1024 / size_of::<f32>();
    let (mut count, mut words) = (0, 0usize);
    for (size, len) in sizes {
        if size == 0 || size != len || size > LIMIT / 4 {
            break;
        }
        let end = words.next_multiple_of(ALIGN) + size;
        if end > LIMIT {
            break;
        }
        words = end;
        count += 1;
    }
    (count, words)
}

// Stage short immutable weights together. Larger tensors and any overflow
// still upload directly from the plan. All sizes below are in f32 words.
fn pack_constants(
    plan: &Plan,
    ids: &mut Vec<usize>,
    locations: &mut [Option<(usize, Range<usize>)>],
    staging: &mut Vec<f32>,
) {
    const SMALL: usize = 16 * 1024 / size_of::<f32>();
    const LIMIT: usize = 1024 * 1024 / size_of::<f32>();
    let data = |id: usize| plan.slots[id].initial.as_deref().unwrap();
    let (mut count, mut words) = (0, 0);
    for &id in ids.iter() {
        let len = data(id).len();
        if len == plan.slots[id].size && len <= SMALL {
            count += 1;
            words += len.next_multiple_of(ALIGN);
            if words >= LIMIT {
                break;
            }
        }
    }
    // Reserve once before changing any locations. Fall back on allocation failure.
    if count < 2 || staging.try_reserve_exact(words.min(LIMIT)).is_err() {
        return;
    }
    ids.retain(|&id| {
        let values = data(id);
        let start = staging.len().next_multiple_of(ALIGN);
        if values.len() != plan.slots[id].size
            || values.len() > SMALL
            || start + values.len() > LIMIT
        {
            return true;
        }
        staging.resize(start, 0.);
        staging.extend_from_slice(values);
        // Buffer zero is the activation arena. The first immutable buffer
        // contains the packed weights with padding excluded from each view.
        locations[id] = Some((1, start..staging.len()));
        false
    });
}

/// Each referenced slot maps to either an activation range or an immutable
/// weight allocation. All device addresses stay stable for graph replay.
pub(super) struct Storage {
    pub(super) parts: Vec<(usize, Range<usize>)>,
    buffers: Vec<CudaSlice<f32>>,
    locations: Vec<Option<(usize, Range<usize>)>>,
    // Resolved only during compilation. Graph replay sees ordinary addresses.
    pub(super) shared: batch::Shared,
}

impl Storage {
    pub(super) fn upload(
        stream: &Arc<CudaStream>,
        plan: &Plan,
        launches: &[Launch],
        workspace: usize,
        expand: Option<&cudarc::driver::CudaFunction>,
        staging: &mut Vec<f32>,
        (resident, shared): (Vec<super::Resident>, batch::Shared),
    ) -> Result<Self> {
        let mut packing = Packing::new(plan, launches, workspace)?;
        if !shared.is_empty() {
            packing.constants.retain(|id| !shared.contains_key(id));
        }
        let mut locations: Vec<_> = packing
            .ranges
            .into_iter()
            .map(|r| r.map(|range| (0, range)))
            .collect();
        // Release uploads discarded by shape retries or layout fusions
        // before reserving the activation arena.
        let streamed = |id: usize| plan.slots[id].initial.as_ref().is_some_and(Vec::is_empty);
        let mut resident = resident;
        resident.retain(|r| {
            r.slot
                .get()
                .is_some_and(|&id| packing.constants.binary_search(&id).is_ok() && streamed(id))
        });
        // A constant copied back to the caller must remain directly indexed.
        // Keep it out of slabs that the next batch can borrow.
        let mut readback = Vec::new();
        if plan
            .outputs
            .iter()
            .any(|&id| plan.slots[id].initial.is_some())
        {
            packing.constants.retain(|id| {
                if plan.outputs.contains(id) {
                    readback.push(*id);
                    return false;
                }
                true
            });
        }
        pack_constants(plan, &mut packing.constants, &mut locations, staging);
        let mut buffers =
            Vec::with_capacity(1 + usize::from(!staging.is_empty()) + packing.constants.len());
        buffers.push(stream.alloc_zeros(packing.words.max(1))?);
        if !staging.is_empty() {
            buffers.push(stream.clone_htod(staging.as_slice())?);
        }
        for id in readback {
            let slot = &plan.slots[id];
            let data = slot.initial.as_deref().unwrap();
            ensure!(data.len() == slot.size, "invalid constant output");
            locations[id] = Some((buffers.len(), 0..data.len()));
            buffers.push(stream.clone_htod(data)?);
        }
        if !resident.is_empty() {
            for super::Resident { slot, data, .. } in resident {
                let id = *slot.get().context("missing CUDA matrix slot")?;
                ensure!(
                    streamed(id) && plan.slots[id].size == data.len() && locations[id].is_none(),
                    "invalid resident CUDA matrix"
                );
                locations[id] = Some((buffers.len(), 0..data.len()));
                buffers.push(data);
            }
            packing.constants.retain(|&id| locations[id].is_none());
        }
        if packing.constants.iter().any(|&id| streamed(id)) {
            return Err(crate::backend::Repack).context("missing resident CUDA matrix");
        }
        let mut ids = packing.constants.as_slice();
        let mut group = true;
        while let Some((&id, tail)) = ids.split_first() {
            if group {
                let (count, words) = slab_size(ids.iter().map(|&id| {
                    let slot = &plan.slots[id];
                    (slot.size, slot.initial.as_ref().unwrap().len())
                }));
                if count >= 2 {
                    // SAFETY: only disjoint, fully uploaded tensor ranges are
                    // exposed. No view includes padding. The owning plan stays
                    // alive until the stream drains, including after an error.
                    match unsafe { stream.alloc::<f32>(words) } {
                        Ok(mut block) => {
                            let mut end = 0usize;
                            for &id in &ids[..count] {
                                let data = plan.slots[id].initial.as_deref().unwrap();
                                let start = end.next_multiple_of(ALIGN);
                                end = start + data.len();
                                stream.memcpy_htod(data, &mut block.slice_mut(start..end))?;
                                locations[id] = Some((buffers.len(), start..end));
                            }
                            buffers.push(block);
                            ids = &ids[count..];
                            continue;
                        }
                        // Smaller individual allocations may still fit.
                        Err(e) if e.0 == super::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY => {
                            group = false;
                        }
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            ids = tail;
            let data = plan.slots[id].initial.as_deref().unwrap();
            let size = plan.slots[id].size;
            locations[id] = Some((buffers.len(), 0..size));
            if size == data.len() {
                buffers.push(stream.clone_htod(data)?);
            } else {
                ensure!(
                    launches
                        .iter()
                        .any(|op| super::winograd::owns(op, id, size)),
                    "unexpected CUDA constant size"
                );
                let kernel = expand.context("missing CUDA filter expansion kernel")?;
                buffers.push(super::winograd::upload(stream, kernel, data, size)?);
            }
        }
        Ok(Self {
            buffers,
            locations,
            parts: packing.parts,
            shared,
        })
    }

    // Publish immutable allocations only after upload, optional device-side
    // packing and graph capture have all succeeded. Slabs can hold many
    // constants; move the allocation once and retain each occupied range.
    pub(super) fn freeze(&mut self, slots: &[(usize, usize)], outputs: &[usize]) {
        let mut selected = vec![false; self.buffers.len()];
        for &(_, id) in slots {
            if let Some((index, _)) = self.locations[id] {
                selected[index] = true;
            }
        }
        // All input and result copies retain the ordinary direct indexing.
        selected[0] = false;
        for &id in outputs {
            if let Some((index, _)) = self.locations[id] {
                selected[index] = false;
            }
        }
        if !selected.contains(&true) {
            return;
        }
        self.shared
            .reserve(slots.len().saturating_sub(self.shared.len()));
        let mut kept = Vec::new();
        let map: Vec<_> = self
            .buffers
            .drain(..)
            .zip(selected)
            .map(|(buffer, share)| {
                if share {
                    (0, Some(Arc::new(buffer)))
                } else {
                    kept.push(buffer);
                    (kept.len() - 1, None)
                }
            })
            .collect();
        self.buffers = kept;
        for &(_, id) in slots {
            if let Some((index, range)) = &self.locations[id]
                && let Some(data) = &map[*index].1
            {
                self.shared.insert(
                    id,
                    batch::Weight {
                        data: data.clone(),
                        range: range.clone(),
                    },
                );
            }
        }
        for location in &mut self.locations {
            if let Some((index, _)) = location {
                let (new, shared) = &map[*index];
                if shared.is_some() {
                    *location = None;
                } else {
                    *index = *new;
                }
            }
        }
    }

    pub(super) fn binding(&self, id: usize) -> CudaView<'_, f32> {
        match self.shared.get(&id) {
            Some(weight) => weight.data.slice(weight.range.clone()),
            None => self.view(id),
        }
    }

    pub(super) fn write_input(
        &mut self,
        stream: &Arc<CudaStream>,
        id: usize,
        input: &[f32],
        feeds: &[(usize, &[f32])],
    ) -> Result<()> {
        if self.parts.is_empty() {
            stream.memcpy_htod(input, &mut self.input(id))?;
            return Ok(());
        }
        for i in 0..self.parts.len() {
            let (id, range) = self.parts[i].clone();
            let mut dst = self.input(id);
            segments(input, feeds, range, |offset, data| {
                stream.memcpy_htod(data, &mut dst.slice_mut(offset..offset + data.len()))?;
                Ok(())
            })?;
        }
        Ok(())
    }

    // Buffer zero holds all activations and scratch. Other allocations
    // contain immutable weights and cannot create graph dependencies.
    pub(super) fn activation_ranges(&self) -> Vec<Option<Range<usize>>> {
        self.locations
            .iter()
            .map(|location| match location {
                Some((0, range)) => Some(range.clone()),
                _ => None,
            })
            .collect()
    }

    pub(super) fn view(&self, id: usize) -> CudaView<'_, f32> {
        let (buffer, range) = self.locations[id].as_ref().unwrap();
        self.buffers[*buffer].slice(range.clone())
    }

    pub(super) fn input(&mut self, id: usize) -> CudaViewMut<'_, f32> {
        let (buffer, range) = self.locations[id].as_ref().unwrap();
        self.buffers[*buffer].slice_mut(range.clone())
    }
}
