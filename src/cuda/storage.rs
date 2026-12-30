//! Assign aligned device ranges after all CUDA kernel fusions.
//! Graph dependencies preserve the order of every use of a shared range,
//! so an expired tensor can make room for several smaller ones.
use super::{CudaSlice, CudaStream, ImportedPlan, Launch, Plan, Result};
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

struct Packing {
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
        spans[plan.input] = (0, 0);
        for (i, op) in launches.iter().enumerate() {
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
                if slot.initial.as_ref().is_some_and(|v| !v.is_empty()) {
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
        // Cap the extra planning work at about 130K pairs per pass.
        if (3..=512).contains(&live.len()) {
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
            ranges,
            words,
            constants,
        })
    }
}

/// Each referenced slot maps to either an activation range or an immutable
/// weight allocation. All device addresses stay stable for graph replay.
pub(super) struct Storage {
    buffers: Vec<CudaSlice<f32>>,
    locations: Vec<Option<(usize, Range<usize>)>>,
}

impl Storage {
    pub(super) fn upload(
        stream: &Arc<CudaStream>,
        plan: &Plan,
        launches: &[Launch],
        workspace: usize,
    ) -> Result<Self> {
        let packing = Packing::new(plan, launches, workspace)?;
        let mut buffers = Vec::with_capacity(1 + packing.constants.len());
        buffers.push(stream.alloc_zeros(packing.words.max(1))?);
        let mut locations: Vec<_> = packing
            .ranges
            .into_iter()
            .map(|r| r.map(|range| (0, range)))
            .collect();
        for id in packing.constants {
            let data = plan.slots[id].initial.as_deref().unwrap();
            locations[id] = Some((buffers.len(), 0..data.len()));
            buffers.push(stream.clone_htod(data)?);
        }
        Ok(Self { buffers, locations })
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
