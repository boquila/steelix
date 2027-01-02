//! Batch changes can move constant allocations after the new runner is ready.
//! Only the importer knows which initializer a slot denotes across compilations.
#[cfg(any(test, target_arch = "x86_64", target_arch = "aarch64"))]
use crate::backend::Op;
use crate::{
    Result,
    backend::{self, Plan, Repack},
};
use anyhow::ensure;
use std::{collections::HashMap, ops::Range};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Format {
    Plain,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Projection(usize, usize),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Convolution(usize, usize),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Winograd(usize, usize),
}

#[derive(Clone)]
struct Buffer {
    slot: usize,
    from: Option<usize>,
    format: Format,
    range: Range<usize>,
}

// Keys here are stable initializer IDs. The runner retains sole ownership of
// the Vecs, including any alignment prefix and losslessly compressed panels.
#[derive(Clone)]
pub(crate) struct BatchWeights(HashMap<usize, Buffer>);

impl BatchWeights {
    pub(super) fn take(&self, slots: &mut [Vec<f32>], old: &mut dyn backend::Executable) {
        if self.0.values().all(|b| b.from.is_none()) {
            return;
        }
        let old = old
            .batch_slots(backend::BatchAccess(()))
            .expect("previous CPU runner");
        for buffer in self.0.values() {
            if let Some(from) = buffer.from {
                slots[buffer.slot] = std::mem::take(&mut old[from]);
            }
        }
    }
}

struct Candidate {
    id: usize,
    old: Option<Buffer>,
    format: Format,
    range: Range<usize>,
}

// During compilation look up candidates by their new plan slot.
#[derive(Default)]
pub(super) struct Packing(HashMap<usize, Candidate>);

impl Packing {
    pub(super) fn new(plan: &Plan, weights: &backend::BatchWeights<'_>) -> Result<Self> {
        let previous = weights.previous.cpu.as_ref();
        if weights.slots.is_empty() && previous.is_none() {
            return Ok(Self::default());
        }
        let mut slots = Self::default();
        for &(id, slot) in weights.slots {
            let value = &plan.slots[slot];
            let Some(data) = &value.initial else { continue };
            if value.size == 0 {
                continue;
            }
            let old = if data.is_empty() {
                Some(
                    previous
                        .and_then(|cpu| cpu.0.get(&id))
                        .ok_or(Repack)?
                        .clone(),
                )
            } else {
                None
            };
            slots.0.insert(
                slot,
                Candidate {
                    id,
                    old,
                    format: Format::Plain,
                    range: 0..value.size,
                },
            );
        }
        // A shape-dependent rewrite can change the set of private weights.
        // Reject unbound markers before a fused packer tries to read them.
        if previous.is_some() {
            for (slot, value) in plan.slots.iter().enumerate() {
                if value.size != 0 && value.initial.as_ref().is_some_and(Vec::is_empty) {
                    ensure!(slots.previous(slot).is_some(), Repack);
                }
            }
        }
        // The small-matrix packing threshold depends on the number of rows.
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        for step in &plan.steps {
            if let Op::MatMul { k, n, .. } = step.op
                && n >= 32
                && (k < 192 || n < 192)
            {
                slots.exclude(step.src[1])?;
            }
        }
        Ok(slots)
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(super) fn exclude(&mut self, slot: usize) -> Result<()> {
        if let Some(candidate) = self.0.remove(&slot) {
            ensure!(candidate.old.is_none(), Repack);
        }
        Ok(())
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(super) fn pack(
        &mut self,
        slot: usize,
        format: Format,
        pack: impl FnOnce() -> Range<usize>,
    ) -> Result<Range<usize>> {
        let Some(candidate) = self.0.get_mut(&slot) else {
            return Ok(pack());
        };
        candidate.format = format;
        candidate.range = if let Some(old) = &candidate.old {
            ensure!(old.format == format, Repack);
            old.range.clone()
        } else {
            pack()
        };
        Ok(candidate.range.clone())
    }

    pub(super) fn previous(&self, slot: usize) -> Option<Format> {
        Some(self.0.get(&slot)?.old.as_ref()?.format)
    }

    // On the first build the transform may reject extreme coefficients.
    // A previous decision is still valid for the same filter on resize.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(super) fn winograd(
        &mut self,
        slot: usize,
        c: backend::Conv,
        data: &mut Vec<f32>,
        transform: impl FnOnce(backend::Conv, &[f32]) -> Option<Vec<f32>>,
    ) -> Result<bool> {
        let format = Format::Winograd(c.input[3], c.output[3]);
        if let Some(previous) = self.previous(slot) {
            if previous != format {
                return Ok(false);
            }
        } else if let Some(packed) = transform(c, data) {
            *data = packed;
        } else {
            return Ok(false);
        }
        self.pack(slot, format, || 0..data.len())?;
        Ok(true)
    }

    pub(super) fn resolve(
        &self,
        plan: &Plan,
        mut bind: impl FnMut(usize, Range<usize>),
    ) -> Result<()> {
        for (&slot, candidate) in &self.0 {
            let data = plan.slots[slot].initial.as_ref().ok_or(Repack)?;
            if let Some(old) = &candidate.old {
                ensure!(
                    candidate.format == old.format
                        && candidate.range == old.range
                        && data.is_empty(),
                    Repack
                );
                bind(slot, candidate.range.clone());
            } else {
                ensure!(candidate.range.end == data.len(), Repack);
            }
        }
        Ok(())
    }

    pub(super) fn publish(self, weights: &mut backend::BatchWeights<'_>) {
        if self.0.is_empty() {
            return;
        }
        let mut saved = HashMap::new();
        for (slot, candidate) in self.0 {
            weights.reuse(candidate.id);
            saved.insert(
                candidate.id,
                Buffer {
                    slot,
                    from: candidate.old.map(|v| v.slot),
                    format: candidate.format,
                    range: candidate.range,
                },
            );
        }
        weights.next.cpu = Some(BatchWeights(saved));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Tensor,
        backend::{Backend, BatchState, ImportedPlan, Slot, Step},
        cpu::Cpu,
    };

    #[test]
    fn resize_moves_private_panels_between_slots_only_on_commit() -> Result<()> {
        let cpu = Cpu { threads: 1 };
        // A non-multiple of the panel width exercises the padded last column.
        // The first filter compresses losslessly, the other needs all 32 bits.
        let (k, n) = (192, 193);
        let mut previous = BatchState::default();
        let mut runner: Option<Box<dyn backend::Executable>> = None;
        let mut pointers = [std::ptr::null(); 2];
        for (m, ids) in [(1, [1, 2]), (32, [2, 1]), (1, [1, 2])] {
            let mut slots = vec![
                Slot {
                    size: 0,
                    initial: None
                };
                5
            ];
            slots[0].size = m * k;
            let mut steps = Vec::new();
            let scales = [1., 1. + f32::EPSILON];
            for (i, &id) in ids.iter().enumerate() {
                let mut data = Vec::new();
                if runner.is_none() {
                    data.resize(k * n, 0.);
                    for j in 0..n {
                        data[(j % k) * n + j] = scales[i];
                    }
                }
                slots[id] = Slot {
                    size: k * n,
                    initial: Some(data),
                };
                slots[3 + i].size = m * n;
                steps.push(Step {
                    op: Op::MatMul { m, k, n },
                    src: vec![0, id],
                    dst: 3 + i,
                    len: m * n,
                });
            }
            let plan = ImportedPlan(Plan {
                slots,
                steps,
                input: 0,
                input_shape: vec![m, k],
                outputs: vec![3, 4],
                output_shapes: vec![vec![m, n]; 2],
            });
            let mut next = BatchState::default();
            if runner.is_some() {
                let unbound = cpu.compile_batch(
                    ImportedPlan(plan.0.clone()),
                    &mut backend::BatchWeights {
                        #[cfg(feature = "wgpu")]
                        batch: m,
                        slots: &[],
                        previous: &previous,
                        next: &mut next,
                    },
                );
                assert!(unbound.is_err_and(|e| e.is::<Repack>()));
            }
            let mut built = cpu.compile_batch(
                plan,
                &mut backend::BatchWeights {
                    #[cfg(feature = "wgpu")]
                    batch: m,
                    slots: &[(10, ids[0]), (20, ids[1])],
                    previous: &previous,
                    next: &mut next,
                },
            )?;
            assert_eq!(next.reused.len(), 2);
            if let Some(old) = &mut runner {
                let pending = built.batch_slots(backend::BatchAccess(())).unwrap();
                assert!(ids.iter().all(|&id| pending[id].is_empty()));
                built.take_batch_weights(&mut **old, &next);
            } else {
                pointers =
                    ids.map(|id| built.batch_slots(backend::BatchAccess(())).unwrap()[id].as_ptr());
            }
            assert_eq!(
                ids.map(|id| built.batch_slots(backend::BatchAccess(())).unwrap()[id].as_ptr()),
                pointers
            );
            let input = vec![1.; m * k];
            let output = || Tensor::from_array(([m, n], vec![0.; m * n]));
            let mut outputs = [output()?, output()?];
            built.run(&input, &mut outputs)?;
            for (tensor, scale) in outputs.iter().zip(scales) {
                assert!(tensor.as_slice().iter().all(|&x| x == scale));
            }
            runner = Some(built);
            previous = next;
        }
        Ok(())
    }
}
