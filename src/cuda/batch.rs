//! A new batch gets its own graph, stream and activation arena. Only the
//! immutable allocations read by the graph can survive a batch switch.
use super::{
    CudaContext, CudaModule, CudaSlice, Device, Launch, Plan, Program, Result, matrix, synchronized,
};
use crate::backend::{self, Op, Repack};
use anyhow::ensure;
use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Weak},
};

#[derive(Clone)]
pub(super) struct Weight {
    pub data: Arc<CudaSlice<f32>>,
    pub range: Range<usize>,
}

pub(super) type Shared = HashMap<usize, Weight>;

struct Saved {
    format: Format,
    data: Weak<CudaSlice<f32>>,
    range: Range<usize>,
}

impl Saved {
    fn get(&self) -> Option<(Format, Weight)> {
        Some((
            self.format,
            Weight {
                data: self.data.upgrade()?,
                range: self.range.clone(),
            },
        ))
    }
}

// Keep ownership in the CUDA executable so the normal context guard handles
// destruction, including on failure or when moved to a different thread.
pub(crate) struct BatchWeights {
    pub(super) ctx: Weak<CudaContext>,
    pub(super) module: Weak<CudaModule>,
    tensor: Weak<CudaModule>,
    saved: HashMap<usize, Saved>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Unknown,
    Plain,
    // An exact BF16 matrix that this grid happened to use as FP32.
    Unpacked,
    Panels { columns: usize, checked: bool },
    Winograd([usize; 2]),
}

struct Slot {
    source: usize,
    words: usize,
    columns: usize,
    prior: Option<(Format, Weight)>,
    format: Format,
}

pub(super) struct Compile<'a, 'b> {
    weights: Option<&'a mut backend::BatchWeights<'b>>,
    slots: HashMap<usize, Slot>,
}

impl<'a, 'b> Compile<'a, 'b> {
    pub fn new(plan: &Plan, weights: Option<&'a mut backend::BatchWeights<'b>>) -> Self {
        let mut slots = HashMap::new();
        if let Some(state) = &weights {
            slots.reserve(state.slots.len());
            for &(source, id) in state.slots {
                let Some(data) = &plan.slots[id].initial else {
                    continue;
                };
                if plan.slots[id].size == 0 {
                    continue;
                }
                let prior = state
                    .previous
                    .cuda
                    .as_ref()
                    .filter(|_| data.is_empty())
                    .and_then(|old| old.saved.get(&source))
                    .and_then(Saved::get);
                slots.insert(
                    id,
                    Slot {
                        source,
                        words: plan.slots[id].size,
                        columns: 0,
                        prior,
                        format: Format::Unknown,
                    },
                );
            }
            for step in &plan.steps {
                if let Op::MatMul { k, n, .. } = step.op
                    && k.is_multiple_of(128)
                    && n.is_multiple_of(32)
                    && let Some(slot) = slots.get_mut(&step.src[1])
                    && slot.words == k * n
                {
                    slot.columns = n;
                }
            }
        }
        Self { weights, slots }
    }

    pub fn packed(&self) -> bool {
        self.slots.values().any(|slot| {
            matches!(
                slot.prior,
                Some((Format::Panels { .. } | Format::Unpacked, _))
            )
        })
    }

    pub fn filter(&self, id: usize, k: usize, n: usize) -> bool {
        self.slots
            .get(&id)
            .and_then(|slot| slot.prior.as_ref())
            .is_some_and(|(format, _)| *format == Format::Winograd([k, n]))
    }

    pub fn install(
        &self,
        device: &Device,
        uses: &[usize],
        plan: &mut Plan,
        ops: &mut [Launch],
    ) -> Result<()> {
        for (&id, slot) in &self.slots {
            let Some((format, weight)) = &slot.prior else {
                continue;
            };
            ensure!(
                Arc::ptr_eq(weight.data.stream().context(), &device.ctx),
                Repack
            );
            if !plan.slots[id].initial.as_ref().is_some_and(Vec::is_empty) {
                continue;
            }
            match format {
                Format::Panels { columns, checked } => {
                    let n = slot.columns;
                    ensure!(
                        n != 0
                            && n == *columns
                            && (weight.range.len() == slot.words / 2
                                || weight.range.len() == slot.words / 2 + n / 32),
                        Repack
                    );
                    // Reserve space for the optional guard. bind() resolves
                    // the physical length after final kernel selection.
                    matrix::install(uses, plan, ops, id, n, slot.words / 2 + n / 32, |dst| {
                        weight.read(dst, n, *checked)
                    })?;
                }
                Format::Plain | Format::Unpacked | Format::Winograd(_) => {}
                Format::Unknown => return Err(Repack.into()),
            }
        }
        Ok(())
    }

    // Let each packer decide eligibility at its normal point in lowering.
    // A matrix that stays FP32 never needs to leave the device.
    pub fn prepare_pack(
        &self,
        uses: &[usize],
        plan: &mut Plan,
        ops: &[Launch],
        shape: impl Fn(&Launch) -> Option<(usize, usize)>,
    ) -> Result<()> {
        if !self
            .slots
            .values()
            .any(|slot| matches!(slot.prior, Some((Format::Unpacked, _))))
        {
            return Ok(());
        }
        for op in ops {
            let Some((k, n)) = shape(op) else { continue };
            let id = op.buffers[1];
            if uses[id] == 1
                && let Some(slot) = self.slots.get(&id)
                && let Some((Format::Unpacked, weight)) = &slot.prior
                && slot.words == k * n
                && let Some(data) = &mut plan.slots[id].initial
                && data.is_empty()
            {
                data.resize(slot.words, 0.);
                weight.read(data, 0, false)?;
            }
        }
        Ok(())
    }

    pub fn bind(&mut self, device: &mut Device, plan: &mut Plan, ops: &[Launch]) -> Result<()> {
        if self.weights.is_none() {
            return Ok(());
        }
        if let Some(old) = self.weights.as_ref().and_then(|w| w.previous.cuda.as_ref())
            && old.ctx.ptr_eq(&Arc::downgrade(&device.ctx))
        {
            device.tensor = old.tensor.upgrade();
            device.cached.reserve(old.saved.len());
        }
        for op in ops {
            if super::winograd::selected(op)
                && let Some(slot) = self.slots.get_mut(&op.buffers[1])
            {
                slot.format = Format::Winograd([op.params[3] as usize, op.params[4] as usize]);
            } else if op.entry == "matmul_panels_checked"
                && let Some(slot) = self.slots.get_mut(&op.buffers[1])
            {
                slot.format = Format::Panels {
                    columns: op.params[2] as usize,
                    checked: true,
                };
            }
        }
        for (&id, slot) in &mut self.slots {
            let value = &mut plan.slots[id];
            let Some(data) = &mut value.initial else {
                continue;
            };
            let n = slot.columns;
            slot.format = if value.size == slot.words {
                if matches!(slot.prior, Some((Format::Unpacked, _)))
                    || (n != 0
                        && data.get(..32).is_some_and(matrix::packable_bf16)
                        && matrix::packable_bf16(&data[32..]))
                {
                    Format::Unpacked
                } else {
                    Format::Plain
                }
            } else if let Format::Winograd([k, n]) = slot.format {
                ensure!(value.size == 16 * k * n && slot.words == 9 * k * n, Repack);
                slot.format
            } else if n != 0
                && (value.size == slot.words / 2 || value.size == slot.words / 2 + n / 32)
            {
                let checked = matches!(slot.format, Format::Panels { checked: true, .. });
                Format::Panels {
                    columns: n,
                    checked,
                }
            } else {
                ensure!(!data.is_empty(), Repack);
                continue;
            };
            let Some((old, weight)) = &slot.prior else {
                continue;
            };
            if *old == slot.format {
                debug_assert!(*old != Format::Unpacked || data.is_empty());
                if matches!(old, Format::Panels { checked: false, .. }) {
                    value.size = weight.range.len();
                }
                ensure!(weight.range.len() == value.size, Repack);
                device.cached.insert(id, weight.clone());
            } else if data.is_empty() {
                // Only a changed guard needs a new, writable allocation.
                let Format::Panels { checked, .. } = *old else {
                    return Err(Repack.into());
                };
                ensure!(matches!(slot.format, Format::Panels { .. }), Repack);
                data.resize(value.size, 0.);
                weight.read(&mut data[..slot.words / 2], n, checked)?;
            }
        }
        Ok(())
    }

    pub fn save(self, program: &mut Program, plan: &Plan) {
        let Some(weights) = self.weights else { return };
        program.slots.freeze(weights.slots, &plan.outputs);
        let mut saved = HashMap::with_capacity(self.slots.len());
        for (id, slot) in self.slots {
            let Some(data) = program.slots.shared.get(&id) else {
                continue;
            };
            if slot.format == Format::Unknown {
                continue;
            }
            weights.reuse(slot.source);
            saved.insert(
                slot.source,
                Saved {
                    format: slot.format,
                    data: Arc::downgrade(&data.data),
                    range: data.range.clone(),
                },
            );
        }
        weights.next.cuda = Some(BatchWeights {
            ctx: Arc::downgrade(program.stream.context()),
            module: Arc::downgrade(&program._module),
            tensor: program
                ._tensor
                .as_ref()
                .map(Arc::downgrade)
                .unwrap_or_default(),
            saved,
        });
    }
}

impl Weight {
    fn read(&self, dst: &mut [f32], n: usize, checked: bool) -> Result<()> {
        let stream = self.data.stream();
        let src = self.data.slice(self.range.clone());
        let mut trailer = vec![0.; if checked { n / 32 } else { 0 }];
        ensure!(dst.len() + trailer.len() <= self.range.len(), Repack);
        synchronized(stream, || {
            stream.memcpy_dtoh(&src.slice(..dst.len()), dst)?;
            if checked {
                stream.memcpy_dtoh(
                    &src.slice(dst.len()..dst.len() + trailer.len()),
                    &mut trailer,
                )?;
            }
            Ok(())
        })?;
        if checked {
            restore(dst, n, &trailer);
        }
        Ok(())
    }
}

// Invert pack_panel_weights, which stores either untouched BF16 pairs
// (inverse == 0) or exact power-of-two-scaled FP16 pairs per 64 columns.
fn restore(words: &mut [f32], n: usize, trailer: &[f32]) {
    for row in words.chunks_exact_mut(n) {
        for (tile, metadata) in row
            .as_chunks_mut::<64>()
            .0
            .iter_mut()
            .zip(trailer.as_chunks::<2>().0)
        {
            let inverse = metadata[1];
            if inverse == 0. {
                continue;
            }
            let bf16 = |bits: u32| {
                let e = (bits >> 10) & 31;
                let m = bits & 1023;
                let abs = if e == 0 {
                    (m as f32) * (1. / 16_777_216.)
                } else {
                    f32::from_bits(((e + 112) << 23) | (m << 13))
                };
                (abs * inverse).to_bits() >> 16 | (bits & 0x8000)
            };
            for word in tile {
                let bits = word.to_bits();
                *word = f32::from_bits(bf16(bits) | bf16(bits >> 16) << 16);
            }
        }
    }
}

#[test]
fn restore_guarded_and_rejected_tiles() {
    // The first tile holds scaled FP16 pairs, including the smallest
    // subnormal and negative zero. The second kept its original BF16 data.
    let mut data = vec![f32::from_bits(0x8000_7800); 256];
    data[128] = f32::from_bits(0x8001_0001);
    restore(&mut data, 128, &[1., 2.0_f32.powi(-15), -1., 0.]);
    assert_eq!(data[0].to_bits(), 0x8000_3f80);
    assert_eq!(data[128].to_bits(), 0xac00_2c00);
    assert_eq!(data[64].to_bits(), 0x8000_7800);
    assert_eq!(data[192].to_bits(), 0x8000_7800);
}

#[cfg(test)]
pub(super) fn check_shared(plans: impl IntoIterator<Item = Plan>) -> Result<()> {
    use super::Cuda;
    use crate::backend::{Backend, BatchState, ImportedPlan};
    let mut state = BatchState::default();
    let mut live = None;
    for mut plan in plans {
        let fresh = ImportedPlan(plan.clone());
        let len = plan.input_shape.iter().product::<usize>();
        let output = plan.output_shapes[0].clone();
        let source = 7;
        if live.is_some() {
            plan.slots[1].initial = Some(Vec::new());
        }
        let mut next = BatchState::default();
        let mut weights = backend::BatchWeights {
            #[cfg(feature = "wgpu")]
            batch: 1,
            slots: &[(source, 1)],
            previous: &state,
            next: &mut next,
        };
        let opening = Cuda.prepare_batch(&state).unwrap();
        let compiled = opening.compile_batch(ImportedPlan(plan), &mut weights)?;
        assert_eq!(next.reused, [source]);
        let saved = next.cuda.as_ref().unwrap();
        if let Some(old) = &state.cuda {
            assert!(saved.ctx.ptr_eq(&old.ctx));
            assert!(saved.module.ptr_eq(&old.module));
            let a = &old.saved[&source];
            let b = &saved.saved[&source];
            if a.format == b.format {
                assert!(a.data.ptr_eq(&b.data));
                assert_eq!(a.range, b.range);
            }
        }
        drop(live.replace(compiled));
        state = next;
        let input: Vec<_> = (0..len).map(|i| (i % 79) as f32 / 128.).collect();
        let outputs =
            || crate::Tensor::from_array((output.clone(), vec![0.; output.iter().product()]));
        let (mut actual, mut expected) = ([outputs()?], [outputs()?]);
        live.as_mut().unwrap().run(&input, &mut actual)?;
        let mut reference = Cuda.compile_imported(fresh)?;
        reference.run(&input, &mut expected)?;
        assert_eq!(actual[0].as_slice(), expected[0].as_slice());
    }
    drop(live);
    assert!(
        state
            .cuda
            .unwrap()
            .saved
            .values()
            .all(|weight| weight.data.upgrade().is_none())
    );
    Ok(())
}
