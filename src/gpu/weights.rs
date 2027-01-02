//! Device-local immutable weights. Only the session being resized can
//! use this queue, and only while its previous executable is idle.
use super::{DeviceContext, Op, Plan, Result, Schedule, bfloat, w, winograd};
use crate::backend::{BatchWeights as Candidates, Repack};
use anyhow::{Context, ensure};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(crate) struct BatchWeights {
    pub(super) context: DeviceContext,
    weights: HashMap<usize, Region>,
    // Only the FP32 views used by the current plan. A second short grid
    // reuses them, and a return to the packed kernel releases them.
    expanded: HashMap<usize, Region>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Plain,
    Bfloat([usize; 2]),
    Winograd([usize; 2]),
}

pub(super) fn bfloat_matrices(candidates: Option<&Candidates<'_>>) -> bfloat::Resident {
    let mut resident = bfloat::Resident::default();
    if let Some(candidates) = candidates
        && let Some(previous) = &candidates.previous.gpu
    {
        for &(id, slot) in candidates.slots {
            if let Some(region) = previous.weights.get(&id)
                && let Format::Bfloat(shape) = region.format
            {
                resident.insert(slot, shape);
            }
        }
    }
    resident
}

#[derive(Clone)]
pub(super) struct Region {
    pub buffer: w::Buffer,
    pub offset: u64,
    pub bytes: u64,
    format: Format,
}

impl Region {
    pub(super) fn binding(&self) -> w::BindingResource<'_> {
        w::BindingResource::Buffer(w::BufferBinding {
            buffer: &self.buffer,
            offset: self.offset,
            size: w::BufferSize::new(self.bytes),
        })
    }

    // At a different batch a Gather can move ahead of the projection,
    // leaving too few rows for the packed kernel. Restore the exact FP32
    // bits once, without downloading the matrix or changing inference.
    fn expand_bfloat(
        &self,
        context: &DeviceContext,
        kernel: &mut Option<w::ComputePipeline>,
    ) -> Result<Self> {
        const EXPAND: &str = "
            @group(0) @binding(0) var<storage, read> src: array<u32>;
            @group(0) @binding(1) var<storage, read_write> dst: array<u32>;
            @compute @workgroup_size(256)
            fn main(@builtin(global_invocation_id) id: vec3<u32>,
                    @builtin(num_workgroups) grid: vec3<u32>) {
                for (var i = id.x; i < arrayLength(&src); i += grid.x * 256u) {
                    dst[2u * i] = src[i] & 0xffff0000u;
                    dst[2u * i + 1u] = src[i] << 16u;
                }
            }";
        let (_, device, queue) = context;
        let limits = device.limits();
        let bytes = self.bytes * 2;
        ensure!(
            bytes <= limits.max_buffer_size && bytes <= limits.max_storage_buffer_binding_size,
            Repack
        );
        #[cfg(not(target_family = "wasm"))]
        let scope = super::ErrorScopes::new(device);
        let buffer = device.create_buffer(&w::BufferDescriptor {
            label: None,
            size: bytes,
            usage: w::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let pipeline = kernel.get_or_insert_with(|| {
            let module = device.create_shader_module(w::ShaderModuleDescriptor {
                label: None,
                source: w::ShaderSource::Wgsl(EXPAND.into()),
            });
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        #[cfg(not(target_family = "wasm"))]
        scope.check()?;
        #[cfg(not(target_family = "wasm"))]
        let scope = super::ErrorScopes::new(device);
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: self.binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            let count = self.bytes.div_ceil(4 * 256) as u32;
            pass.dispatch_workgroups(count.min(limits.max_compute_workgroups_per_dimension), 1, 1);
        }
        // Vulkan replay reads this buffer outside WGPU's resource tracker.
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if context.0.get_info().backend == w::Backend::Vulkan {
            encoder.transition_resources(
                std::iter::once(w::BufferTransition {
                    buffer: &buffer,
                    state: w::BufferUses::STORAGE_READ_ONLY,
                }),
                std::iter::empty(),
            );
        }
        queue.submit([encoder.finish()]);
        #[cfg(not(target_family = "wasm"))]
        scope.check()?;
        Ok(Self {
            buffer,
            offset: 0,
            bytes,
            format: Format::Plain,
        })
    }
}

// Keys are logical slots until the portable allocator compacts them.
#[derive(Default)]
pub(super) struct Bindings(BTreeMap<usize, (usize, Region)>);

struct Upload {
    id: usize,
    slot: usize,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    offset: u64,
    bytes: u64,
    format: Format,
}

impl Bindings {
    pub(super) fn check(&self, p: &Plan) -> Result<()> {
        for (i, slot) in p.slots.iter().enumerate() {
            if slot.size > 0 && slot.initial.as_ref().is_some_and(Vec::is_empty) {
                ensure!(self.0.contains_key(&i), Repack);
            }
        }
        Ok(())
    }

    pub(super) fn get(&self, slot: usize) -> Option<&Region> {
        self.0.get(&slot).map(|(_, region)| region)
    }

    pub(super) fn prepare(
        p: &mut Plan,
        schedule: &mut Schedule,
        always_plain: &[usize],
        candidates: Option<&Candidates<'_>>,
        context: &DeviceContext,
    ) -> Result<Self> {
        let mut bindings = Self::default();
        let Some(candidates) = candidates.filter(|w| !w.slots.is_empty()) else {
            return Ok(bindings);
        };
        let limits = context.1.limits();
        let alignment = u64::from(limits.min_storage_buffer_offset_alignment);
        let mut pending = Vec::new();
        let mut total = 0u64;
        let mut filters = HashMap::new();
        let mut unstable = HashSet::new();
        for (i, step) in p.steps.iter().enumerate() {
            if let Op::Conv(c) = step.op {
                filters.insert(step.src[1], (i, c));
            }
            if let Op::MatMul { k, n, .. } = step.op {
                // A larger row count can enable one of the compact
                // representations even when the first batch used FP32.
                for &slot in &step.src[1..] {
                    if let Some(data) = p.slots[slot].initial.as_deref()
                        && !data.is_empty()
                        && ((super::projection::dense(k, n)
                            && super::bfloat::exact(&p.slots[slot], k * n))
                            || super::band::columns(k, n, data).is_some())
                    {
                        unstable.insert(slot);
                    }
                }
            }
        }
        for &i in &schedule.bands {
            unstable.extend(&p.steps[i].src[1..]);
        }
        // A short sequence may lose the packed dispatch at batch one.
        // Only release weights already packed by the ordinary selector.
        let mut packed = bfloat::Resident::default();
        for &i in &schedule.bfloat {
            let step = &p.steps[i];
            let Op::MatMul { m, k, n } = step.op else {
                unreachable!()
            };
            let batch = candidates.batch;
            if batch == 0 || !m.is_multiple_of(batch) || m / batch < bfloat::MIN_ROWS {
                unstable.extend(&step.src[1..]);
            }
            for &slot in &step.src[1..] {
                if p.slots[slot].size == k * n / 2 {
                    packed.insert(slot, [k, n]);
                }
            }
        }
        let mut seen = HashSet::new();
        let mut expansion_kernel = None;
        for &(id, slot) in candidates.slots {
            if !seen.insert(slot) {
                continue;
            }
            let weight = &mut p.slots[slot];
            let Some(data) = &weight.initial else {
                continue;
            };
            if weight.size == 0 {
                continue;
            }
            if data.is_empty() {
                let previous = candidates.previous.gpu.as_ref().context(Repack)?;
                let region = previous.weights.get(&id).context(Repack)?;
                if let Format::Bfloat([k, n]) = region.format
                    && !packed.contains_key(&slot)
                {
                    ensure!(
                        weight.size == k * n && region.bytes == weight.size as u64 * 2,
                        Repack
                    );
                    let expanded = match previous.expanded.get(&id) {
                        Some(view) => view.clone(),
                        None => region.expand_bfloat(context, &mut expansion_kernel)?,
                    };
                    bindings.0.insert(slot, (id, expanded));
                    continue;
                }
                if let Some(&shape) = packed.get(&slot) {
                    ensure!(region.format == Format::Bfloat(shape), Repack);
                }
                if let Format::Winograd([k, n]) = region.format {
                    let &(i, c) = filters.get(&slot).context(Repack)?;
                    ensure!(
                        weight.size == 9 * k * n
                            && [c.input[3], c.output[3]] == [k, n]
                            && p.steps[i].src.len() == 3
                            && winograd::eligible(c),
                        Repack
                    );
                    schedule.winograd.push(i);
                    weight.size = 16 * k * n;
                }
                ensure!(region.bytes == weight.size as u64 * 4, Repack);
                bindings.0.insert(slot, (id, region.clone()));
                continue;
            }
            // Banded and bfloat projections can switch format at a row
            // threshold. Leave the original available for those matrices.
            if unstable.contains(&slot) {
                continue;
            }
            ensure!(data.len() == weight.size, Repack);
            let mut format = Format::Plain;
            let mut words = weight.size;
            if let Some(&shape) = packed.get(&slot) {
                format = Format::Bfloat(shape);
            }
            if let Some(&(i, c)) = filters.get(&slot) {
                // Padding behavior depends on finite coefficients.
                if data.iter().any(|x| !x.is_finite()) {
                    continue;
                }
                if schedule.winograd.contains(&i) {
                    if !winograd::stable(c) {
                        continue;
                    }
                    format = Format::Winograd([c.input[3], c.output[3]]);
                    words = 16 * c.input[3] * c.output[3];
                } else if winograd::may_expand(c) && always_plain.binary_search(&i).is_err() {
                    continue;
                }
            }
            let bytes = words as u64 * 4;
            if bytes > limits.max_storage_buffer_binding_size
                || words > crate::backend::MAX_ELEMENTS
            {
                continue;
            }
            pending.push(Upload {
                id,
                slot,
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                offset: total,
                bytes,
                format,
            });
            total = (total + bytes).next_multiple_of(alignment);
        }
        schedule.winograd.sort_unstable();
        if pending.is_empty() {
            return Ok(bindings);
        }
        bindings.upload(p, context, pending, total)?;
        Ok(bindings)
    }

    fn upload(
        &mut self,
        p: &mut Plan,
        context: &DeviceContext,
        pending: Vec<Upload>,
        _total: u64,
    ) -> Result<()> {
        let device = &context.1;
        let usage =
            w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC | w::BufferUsages::COPY_DST;
        #[cfg(not(target_family = "wasm"))]
        let scope = super::ErrorScopes::new(device);
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if context.0.get_info().backend == w::Backend::Vulkan
            && _total <= device.limits().max_buffer_size
        {
            // A dedicated immutable buffer keeps an old plan's scratch
            // allocations out of the next batch's working set.
            let buffer = device.create_buffer(&w::BufferDescriptor {
                label: None,
                size: _total,
                usage,
                mapped_at_creation: false,
            });
            scope.check()?;
            let scope = super::ErrorScopes::new(device);
            let upload = pending.into_iter().map(|u| {
                let slot = &mut p.slots[u.slot];
                let data = std::mem::take(slot.initial.as_mut().unwrap());
                slot.size = u.bytes as usize / 4;
                self.insert(&u, buffer.clone(), u.offset);
                (u.offset, (u.format, data))
            });
            super::upload::weights(
                device,
                &context.2,
                &buffer,
                _total,
                upload,
                |(format, data), scratch| {
                    if let Format::Winograd(shape) = format {
                        winograd::expand_into(*shape, data, scratch)?;
                        Ok(bytemuck::cast_slice(scratch))
                    } else {
                        Ok(bytemuck::cast_slice(data))
                    }
                },
            )?;
            return scope.check();
        }
        let mut scratch = Vec::new();
        for u in pending {
            let slot = &mut p.slots[u.slot];
            let values = std::mem::take(slot.initial.as_mut().unwrap());
            let data = if let Format::Winograd(shape) = u.format {
                winograd::expand_into(shape, &values, &mut scratch)?;
                scratch.as_slice()
            } else {
                &values
            };
            let buffer = super::initialized(device, usage, bytemuck::cast_slice(data))?;
            slot.size = data.len();
            self.insert(&u, buffer, 0);
        }
        #[cfg(not(target_family = "wasm"))]
        scope.check()?;
        Ok(())
    }

    fn insert(&mut self, u: &Upload, buffer: w::Buffer, offset: u64) {
        self.0.insert(
            u.slot,
            (
                u.id,
                Region {
                    buffer,
                    offset,
                    bytes: u.bytes,
                    format: u.format,
                },
            ),
        );
    }

    // Plan::reuse places live constants first in their original order.
    // Unused constants have already been released by release_unused.
    pub(super) fn remap(&mut self, p: &Plan) {
        if self.0.is_empty() {
            return;
        }
        let mut entries = std::mem::take(&mut self.0);
        for (new, (old, _)) in p
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.initial.is_some())
            .enumerate()
        {
            if let Some(value) = entries.remove(&old) {
                self.0.insert(new, value);
            }
        }
        debug_assert!(entries.is_empty());
    }

    pub(super) fn retain(self, candidates: &mut Candidates<'_>, context: DeviceContext) {
        let mut expanded = HashMap::new();
        let weights = self
            .0
            .into_values()
            .map(|(id, region)| {
                candidates.reuse(id);
                if region.format == Format::Plain
                    && let Some(previous) = &candidates.previous.gpu
                    && let Some(packed) = previous.weights.get(&id)
                    && matches!(packed.format, Format::Bfloat(_))
                {
                    expanded.insert(id, region);
                    return (id, packed.clone());
                }
                (id, region)
            })
            .collect();
        candidates.next.gpu = Some(BatchWeights {
            context,
            weights,
            expanded,
        });
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
#[test]
#[ignore = "requires a WGPU adapter"]
fn resize_rebinds_original_device_regions() -> Result<()> {
    use crate::backend::{Backend, BatchState, ImportedPlan, Slot, Step};
    use crate::{Tensor, gpu::Wgpu};

    // Two equal-size matrices deliberately trade slots. The stable IDs
    // must keep each binding and its byte offset attached to its values.
    let mut previous = BatchState::default();
    for batch in [1, 4, 2] {
        let len = batch * 2;
        let active = || Slot {
            size: len,
            initial: None,
        };
        let matrix = |scale| Slot {
            size: 4,
            initial: Some(if batch == 1 {
                vec![scale, 0., 0., scale]
            } else {
                Vec::new()
            }),
        };
        let slots = if batch == 4 {
            [(7, 3), (9, 1)]
        } else {
            [(7, 1), (9, 3)]
        };
        let mul = |weight, dst| Step {
            op: Op::MatMul {
                m: batch,
                k: 2,
                n: 2,
            },
            src: vec![0, weight],
            dst,
            len,
        };
        let plan = Plan {
            slots: vec![active(), matrix(2.), active(), matrix(3.), active()],
            steps: vec![mul(slots[0].1, 2), mul(slots[1].1, 4)],
            input: 0,
            outputs: vec![2, 4],
            input_shape: vec![batch, 2],
            output_shapes: vec![vec![batch, 2]; 2],
        };
        let mut next = BatchState::default();
        let mut runner = Wgpu.compile_batch(
            ImportedPlan(plan),
            &mut Candidates {
                batch,
                slots: &slots,
                previous: &previous,
                next: &mut next,
            },
        )?;
        let weights = &next.gpu.as_ref().unwrap().weights;
        assert_eq!(weights.len(), 2);
        if let Some(old) = &previous.gpu {
            for (&id, region) in weights {
                assert_eq!(old.weights[&id].buffer, region.buffer);
                assert_eq!(old.weights[&id].offset, region.offset);
            }
        }
        let output = || Tensor::from_array(([batch, 2], vec![0.; len]));
        let mut outputs = [output()?, output()?];
        runner.run(&vec![1.; len], &mut outputs)?;
        assert_eq!(outputs[0].as_slice(), vec![2.; len]);
        assert_eq!(outputs[1].as_slice(), vec![3.; len]);
        previous = next;
    }
    Ok(())
}

#[cfg(all(test, not(target_family = "wasm")))]
#[test]
#[ignore = "requires a WGPU adapter"]
fn resize_reuses_bfloat_projections() -> Result<()> {
    use crate::backend::{Backend, BatchState, ImportedPlan, Slot, Step};
    use crate::{Tensor, gpu::Wgpu};

    let (k, n) = (384, 256);
    let compile = |previous: &BatchState, batch, rows| -> Result<_> {
        let m = batch * rows;
        let mut data = Vec::new();
        if previous.reused.is_empty() {
            data.resize(k * n, 0.);
            for pair in data[..n].as_chunks_mut::<2>().0 {
                pair.copy_from_slice(&[0.5, -2.]);
            }
        }
        let plan = Plan {
            slots: vec![
                Slot {
                    size: m * k,
                    initial: None,
                },
                Slot {
                    size: k * n,
                    initial: Some(data),
                },
                Slot {
                    size: m * n,
                    initial: None,
                },
            ],
            steps: vec![Step {
                op: Op::MatMul { m, k, n },
                src: vec![0, 1],
                dst: 2,
                len: m * n,
            }],
            input: 0,
            outputs: vec![2],
            input_shape: vec![batch, rows, k],
            output_shapes: vec![vec![batch, rows, n]],
        };
        let mut next = BatchState::default();
        let runner = Wgpu.compile_batch(
            ImportedPlan(plan),
            &mut Candidates {
                batch,
                slots: &[(7, 1)],
                previous,
                next: &mut next,
            },
        )?;
        Ok((runner, next))
    };
    // The full grid qualifies, but the per-sample grid would not.
    let (_, mut previous) = compile(&BatchState::default(), 2, 32)?;
    assert!(previous.reused.is_empty());
    // A row selection can shorten the projection at batch one. The
    // original packed region must survive both layouts and repeated swaps.
    for (batch, rows) in [(4, 64), (1, 1), (1, 63), (2, 64), (1, 64)] {
        let (mut runner, next) = compile(&previous, batch, rows)?;
        assert_eq!(next.reused, [7]);
        let region = &next.gpu.as_ref().unwrap().weights[&7];
        assert_eq!(region.format, Format::Bfloat([k, n]));
        assert_eq!(region.bytes, (k * n * 2) as u64);
        let expanded = &next.gpu.as_ref().unwrap().expanded;
        assert_eq!(expanded.contains_key(&7), rows < 64);
        if rows == 63 {
            let old = &previous.gpu.as_ref().unwrap().expanded[&7];
            assert_eq!(old.buffer, expanded[&7].buffer);
        }
        if !previous.reused.is_empty() {
            let old = &previous.gpu.as_ref().unwrap().weights[&7];
            assert_eq!(old.buffer, region.buffer);
            assert_eq!(old.offset, region.offset);
        }
        let mut outputs = [Tensor::from_array((
            [batch, rows, n],
            vec![0.; batch * rows * n],
        ))?];
        runner.run(&vec![1.; batch * rows * k], &mut outputs)?;
        assert!(
            outputs[0]
                .as_slice()
                .as_chunks::<2>()
                .0
                .iter()
                .all(|p| *p == [0.5, -2.])
        );
        previous = next;
    }
    Ok(())
}

#[cfg(all(test, not(target_family = "wasm")))]
#[test]
#[ignore = "requires a WGPU adapter"]
fn resize_reuses_constant_filters() -> Result<()> {
    check_filter(1., Format::Winograd([32, 128]), 16)?;
    // These coefficients exceed the transform's numerical limit.
    check_filter(256., Format::Plain, 9)
}

#[cfg(all(test, not(target_family = "wasm")))]
fn check_filter(value: f32, format: Format, taps: usize) -> Result<()> {
    use crate::backend::{Activation, Backend, BatchState, Conv, ImportedPlan, Slot, Step};
    use crate::{Tensor, gpu::Wgpu};

    let (k, n) = (32, 128);
    let mut previous = BatchState::default();
    for batch in [1, 3] {
        let c = Conv {
            input: [batch, 8, 8, k],
            output: [batch, 8, 8, n],
            kernel: [3, 3],
            stride: [1, 1],
            pad: [1, 1],
            groups: 1,
            activation: Activation::Identity,
        };
        let mut data = Vec::new();
        if batch == 1 {
            data.resize(9 * k * n, 0.);
            data[4 * k * n..][..n].fill(value);
        }
        let len = c.output.iter().product();
        let plan = Plan {
            slots: vec![
                Slot {
                    size: c.input.iter().product(),
                    initial: None,
                },
                Slot {
                    size: 9 * k * n,
                    initial: Some(data),
                },
                Slot {
                    size: n,
                    initial: Some(vec![1.; n]),
                },
                Slot {
                    size: len,
                    initial: None,
                },
            ],
            steps: vec![Step {
                op: Op::Conv(c),
                src: vec![0, 1, 2],
                dst: 3,
                len,
            }],
            input: 0,
            outputs: vec![3],
            input_shape: c.input.to_vec(),
            output_shapes: vec![c.output.to_vec()],
        };
        let mut next = BatchState::default();
        let mut runner = Wgpu.compile_batch(
            ImportedPlan(plan),
            &mut Candidates {
                batch,
                slots: &[(5, 1)],
                previous: &previous,
                next: &mut next,
            },
        )?;
        let region = &next.gpu.as_ref().unwrap().weights[&5];
        assert_eq!(region.format, format);
        assert_eq!(region.bytes, (taps * k * n * 4) as u64);
        if let Some(old) = &previous.gpu {
            assert_eq!(old.weights[&5].buffer, region.buffer);
        }
        let mut outputs = [Tensor::from_array((c.output, vec![0.; len]))?];
        runner.run(&vec![2.; c.input.iter().product()], &mut outputs)?;
        assert!(outputs[0].as_slice().iter().all(|&x| x == 2. * value + 1.));
        previous = next;
    }
    Ok(())
}
