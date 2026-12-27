//! Vulkan replay for fixed WGPU plans. WGPU owns the device, queue and
//! storage. Its HAL allows persistent staging maps. Vulkan lets us record
//! a reusable command buffer, unlike the single-use WebGPU encoder.
use super::{Command, Executable, Kernel, Plan, Result, Tensor};
use crate::arena;
use anyhow::{Context, ensure};
use ash::vk;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};
use wgpu::{
    self as w, BufferUses as Uses,
    hal::{self, Device as _, api::Vulkan},
    naga,
};

mod indirect;
mod subgroups;
mod weights;

struct Staging {
    device: w::Device,
    buffer: Option<hal::vulkan::Buffer>,
    mapping: Option<hal::BufferMapping>,
    len: usize,
}

// SAFETY: the owning runner controls the mapping and never submits
// work while the host is accessing it.
unsafe impl Send for Staging {}

// Static runners own their maps exclusively and may lend immutable
// readback views. Dynamic runners share maps under a session lock and
// always copy the result before releasing that lock.
struct Mapping(Staging);

// SAFETY: Host access is serialized with submission and fence completion.
// Only static readbacks expose shared references outside their runner.
unsafe impl Sync for Mapping {}
impl std::panic::RefUnwindSafe for Mapping {}
impl AsRef<[f32]> for Mapping {
    fn as_ref(&self) -> &[f32] {
        let ptr = self.0.mapping.as_ref().unwrap().ptr.cast::<f32>();
        // SAFETY: compile checks alignment and length. Staging owns this
        // complete mapping and initializes it before constructing views.
        unsafe { std::slice::from_raw_parts(ptr.as_ptr(), self.0.len / 4) }
    }
}

impl Staging {
    fn new(device: &w::Device, len: usize, usage: Uses) -> Result<Self> {
        // SAFETY: private Vulkan device. The owner unmaps and destroys each
        // buffer before releasing its last device reference.
        unsafe {
            let hal = device.as_hal::<Vulkan>().context("missing Vulkan device")?;
            let buffer = hal.create_buffer(&hal::BufferDescriptor {
                label: None,
                size: len as u64,
                usage,
                memory_flags: hal::MemoryFlags::PREFER_COHERENT,
            })?;
            let mut slot = Self {
                device: device.clone(),
                buffer: Some(buffer),
                mapping: None,
                len,
            };
            let mapped = hal.map_buffer(slot.buffer.as_ref().unwrap(), 0..len as u64);
            drop(hal);
            slot.mapping = Some(mapped?);
            Ok(slot)
        }
    }

    fn initialize(&mut self) {
        let map = self.mapping.as_ref().unwrap();
        assert!(map.is_coherent);
        // SAFETY: this mapping spans the whole buffer. The runner has not
        // submitted work or constructed any host slices yet.
        unsafe { map.ptr.as_ptr().write_bytes(0, self.len) }
    }

    fn raw(&self) -> vk::Buffer {
        // SAFETY: this wrapper retains the live HAL buffer.
        unsafe { self.buffer.as_ref().unwrap().raw_handle() }
    }
}

type Maps = (Arc<Mapping>, Arc<Mapping>);

// Recorded Vulkan commands retain their original buffer handles. Grow a
// map only when necessary and keep earlier generations alive via Replay.
#[derive(Clone, Default)]
pub(super) struct Pool(Arc<Mutex<Cache>>);

impl Pool {
    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Cache>> {
        let cache = self
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("staging lock poisoned"))?;
        ensure!(!cache.quarantined, "Vulkan submission status unknown");
        Ok(cache)
    }
}

#[derive(Default)]
struct Cache {
    maps: Option<Maps>,
    quarantined: bool,
}

impl Cache {
    fn pair(&self, device: &w::Device, input: usize, output: usize) -> Option<Maps> {
        let buffer = |old: Option<&Arc<Mapping>>, len, usage| {
            if let Some(old) = old
                && old.0.len >= len
                && &old.0.device == device
            {
                return Some(old.clone());
            }
            let slot = Staging::new(device, len, usage).ok()?;
            let map = slot.mapping.as_ref()?;
            (map.is_coherent && map.ptr.as_ptr().cast::<f32>().is_aligned())
                .then(|| Arc::new(Mapping(slot)))
        };
        let maps = self.maps.as_ref();
        Some((
            buffer(maps.map(|m| &m.0), input, Uses::MAP_WRITE | Uses::COPY_SRC)?,
            buffer(maps.map(|m| &m.1), output, Uses::MAP_READ | Uses::COPY_DST)?,
        ))
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        // SAFETY: the runner has already waited for any pending commands.
        unsafe {
            let hal = self.device.as_hal::<Vulkan>().unwrap();
            let buffer = self.buffer.take().unwrap();
            if self.mapping.is_some() {
                hal.unmap_buffer(&buffer);
            }
            hal.destroy_buffer(buffer);
        }
    }
}

// A compute barrier orders all earlier dispatches. Between barriers
// only reads may share a slot. Keep every allocation alive across the
// entire group so physical reuse cannot introduce new dependencies.
struct Accesses {
    epoch: usize,
    reads: Vec<usize>,
    writes: Vec<usize>,
}

impl Accesses {
    fn new(slots: usize) -> Self {
        Self {
            epoch: 1,
            reads: vec![0; slots],
            writes: vec![0; slots],
        }
    }

    fn needs_barrier(&mut self, src: &[usize], dst: usize) -> bool {
        let conflict = self.reads[dst] == self.epoch
            || self.writes[dst] == self.epoch
            || src.iter().any(|&i| self.writes[i] == self.epoch);
        if conflict {
            self.epoch += 1;
        }
        for &i in src {
            self.reads[i] = self.epoch;
        }
        self.writes[dst] = self.epoch;
        conflict
    }
}

struct Replay {
    name: String,
    raw: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    descriptors: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipelines: Vec<vk::Pipeline>,
    upload: Arc<Mapping>,
    input: usize,
    readback: Arc<Mapping>,
    views: Vec<Tensor>,
    sizes: Vec<usize>,
    _storage: w::Buffer,
    _weights: Option<w::Buffer>,
    _queue: w::Queue,
}

impl Drop for Replay {
    fn drop(&mut self) {
        // SAFETY: no other user of this queue. Null handles cover partially
        // constructed sessions. Command buffers are freed with the pool.
        unsafe {
            let d = &self.raw;

            d.destroy_command_pool(self.pool, None);
            d.destroy_fence(self.fence, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            for &pipeline in &self.pipelines {
                d.destroy_pipeline(pipeline, None);
            }
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_descriptor_set_layout(self.layout, None);
        }
    }
}

// Group dispatches between barriers before choosing physical storage.
// Keeping each value alive for its entire group lets independent dispatches
// execute in parallel even when an earlier group used overlapping bytes.
struct Layout {
    ranges: Vec<vk::DescriptorBufferInfo>,
    size: u64,
    weight_bytes: u64,
    workgroup_bytes: u32,
    barriers: Vec<bool>,
    filters: HashMap<usize, [usize; 2]>,
}

impl Layout {
    fn plan(p: &Plan, commands: &[Command<'_>], limits: &w::Limits) -> Result<Option<Self>> {
        let mut group = Accesses::new(p.slots.len());
        let barriers: Vec<_> = commands
            .iter()
            .map(|c| group.needs_barrier(&c.src, c.dst))
            .collect();
        let mut layout = Self {
            ranges: vec![vk::DescriptorBufferInfo::default(); p.slots.len()],
            size: 0,
            weight_bytes: 0,
            workgroup_bytes: limits.max_compute_workgroup_storage_size,
            barriers,
            filters: HashMap::new(),
        };
        // The shader consumes sixteen coefficients per channel pair,
        // even when the host still owns just the original nine.
        for c in commands {
            if let Kernel::Winograd(conv) = c.kernel {
                let (k, n) = (conv.input[3], conv.output[3]);
                let id = c.src[1];
                if p.slots[id].size == 9 * k * n {
                    layout.filters.insert(id, [k, n]);
                }
            }
        }
        for separate in [false, true] {
            if separate {
                // A tight device limit can make it worthwhile to reuse bytes
                // between adjacent commands instead of dispatching together.
                if commands.len() < 2 {
                    break;
                }
                layout.barriers[1..].fill(true);
            }
            if !layout.assign(p, commands, limits)? {
                return Ok(None);
            }
            if layout.size <= limits.max_buffer_size {
                return Ok(Some(layout));
            }
        }
        // Prefer one allocation. If even the serialized layout
        // is too large, put immutable constants in their own buffer.
        if layout.weight_bytes <= limits.max_buffer_size
            && layout.size - layout.weight_bytes <= limits.max_buffer_size
        {
            return Ok(Some(layout));
        }
        Ok(None)
    }

    fn assign(&mut self, p: &Plan, commands: &[Command<'_>], limits: &w::Limits) -> Result<bool> {
        use arena::Lifetime;
        let alignment = u64::from(limits.min_storage_buffer_offset_alignment);
        let mut spans = vec![(usize::MAX, 0); p.slots.len()];
        spans[p.input].0 = 0;
        let mut group = 0;
        // A multipart concatenation lives from its first write through
        // the last consumer of any of its parts.
        for (c, &wait) in commands.iter().zip(&self.barriers) {
            group += usize::from(wait);
            for &id in c.src.iter().chain([&c.dst]) {
                let (first, last) = &mut spans[id];
                *first = (*first).min(group);
                *last = group;
            }
        }
        for &id in &p.outputs {
            spans[id].0 = spans[id].0.min(group);
            spans[id].1 = group;
        }
        let mut base = 0u64;
        let mut ids = Vec::new();
        let mut lives = Vec::new();
        for (id, (slot, (first, last))) in p.slots.iter().zip(spans).enumerate() {
            if first == usize::MAX && slot.initial.is_none() {
                continue;
            }
            ensure!(
                slot.size <= crate::backend::MAX_ELEMENTS,
                "tensor exceeds storage limit"
            );
            let elements = self
                .filters
                .get(&id)
                .map_or(slot.size, |&[k, n]| 16 * k * n);
            let bytes = elements as u64 * 4;
            // Empty constants can be graph outputs. Vulkan descriptors
            // need a nonempty range, so leave those plans to portable WGPU.
            if bytes == 0 || bytes > limits.max_storage_buffer_binding_size {
                return Ok(false);
            }
            self.ranges[id].range = bytes;
            if slot.initial.is_some() {
                // Weights are immutable across runs. Keep them out of the scratch area.
                self.ranges[id].offset = base;
                base = base
                    .checked_add(bytes)
                    .and_then(|n| n.checked_next_multiple_of(alignment))
                    .context("weight overflow")?;
            } else {
                ids.push(id);
                lives.push(Lifetime { first, last, bytes });
            }
        }
        let (offsets, capacity) =
            arena::place(&lives, alignment).context("invalid activation layout")?;
        self.weight_bytes = base;
        self.size = base.checked_add(capacity).context("storage overflow")?;
        for (id, offset) in ids.into_iter().zip(offsets) {
            self.ranges[id].offset = base + offset;
        }
        Ok(true)
    }
}

pub(super) fn compile(
    p: &mut Plan,
    commands: &[Command<'_>],
    device: &w::Device,
    queue: &w::Queue,
    name: &str,
    pool: Option<&Pool>,
) -> Result<Option<Box<dyn Executable>>> {
    let guard = pool.map(Pool::lock).transpose()?;
    let empty = Cache::default();
    let cache = guard.as_deref().unwrap_or(&empty);
    let Some(runner) = compile_with_limits(
        p,
        commands,
        device,
        queue,
        name,
        &device.limits(),
        |d, i, o| cache.pair(d, i, o),
    )?
    else {
        return Ok(None);
    };
    if let (Some(pool), Some(mut cache)) = (pool, guard) {
        let replay = runner.0.as_ref().unwrap();
        cache.maps = Some((replay.upload.clone(), replay.readback.clone()));
        Ok(Some(Box::new(Shared {
            runner,
            pool: pool.clone(),
        })))
    } else {
        Ok(Some(Box::new(runner)))
    }
}

fn compile_with_limits(
    p: &mut Plan,
    commands: &[Command<'_>],
    device: &w::Device,
    queue: &w::Queue,
    name: &str,
    limits: &w::Limits,
    staging: impl FnOnce(&w::Device, usize, usize) -> Option<Maps>,
) -> Result<Option<Runner>> {
    if commands.is_empty() {
        return Ok(None);
    }
    let dispatch = indirect::Dispatches::reserve(p, commands);
    let Some(mut layout) = Layout::plan(p, commands, limits)? else {
        return Ok(None);
    };
    let ranges = &mut layout.ranges;
    let size = |dims: &[usize]| {
        dims.iter()
            .try_fold(4usize, |v, d| v.checked_mul(*d))
            .context("invalid tensor size")
    };
    let input = size(&p.input_shape)?;
    let sizes: Vec<_> = p
        .output_shapes
        .iter()
        .map(|s| size(s))
        .collect::<Result<_>>()?;
    let output = sizes
        .iter()
        .try_fold(0usize, |v, n| v.checked_add(*n))
        .context("output overflow")?;
    ensure!(
        input > 0
            && input as u64 <= ranges[p.input].range
            && !sizes.is_empty()
            && sizes.len() == p.outputs.len(),
        "invalid plan I/O"
    );
    for (&id, &n) in p.outputs.iter().zip(&sizes) {
        ensure!(
            n > 0 && n as u64 <= ranges[id].range,
            "invalid output range"
        );
    }
    if input.max(output) > isize::MAX as usize || input.max(output) as u64 > limits.max_buffer_size
    {
        return Ok(None);
    }
    // A single buffer is enough for most plans. When split, the first
    // part is the immutable prefix and only the scratch offsets change.
    let oom = device.push_error_scope(w::ErrorFilter::OutOfMemory);
    let validation = device.push_error_scope(w::ErrorFilter::Validation);
    let mut usage =
        w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC | w::BufferUsages::COPY_DST;
    if !dispatch.widths.is_empty() {
        usage |= w::BufferUsages::INDIRECT;
    }
    // Scratch can share an existing 4 MiB block. Keep one buffer when
    // splitting would save less than 1/32 of the weights. Small savings
    // on weight-heavy workloads can cost more in dispatch time.
    let scratch = layout.size - layout.weight_bytes;
    let split = if layout.size > limits.max_buffer_size
        || (layout.weight_bytes > 8 << 20
            && scratch <= 3 << 20
            && scratch >= layout.weight_bytes / 32)
    {
        layout.weight_bytes
    } else {
        0
    };
    let allocate = |size| {
        device.create_buffer(&w::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let weights = (split != 0).then(|| allocate(split));
    let storage = allocate(layout.size - split);
    let invalid = pollster::block_on(validation.pop());
    let exhausted = pollster::block_on(oom.pop());
    if invalid.is_some() || exhausted.is_some() {
        return Ok(None);
    }
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.clear_buffer(&storage, 0, None);
    if let Some(b) = &weights {
        encoder.clear_buffer(b, 0, None);
    }
    queue.submit([encoder.finish()]);
    let constants = weights.as_ref().unwrap_or(&storage);
    weights::upload(p, ranges, &layout.filters, device, queue, constants)?;

    // Some Vulkan drivers pin all host buffers at the first submission.
    // Wait until the model has left host memory before allocating I/O.
    let Some((upload, readback)) = staging(device, input, output) else {
        weights::restore(p, ranges, layout.weight_bytes, device, queue, constants)?;
        return Ok(None);
    };

    // SAFETY: WGPU has finished all writes. The session exclusively owns
    // this device, queue and storage buffers for the rest of their lifetimes.
    let (raw, q, family, buffer, constants, groups) = unsafe {
        let handle = |b: &w::Buffer| -> Result<_> {
            Ok(b.as_hal::<Vulkan>()
                .context("missing storage")?
                .raw_handle())
        };
        let b = handle(&storage)?;
        let constants = weights.as_ref().map(handle).transpose()?.unwrap_or(b);
        let d = device.as_hal::<Vulkan>().context("missing Vulkan device")?;
        (
            d.raw_device().clone(),
            d.raw_queue(),
            d.queue_family_index(),
            b,
            constants,
            subgroups::supported(&d),
        )
    };
    for r in ranges {
        if r.offset < split {
            r.buffer = constants;
        } else {
            r.buffer = buffer;
            r.offset -= split;
        }
    }
    let mut replay = Replay {
        name: format!("{name} (Vulkan HAL)"),
        raw,
        queue: q,
        pool: vk::CommandPool::null(),
        commands: vk::CommandBuffer::null(),
        fence: vk::Fence::null(),
        descriptors: vk::DescriptorPool::null(),
        layout: vk::DescriptorSetLayout::null(),
        pipeline_layout: vk::PipelineLayout::null(),
        pipelines: vec![],
        upload,
        input,
        readback,
        views: Vec::with_capacity(sizes.len()),
        sizes,
        _storage: storage,
        _weights: weights,
        _queue: queue.clone(),
    };
    replay.record(p, commands, &layout, &dispatch, family, groups)?;

    // Recording doesn't submit any work. Touch the mapped pages after
    // compilation releases its scratch memory, before creating host views.
    for map in [&mut replay.upload, &mut replay.readback] {
        if let Some(m) = Arc::get_mut(map) {
            m.0.initialize();
        }
    }
    let mut offset = 0;
    for (shape, &size) in p.output_shapes.iter().zip(&replay.sizes) {
        replay.views.push(Tensor::from_shared(
            shape.clone(),
            replay.readback.clone(),
            offset,
        )?);
        offset += size / 4;
    }

    Ok(Some(Runner(Some(Box::new(replay)))))
}

impl Replay {
    fn spirv(source: &super::shader::Source) -> Result<Vec<u32>> {
        use naga::{back::spv, valid};
        let module = naga::front::wgsl::parse_str(&source.text)?;
        // SPIR-V 1.6 guarantees full compute subgroups when the X
        // dimension is a multiple of the subgroup size. Other shaders
        // retain the baseline Vulkan requirements.
        let (lang_version, capabilities) = if source.subgroups {
            ((1, 6), valid::Capabilities::SUBGROUP)
        } else {
            ((1, 0), valid::Capabilities::empty())
        };
        let info =
            valid::Validator::new(valid::ValidationFlags::all(), capabilities).validate(&module)?;
        let code = spv::write_vec(
            &module,
            &info,
            &spv::Options {
                lang_version,
                zero_initialize_workgroup_memory: if source.clear_workgroup {
                    spv::ZeroInitializeWorkgroupMemoryMode::Polyfill
                } else {
                    spv::ZeroInitializeWorkgroupMemoryMode::None
                },
                bounds_check_policies: naga::proc::BoundsCheckPolicies {
                    index: naga::proc::BoundsCheckPolicy::Restrict,
                    buffer: naga::proc::BoundsCheckPolicy::Restrict,
                    ..Default::default()
                },
                ..Default::default()
            },
            None,
        )?;
        Ok(code)
    }

    fn pipeline(
        d: &ash::Device,
        layout: vk::PipelineLayout,
        source: &super::shader::Source,
    ) -> Result<vk::Pipeline> {
        let code = Self::spirv(source)?;
        // SAFETY: Naga validated this WGSL. All shaders use only storage
        // buffers in set 0, and a single compute entry point called main.
        unsafe {
            let shader =
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader)
                .name(c"main");
            let spec = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout);
            let result = d.create_compute_pipelines(vk::PipelineCache::null(), &[spec], None);
            d.destroy_shader_module(shader, None);
            match result {
                Ok(pipelines) => Ok(pipelines[0]),
                Err((partial, e)) => {
                    for pipeline in partial {
                        d.destroy_pipeline(pipeline, None);
                    }
                    Err(e.into())
                }
            }
        }
    }

    fn record(
        &mut self,
        p: &Plan,
        commands: &[Command<'_>],
        layout: &Layout,
        dispatch: &indirect::Dispatches,
        family: u32,
        groups: bool,
    ) -> Result<()> {
        use vk::{AccessFlags as Access, PipelineStageFlags as Stage};
        let d = &self.raw;
        let count = u32::try_from(commands.len())?;
        let ranges = &layout.ranges;
        let barriers = &layout.barriers;
        let mut readers = Stage::COMPUTE_SHADER;
        if !dispatch.widths.is_empty() {
            readers |= Stage::DRAW_INDIRECT;
        }
        // A compacted attention dispatch also reads a row map.
        let bindings_per_step = if commands.iter().any(|s| s.src.len() == 5) {
            6
        } else {
            5
        };
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(
                count
                    .checked_mul(bindings_per_step)
                    .context("descriptor count overflow")?,
            )];
        let bindings: Vec<_> = (0..bindings_per_step)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let storage = ranges[p.input].buffer;
        // SAFETY: the command pool belongs to this queue family. The runner
        // keeps every referenced pipeline, set and buffer alive until idle.
        unsafe {
            self.fence = d.create_fence(&Default::default(), None)?;
            self.pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )?;
            self.commands = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .command_buffer_count(1),
            )?[0];
            self.descriptors = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&pool_sizes)
                    .max_sets(count),
                None,
            )?;
            self.layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let layouts = [self.layout];
            self.pipeline_layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                None,
            )?;
            let cmd = self.commands;
            let barrier = |from, to, src, dst| {
                let memory = vk::MemoryBarrier::default()
                    .src_access_mask(src)
                    .dst_access_mask(dst);
                d.cmd_pipeline_barrier(
                    cmd,
                    from,
                    to,
                    vk::DependencyFlags::empty(),
                    &[memory],
                    &[],
                    &[],
                );
            };
            d.begin_command_buffer(cmd, &Default::default())?;
            d.cmd_copy_buffer(
                cmd,
                self.upload.0.raw(),
                storage,
                &[vk::BufferCopy::default()
                    .dst_offset(ranges[p.input].offset)
                    .size(self.input as u64)],
            );
            let access = Access::SHADER_READ | Access::SHADER_WRITE;
            barrier(
                Stage::TRANSFER,
                Stage::COMPUTE_SHADER,
                Access::TRANSFER_WRITE,
                access,
            );
            let mut cache = HashMap::new();
            let mut dispatches = Vec::with_capacity(commands.len());
            for step in commands {
                ensure!(
                    (1..bindings_per_step as usize).contains(&step.src.len())
                        && !step.src.contains(&step.dst),
                    "invalid shader arguments"
                );
                let optimized = if groups {
                    subgroups::program(&step.kernel)
                } else {
                    None
                };
                let (source, grid) = optimized.unwrap_or_else(|| {
                    step.kernel.program_for(super::shader::Target {
                        widths: &dispatch.widths,
                        workgroup_bytes: layout.workgroup_bytes,
                    })
                });
                ensure!(
                    grid.iter().all(|n| (1..=65535).contains(n)),
                    "invalid Vulkan grid"
                );
                let next = cache.len();
                let id = *cache.entry(source).or_insert(next);
                dispatches.push((id, grid));
            }
            // Vulkan permits concurrent pipeline creation without a shared
            // pipeline cache. Store each handle immediately for cleanup if a
            // different worker encounters a shader error.
            use rayon::prelude::*;
            let layout = self.pipeline_layout;
            let mut sources = vec![None; cache.len()];
            for (source, &i) in &cache {
                sources[i] = Some(source);
            }
            self.pipelines.resize(sources.len(), vk::Pipeline::null());
            // Driver compiler state is expensive per worker. On large pools,
            // aim for four shaders per worker, with room for 16 in parallel.
            let workers = sources.len().div_ceil(4).max(16);
            let compile = |(handle, source): (&mut _, Option<_>)| -> Result<()> {
                *handle = Self::pipeline(d, layout, source.unwrap())?;
                Ok(())
            };
            if workers >= rayon::current_num_threads() {
                self.pipelines
                    .par_iter_mut()
                    .zip(sources)
                    .try_for_each(compile)?;
            } else {
                // A few long shaders can dominate a static partition. Hold the
                // lock only to claim a job, never during compilation.
                let jobs = std::sync::Mutex::new(self.pipelines.iter_mut().zip(sources));
                (0..workers)
                    .into_par_iter()
                    .try_for_each(|_| -> Result<()> {
                        loop {
                            let job = jobs.lock().unwrap().next();
                            let Some(job) = job else { return Ok(()) };
                            compile(job)?;
                        }
                    })?;
            }
            for ((step, (id, grid)), &wait) in commands.iter().zip(dispatches).zip(barriers) {
                let pipeline = self.pipelines[id];
                let group = d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.descriptors)
                        .set_layouts(&layouts),
                )?[0];
                for (i, &id) in step.src.iter().chain([&step.dst]).enumerate() {
                    let bind = vk::WriteDescriptorSet::default()
                        .dst_set(group)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(&ranges[id]));
                    d.update_descriptor_sets(&[bind], &[]);
                }
                if wait {
                    barrier(readers, Stage::COMPUTE_SHADER, Access::SHADER_WRITE, access);
                }
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[group],
                    &[],
                );
                if let Some(offset) = dispatch.offset(step, ranges) {
                    // The map's aligned range includes all three words.
                    // It stays live until the last compact projection.
                    d.cmd_dispatch_indirect(cmd, storage, offset);
                } else {
                    d.cmd_dispatch(cmd, grid[0], grid[1], 1);
                    if !dispatch.widths.is_empty() && matches!(step.kernel, Kernel::RowIndex { .. })
                    {
                        // Publish the dispatch table once for all its readers.
                        barrier(
                            Stage::COMPUTE_SHADER,
                            Stage::DRAW_INDIRECT,
                            Access::SHADER_WRITE,
                            Access::INDIRECT_COMMAND_READ,
                        );
                    }
                }
            }
            barrier(
                Stage::COMPUTE_SHADER | Stage::TRANSFER,
                Stage::TRANSFER,
                Access::SHADER_WRITE | Access::TRANSFER_WRITE,
                Access::TRANSFER_READ,
            );
            let mut offset = 0;
            for (&id, &n) in p.outputs.iter().zip(&self.sizes) {
                d.cmd_copy_buffer(
                    cmd,
                    ranges[id].buffer,
                    self.readback.0.raw(),
                    &[vk::BufferCopy::default()
                        .src_offset(ranges[id].offset)
                        .dst_offset(offset)
                        .size(n as u64)],
                );
                offset += n as u64;
            }
            barrier(
                Stage::TRANSFER,
                Stage::HOST,
                Access::TRANSFER_WRITE,
                Access::HOST_READ,
            );
            d.end_command_buffer(cmd)?;
        }
        Ok(())
    }
}

// On a failed wait we may have an active command buffer. If even the
// idle check fails, quarantine the complete ownership tree, including
// the WGPU device. Never overwrite or destroy a pending allocation.
struct Runner(Option<Box<Replay>>);

impl Runner {
    fn submit(&mut self, input: &[f32]) -> Result<&Replay> {
        self.upload(|dst| dst.copy_from_slice(bytemuck::cast_slice(input)))
    }

    fn upload(&mut self, write: impl FnOnce(&mut [u8])) -> Result<&Replay> {
        let graph = self
            .0
            .as_mut()
            .context("Vulkan submission status unknown")?;
        // SAFETY: the upload map covers input bytes and is private to
        // this runner or exclusively locked by Shared for this call.
        let ptr = graph.upload.0.mapping.as_ref().unwrap().ptr;
        write(unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), graph.input) });
        // SAFETY: exclusive queue access. Host-coherent writes precede
        // submission. The host reads only after the recorded host barrier
        // and fence. A failed wait must also drain the queue before reuse.
        unsafe {
            let d = &graph.raw;
            let commands = [graph.commands];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            d.reset_fences(&[graph.fence])?;
            if let Err(e) = d
                .queue_submit(graph.queue, &[submit], graph.fence)
                .and_then(|_| d.wait_for_fences(&[graph.fence], true, u64::MAX))
            {
                if d.queue_wait_idle(graph.queue).is_err() {
                    std::mem::forget(self.0.take());
                }
                return Err(e.into());
            }
        }
        Ok(self.0.as_deref().unwrap())
    }
}

impl Executable for Runner {
    fn device_name(&self) -> &str {
        self.0.as_ref().map_or("Vulkan unavailable", |r| &r.name)
    }
    fn lends_outputs(&self) -> bool {
        true
    }
    fn run_borrowed<'a>(&'a mut self, input: &[f32], _: &'a mut [Tensor]) -> Result<&'a [Tensor]> {
        Ok(&self.submit(input)?.views)
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        copy_outputs(self.submit(input)?, outputs)
    }
}

// Never lend shared mappings across a call. A failed drain quarantines
// every runner using the same queue, including older map generations.
struct Shared {
    runner: Runner,
    pool: Pool,
}

impl Shared {
    fn execute(
        &mut self,
        parts: &[&[f32]],
        read: impl FnOnce(&Replay) -> Result<()>,
    ) -> Result<()> {
        let mut cache = self.pool.lock()?;
        let n = parts
            .iter()
            .try_fold(0usize, |s, v| s.checked_add(std::mem::size_of_val(*v)));
        ensure!(
            n == self.runner.0.as_ref().map(|r| r.input),
            "invalid input length"
        );
        let result = self
            .runner
            .upload(|mut dst| {
                for part in parts {
                    let (head, tail) = dst.split_at_mut(std::mem::size_of_val(*part));
                    head.copy_from_slice(bytemuck::cast_slice(part));
                    dst = tail;
                }
            })
            .and_then(read);
        cache.quarantined = self.runner.0.is_none();
        result
    }
}

impl Executable for Shared {
    fn device_name(&self) -> &str {
        self.runner.device_name()
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        self.execute(&[input], |graph| copy_outputs(graph, outputs))
    }
    fn run_into(&mut self, parts: &[&[f32]], dst: &mut Vec<f32>, len: usize) -> Result<()> {
        self.execute(parts, |graph| {
            let [view] = graph.views.as_slice() else {
                anyhow::bail!("expected one output")
            };
            let values = view.as_slice();
            ensure!(values.len() == len, "incorrect output buffer size");
            dst.clear();
            dst.extend_from_slice(values);
            Ok(())
        })
    }
}

fn copy_outputs(graph: &Replay, outputs: &mut [Tensor]) -> Result<()> {
    ensure!(
        graph.views.len() == outputs.len(),
        "incorrect number of output buffers"
    );
    for (src, dst) in graph.views.iter().zip(outputs) {
        ensure!(
            dst.as_mut_slice().len() == src.as_slice().len(),
            "incorrect output buffer size"
        );
        dst.as_mut_slice().copy_from_slice(src.as_slice());
    }
    Ok(())
}

#[test]
fn deferred_filters_reserve_full_bindings_and_survive_portable_fallback() -> Result<()> {
    use crate::{
        backend::{Activation, Conv, Op, Slot, Step},
        gpu::winograd,
    };

    let c = Conv {
        input: [1, 8, 8, 32],
        output: [1, 8, 8, 32],
        kernel: [3, 3],
        stride: [1, 1],
        pad: [1, 1],
        groups: 1,
        activation: Activation::Identity,
    };
    let n = 32 * 32;
    let raw = 9 * n;
    let expanded = 16 * n;
    let image = 8 * 8 * 32;
    let slot = |size| Slot {
        size,
        initial: None,
    };
    let constant = |data: Vec<f32>| Slot {
        size: data.len(),
        initial: Some(data),
    };
    let conv = |src, dst| Step {
        op: Op::Conv(c),
        src,
        dst,
        len: image,
    };
    // The first filter includes cancellation at the lower end of the
    // sufficient interval. The second requires the exact check but passes.
    let mut x = vec![-0.; raw];
    x[0] = f32::from_bits((127 - 80) << 23);
    x[n] = -x[0].next_up();
    // A one-ULP difference at the lower bound survives both transforms.
    x[n + 1] = x[0];
    x[4 * n + 1] = -x[0].next_up();
    x[4 * n + 3] = 8.;
    for tap in 0..9 {
        x[tap * n + 7] = -8.;
    }
    let mut y = vec![0.; raw];
    y[0] = 20.;
    let expected = winograd::expand([32, 32], &x)?;
    assert_eq!(
        expected[5 * 16 * 32 + 1],
        -f32::from_bits((127 - 119) << 23)
    );
    let outlier = winograd::expand([32, 32], &y)?;
    let mut p = Plan {
        slots: vec![
            slot(image),
            constant(x.clone()),
            constant(vec![0.; 32]),
            slot(image),
            constant(y),
            slot(image),
            constant(vec![1.]),
        ],
        input: 0,
        input_shape: c.input.to_vec(),
        outputs: vec![5],
        output_shapes: vec![c.output.to_vec()],
        steps: vec![conv(vec![0, 1, 2], 3), conv(vec![3, 4, 2], 5)],
    };
    let uses = p.uses();
    let selected = winograd::prepare(&p, &uses);
    assert_eq!(selected, [0, 1]);
    assert_eq!(p.slots[1].size, raw);
    assert_eq!(p.slots[4].size, raw);
    assert_eq!(p.slots[1].initial.as_deref(), Some(x.as_slice()));
    let layout = |p: &Plan, limit| {
        let mut commands: Vec<_> = p.steps.iter().map(Command::new).collect();
        for cmd in &mut commands {
            winograd::bind(cmd);
        }
        let limits = w::Limits {
            max_storage_buffer_binding_size: limit,
            ..Default::default()
        };
        Layout::plan(p, &commands, &limits).unwrap()
    };
    let bytes = expanded as u64 * 4;
    // Only the deferred filter exceeds this artificial binding limit.
    let mut single = p.clone();
    single.steps.pop();
    single.outputs[0] = 3;
    single.slots[4].initial = None;
    assert!(layout(&single, bytes - 4).is_none());
    let deferred = layout(&p, bytes).unwrap();
    assert_eq!(deferred.filters.len(), 2);
    assert_eq!(deferred.filters[&4], [32, 32]);
    assert_eq!(deferred.filters[&1], [32, 32]);
    assert_eq!(deferred.ranges[1].range, bytes);
    assert_eq!(deferred.ranges[2].range, 32 * 4);
    assert_eq!(deferred.ranges[4].range, bytes);
    assert_eq!(deferred.ranges[6].range, 4);
    assert!(deferred.ranges[2].offset >= deferred.ranges[1].offset + bytes);
    winograd::finish(&mut p, &selected)?;
    let finished = layout(&p, bytes).unwrap();
    assert!(finished.filters.is_empty());
    assert_eq!(finished.weight_bytes, deferred.weight_bytes);
    for (id, values) in [(1, expected), (4, outlier)] {
        assert_eq!(p.slots[id].size, expanded);
        let actual = p.slots[id].initial.as_ref().unwrap();
        assert_eq!(actual.len(), expanded);
        assert!(
            actual
                .iter()
                .zip(values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    Ok(())
}

#[test]
fn independent_dispatches_share_one_barrier() {
    let mut seen = Accesses::new(8);
    // Three projections share an input, followed by two independent reads.
    assert!(!seen.needs_barrier(&[0, 1], 4));
    assert!(!seen.needs_barrier(&[0, 2], 5));
    assert!(!seen.needs_barrier(&[0, 3], 6));
    assert!(seen.needs_barrier(&[4], 0)); // first writer, not the most recent
    assert!(!seen.needs_barrier(&[5, 6], 7));
    assert!(seen.needs_barrier(&[1], 4)); // a previous read still in flight
    assert!(!seen.needs_barrier(&[5], 6));
    assert!(seen.needs_barrier(&[2], 4)); // repeated destination
    assert!(seen.needs_barrier(&[1, 2, 3, 4], 7));
}

#[test]
fn tight_buffer_limit_serializes_only_when_joint_groups_will_not_fit() {
    use crate::backend::{Map, Op, Slot, Step};
    // Two independent chains. The first pair can execute concurrently,
    // as can the second. Both outputs must survive until the readback.
    let mut p = Plan {
        slots: (0..6)
            .map(|id| Slot {
                size: 16,
                initial: (id == 1).then(|| vec![0.25; 16]),
            })
            .collect(),
        input: 0,
        input_shape: vec![16],
        outputs: vec![4, 5],
        output_shapes: vec![vec![16], vec![16]],
        steps: (0..4)
            .map(|src| Step {
                op: Op::Map(Map::Neg),
                src: vec![src],
                dst: src + 2,
                len: 16,
            })
            .collect(),
    };
    // A fused-away temporary needs neither a binding nor scratch storage.
    p.slots.push(Slot {
        size: usize::MAX,
        initial: None,
    });
    let commands: Vec<_> = p.steps.iter().map(Command::new).collect();
    let mut limits = w::Limits {
        min_storage_buffer_offset_alignment: 64,
        max_storage_buffer_binding_size: 64,
        max_buffer_size: 320,
        ..Default::default()
    };
    let plan = |limits: &w::Limits| Layout::plan(&p, &commands, limits).unwrap();
    let grouped = plan(&limits).unwrap();
    assert_eq!(grouped.barriers, [false, false, true, false]);
    assert_eq!(grouped.size, 320);
    limits.max_buffer_size = 256;
    let packed = plan(&limits).unwrap();
    assert_eq!(packed.barriers, [false, true, true, true]);
    assert_eq!(packed.size, 256);
    for layout in [grouped, packed] {
        assert_eq!(layout.ranges[1].offset, 0);
        assert_eq!(layout.ranges[6].range, 0);
        assert_ne!(layout.ranges[4].offset, layout.ranges[5].offset);
        for c in &commands {
            let from = layout.ranges[c.src[0]].offset;
            let to = layout.ranges[c.dst].offset;
            assert!(to >= 64 && to + 64 <= layout.size);
            assert_ne!(from, to);
        }
    }
    limits.max_buffer_size = 255;
    let split = plan(&limits).unwrap();
    assert_eq!((split.size, split.weight_bytes), (256, 64));
    // Neither the transient region nor the immutable prefix may
    // exceed the device's per-buffer limit.
    limits.max_buffer_size = 191;
    assert!(plan(&limits).is_none());
    limits.max_buffer_size = 320;
    limits.max_storage_buffer_binding_size = 63;
    assert!(plan(&limits).is_none());

    limits.max_storage_buffer_binding_size = 64;
    p.slots.extend(vec![p.slots[1].clone(); 5]);
    assert!(Layout::plan(&p, &commands, &limits).unwrap().is_none());
}

#[cfg(test)]
fn empty_constant_output() -> Plan {
    use crate::backend::{Activation, Op, Slot, Step};
    Plan {
        slots: vec![
            Slot {
                size: 2,
                initial: None,
            },
            Slot {
                size: 2,
                initial: None,
            },
            Slot {
                size: 0,
                initial: Some(vec![]),
            },
        ],
        steps: vec![Step {
            op: Op::Unary(Activation::Relu),
            src: vec![0],
            dst: 1,
            len: 2,
        }],
        input: 0,
        outputs: vec![1, 2],
        input_shape: vec![2],
        output_shapes: vec![vec![2], vec![0]],
    }
}

#[test]
fn empty_graph_output_declines_replay() {
    let p = empty_constant_output();
    let commands = [Command::new(&p.steps[0])];
    assert!(
        Layout::plan(&p, &commands, &w::Limits::default())
            .unwrap()
            .is_none()
    );
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn mixed_empty_and_live_results_on_wgpu() {
    use crate::backend::{Backend, ImportedPlan};
    let plan = empty_constant_output();
    let mut outputs: Vec<_> = plan
        .output_shapes
        .iter()
        .map(|shape| Tensor {
            shape: shape.clone(),
            data: vec![0.; shape[0]],
            typed: Default::default(),
        })
        .collect();
    let mut exec = super::Wgpu.compile_imported(ImportedPlan(plan)).unwrap();
    exec.run(&[-2., 3.], &mut outputs).unwrap();
    assert_eq!(outputs[0].as_slice(), [0., 3.]);
    assert!(outputs[1].as_slice().is_empty());
}

#[test]
#[ignore = "requires a Vulkan WGPU adapter"]
fn shared_maps_use_each_plans_lengths_and_survive_growth() -> Result<()> {
    use crate::backend::{Map, Op, Slot, Step};
    let (adapter, device, queue) = super::Wgpu::open()?;
    let info = adapter.get_info();
    if info.backend != w::Backend::Vulkan {
        return Ok(());
    }
    let pool = Pool::default();
    let make = |n| -> Result<_> {
        let step = Step {
            op: Op::Map(Map::Neg),
            src: vec![0],
            dst: 1,
            len: n,
        };
        let mut plan = Plan {
            slots: vec![
                Slot {
                    size: n,
                    initial: None
                };
                2
            ],
            steps: vec![],
            input: 0,
            input_shape: vec![n],
            outputs: vec![1],
            output_shapes: vec![vec![n]],
        };
        let runner = compile(
            &mut plan,
            &[Command::new(&step)],
            &device,
            &queue,
            &info.name,
            Some(&pool),
        )?
        .context("no coherent maps")?;
        assert!(!runner.lends_outputs());
        Ok(runner)
    };
    let mut full = make(9)?;
    let maps = pool.lock()?.maps.clone().unwrap();
    let mut short = make(3)?;
    let cached = pool.lock()?.maps.clone().unwrap();
    assert!(Arc::ptr_eq(&maps.0, &cached.0) && Arc::ptr_eq(&maps.1, &cached.1));
    let mut large = make(24)?;
    let mut output = Vec::with_capacity(24);
    assert!(short.run_into(&[&[1.; 9]], &mut output, 3).is_err());
    for x in [2., -4.] {
        large.run_into(&[&[x; 24]], &mut output, 24)?;
        assert_eq!(output, [-x; 24]);
        short.run_into(&[&[x], &[1., 3.]], &mut output, 3)?;
        assert_eq!(output, [-x, -1., -3.]);
        full.run_into(&[&[x; 9]], &mut output, 9)?;
        assert_eq!(output, [-x; 9]);
    }
    pool.lock()?.quarantined = true;
    assert!(short.run_into(&[&[1.; 3]], &mut output, 3).is_err());
    Ok(())
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn multipart_and_aliased_results_survive_reuse_on_wgpu() -> Result<()> {
    use crate::backend::{Backend, ImportedPlan, Map, Op, Slot, Step};
    let copy = |src, to| Step {
        op: Op::Copy {
            rows: 2,
            width: 2,
            from: 0,
            to,
            src_pitch: 2,
            dst_pitch: 4,
        },
        src: vec![src],
        dst: 2,
        len: 8,
    };
    let negate = |src, dst| Step {
        op: Op::Map(Map::Neg),
        src: vec![src],
        dst,
        len: 4,
    };
    let outputs = vec![2usize, 0, 1, 2];
    let slots: Vec<_> = (0..6)
        .map(|id| Slot {
            size: if id == 2 { 8 } else { 4 },
            initial: (id == 1).then(|| vec![10., 20., 30., 40.]),
        })
        .collect();
    let shapes: Vec<_> = outputs.iter().map(|&id| vec![slots[id].size]).collect();
    let mut buffers: Vec<_> = shapes
        .iter()
        .map(|s| Tensor {
            shape: s.clone(),
            data: vec![0.; s[0]],
            typed: Default::default(),
        })
        .collect();
    let mut plan = Plan {
        input: 0,
        input_shape: vec![4],
        slots,
        outputs,
        output_shapes: shapes,
        steps: vec![
            negate(0, 3),
            copy(3, 0),
            negate(1, 4),
            negate(4, 5),
            copy(5, 2),
        ],
    };
    let check = |mut graph: Box<dyn Executable>, buffers: &mut [Tensor]| -> Result<()> {
        for a in [1., -7., 2.] {
            let input = [a, a + 1., a + 2., a + 3.];
            graph.run(&input, buffers)?;
            assert_eq!(
                buffers[0].as_slice(),
                [-a, -input[1], 10., 20., -input[2], -input[3], 30., 40.]
            );
            assert_eq!(buffers[1].as_slice(), input);
            assert_eq!(buffers[2].as_slice(), [10., 20., 30., 40.]);
            assert_eq!(buffers[3].as_slice(), buffers[0].as_slice());
        }
        Ok(())
    };
    check(
        super::Wgpu.compile_imported(ImportedPlan(plan.clone()))?,
        &mut buffers,
    )?;

    let (adapter, device, queue) = super::Wgpu::open()?;
    let info = adapter.get_info();
    if info.backend != w::Backend::Vulkan {
        return Ok(());
    }
    // Four live activations fit, but the fifth (constant) span must
    // use a separate buffer. Outputs include both input and constant.
    let mut limits = device.limits();
    let alignment = limits.min_storage_buffer_offset_alignment.max(256);
    limits.min_storage_buffer_offset_alignment = alignment;
    limits.max_buffer_size = 4 * u64::from(alignment);
    let steps = std::mem::take(&mut plan.steps);
    let commands: Vec<_> = steps.iter().map(Command::new).collect();
    let layout = Layout::plan(&plan, &commands, &limits)?.unwrap();
    assert!(layout.size > limits.max_buffer_size);
    // A device without coherent maps must leave the uploaded constant
    // intact for the portable path, including when it is also an output.
    assert!(
        compile_with_limits(
            &mut plan,
            &commands,
            &device,
            &queue,
            &info.name,
            &limits,
            |_, _, _| None
        )?
        .is_none()
    );
    assert_eq!(
        plan.slots[1].initial.as_deref(),
        Some([10., 20., 30., 40.].as_slice())
    );
    assert!(
        plan.slots
            .iter()
            .enumerate()
            .all(|(i, s)| i == 1 || s.initial.is_none())
    );
    let exec = compile_with_limits(
        &mut plan,
        &commands,
        &device,
        &queue,
        &info.name,
        &limits,
        |d, i, o| Cache::default().pair(d, i, o),
    )?
    .unwrap();
    check(Box::new(exec), &mut buffers)
}

#[test]
#[ignore = "requires a Vulkan WGPU adapter"]
fn portable_retry_keeps_a_transformed_filter_across_upload_pages() -> Result<()> {
    use crate::{
        backend::{Activation, Conv, Op, Slot, Step},
        gpu::{Wgpu, winograd},
    };
    let (adapter, device, queue) = Wgpu::open()?;
    let info = adapter.get_info();
    if info.backend != w::Backend::Vulkan {
        return Ok(());
    }

    // The full transform needs a third page, so the first must be reused.
    let (k, n) = (384, 352);
    let mut weights = vec![0.; 9 * k * n];
    for i in 0..n {
        weights[4 * k * n + i * n + i] = 2.;
    }
    let expected = winograd::expand([k, n], &weights)?;
    let c = Conv {
        input: [1, 8, 8, k],
        output: [1, 8, 8, n],
        kernel: [3, 3],
        stride: [1, 1],
        pad: [1, 1],
        groups: 1,
        activation: Activation::Identity,
    };
    let mut p = Plan {
        slots: vec![
            Slot {
                size: 64 * k,
                initial: None,
            },
            Slot {
                size: weights.len(),
                initial: Some(weights),
            },
            Slot {
                size: n,
                initial: Some(vec![0.; n]),
            },
            Slot {
                size: 64 * n,
                initial: None,
            },
        ],
        input: 0,
        input_shape: c.input.to_vec(),
        outputs: vec![3],
        output_shapes: vec![c.output.to_vec()],
        steps: vec![Step {
            op: Op::Conv(c),
            src: vec![0, 1, 2],
            dst: 3,
            len: 64 * n,
        }],
    };
    let selected = winograd::prepare(&p, &p.uses());
    assert_eq!(selected, [0]);
    let step = p.steps[0].clone();
    let mut commands = [Command::new(&step)];
    winograd::bind(&mut commands[0]);
    assert!(
        compile_with_limits(
            &mut p,
            &commands,
            &device,
            &queue,
            &info.name,
            &device.limits(),
            |_, _, _| None
        )?
        .is_none()
    );
    winograd::finish(&mut p, &selected)?;
    assert_eq!(p.slots[1].size, expected.len());
    assert!(
        p.slots[1]
            .initial
            .as_deref()
            .unwrap()
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let mut graph = Wgpu::portable(&p, &commands, adapter, device, queue)?;
    let x = (0..64 * k)
        .map(|i| (i % 31) as f32 - 15.)
        .collect::<Vec<_>>();
    let mut outputs = [Tensor {
        shape: c.output.to_vec(),
        data: vec![0.; 64 * n],
        typed: Default::default(),
    }];
    graph.run(&x, &mut outputs)?;
    for (i, &value) in outputs[0].as_slice().iter().enumerate() {
        assert_eq!(value, 2. * x[i / n * k + i % n]);
    }
    Ok(())
}
