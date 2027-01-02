//! WGPU. Build all pipelines, bind groups and storage at load time.
//! Submit one compute pass and one contiguous host readback per run.
mod attention;
mod band;
mod bfloat;
mod gate;
mod heads;
mod join;
#[cfg(not(target_family = "wasm"))]
mod opening;
mod projection;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod replay;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) use replay::DynamicReplay;
mod runs;
mod shader;
#[cfg(not(target_family = "wasm"))]
pub(crate) mod upload;
mod weights;
pub(crate) use weights::BatchWeights;
#[cfg(target_family = "wasm")]
mod web;
mod winograd;
use crate::{Result, backend::*, value::Tensor};
#[cfg(not(target_family = "wasm"))]
use anyhow::Context;
use anyhow::ensure;
use std::borrow::Cow;
use std::collections::HashMap;
#[cfg(not(target_family = "wasm"))]
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
#[cfg(target_family = "wasm")]
pub use web::WebGpuSession;
#[cfg(target_family = "wasm")]
pub(crate) use web::readback;
use wgpu as w;

// WGPU panics on uncaptured device errors. Keep the guards in pop order,
// including when an early return drops the scopes before we check them.
pub(crate) struct ErrorScopes([w::ErrorScopeGuard; 3]);

impl ErrorScopes {
    pub(crate) fn new(device: &w::Device) -> Self {
        let memory = device.push_error_scope(w::ErrorFilter::OutOfMemory);
        let internal = device.push_error_scope(w::ErrorFilter::Internal);
        let validation = device.push_error_scope(w::ErrorFilter::Validation);
        Self([validation, internal, memory])
    }

    pub(crate) async fn finish(self) -> Result<()> {
        // Pop every scope before yielding to the browser.
        for error in self.0.map(w::ErrorScopeGuard::pop) {
            if let Some(error) = error.await {
                anyhow::bail!("WGPU: {error}");
            }
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn check(self) -> Result<()> {
        pollster::block_on(self.finish())
    }
}

// Our constants are whole 32-bit words. Propagate mapping failures to the caller.
pub(crate) fn initialized(
    device: &w::Device,
    usage: w::BufferUsages,
    data: &[u8],
) -> Result<w::Buffer> {
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: data.len() as u64,
        usage,
        mapped_at_creation: !data.is_empty(),
    });
    if !data.is_empty() {
        buffer.get_mapped_range_mut(..)?.copy_from_slice(data);
        buffer.unmap();
    }
    Ok(buffer)
}

// Bind shader-only work here so no other backend has to interpret it.
// Standard dispatches borrow all bindings from the original plan.
struct Command<'a> {
    kernel: Kernel<'a>,
    src: Cow<'a, [usize]>,
    dst: usize,
}

enum Kernel<'a> {
    Standard(&'a Step),
    CheckedGather(&'a Step, usize),
    SkipPadding(&'a Step),
    Banded([usize; 4]),
    Winograd(Conv),
    Gated(&'a Conv, usize),
    Joined(&'a Conv, join::Layout),
    Compact(&'a Step),
    NormResidual(&'a Step, runs::Residual),
    Projection(&'a Step, projection::Store),
    Bfloat(&'a Step, projection::Store),
    Head(&'a Step, heads::Transform),
    RowStarts {
        rows: usize,
        tokens: usize,
        heads: usize,
        hidden: usize,
    },
    RowIndex {
        rows: usize,
        tokens: usize,
    },
}

// Match while logical values still have distinct slots. Both the Vulkan
// replay path and portable WGPU resolve the same schedule after planning.
#[derive(Clone, Default)]
struct Schedule {
    rows: Option<runs::Schedule>,
    gathers: Vec<usize>,
    transforms: Vec<(usize, heads::Transform)>,
    stores: Vec<(usize, projection::Store)>,
    joins: Vec<(usize, join::Layout)>,
    bands: Vec<usize>,
    winograd: Vec<usize>,
    bfloat: Vec<usize>,
}

impl Schedule {
    #[cfg(test)]
    fn build(p: &mut Plan) -> Self {
        Self::build_with(p, &bfloat::Resident::default())
    }

    fn build_with(p: &mut Plan, resident: &bfloat::Resident) -> Self {
        let mut transforms = heads::fuse(p);
        if let Some(mut rows) = runs::schedule(p) {
            rows.pack(p, &mut transforms);
            return Self {
                rows: Some(rows),
                transforms,
                ..Self::default()
            };
        }
        let mut stores = projection::fuse_with(p, &mut transforms, resident);
        // Consume private copies last. Their sources now remain live until
        // the convolution reads them, even across intervening operations.
        let joins = join::fuse(p, &mut transforms, &mut stores);
        Self {
            transforms,
            stores,
            joins,
            ..Self::default()
        }
    }

    fn lower<'a>(self, steps: &'a [Step], slots: &mut Vec<Slot>) -> Vec<Command<'a>> {
        let mut commands = runs::lower(steps, slots, self.rows, self.transforms);
        for (i, store) in self.stores {
            commands[i].kernel = Kernel::Projection(&steps[i], store);
        }
        for (i, parts) in self.joins {
            let Op::Conv(c) = &steps[i].op else {
                unreachable!()
            };
            commands[i].kernel = Kernel::Joined(c, parts);
        }
        bind_packed(&mut commands, self.bands, |c| band::bind(c, slots));
        bind_packed(&mut commands, self.bfloat, bfloat::bind);
        bind_packed(&mut commands, self.winograd, winograd::bind);
        if !self.gathers.is_empty() {
            // Share one error word across all computed lookups in this run.
            let flag = slots.len();
            slots.push(Slot {
                size: 1,
                initial: None,
            });
            bind_packed(&mut commands, self.gathers, |c| {
                let Kernel::Standard(s) = c.kernel else {
                    unreachable!()
                };
                c.src.to_mut().push(flag);
                c.kernel = Kernel::CheckedGather(s, s.op.gather_width().unwrap());
            });
        }
        preserve_padding(&mut commands, slots);
        commands
    }
}

fn gather_flag(commands: &[Command<'_>]) -> Option<usize> {
    commands.iter().find_map(|c| match c.kernel {
        Kernel::CheckedGather(..) => Some(c.src[2]),
        _ => None,
    })
}

fn check_gathers(bytes: &[u8]) -> Result<()> {
    ensure!(bytes.ends_with(&[0; 4]), "gather index out of bounds");
    Ok(())
}

// The portable allocator renumbers slots. Track original step indices
// through lowering, skipping the two synthetic row-index commands.
fn bind_packed(
    commands: &mut [Command<'_>],
    selected: Vec<usize>,
    bind: impl Fn(&mut Command<'_>),
) {
    if selected.is_empty() {
        return;
    }
    let mut indices = selected.into_iter().peekable();
    let steps = commands
        .iter_mut()
        .filter(|c| !matches!(c.kernel, Kernel::RowStarts { .. } | Kernel::RowIndex { .. }));
    for (i, c) in steps.enumerate() {
        if indices.peek() != Some(&i) {
            continue;
        }
        bind(c);
        indices.next();
    }
    assert!(indices.next().is_none());
}

// Adding a zero product can also change the sign of a negative-zero bias.
fn signed_zero_bias(slot: &Slot) -> bool {
    slot.initial
        .as_deref()
        .is_none_or(|b| b.iter().any(|v| v.to_bits() == (-0.0f32).to_bits()))
}

// The tiled kernels fill missing pixels with zero. Multiplying that
// zero by a nonfinite coefficient would turn a skipped tap into NaN.
// Select the tap-skipping shader once, before any weights are uploaded.
fn preserve_padding(commands: &mut [Command<'_>], slots: &[Slot]) {
    for command in commands {
        let Kernel::Standard(s) = command.kernel else {
            continue;
        };
        let Op::Conv(c) = s.op else { continue };
        let [_, filter, bias] = s.src[..] else {
            continue;
        };
        if c.groups != 1
            || !(0..2).any(|axis| {
                c.pad[axis] != 0
                    || (c.output[axis + 1] - 1) * c.stride[axis] + c.kernel[axis]
                        > c.input[axis + 1]
            })
        {
            continue;
        }
        if signed_zero_bias(&slots[bias])
            || slots[filter]
                .initial
                .as_deref()
                .is_none_or(|w| w.iter().any(|v| !v.is_finite()))
        {
            command.kernel = Kernel::SkipPadding(s);
        }
    }
}

impl<'a> Command<'a> {
    fn new(step: &'a Step) -> Self {
        Self {
            kernel: Kernel::Standard(step),
            src: Cow::Borrowed(&step.src),
            dst: step.dst,
        }
    }
}

/// Native GPU backend for [crate::session::SessionBuilder::with_backend].
/// In the browser, use `WebGpuSession` instead.
pub struct Wgpu;
struct Dispatch {
    pipeline: w::ComputePipeline,
    group: w::BindGroup,
    grid: [u32; 2],
}
struct Runner {
    name: String,
    device: w::Device,
    queue: w::Queue,
    buffers: Vec<w::Buffer>,
    input: usize,
    outputs: Vec<usize>,
    gather_flag: Option<usize>,
    readback: w::Buffer,
    #[cfg(not(target_family = "wasm"))]
    upload: w::Buffer,
    #[cfg(not(target_family = "wasm"))]
    tx: SyncSender<Result<(), w::BufferAsyncError>>,
    #[cfg(not(target_family = "wasm"))]
    rx: Receiver<Result<(), w::BufferAsyncError>>,
    steps: Vec<Dispatch>,
}

// When every slot still identifies a distinct value, fold a private
// convolution's activation or a private sum's final division into its store.
fn fuse_stores(p: &mut Plan) {
    if !p.steps.iter().any(|s| {
        matches!(
            s.op,
            Op::Unary(Activation::Relu | Activation::Sigmoid)
                | Op::Reduce {
                    kind: Reduction::Sum,
                    ..
                }
        )
    }) {
        return;
    }
    let uses = p.uses();
    let mut steps = Vec::<Step>::with_capacity(p.steps.len());
    for step in std::mem::take(&mut p.steps) {
        if let Some(last) = steps.last_mut()
            && last.len == step.len
            && uses[last.dst] == 1
            && step.src.first() == Some(&last.dst)
        {
            match (&mut last.op, &step.op) {
                (Op::Conv(c), Op::Unary(kind @ (Activation::Relu | Activation::Sigmoid)))
                    if step.src.len() == 1 && matches!(c.activation, Activation::Identity) =>
                {
                    c.activation = *kind;
                    last.dst = step.dst;
                    continue;
                }
                // Match the parallel reduction in shader::reduction. Its
                // mean divides after exactly the same tree of additions.
                (
                    Op::Reduce { kind, width, .. },
                    Op::Binary {
                        kind: Binary::Div,
                        shape,
                        a,
                        b,
                    },
                ) if matches!(kind, Reduction::Sum)
                    && *width >= 256
                    && last.len <= 65_535
                    && step.src.len() == 2
                    && p.slots[step.src[1]].initial.as_deref() == Some(&[*width as f32])
                    && crate::backend::attention::contiguous(shape, a, 1)
                    && b.len() == shape.len()
                    && b.iter().all(|&s| s == 0) =>
                {
                    *kind = Reduction::Mean;
                    last.dst = step.dst;
                    continue;
                }
                _ => {}
            }
        }
        steps.push(step);
    }
    p.steps = steps;
}

// Free obsolete weight layouts before preparing a device or deferring a branch.
fn release_unused(plan: &mut Plan) -> Vec<usize> {
    let uses = plan.uses();
    for (slot, &count) in plan.slots.iter_mut().zip(&uses) {
        if count == 0 {
            slot.initial = None;
        }
    }
    uses
}

#[cfg(not(target_family = "wasm"))]
impl Backend for Wgpu {
    fn batch_factory(&self) -> Option<BatchFactory> {
        Some(Box::new(|| crate::Session::builder().with_backend(Wgpu)))
    }

    fn image_workspace(&self) -> u64 {
        w::Limits::default().max_storage_buffer_binding_size
    }

    fn dynamic_device(&self) -> Result<DynamicDevice> {
        Ok(DynamicDevice::Gpu(DynamicContext(Self::open()?)))
    }

    fn prepare(&self) -> Option<Box<dyn Backend>> {
        opening::start()
    }

    fn prepare_batch(&self, state: &BatchState) -> Option<Box<dyn Backend>> {
        if state.gpu.is_some() {
            None
        } else {
            self.prepare()
        }
    }

    fn compile_batch(
        &self,
        plan: ImportedPlan,
        weights: &mut crate::backend::BatchWeights<'_>,
    ) -> Result<Box<dyn Executable>> {
        Self::import_batch(plan, Self::open, Some(weights))
    }

    fn compile(&self, p: &Plan) -> Result<Box<dyn Executable>> {
        Self::direct(p, Self::open)
    }

    fn compile_imported(&self, plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        Self::imported(plan, Self::open)
    }
}

// The browser owns its device on the JavaScript thread and awaits results.
// Only a native runner can implement the synchronous, Send executable API.
#[cfg(target_family = "wasm")]
type Compiled = Box<Runner>;
#[cfg(not(target_family = "wasm"))]
type Compiled = Box<dyn Executable>;

pub(crate) type DeviceContext = (w::Adapter, w::Device, w::Queue);

// Vulkan replay needs exclusive access to a queue from the same device.
// Only this module can construct the context carried through Backend.
#[cfg(not(target_family = "wasm"))]
#[doc(hidden)]
pub struct DynamicContext(DeviceContext);

#[cfg(not(target_family = "wasm"))]
impl DynamicContext {
    pub(crate) fn into_parts(self) -> DeviceContext {
        self.0
    }
}

impl Wgpu {
    #[cfg(not(target_family = "wasm"))]
    fn direct(
        p: &Plan,
        open: impl FnOnce() -> Result<DeviceContext>,
    ) -> Result<Box<dyn Executable>> {
        let (io, lookups) = p.direct_io()?;
        let (adapter, device, queue) = open()?;
        let mut commands: Vec<_> = p.steps.iter().map(Command::new).collect();
        for (i, width) in lookups {
            commands[i].src.to_mut().push(p.slots.len());
            commands[i].kernel = Kernel::CheckedGather(&p.steps[i], width);
        }
        preserve_padding(&mut commands, &p.slots);
        Ok(io.wrap(Self::portable(
            p,
            &commands,
            adapter,
            device,
            queue,
            &Default::default(),
        )?))
    }

    #[cfg(not(target_family = "wasm"))]
    fn imported(
        plan: ImportedPlan,
        open: impl FnOnce() -> Result<DeviceContext>,
    ) -> Result<Compiled> {
        Self::import_batch(plan, open, None)
    }

    fn import_batch(
        mut plan: ImportedPlan,
        open: impl FnOnce() -> Result<DeviceContext>,
        weights: Option<&mut crate::backend::BatchWeights<'_>>,
    ) -> Result<Compiled> {
        rotary::fuse(&mut plan.0);
        crate::backend::attention::fuse(&mut plan.0);
        crate::backend::attention::fuse_transposed(&mut plan.0);
        fuse_stores(&mut plan.0);
        gate::fuse(&mut plan.0);
        crate::backend::post::fuse(&mut plan.0);
        // A stored BF16 projection must also keep its original fusion choices.
        let resident = weights::bfloat_matrices(weights.as_deref());
        let mut schedule = Schedule::build_with(&mut plan.0, &resident);
        schedule.gathers = plan.computed_gathers();
        let uses = release_unused(&mut plan.0);
        let (transformed, always_plain) = winograd::prepare(&plan.0, &uses);
        schedule.winograd = transformed;
        schedule.bands = band::pack(&mut plan.0, &uses);
        schedule.bfloat = bfloat::pack_with(&mut plan.0, &uses, &schedule.stores, &resident);
        let context = match weights.as_ref().and_then(|w| w.previous.gpu.as_ref()) {
            Some(previous) => previous.context.clone(),
            None => open()?,
        };
        let mut shared = weights::Bindings::prepare(
            &mut plan.0,
            &mut schedule,
            &always_plain,
            weights.as_deref(),
            &context,
        )?;
        // Never allow an unresolved marker to alias activation storage.
        shared.check(&plan.0)?;
        let runner = Self::finish(plan, schedule, context.clone(), &mut shared)?;
        if let Some(weights) = weights {
            shared.retain(weights, context);
        }
        Ok(runner)
    }

    fn finish(
        mut plan: ImportedPlan,
        schedule: Schedule,
        (adapter, device, queue): DeviceContext,
        shared: &mut weights::Bindings,
    ) -> Result<Compiled> {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let info = adapter.get_info();
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if info.backend == w::Backend::Vulkan {
            // Keep distinct values until Vulkan assigns aligned subranges.
            // Portable WGPU needs a separate buffer for each live binding.
            let count = plan.0.slots.len();
            let steps = std::mem::take(&mut plan.0.steps);
            let commands = schedule.clone().lower(&steps, &mut plan.0.slots);
            if let Some(exec) =
                replay::compile(&mut plan.0, &commands, &device, &queue, &info.name, shared)?
            {
                return Ok(exec);
            }
            plan.0.slots.truncate(count);
            plan.0.steps = steps;
        }
        winograd::finish(&mut plan.0, &schedule.winograd)?;
        shared.remap(&plan.0);
        let mut plan = plan.finish()?;
        let steps = std::mem::take(&mut plan.steps);
        let commands = schedule.lower(&steps, &mut plan.slots);
        Self::portable(&plan, &commands, adapter, device, queue, shared)
    }

    #[cfg(not(target_family = "wasm"))]
    fn open() -> Result<DeviceContext> {
        let desc = w::InstanceDescriptor::new_without_display_handle_from_env();
        // On Windows probing DX12 as well can dominate small model startup.
        // Respect explicit backend selection and retain high-performance
        // adapter selection if Vulkan exposes only integrated/software GPUs.
        #[cfg(target_os = "windows")]
        if std::env::var_os("WGPU_BACKEND").is_none() {
            let mut first = w::InstanceDescriptor::new_without_display_handle_from_env();
            first.backends = w::Backends::VULKAN;
            if let Ok(result) = Self::request(first, true) {
                return Ok(result);
            }
        }
        Self::request(desc, false)
    }

    #[cfg(not(target_family = "wasm"))]
    fn request(
        desc: w::InstanceDescriptor,
        discrete: bool,
    ) -> Result<(w::Adapter, w::Device, w::Queue)> {
        let instance = w::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
            power_preference: w::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .context("requesting a WGPU adapter")?;
        ensure!(
            !discrete || adapter.get_info().device_type == w::DeviceType::DiscreteGpu,
            "no discrete Vulkan adapter"
        );
        let mut required_limits = w::Limits::default();
        let available = adapter.limits();
        required_limits.max_storage_buffer_binding_size = available.max_storage_buffer_binding_size;
        required_limits.max_buffer_size = available.max_buffer_size;
        if available.max_compute_workgroup_storage_size >= shader::LARGE_TILE_BYTES {
            required_limits.max_compute_workgroup_storage_size = shader::LARGE_TILE_BYTES;
        }
        // Open once, including optional shape arithmetic when supported.
        let mut required_features = w::Features::empty();
        if crate::dynamic::gpu::supports_native(adapter.features(), available.max_immediate_size) {
            required_features = crate::dynamic::gpu::FEATURES;
            required_limits.max_immediate_size = crate::dynamic::gpu::IMMEDIATE_SIZE;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&w::DeviceDescriptor {
            required_features,
            required_limits,
            // Vulkan replay packs almost everything into one arena. Large
            // reservations for the few small buffers just pin unused VRAM.
            memory_hints: if adapter.get_info().backend == w::Backend::Vulkan {
                w::MemoryHints::Manual {
                    suballocated_device_memory_block_size: (4 << 20)..(8 << 20),
                }
            } else {
                w::MemoryHints::MemoryUsage
            },
            ..Default::default()
        }))?;
        Ok((adapter, device, queue))
    }

    fn portable(
        p: &Plan,
        commands: &[Command<'_>],
        adapter: w::Adapter,
        device: w::Device,
        queue: w::Queue,
        shared: &weights::Bindings,
    ) -> Result<Compiled> {
        let limits = device.limits();
        #[cfg(not(target_family = "wasm"))]
        let scope = ErrorScopes::new(&device);
        let mut buffers = Vec::new();
        let gather_flag = gather_flag(commands);
        // Borrowed direct plans cannot append the status slot at lowering.
        let extra = (gather_flag == Some(p.slots.len())).then_some(Slot {
            size: 1,
            initial: None,
        });
        for (id, slot) in p.slots.iter().chain(&extra).enumerate() {
            let size = slot.size as u64 * 4;
            ensure!(
                size <= limits.max_storage_buffer_binding_size,
                "tensor too large for storage binding"
            );
            let usage =
                w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC | w::BufferUsages::COPY_DST;
            buffers.push(if let Some(region) = shared.get(id) {
                ensure!(region.bytes == size, "invalid shared binding");
                region.buffer.clone()
            } else if let Some(data) = &slot.initial {
                initialized(&device, usage, bytemuck::cast_slice(data))?
            } else {
                device.create_buffer(&w::BufferDescriptor {
                    label: None,
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            });
        }
        let bytes = |shape: &[usize]| shape.iter().product::<usize>() as u64 * 4;
        let size = p
            .output_shapes
            .iter()
            .map(|shape| bytes(shape))
            .sum::<u64>()
            + 4 * u64::from(gather_flag.is_some());
        ensure!(
            size <= limits.max_buffer_size,
            "readback exceeds device limits"
        );
        let readback = device.create_buffer(&w::BufferDescriptor {
            label: None,
            size,
            usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        #[cfg(not(target_family = "wasm"))]
        let upload = device.create_buffer(&w::BufferDescriptor {
            label: None,
            size: bytes(&p.input_shape),
            usage: w::BufferUsages::MAP_WRITE | w::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        #[cfg(not(target_family = "wasm"))]
        let (tx, rx) = sync_channel(2);
        let mut steps = Vec::new();
        let mut cache = HashMap::new();
        for s in commands {
            let (source, grid) = s.kernel.program_for(shader::Target {
                widths: &[],
                workgroup_bytes: limits.max_compute_workgroup_storage_size,
            });
            ensure!(
                grid.iter()
                    .all(|&d| d > 0 && d <= limits.max_compute_workgroups_per_dimension),
                "dispatch exceeds WGPU limit"
            );
            let pipeline = if let Some(cached) = cache.get(&source) {
                w::ComputePipeline::clone(cached)
            } else {
                let module = device.create_shader_module(w::ShaderModuleDescriptor {
                    label: None,
                    source: w::ShaderSource::Wgsl(source.text.as_str().into()),
                });
                let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: w::PipelineCompilationOptions {
                        zero_initialize_workgroup_memory: source.clear_workgroup,
                        ..Default::default()
                    },
                    cache: None,
                });
                cache.insert(source, pipeline.clone());
                pipeline
            };
            let entries: Vec<_> = s
                .src
                .iter()
                .chain([&s.dst])
                .enumerate()
                .map(|(i, &id)| w::BindGroupEntry {
                    binding: i as u32,
                    resource: shared
                        .get(id)
                        .map_or_else(|| buffers[id].as_entire_binding(), weights::Region::binding),
                })
                .collect();
            let group = device.create_bind_group(&w::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            steps.push(Dispatch {
                pipeline,
                group,
                grid,
            });
        }
        #[cfg(not(target_family = "wasm"))]
        scope.check()?;
        let info = adapter.get_info();
        Ok(Box::new(Runner {
            name: format!("{} ({:?})", info.name, info.backend),
            device,
            queue,
            buffers,
            input: p.input,
            outputs: p.outputs.clone(),
            gather_flag,
            readback,
            #[cfg(not(target_family = "wasm"))]
            upload,
            #[cfg(not(target_family = "wasm"))]
            tx,
            #[cfg(not(target_family = "wasm"))]
            rx,
            steps,
        }))
    }
}

impl Runner {
    // Each submission writes one complete result, or one sample of a
    // sequential batch. The caller handles device-specific synchronization.
    #[inline]
    fn submit(
        &self,
        mut encoder: w::CommandEncoder,
        lengths: impl Iterator<Item = usize>,
    ) -> w::BufferSlice<'_> {
        if let Some(id) = self.gather_flag {
            encoder.clear_buffer(&self.buffers[id], 0, None);
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for step in &self.steps {
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.group, &[]);
                pass.dispatch_workgroups(step.grid[0], step.grid[1], 1);
            }
        }
        let mut offset = 0;
        for (&id, len) in self
            .outputs
            .iter()
            .zip(lengths)
            .chain(self.gather_flag.as_ref().map(|i| (i, 1)))
        {
            if len == 0 {
                continue;
            }
            let size = len as u64 * 4;
            encoder.copy_buffer_to_buffer(&self.buffers[id], 0, &self.readback, offset, size);
            offset += size;
        }
        #[cfg(test)]
        assert_eq!(offset, self.readback.size());
        self.queue.submit([encoder.finish()]);
        self.readback.slice(..offset)
    }
}

// An empty mapping need not be aligned for f32. Copy into the typed
// destinations as bytes, including when a batch is split across submissions.
fn read_outputs(
    mut bytes: &[u8],
    outputs: &mut [Tensor],
    sample: usize,
    repeats: usize,
) -> Result<()> {
    for out in outputs {
        let n = out.data.len() / repeats;
        let dst = bytemuck::cast_slice_mut(&mut out.data[sample * n..(sample + 1) * n]);
        let (data, rest) = bytes.split_at(dst.len());
        dst.copy_from_slice(data);
        bytes = rest;
    }
    if !bytes.is_empty() {
        check_gathers(bytes)?;
    }
    Ok(())
}

// Pack straight into mapped staging storage. Integer IDs and checks
// already occupy their own ranges, so no intermediate tensor is needed.
#[cfg(not(target_family = "wasm"))]
fn upload(data: &[f32], feeds: &[(usize, &[f32])], mut write: impl FnMut(usize, &[u8])) {
    let mut pos = 0;
    for &(offset, values) in feeds {
        if pos < offset {
            write(pos * 4, bytemuck::cast_slice(&data[pos..offset]));
        }
        pos = offset + values.len();
        write(offset * 4, bytemuck::cast_slice(values));
    }
    if pos < data.len() {
        write(pos * 4, bytemuck::cast_slice(&data[pos..]));
    }
}

#[cfg(not(target_family = "wasm"))]
impl Executable for Runner {
    fn device_name(&self) -> &str {
        &self.name
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        self.run_feeds(input, &[], outputs).map(|_| ())
    }
    fn borrows_feeds(&self) -> bool {
        true
    }
    fn run_feeds<'a>(
        &'a mut self,
        input: &[f32],
        feeds: &[(usize, &[f32])],
        outputs: &'a mut [Tensor],
    ) -> Result<&'a [Tensor]> {
        let bytes = std::mem::size_of_val(input) as u64;
        {
            let mut view = self.upload.slice(..bytes).get_mapped_range_mut()?;
            upload(input, feeds, |offset, src| {
                view.slice(offset..offset + src.len()).copy_from_slice(src);
            });
        }
        self.upload.unmap();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.upload, 0, &self.buffers[self.input], 0, bytes);
        let slice = self.submit(encoder, outputs.iter().map(|o| o.data.len()));
        let tx = self.tx.clone();
        slice.map_async(w::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let tx = self.tx.clone();
        self.upload
            .slice(..)
            .map_async(w::MapMode::Write, move |r| {
                let _ = tx.send(r);
            });
        self.device.poll(w::PollType::wait_indefinitely())?;
        let first = self.rx.recv()?;
        let second = self.rx.recv()?;
        first?;
        second?;
        let result = read_outputs(&slice.get_mapped_range()?, outputs, 0, 1);
        self.readback.unmap();
        result?;
        Ok(outputs)
    }
}
