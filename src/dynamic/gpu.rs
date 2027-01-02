//! The GPU computes shapes, allocates intermediates and selects dispatch
//! sizes. Only the input and declared outputs cross the device boundary.
use super::encoding::{Command, Encoding, OPS};
use super::*;
use crate::gpu::{ErrorScopes, initialized};
#[cfg(not(target_family = "wasm"))]
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use wgpu::{self as w, BufferUsages as Usage};

#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

pub(crate) const FEATURES: w::Features = w::Features::SHADER_INT64
    .union(w::Features::SHADER_F64)
    .union(w::Features::IMMEDIATES);
pub(crate) const IMMEDIATE_SIZE: u32 = size_of::<[u32; 4]>() as u32;

#[cfg(not(target_family = "wasm"))]
pub(crate) fn supports_native(features: w::Features, max_immediate_size: u32) -> bool {
    features.contains(FEATURES) && max_immediate_size >= IMMEDIATE_SIZE
}

#[derive(Debug, PartialEq, Eq)]
enum ShaderPath {
    Native64,
    Portable,
    Software(String),
}

impl ShaderPath {
    fn select(
        backend: w::Backend,
        device_type: w::DeviceType,
        native_supported: impl FnOnce() -> bool,
        dispatch: impl FnOnce() -> String,
    ) -> Option<Self> {
        match backend {
            w::Backend::Vulkan => native_supported().then_some(Self::Native64),
            w::Backend::Dx12 | w::Backend::BrowserWebGpu if device_type == w::DeviceType::Cpu => {
                Some(Self::Software(dispatch()))
            }
            w::Backend::Metal | w::Backend::Dx12 | w::Backend::BrowserWebGpu => {
                Some(Self::Portable)
            }
            w::Backend::Noop | w::Backend::Gl => None,
        }
    }

    fn native(&self) -> bool {
        match self {
            Self::Native64 => true,
            Self::Portable | Self::Software(_) => false,
        }
    }
}

pub(crate) struct Gpu {
    plan: Schedule,
    encoder: Encoder,
}

enum Encoder {
    Portable(Box<Portable>),
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    Replay(crate::gpu::DynamicReplay),
}

pub(crate) struct Schedule {
    pub(crate) device: w::Device,
    pub(crate) queue: w::Queue,
    pub(crate) buffers: [w::Buffer; 5],
    pub(crate) permanent: u64,
    commands: Vec<Command>,
    publish: [u32; 4],
    ports: Vec<Port>,
}

// Desktop remaps its upload and readback buffers together. Browsers write
// directly to the queue and wait for readback through JavaScript.
#[cfg(not(target_family = "wasm"))]
struct Staging {
    upload: w::Buffer,
    tx: SyncSender<Result<(), w::BufferAsyncError>>,
    rx: Receiver<Result<(), w::BufferAsyncError>>,
}

struct Portable {
    name: String,
    #[cfg(not(target_family = "wasm"))]
    staging: Staging,
    readback: w::Buffer,
    params: Option<Parameters>,
    group: w::BindGroup,
    grid: w::BindGroup,
    pipelines: HashMap<&'static str, w::ComputePipeline>,
}

pub(crate) struct Dispatch {
    pub(crate) kernel: &'static str,
    pub(crate) args: [u32; 4],
    pub(crate) direct: Option<u32>,
}

impl Dispatch {
    pub(crate) fn clear(&self) -> bool {
        !matches!(self.kernel, "tiled" | "convolve" | "normalize" | "spectrum")
    }
}

impl Schedule {
    pub(crate) fn dispatches(&self, publish_only: bool) -> impl Iterator<Item = Dispatch> {
        let commands = if publish_only {
            &[][..]
        } else {
            &self.commands[..]
        };
        commands
            .iter()
            .flat_map(|c| {
                let prepare = Dispatch {
                    kernel: match c.kernel {
                        "recur" | "convolve" | "spectrum" | "resize" => "prepare_signal",
                        _ => "prepare",
                    },
                    args: c.args,
                    direct: Some(1),
                };
                std::iter::once(prepare).chain(c.stages.clone().map(move |stage| {
                    let mut args = c.args;
                    args[2] = stage;
                    Dispatch {
                        kernel: c.kernel,
                        args,
                        direct: (c.kernel == "iterate").then_some(1),
                    }
                }))
            })
            .chain(std::iter::once(Dispatch {
                kernel: "publish",
                args: self.publish,
                direct: Some(self.buffers[4].size().div_ceil(4096).min(65535) as u32),
            }))
    }
}

// Constant opcodes let software renderers eliminate unrelated branches and
// avoid a Gather miscompile on WARP. Include the body of each Loop too.
// The encoder rejects nested loops.
fn software_dispatch(program: &Program) -> String {
    let used: std::collections::HashSet<_> = program
        .steps
        .iter()
        .flat_map(|step| std::iter::once(step).chain(step.body.iter().flat_map(|body| &body.steps)))
        .map(encoding::operator)
        .collect();
    dispatch_cases(&used)
}

fn dispatch_cases(used: &std::collections::HashSet<&str>) -> String {
    let mut prepare = String::from("fn prepare_op(op: u32) { state.tasks = 0u; switch op {\n");
    let mut eval = String::from("fn evaluate(op: u32, i: u32) { switch op {\n");
    let mut family = "index";
    // Generate only from known operator names, in the same order as dispatch.wgsl.
    for &op in OPS {
        if used.contains(op) {
            prepare.push_str(&format!("case OP_{op}: {{ prepare_{family}(OP_{op}); }}\n"));
            eval.push_str(&format!("case OP_{op}: {{ eval_{family}(OP_{op},i); }}\n"));
        }
        if op == "TopK" {
            family = "math";
        }
        if op == "Softmax" {
            family = "ops";
        }
    }
    prepare.push_str("default: { fail(); } } }\n");
    eval.push_str("default: { fail(); } } }\n");
    prepare + &eval
}

fn shader(path: &ShaderPath) -> String {
    let dispatch = match path {
        ShaderPath::Native64 | ShaderPath::Portable => include_str!("gpu/dispatch.wgsl"),
        ShaderPath::Software(cases) => cases.as_str(),
    };
    let software = matches!(path, ShaderPath::Software(_));
    let mut s = String::new();
    for (i, op) in OPS.iter().enumerate() {
        s.push_str(&format!("const OP_{op} = {i}u;\n"));
    }
    if !path.native() {
        s.push_str(include_str!("gpu/soft_int.wgsl"));
        s.push_str(include_str!("gpu/soft_float.wgsl"));
    }
    if software {
        s.push_str(include_str!("gpu/software.wgsl"));
    }
    for module in [
        include_str!("gpu/common.wgsl"),
        include_str!("gpu/ops.wgsl"),
        include_str!("gpu/math.wgsl"),
        include_str!("gpu/lstm.wgsl"),
        include_str!("gpu/stft.wgsl"),
        include_str!("gpu/index.wgsl"),
        include_str!("gpu/run.wgsl"),
    ] {
        // Keep Vulkan's original expressions intact. Wrapping even native
        // operators in helper functions can defeat the driver's shader cache.
        // The arithmetic alternatives do not nest. The dispatch table is
        // separate so software renderers can specialize it for the graph.
        let mut emit = true;
        for line in module.split_inclusive('\n') {
            match line.trim_end() {
                "#dispatch" => s.push_str(dispatch),
                "#if NATIVE_64" => emit = path.native(),
                "#if PORTABLE" => emit = !path.native(),
                "#if BROWSER" => emit = cfg!(target_family = "wasm"),
                "#if SOFTWARE" => emit = software,
                "#else" => emit = !emit,
                "#endif" => emit = true,
                _ if emit => s.push_str(line),
                _ => {}
            }
        }
        s.push('\n');
    }
    s
}

pub(super) fn compile(
    (adapter, device, queue): crate::gpu::DeviceContext,
    program: Program,
    values: Vec<Value>,
    inputs: &[Outlet],
    ports: Vec<Port>,
) -> Result<Box<Gpu>> {
    let info = adapter.get_info();
    let Some(path) = ShaderPath::select(
        info.backend,
        info.device_type,
        // Wgpu::request enables these features together with IMMEDIATE_SIZE.
        || device.features().contains(FEATURES),
        || software_dispatch(&program),
    ) else {
        bail!(
            "Data-dependent shapes require Metal, Direct3D 12 or Vulkan with 64-bit shaders and 16 bytes of immediate data. Got {:?} on {}.",
            info.backend,
            info.name
        );
    };
    // Exercise the same shader and dispatch path on software Vulkan in CI.
    #[cfg(test)]
    let path = if path.native() && std::env::var_os("STEELIX_TEST_PORTABLE_SHADERS").is_some() {
        ShaderPath::Portable
    } else {
        path
    };
    let mut encoded = encoding::encode("WGPU", program, &values, inputs)?;
    let heap = encoded.heap;
    #[cfg(not(target_family = "wasm"))]
    let weight_words = encoded.weight_words;
    let limits = adapter.limits();
    let limit = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    let permanent = heap as u64 * 4;
    // Large parameter matrices do not imply equally large activations.
    // Grow on demand instead of reserving another copy of all weights.
    let workspace = permanent.next_power_of_two().clamp(64 << 10, 128 << 20);
    let bytes = (permanent + workspace).min(limit & !15);
    ensure!(
        bytes >= heap as u64 * 4 + 16,
        "graph exceeds WGPU storage limit"
    );
    let arena = buffer(
        &device,
        Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        bytes,
    )?;
    let constants = encoded.constants(values)?;
    #[cfg(not(target_family = "wasm"))]
    let scope = ErrorScopes::new(&device);
    #[cfg(not(target_family = "wasm"))]
    crate::gpu::upload::weights(
        &device,
        &queue,
        &arena,
        weight_words as u64 * 4,
        constants,
        encoding::unpack,
    )?;
    #[cfg(target_family = "wasm")]
    {
        let mut flags = Vec::new();
        for (offset, data) in constants {
            queue.write_buffer(&arena, offset, encoding::unpack(&data, &mut flags)?);
        }
    }
    let Encoding {
        commands,
        publish,
        state,
        code,
        input_len,
        ..
    } = encoded;
    let state = initialized(&device, Usage::STORAGE, bytemuck::cast_slice(&state))?;
    let code = initialized(&device, Usage::STORAGE, bytemuck::cast_slice(&code))?;
    #[cfg(not(target_family = "wasm"))]
    scope.check()?;
    let indirect = buffer(
        &device,
        Usage::STORAGE | Usage::INDIRECT | Usage::COPY_SRC | Usage::COPY_DST,
        17 * 12,
    )?;
    let tmp = buffer(
        &device,
        Usage::STORAGE | Usage::COPY_DST,
        if commands.iter().any(|c| c.kernel == "sort_index") {
            (input_len as u64 * 16).max(1 << 20).min(limit)
        } else {
            4
        },
    )?;
    let plan = Schedule {
        device,
        queue,
        buffers: [arena, state, code, tmp, indirect],
        permanent,
        commands,
        publish,
        ports,
    };
    let encoder = Encoder::new(&plan, info, input_len * 4, &path)?;
    Ok(Box::new(Gpu { plan, encoder }))
}

// Devices without immediate data use one reusable, aligned uniform buffer.
struct Parameters {
    buffer: w::Buffer,
    stride: u32,
}

impl Parameters {
    fn new(plan: &Schedule) -> Result<Self> {
        let device = &plan.device;
        let stride = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let bytes = u64::from(stride) * plan.dispatches(false).count() as u64;
        ensure!(
            bytes <= device.limits().max_buffer_size.min(u32::MAX.into()),
            "too many GPU commands"
        );
        let mut records = vec![0u8; bytes as usize];
        for (dst, d) in records
            .chunks_exact_mut(stride as usize)
            .zip(plan.dispatches(false))
        {
            dst[..16].copy_from_slice(bytemuck::bytes_of(&d.args));
        }
        Ok(Self {
            buffer: initialized(device, Usage::UNIFORM, &records)?,
            stride,
        })
    }

    fn offset(&self, index: usize, publish_only: bool) -> u32 {
        if publish_only {
            self.buffer.size() as u32 - self.stride
        } else {
            index as u32 * self.stride
        }
    }
}

impl Encoder {
    fn new(
        plan: &Schedule,
        info: w::AdapterInfo,
        input_bytes: usize,
        path: &ShaderPath,
    ) -> Result<Self> {
        debug_assert!(input_bytes as u64 <= plan.permanent);
        let source = shader(path);
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if path.native()
            && let Some(replay) =
                crate::gpu::DynamicReplay::new(plan, &source, &info.name, input_bytes)?
        {
            return Ok(Self::Replay(replay));
        }
        let device = &plan.device;
        #[cfg(not(target_family = "wasm"))]
        let scope = ErrorScopes::new(device);
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: None,
            source: w::ShaderSource::Wgsl(source.into()),
        });
        let params = (!path.native())
            .then(|| Parameters::new(plan))
            .transpose()?;
        let (layout, group) = bind(device, &plan.buffers[..4], params.as_ref());
        let (indirect_layout, grid) = bind(device, &plan.buffers[4..], None);
        let mut pipelines = HashMap::new();
        for dispatch in plan.dispatches(false) {
            let key = dispatch.kernel;
            if pipelines.contains_key(key) {
                continue;
            }
            let layouts = [Some(&layout), Some(&indirect_layout)];
            let count = if dispatch.direct.is_some() { 2 } else { 1 };
            let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &layouts[..count],
                immediate_size: if path.native() { IMMEDIATE_SIZE } else { 0 },
            });
            let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some(key),
                module: &module,
                entry_point: Some(key),
                layout: Some(&pipeline_layout),
                compilation_options: w::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: dispatch.clear(),
                    ..Default::default()
                },
                cache: None,
            });
            pipelines.insert(key, pipeline);
        }
        #[cfg(not(target_family = "wasm"))]
        let staging = {
            let upload = device.create_buffer(&w::BufferDescriptor {
                label: None,
                usage: Usage::MAP_WRITE | Usage::COPY_SRC,
                size: input_bytes as u64,
                mapped_at_creation: true,
            });
            if let Err(error) = scope.check() {
                if info.backend == w::Backend::Dx12 && error.to_string().contains("FXC") {
                    return Err(error.context(
                        "FXC cannot compile data-dependent shapes. Put dxcompiler.dll beside the executable or on PATH and set WGPU_DX12_COMPILER=dxc.",
                    ));
                }
                return Err(error);
            }
            let (tx, rx) = sync_channel(2);
            Staging { upload, tx, rx }
        };
        Ok(Self::Portable(Box::new(Portable {
            name: format!("{} ({:?})", info.name, info.backend),
            #[cfg(not(target_family = "wasm"))]
            staging,
            readback: buffer(
                device,
                Usage::COPY_DST | Usage::MAP_READ,
                plan.buffers[4].size(),
            )?,
            params,
            group,
            grid,
            pipelines,
        })))
    }
}

fn bind(
    device: &w::Device,
    buffers: &[w::Buffer],
    params: Option<&Parameters>,
) -> (w::BindGroupLayout, w::BindGroup) {
    let mut layout_entries = (0..buffers.len() as u32)
        .map(|binding| w::BindGroupLayoutEntry {
            binding,
            visibility: w::ShaderStages::COMPUTE,
            ty: w::BindingType::Buffer {
                ty: w::BufferBindingType::Storage {
                    read_only: binding == 2,
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect::<Vec<_>>();
    let mut entries = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| w::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    if let Some(params) = params {
        let size = w::BufferSize::new(16);
        layout_entries.push(w::BindGroupLayoutEntry {
            binding: 4,
            visibility: w::ShaderStages::COMPUTE,
            ty: w::BindingType::Buffer {
                ty: w::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: size,
            },
            count: None,
        });
        entries.push(w::BindGroupEntry {
            binding: 4,
            resource: w::BindingResource::Buffer(w::BufferBinding {
                buffer: &params.buffer,
                offset: 0,
                size,
            }),
        });
    }
    let layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: None,
        entries: &layout_entries,
    });
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &entries,
    });
    (layout, group)
}

fn buffer(device: &w::Device, usage: Usage, size: u64) -> Result<w::Buffer> {
    #[cfg(not(target_family = "wasm"))]
    let scope = ErrorScopes::new(device);
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        usage,
        size,
        mapped_at_creation: false,
    });
    #[cfg(not(target_family = "wasm"))]
    scope.check()?;
    Ok(buffer)
}

impl Schedule {
    fn status(&self, words: &[u32], outputs: &mut [Tensor]) -> Result<u32> {
        encoding::status("WGPU", &self.commands, &self.ports, words, outputs)
    }

    fn grow(&self, status: u32) -> Result<([w::Buffer; 5], bool)> {
        // Keep the current bindings usable if any allocation fails.
        let mut buffers = self.buffers.clone();
        let limits = self.device.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            & !15;
        // Keep each high-water mark. If the arena grows, copy only the
        // permanent region on-device and replay with the same input.
        if status & (1 << 31) == 0 {
            let index = if status & (1 << 30) != 0 { 0 } else { 3 };
            let old = &self.buffers[index];
            let need = u64::from(status & if index == 0 { 0x3fff_ffff } else { 0x1fff_ffff }) * 4;
            let size = if index == 0 {
                (old.size() + need.max(old.size() - self.permanent)).min(limit)
            } else {
                need.next_power_of_two().min(limit)
            };
            ensure!(
                size > old.size(),
                "dynamic tensors exceed WGPU storage limit"
            );
            let new = buffer(&self.device, old.usage(), size)?;
            if index == 0 {
                #[cfg(not(target_family = "wasm"))]
                let scope = ErrorScopes::new(&self.device);
                let mut encoder = self.device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(old, 0, &new, 0, self.permanent);
                self.queue.submit([encoder.finish()]);
                #[cfg(not(target_family = "wasm"))]
                scope.check()?;
            }
            buffers[index] = new;
            return Ok((buffers, false));
        }
        // Only repeat the output copy. The graph stays live on the GPU.
        let size = u64::from(status & 0x7fff_ffff) * 4;
        ensure!(
            size > self.buffers[4].size() && size <= limit,
            "outputs exceed WGPU storage limit"
        );
        buffers[4] = buffer(&self.device, self.buffers[4].usage(), size)?;
        Ok((buffers, true))
    }
}

impl Portable {
    #[cfg(not(target_family = "wasm"))]
    fn run(
        &mut self,
        plan: &Schedule,
        input: &[f32],
        outputs: &mut [Tensor],
        publish_only: bool,
    ) -> Result<u32> {
        let Staging { upload, tx, rx } = &self.staging;
        let mut encoder = plan.device.create_command_encoder(&Default::default());
        if !publish_only {
            upload
                .slice(..)
                .get_mapped_range_mut()?
                .copy_from_slice(bytemuck::cast_slice(input));
            upload.unmap();
            encoder.copy_buffer_to_buffer(upload, 0, &plan.buffers[0], 0, upload.size());
        }
        self.submit(plan, encoder, publish_only);
        let slice = self.readback.slice(..);
        let notify = || {
            let tx = tx.clone();
            move |r| {
                let _ = tx.send(r);
            }
        };
        slice.map_async(w::MapMode::Read, notify());
        if !publish_only {
            upload.slice(..).map_async(w::MapMode::Write, notify());
        }
        plan.device.poll(w::PollType::wait_indefinitely())?;
        let first = rx.recv()?;
        if !publish_only {
            rx.recv()??;
        }
        first?;
        let view = slice.get_mapped_range()?;
        let words: &[u32] = bytemuck::cast_slice(&view);
        let status = plan.status(words, outputs);
        drop(view);
        self.readback.unmap();
        status
    }

    fn submit(&self, plan: &Schedule, mut encoder: w::CommandEncoder, publish_only: bool) {
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if self.params.is_none() {
                pass.set_bind_group(0, &self.group, &[]);
            }
            let mut previous = "";
            for (index, d) in plan.dispatches(publish_only).enumerate() {
                if d.kernel != previous {
                    pass.set_pipeline(&self.pipelines[d.kernel]);
                    pass.set_bind_group(1, d.direct.map(|_| &self.grid), &[]);
                    previous = d.kernel;
                }
                if let Some(params) = &self.params {
                    pass.set_bind_group(0, &self.group, &[params.offset(index, publish_only)]);
                } else {
                    pass.set_immediates(0, bytemuck::bytes_of(&d.args));
                }
                if let Some(n) = d.direct {
                    pass.dispatch_workgroups(n, 1, 1);
                } else {
                    pass.dispatch_workgroups_indirect(&plan.buffers[4], u64::from(d.args[2]) * 12);
                }
            }
        }
        encoder.copy_buffer_to_buffer(&plan.buffers[4], 0, &self.readback, 0, self.readback.size());
        plan.queue.submit([encoder.finish()]);
    }

    // Keep the old bindings live until the replacement passes validation.
    fn rebind(
        &self,
        device: &w::Device,
        buffers: &[w::Buffer; 5],
        publish_only: bool,
    ) -> Result<impl FnOnce(&mut Self) + use<>> {
        let (group, readback) = if publish_only {
            let readback = buffer(device, Usage::COPY_DST | Usage::MAP_READ, buffers[4].size())?;
            (bind(device, &buffers[4..], None).1, Some(readback))
        } else {
            (bind(device, &buffers[..4], self.params.as_ref()).1, None)
        };
        Ok(move |p: &mut Self| {
            if let Some(readback) = readback {
                p.readback = readback;
                p.grid = group;
            } else {
                p.group = group;
            }
        })
    }
}

#[cfg(target_family = "wasm")]
impl Gpu {
    pub(crate) fn device_name(&self) -> &str {
        let Encoder::Portable(p) = &self.encoder;
        &p.name
    }

    pub(crate) async fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        let Encoder::Portable(p) = &mut self.encoder;
        let plan = &mut self.plan;
        let mut publish_only = false;
        loop {
            let scope = plan.device.push_error_scope(w::ErrorFilter::Validation);
            if !publish_only {
                plan.queue
                    .write_buffer(&plan.buffers[0], 0, bytemuck::cast_slice(input));
            }
            let encoder = plan.device.create_command_encoder(&Default::default());
            p.submit(plan, encoder, publish_only);
            let status = crate::gpu::readback(scope, p.readback.slice(..), |bytes| {
                plan.status(
                    bytemuck::try_cast_slice(bytes)
                        .map_err(|_| anyhow::anyhow!("unaligned WebGPU output"))?,
                    outputs,
                )
            })
            .await?;
            if status == 0 {
                return Ok(());
            }
            let scope = ErrorScopes::new(&plan.device);
            let (buffers, copy_only) = plan.grow(status)?;
            let rebind = p.rebind(&plan.device, &buffers, copy_only)?;
            scope.finish().await?;
            rebind(p);
            plan.buffers = buffers;
            publish_only = copy_only;
        }
    }
}

#[cfg(not(target_family = "wasm"))]
impl Executable for Gpu {
    fn device_name(&self) -> &str {
        match &self.encoder {
            Encoder::Portable(p) => &p.name,
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Encoder::Replay(r) => r.name(),
        }
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        let mut publish_only = false;
        loop {
            let status = match &mut self.encoder {
                Encoder::Portable(p) => p.run(&self.plan, input, outputs, publish_only)?,
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                Encoder::Replay(r) => self
                    .plan
                    .status(r.submit(&self.plan, input, publish_only)?, outputs)?,
            };
            if status == 0 {
                return Ok(());
            }
            let (buffers, copy_only) = self.plan.grow(status)?;
            publish_only = copy_only;
            match &mut self.encoder {
                Encoder::Portable(p) => {
                    let device = &self.plan.device;
                    let scope = ErrorScopes::new(device);
                    let rebind = p.rebind(device, &buffers, publish_only)?;
                    scope.check()?;
                    rebind(p);
                }
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                Encoder::Replay(r) => r.resize(&self.plan.device, buffers[4].size())?,
            }
            self.plan.buffers = buffers;
        }
    }
}
