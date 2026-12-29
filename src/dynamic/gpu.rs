//! The GPU computes shapes, allocates intermediates and selects dispatch
//! sizes. Only the input and declared outputs cross the device boundary.
use super::*;
use crate::gpu::{ErrorScopes, initialized};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use wgpu::{self as w, BufferUsages as Usage};

pub(crate) const FEATURES: w::Features = w::Features::SHADER_INT64
    .union(w::Features::SHADER_F64)
    .union(w::Features::IMMEDIATES);

// The order defines the index, math and elementwise ranges in run.wgsl.
#[rustfmt::skip]
const OPS: &[&str] = &[
    "Unique", "ScatterElements", "ScatterND", "CumSum", "NonZero", "TopK", "MatMul",
    "Gemm", "LayerNormalization", "BatchNormalization", "ReduceSum", "ReduceMin", "ReduceMax",
    "ReduceL2", "ReduceMean", "ArgMax", "Softmax", "Add", "And",
    "Cast", "Clip", "Concat", "ConstantOfShape", "Cos", "Div",
    "Equal", "Erf", "Expand", "Flatten", "Floor", "Gather",
    "GatherElements", "Greater", "GreaterOrEqual", "Identity", "LeakyRelu", "Less",
    "LessOrEqual", "Max", "Min", "Mod", "Mul", "Neg",
    "Not", "Or", "Pad", "Pow", "Range", "Relu",
    "Reshape", "Shape", "Sigmoid", "Sin", "Slice", "Split",
    "Squeeze", "Sub", "Tile", "Transpose", "Trilu", "Unsqueeze",
    "Where", "Loop", "Atan", "Exp", "Round", "Sqrt", "Tanh", "LSTM", "Conv", "ConvTranspose", "STFT", "Resize", "Snake",
];

fn attributes(step: &Step) -> Result<[u32; 19]> {
    let node = &step.node;
    let get = |key: &str, default| attr(node, key, default) as u32;
    let mut a = [0; 19];
    let op = node.op.as_str();
    if let Some(math::RowOp::Standardize(axis, epsilon)) = step.kernel.row {
        a[0] = axis as u32;
        a[5] = epsilon.to_bits();
        return Ok(a);
    }
    if let Some(c) = &step.kernel.conv {
        a[..8].copy_from_slice(&[
            c.groups as u32,
            c.kernel as u32,
            c.stride as u32,
            c.dilation as u32,
            c.pad as u32,
            c.pitch as u32,
            c.crop as u32,
            c.delta as u32,
        ]);
        return Ok(a);
    }
    if op == "LSTM" {
        a[0] = lstm::direction(node)?;
        return Ok(a);
    }
    if op == "STFT" {
        a[0] = get("onesided", 1);
        return Ok(a);
    }
    if op == "Resize" {
        a[0] = node.resize_mode(false)? as u32;
        return Ok(a);
    }
    ensure!(
        get("training_mode", 0) == 0 && get("stash_type", 1) == 1,
        "unsupported {op} attributes"
    );
    a[0] = get(
        "axis",
        match op {
            "LayerNormalization" | "Softmax" | "TopK" => -1,
            "Flatten" => 1,
            _ => 0,
        },
    );
    a[1] = get("keepdims", 1);
    a[2] = get("to", 0);
    a[3] = match reduction(node) {
        b"none" => 0,
        b"min" => 1,
        b"max" => 2,
        b"add" => 3,
        b"mul" => 4,
        _ => bail!("unsupported scatter reduction"),
    };
    a[4] = get("largest", 1);
    a[5] = float_attr(node, "epsilon", 1e-5).to_bits();
    a[6] = float_attr(node, "alpha", 0.01).to_bits();
    for (i, key) in [
        "exclusive",
        "reverse",
        "select_last_index",
        "upper",
        "allowzero",
        "noop_with_empty_axes",
        "fmod",
        "sorted",
    ]
    .iter()
    .enumerate()
    {
        a[7] |= get(key, i64::from(matches!(*key, "upper" | "sorted"))) << i;
    }
    if node.attrs.iter().any(|a| a.name == "axis") {
        a[7] |= 256;
    }
    if op == "Pad" {
        a[7] |= match node.string("mode", b"constant") {
            b"constant" => 0,
            b"reflect" => 512,
            _ => bail!("unsupported padding mode"),
        };
    }
    // Clamp Shape bounds before packing ONNX's signed 64-bit sentinels.
    a[8] = attr(node, "start", 0).clamp(-8, 8) as u32;
    a[9] = attr(node, "end", 8).clamp(-8, 8) as u32;
    if let Some(list) = node
        .attrs
        .iter()
        .find(|a| matches!(a.name.as_str(), "perm" | "axes" | "split"))
    {
        ensure!(list.ints.len() <= 8, "too many axes");
        a[10] = list.ints.len() as u32;
        for (out, &v) in a[11..].iter_mut().zip(&list.ints) {
            *out = v as u32;
        }
    }
    Ok(a)
}

struct Command {
    args: [u32; 4],
    prepare: &'static str,
    kernel: &'static str,
    stages: std::ops::Range<u32>,
}

fn encode(code: &mut Vec<u32>, step: &Step, previous: u32) -> Result<Command> {
    let op = match step.kernel.row {
        Some(math::RowOp::Standardize(..)) => "LayerNormalization",
        Some(math::RowOp::Snake) => "Snake",
        None => step.node.op.as_str(),
    };
    let id = OPS
        .iter()
        .position(|&s| s == op)
        .with_context(|| format!("unsupported WGPU operation {op}"))? as u32;
    let pc = code.len() as u32;
    let n = step.inputs.len();
    let m = step.outputs.len();
    ensure!(
        match op {
            "TopK" => m == 2,
            "Unique" => m <= 4,
            "LSTM" => m <= 3,
            "LayerNormalization" => m == 1 && (n >= 2 || step.kernel.row.is_some()),
            "Snake" => m == 1 && step.kernel.row.is_some(),
            "Loop" | "Split" => true,
            _ => m == 1,
        },
        "invalid output count for {op}"
    );
    // Opcode, arity, release count, 19 attributes, then input/output/release slots.
    code.extend([id, n as u32, m as u32, step.release.len() as u32]);
    code.extend(attributes(step)?);
    fn ids(v: &[usize]) -> impl Iterator<Item = u32> {
        v.iter().map(|&i| i as u32)
    }
    for v in [&step.inputs, &step.outputs, &step.release] {
        code.extend(ids(v));
    }
    let (kernel, stages) = match op {
        "Gemm" | "MatMul" => ("tiled", 0..1),
        "Conv" | "ConvTranspose" => ("convolve", 0..1),
        "LSTM" => ("recur", 0..1),
        "STFT" => ("spectrum", 0..1),
        "Resize" => ("resize", 0..1),
        "Softmax" | "LayerNormalization" => ("normalize", 0..1),
        "Unique" => ("sort_index", 0..17),
        "NonZero" => ("sort_index", 13..17),
        "TopK" => ("sort_index", 0..14),
        "ScatterElements" | "ScatterND" => ("sort_index", 1..4),
        "Identity" | "Shape" | "Flatten" | "Reshape" | "Unsqueeze" | "Squeeze" => ("", 0..0),
        "Loop" => {
            let body = step.body.as_ref().context("missing loop body")?;
            ensure!(!body.steps.is_empty(), "empty WGPU loop body");
            code.extend(ids(&body.inputs));
            code.extend(ids(&body.outputs));
            for s in &body.steps {
                ensure!(
                    !matches!(
                        s.node.op.as_str(),
                        "Loop"
                            | "Conv"
                            | "ConvTranspose"
                            | "LSTM"
                            | "STFT"
                            | "Resize"
                            | "LayerNormalization"
                            | "Softmax"
                            | "TopK"
                            | "Unique"
                            | "NonZero"
                    ),
                    "unsupported WGPU loop operation {}",
                    s.node.op
                );
                encode(code, s, 0)?;
            }
            (
                "iterate",
                body.steps.len() as u32..body.steps.len() as u32 + 1,
            )
        }
        _ => ("compute", 0..1),
    };
    Ok(Command {
        args: [pc, id, 0, previous],
        prepare: match kernel {
            "recur" | "convolve" | "spectrum" | "resize" => "prepare_signal",
            _ => "prepare",
        },
        kernel,
        stages,
    })
}

struct Gpu {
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

struct Portable {
    name: String,
    tx: SyncSender<Result<(), w::BufferAsyncError>>,
    rx: Receiver<Result<(), w::BufferAsyncError>>,
    readback: w::Buffer,
    upload: w::Buffer,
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
                    kernel: c.prepare,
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

fn shader() -> String {
    let mut s = String::new();
    for (i, op) in OPS.iter().enumerate() {
        s.push_str(&format!("const OP_{op} = {i}u;\n"));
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
        s.push_str(module);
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
) -> Result<Box<dyn Executable>> {
    let mut commands = Vec::new();
    let mut code = Vec::new();
    let mut previous = 0;
    for step in &program.steps {
        let c = encode(&mut code, step, previous)?;
        previous = c.args[0] + 1;
        commands.push(c);
    }
    let publish = [code.len() as u32, ports.len() as u32, 0, 0];
    code.extend(program.outputs.iter().map(|&i| i as u32));
    let mut state = vec![0u32; 4 + 12 * values.len()];
    let mut input_len = 0;
    for (&slot, input) in program.inputs.iter().zip(inputs) {
        let t = &mut state[4 + 12 * slot..][..12];
        t[0] = input_len as u32;
        t[1] = size(input.shape())? as u32;
        t[2] = input.shape().len() as u32;
        t[3] = if input.is_i64() { 7 } else { 1 };
        for (d, &v) in t[4..].iter_mut().zip(input.shape()) {
            *d = v as u32;
        }
        input_len += input_words(input);
    }
    drop(program);
    let words = |v: &Value| {
        v.len()
            * if matches!(v.data, Data::I(_) | Data::D(_)) {
                2
            } else {
                1
            }
    };
    let weight_words: usize = values.iter().map(words).sum();
    let heap = (input_len + weight_words).next_multiple_of(4);
    let info = adapter.get_info();
    let limits = adapter.limits();
    ensure!(
        device.features().contains(FEATURES),
        "{:?} on {} lacks support for data-dependent shapes (64-bit integer and floating-point shaders and 16 bytes of immediate data required). Use a compatible Vulkan adapter or CPU.",
        info.backend,
        info.name
    );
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
    state[1] = heap.try_into()?;
    let mut offset = input_len;
    let constants = values
        .into_iter()
        .zip(state[4..].as_chunks_mut::<12>().0)
        .filter_map(|(v, t)| {
            t[3] = match &v.data {
                Data::Missing => return None,
                Data::F(_) => 1,
                Data::I(_) => 7,
                Data::B(_) => 9,
                Data::D(_) => 11,
            };
            t[0] = offset as u32;
            t[1] = v.len() as u32;
            t[2] = v.shape.len() as u32;
            for (d, &v) in t[4..].iter_mut().zip(&v.shape) {
                *d = v as u32;
            }
            let start = offset as u64 * 4;
            offset += words(&v);
            Some((start, v.data))
        });
    let scope = ErrorScopes::new(&device);
    crate::gpu::upload::weights(
        &device,
        &queue,
        &arena,
        weight_words as u64 * 4,
        constants,
        |data, flags: &mut Vec<u32>| {
            Ok(match data {
                Data::F(a) => bytemuck::cast_slice(a),
                Data::I(a) => bytemuck::cast_slice(a),
                Data::D(a) => bytemuck::cast_slice(a),
                Data::B(a) => {
                    flags.clear();
                    flags.extend(a.iter().map(|&b| u32::from(b)));
                    bytemuck::cast_slice(flags)
                }
                Data::Missing => unreachable!(),
            })
        },
    )?;
    let state = initialized(&device, Usage::STORAGE, bytemuck::cast_slice(&state))?;
    let code = initialized(&device, Usage::STORAGE, bytemuck::cast_slice(&code))?;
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
    let encoder = Encoder::new(&plan, info, input_len * 4)?;
    Ok(Box::new(Gpu { plan, encoder }))
}

impl Encoder {
    fn new(plan: &Schedule, info: w::AdapterInfo, input_bytes: usize) -> Result<Self> {
        let source = shader();
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if info.backend == w::Backend::Vulkan
            && let Some(replay) =
                crate::gpu::DynamicReplay::new(plan, &source, &info.name, input_bytes)?
        {
            return Ok(Self::Replay(replay));
        }
        let device = &plan.device;
        let scope = ErrorScopes::new(device);
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: None,
            source: w::ShaderSource::Wgsl(source.into()),
        });
        let (layout, group) = bind(device, &plan.buffers[..4]);
        let (indirect_layout, grid) = bind(device, &plan.buffers[4..]);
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
                immediate_size: 16,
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
        let upload = device.create_buffer(&w::BufferDescriptor {
            label: None,
            usage: Usage::MAP_WRITE | Usage::COPY_SRC,
            size: input_bytes as u64,
            mapped_at_creation: true,
        });
        scope.check()?;
        let (tx, rx) = sync_channel(2);
        Ok(Self::Portable(Box::new(Portable {
            name: format!("{} ({:?})", info.name, info.backend),
            tx,
            rx,
            readback: buffer(
                device,
                Usage::COPY_DST | Usage::MAP_READ,
                plan.buffers[4].size(),
            )?,
            upload,
            group,
            grid,
            pipelines,
        })))
    }
}

fn bind(device: &w::Device, buffers: &[w::Buffer]) -> (w::BindGroupLayout, w::BindGroup) {
    let layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: None,
        entries: &(0..buffers.len() as u32)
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
            .collect::<Vec<_>>(),
    });
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &buffers
            .iter()
            .enumerate()
            .map(|(i, b)| w::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>(),
    });
    (layout, group)
}

fn buffer(device: &w::Device, usage: Usage, size: u64) -> Result<w::Buffer> {
    let scope = ErrorScopes::new(device);
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        usage,
        size,
        mapped_at_creation: false,
    });
    scope.check()?;
    Ok(buffer)
}

impl Schedule {
    fn status(&self, mut words: &[u32], outputs: &mut [Tensor]) -> Result<u32> {
        if words[0] >= 1 << 29 {
            return Ok(words[0]);
        }
        if words[0] != 0 {
            let pc = words[0] - 1;
            let cmd = self
                .commands
                .iter()
                .rev()
                .find(|c| c.args[0] <= pc)
                .context("invalid program counter")?;
            bail!(
                "WGPU {} at {} failed (word {pc})",
                OPS[cmd.args[1] as usize],
                cmd.args[0]
            );
        }
        words = &words[1..];
        for (out, port) in outputs.iter_mut().zip(&self.ports) {
            let (kind, rank, len) = (words[0], words[1] as usize, words[2] as usize);
            out.shape.clear();
            out.shape
                .extend(words[3..3 + rank].iter().map(|&d| d as usize));
            ensure!(
                port.accepts(&out.shape)
                    && size(&out.shape)? == len
                    && ElementType::try_from(kind as i32)? == port.ty,
                "invalid WGPU output {}",
                port.name
            );
            words = &words[11..];
            out.data.clear();
            if kind == 1 {
                out.typed = OutputData::Float;
                out.data
                    .extend_from_slice(bytemuck::cast_slice(&words[..len]));
                words = &words[len..];
            } else {
                if !matches!(out.typed, OutputData::Int64(_)) {
                    out.typed = OutputData::Int64(Vec::new());
                }
                let OutputData::Int64(v) = &mut out.typed else {
                    unreachable!()
                };
                v.clear();
                v.extend(
                    words[..2 * len]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|p| i64::from(p[0]) | (i64::from(p[1]) << 32)),
                );
                out.data.extend(v.iter().map(|&i| i as f32));
                words = &words[2 * len..];
            }
        }
        Ok(0)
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
                let scope = ErrorScopes::new(&self.device);
                let mut encoder = self.device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(old, 0, &new, 0, self.permanent);
                self.queue.submit([encoder.finish()]);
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
    fn run(
        &mut self,
        plan: &Schedule,
        input: &[f32],
        outputs: &mut [Tensor],
        publish_only: bool,
    ) -> Result<u32> {
        let mut encoder = plan.device.create_command_encoder(&Default::default());
        if !publish_only {
            self.upload
                .slice(..)
                .get_mapped_range_mut()?
                .copy_from_slice(bytemuck::cast_slice(input));
            self.upload.unmap();
            encoder.copy_buffer_to_buffer(&self.upload, 0, &plan.buffers[0], 0, self.upload.size());
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.group, &[]);
            let mut previous = "";
            for d in plan.dispatches(publish_only) {
                if d.kernel != previous {
                    pass.set_pipeline(&self.pipelines[d.kernel]);
                    pass.set_bind_group(1, d.direct.map(|_| &self.grid), &[]);
                    previous = d.kernel;
                }
                pass.set_immediates(0, bytemuck::bytes_of(&d.args));
                if let Some(n) = d.direct {
                    pass.dispatch_workgroups(n, 1, 1);
                } else {
                    pass.dispatch_workgroups_indirect(&plan.buffers[4], u64::from(d.args[2]) * 12);
                }
            }
        }
        encoder.copy_buffer_to_buffer(&plan.buffers[4], 0, &self.readback, 0, self.readback.size());
        plan.queue.submit([encoder.finish()]);
        let slice = self.readback.slice(..);
        let notify = || {
            let tx = self.tx.clone();
            move |r| {
                let _ = tx.send(r);
            }
        };
        slice.map_async(w::MapMode::Read, notify());
        if !publish_only {
            self.upload.slice(..).map_async(w::MapMode::Write, notify());
        }
        plan.device.poll(w::PollType::wait_indefinitely())?;
        let first = self.rx.recv()?;
        if !publish_only {
            self.rx.recv()??;
        }
        first?;
        let view = slice.get_mapped_range()?;
        let words: &[u32] = bytemuck::cast_slice(&view);
        let status = plan.status(words, outputs);
        drop(view);
        self.readback.unmap();
        status
    }
}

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
                    if publish_only {
                        let readback =
                            buffer(device, Usage::COPY_DST | Usage::MAP_READ, buffers[4].size())?;
                        let grid = bind(device, &buffers[4..]).1;
                        scope.check()?;
                        p.readback = readback;
                        p.grid = grid;
                    } else {
                        let group = bind(device, &buffers[..4]).1;
                        scope.check()?;
                        p.group = group;
                    }
                }
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                Encoder::Replay(r) => r.resize(&self.plan.device, buffers[4].size())?,
            }
            self.plan.buffers = buffers;
        }
    }
}
