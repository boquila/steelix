//! Dynamic CUDA uses one stream and fixed grids. Shape computation, task
//! counts, allocation and last-use releases all stay inside the graph.
use super::{
    Outlet, Port, Program, Value,
    encoding::{self, Command},
};
use crate::{
    Result, Tensor,
    backend::Executable,
    cuda::{DynamicContext, Replay, Restore, synchronized, verify_signatures},
};
use anyhow::{Context, bail, ensure};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr,
        sys::{self, CUgraphInstantiate_flags, CUstreamCaptureMode},
    },
    nvrtc::Ptx,
};
use std::{collections::HashMap, sync::Arc};

mod fuse;
use crate::cuda::OutputStorage;

const PTX: &str = include_str!("../cuda/dynamic.ptx");
// Bound each allocation and leave headroom for u32 word arithmetic.
const LIMIT: usize = if usize::BITS == 32 { 1 << 28 } else { 1 << 30 };
type Buffers<'a> = [&'a CudaSlice<u32>; 5];
type Call = (&'static str, [u32; 4]);

fn calls(commands: &[Command], publish: [u32; 4]) -> impl Iterator<Item = Call> {
    commands
        .iter()
        .flat_map(|c| {
            let iterate = c.kernel == "iterate";
            let prepare = (!iterate).then_some(("dyn_prepare", c.args));
            let entry = match c.args[1] {
                _ if iterate => "dyn_iterate",
                _ if c.kernel == "attention" => "dyn_attention",
                0..=5 => "dyn_index",
                6..=16 => "dyn_math",
                68 => "dyn_recur",
                69 | 70 => "dyn_convolve",
                71 => "dyn_spectrum",
                72 => "dyn_resize",
                _ => "dyn_ops",
            };
            prepare.into_iter().chain(c.stages.clone().map(move |z| {
                let [x, y, _, w] = c.args;
                (entry, [x, y, z, w])
            }))
        })
        .chain(std::iter::once(("dyn_publish", publish)))
}

fn grid((entry, args): Call, sm_count: u32) -> (u32, u32) {
    match entry {
        "dyn_prepare" => (1, 1),
        "dyn_iterate" => (1, 128),
        "dyn_recur" => (sm_count * 2, 512),
        // The global prefix sum must run once, even for empty inputs.
        "dyn_index" if args[2] == 15 => (1, 128),
        "dyn_math" | "dyn_convolve" | "dyn_ops" => (sm_count * 3, 128),
        "dyn_index" => (sm_count * 4, 128),
        "dyn_attention" => (sm_count * 12, 128),
        _ => (sm_count * 2, 128),
    }
}

struct Plan {
    commands: Vec<Command>,
    publish: [u32; 4],
    functions: HashMap<&'static str, CudaFunction>,
    sm_count: u32,
    recurrent_limit: u32,
}

impl Plan {
    fn new(ctx: &Arc<CudaContext>, commands: Vec<Command>, publish: [u32; 4]) -> Result<Self> {
        verify_signatures(
            &[PTX],
            calls(&commands, publish).map(|(name, _)| (name, 5, 9)),
        )?;
        let module = ctx.load_module(Ptx::from_src(PTX))?;
        let mut functions = HashMap::new();
        for (name, _) in calls(&commands, publish) {
            if let std::collections::hash_map::Entry::Vacant(slot) = functions.entry(name) {
                slot.insert(module.load_function(name).with_context(|| name)?);
            }
        }
        // Query the loaded kernel once. Register occupancy can restrict
        // the recurrence block below the device-wide thread limit.
        let recurrent_limit = functions
            .get("dyn_recur")
            .map(CudaFunction::max_threads_per_block)
            .transpose()?
            .unwrap_or(128);
        ensure!(
            recurrent_limit >= 128,
            "insufficient recurrent block capacity"
        );
        let sm =
            ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        Ok(Self {
            commands,
            publish,
            functions,
            sm_count: sm.max(1) as u32,
            recurrent_limit: 1 << (recurrent_limit as u32).ilog2(),
        })
    }

    fn launch(&self, stream: &CudaStream, buffers: Buffers<'_>, call: Call) -> Result<()> {
        let lengths = buffers.map(|b| b.len() as u32);
        let (blocks, mut threads) = grid(call, self.sm_count);
        if call.0 == "dyn_recur" {
            threads = threads.min(self.recurrent_limit);
        }
        let pointers = buffers.map(|b| b.device_ptr(stream));
        // SAFETY: Plan verified five addresses and nine words. Device code
        // checks extents. Runner owns the plan and independent allocations
        // for every replay and publish retry on the same private stream.
        unsafe {
            crate::cuda::launch_verified(
                stream,
                &self.functions[call.0],
                blocks,
                threads,
                &pointers,
                call.1.iter().chain(&lengths),
            )
        }
        .with_context(|| call.0)
    }

    fn capture(&self, stream: &Arc<CudaStream>, buffers: Buffers<'_>) -> Result<Replay> {
        stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let result = calls(&self.commands, self.publish)
            .try_for_each(|call| self.launch(stream, buffers, call));
        let graph = stream.end_capture(CUgraphInstantiate_flags(0));
        result?;
        let graph = graph?.context("empty dynamic CUDA graph")?;
        #[cfg(test)]
        crate::cuda::verify_graph(&graph, calls(&self.commands, self.publish).count())?;
        Ok(Replay(graph))
    }
}

struct Runner {
    name: String,
    // Drop captured addresses before their module and storage.
    graph: Replay,
    plan: Plan,
    buffers: [CudaSlice<u32>; 5],
    stream: Arc<CudaStream>,
    heap: usize,
    input_len: usize,
    ports: Vec<Port>,
    views: Vec<Tensor>,
    readback: Arc<OutputStorage>,
    restore: Option<Restore>,
}

// A known, modest output need not trigger a second graph capture.
// Avoid committing a large allocation on the strength of metadata alone.
fn initial_output_words(ports: &[Port]) -> usize {
    let count = ports.iter().try_fold(1usize, |words, port| {
        let width = if port.ty == crate::value::ElementType::Int64 {
            2usize
        } else {
            1
        };
        let payload = port
            .dims
            .iter()
            .try_fold(width, |n, &d| n.checked_mul(d?))?;
        words.checked_add(11)?.checked_add(payload)
    });
    count.filter(|&n| n <= 1 << 18).unwrap_or(51)
}

// Reserve up to 32 MiB based on permanent storage alone, or up to
// 128 MiB if a whole expanded input may need to fit. Device growth
// requests remain authoritative, including for changing row counts.
fn initial_work_words(heap: usize, rows: usize, depth: usize) -> usize {
    let dense = rows.saturating_mul(depth).min(32 << 20);
    heap.clamp(16 << 10, 8 << 20).max(dense).next_power_of_two()
}

// Size the first sort pass from the inputs, without reserving a multiple
// of unrelated large feeds. The device requests more space on demand.
fn initial_sort_words(input_len: usize) -> usize {
    input_len.saturating_mul(4).clamp(1 << 18, 32 << 20)
}

// Batch consecutive small constants. Big arrays transfer directly, with
// each source kept alive until its copy finishes, even on a failed upload.
fn upload_constants(
    constants: impl Iterator<Item = (u64, super::Data)>,
    mut start: usize,
    end: usize,
    mut send: impl FnMut(usize, &[u32]) -> Result<()>,
) -> Result<()> {
    const WORDS: usize = 1 << 18;
    let mut flags = Vec::new();
    let mut batch = Vec::new();
    for (offset, value) in constants {
        let src: &[u32] = bytemuck::cast_slice(encoding::unpack(&value, &mut flags)?);
        let pos = start + batch.len();
        ensure!(
            offset == pos as u64 * 4 && src.len() <= end - pos,
            "invalid constant offset"
        );
        if !batch.is_empty() && batch.len() + src.len() > WORDS {
            send(start, &batch)?;
            start = pos;
            batch.clear();
        }
        if src.len() >= WORDS {
            send(start, src)?;
            start += src.len();
        } else {
            batch.extend_from_slice(src);
        }
    }
    ensure!(start + batch.len() == end, "incomplete constant upload");
    if !batch.is_empty() {
        send(start, &batch)?;
    }
    Ok(())
}

pub(super) fn compile(
    context: DynamicContext,
    program: Program,
    values: Vec<Value>,
    inputs: &[Outlet],
    ports: Vec<Port>,
) -> Result<Box<dyn Executable>> {
    let ctx = &context.ctx;
    let _caller = Restore::bind(ctx)?;
    let scatter = program.steps.iter().any(|s| s.node.op == "ScatterElements");
    // A dense projection can materialize more input elements than
    // its entire weight matrix. Use the largest known row count and
    // projection depth as hints only, never as inferred output shapes.
    let rows = inputs
        .iter()
        .filter_map(|p| match p.shape() {
            [m, _] => Some(*m),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let depth = program
        .steps
        .iter()
        .filter(|s| matches!(s.node.op.as_str(), "MatMul" | "Gemm"))
        .filter_map(|s| {
            let rhs = values.get(*s.inputs.get(1)?)?;
            match rhs.shape.as_slice() {
                [k, _] if rhs.len() != 0 => Some(*k),
                _ => None,
            }
        })
        .max()
        .unwrap_or(0);
    let mut encoded = fuse::encode(program, &values, inputs)?;
    let heap = encoded.heap;
    let input_len = encoded.input_len;
    ensure!(
        heap <= LIMIT - 4 && encoded.state.len() <= LIMIT && encoded.code.len() < 1 << 29,
        "dynamic graph exceeds CUDA storage limit"
    );
    let plan = Plan::new(ctx, std::mem::take(&mut encoded.commands), encoded.publish)?;
    let stream = ctx.new_stream()?;
    let work = initial_work_words(heap, rows, depth);
    let mut data = stream.alloc_zeros::<u32>((heap + work).min(LIMIT))?;
    let end = input_len + encoded.weight_words;
    upload_constants(encoded.constants(values)?, input_len, end, |start, src| {
        synchronized(&stream, || {
            stream.memcpy_htod(src, &mut data.slice_mut(start..))?;
            Ok(())
        })
    })?;
    let tmp = if plan.commands.iter().any(|c| c.kernel == "sort_index") {
        // ScatterElements uses a row entry for every destination,
        // plus one per update when reducing. Avoid repeated graph
        // captures with a bounded allowance for expanded tensors.
        let expanded = if scatter { (work / 8).min(2 << 20) } else { 0 };
        initial_sort_words(input_len).max(expanded)
    } else {
        1
    };
    let output_words = initial_output_words(&ports);
    // Keep the 12-word tensor descriptors in place. Four extra words
    // per slot hold two free spans per tensor. Eight more hold task
    // counts and snapshots at data-dependent size checks.
    let extra = encoded.state.len() - 4;
    ensure!(encoded.state.len() + extra <= LIMIT, "CUDA state limit");
    encoded.state.try_reserve_exact(extra)?;
    encoded.state.resize(encoded.state.len() + extra, 0);
    let buffers = synchronized(&stream, || {
        Ok([
            data,
            stream.clone_htod(&encoded.state)?,
            stream.clone_htod(&encoded.code)?,
            stream.alloc_zeros(tmp)?,
            stream.alloc_zeros(output_words)?,
        ])
    })?;
    let readback = Arc::new(OutputStorage::new(ctx, output_words)?);
    let graph = plan.capture(&stream, buffers.each_ref())?;
    Ok(Box::new(Runner {
        name: format!("{} (CUDA)", ctx.name()?),
        graph,
        plan,
        buffers,
        stream,
        heap,
        input_len,
        views: ports
            .iter()
            .map(|_| Tensor {
                shape: Vec::with_capacity(8),
                data: Vec::new(),
                typed: Default::default(),
            })
            .collect(),
        ports,
        readback,
        restore: None,
    }))
}

// The high bits distinguish output size, an additional arena request,
// and the total sort workspace. An ordinary failure is a program counter.
fn growth(status: u32, heap: usize, sizes: [usize; 5]) -> Result<(usize, usize)> {
    let (index, size) = if status & (1 << 31) != 0 {
        let request = (status & 0x7fff_ffff) as usize;
        let old = sizes[4];
        ensure!(request > old, "invalid output request");
        // Preserve the high-water mark. Amortize small increases without
        // adding more than 64 KiB of readback to a subsequent replay.
        (4, request.max((old + (old / 4).min(16 << 10)).min(LIMIT)))
    } else if status & (1 << 30) != 0 {
        let request = (status & 0x3fff_ffff) as usize;
        ensure!(
            request > 0 && request.is_multiple_of(4),
            "invalid arena request"
        );
        (0, (sizes[0] + request.max(sizes[0] - heap)).min(LIMIT))
    } else if status & (1 << 29) != 0 {
        let request = (status & 0x1fff_ffff) as usize;
        ensure!(request > sizes[3], "invalid sort request");
        (3, request.next_power_of_two())
    } else {
        bail!("invalid growth request")
    };
    ensure!(
        size > sizes[index] && size <= LIMIT,
        "dynamic CUDA storage limit"
    );
    Ok((index, size))
}

impl Runner {
    fn grow(&mut self, status: u32) -> Result<bool> {
        let sizes = self.buffers.each_ref().map(CudaSlice::len);
        let (index, size) = growth(status, self.heap, sizes)?;
        let _caller = Restore::bind(self.stream.context())?;
        let next = synchronized(&self.stream, || {
            let mut next = self.stream.alloc_zeros(size)?;
            if index == 0 {
                self.stream
                    .memcpy_dtod(&self.buffers[0].slice(..self.heap), &mut next)?;
            }
            Ok(next)
        })?;
        let mut refs = self.buffers.each_ref();
        refs[index] = &next;
        let graph = self.plan.capture(&self.stream, refs)?;
        if index == 4 {
            Arc::get_mut(&mut self.readback)
                .context("outstanding CUDA output")?
                .grow(self.stream.context(), size)?;
        }
        // Commit only after every allocation and the new capture succeeded.
        self.graph = graph;
        self.buffers[index] = next;
        Ok(index == 4)
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        self.restore = Restore::bind(self.stream.context()).unwrap_or_default();
    }
}

impl Executable for Runner {
    fn device_name(&self) -> &str {
        &self.name
    }

    fn lends_outputs(&self) -> bool {
        true
    }

    fn run_borrowed<'a>(&'a mut self, input: &[f32], _: &'a mut [Tensor]) -> Result<&'a [Tensor]> {
        self.execute(input, None)?;
        Ok(&self.views)
    }

    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        self.execute(input, Some(outputs))
    }
}

impl Runner {
    fn execute(&mut self, input: &[f32], mut outputs: Option<&mut [Tensor]>) -> Result<()> {
        use crate::value::OutputData;
        ensure!(
            input.len() == self.input_len,
            "invalid dynamic CUDA input length"
        );
        // Only views from the previous call share the readback. Drop
        // their ranges before borrowing the entire buffer for CUDA.
        for view in &mut self.views {
            if matches!(view.typed, OutputData::Shared(..)) {
                view.typed = OutputData::Float;
            }
        }
        let mut upload = true;
        let mut publish_only = false;
        loop {
            synchronized(&self.stream, || {
                if upload {
                    self.stream
                        .memcpy_htod(bytemuck::cast_slice(input), &mut self.buffers[0])?;
                }
                if publish_only {
                    self.plan.launch(
                        &self.stream,
                        self.buffers.each_ref(),
                        ("dyn_publish", self.plan.publish),
                    )?;
                } else {
                    self.graph.0.launch()?;
                }
                let storage =
                    Arc::get_mut(&mut self.readback).context("outstanding CUDA output")?;
                self.stream
                    .memcpy_dtoh(&self.buffers[4], storage.words_mut())?;
                Ok(())
            })?;
            let words = bytemuck::cast_slice(self.readback.as_ref().as_ref());
            let status = if let Some(out) = outputs.as_deref_mut() {
                encoding::status("CUDA", &self.plan.commands, &self.ports, words, out)?
            } else {
                encoding::decode(
                    "CUDA",
                    &self.plan.commands,
                    &self.ports,
                    words,
                    &mut self.views,
                    |out, range| out.typed = OutputData::Shared(self.readback.clone(), range),
                )?
            };
            if status == 0 {
                return Ok(());
            }
            publish_only = self.grow(status)?;
            upload = false;
        }
    }
}

#[cfg(test)]
mod tests;
