//! NVIDIA CUDA backend for fixed and data-dependent shapes on Windows and Linux.
//!
//! Enable `cuda` and call `Session::builder().with_backend(steelix::cuda::Cuda)`.
//! The driver compiles the bundled Rust kernels for the first visible GPU.
//! Missing drivers and unsupported operations return errors when compiling a plan.

mod abi;
mod batch;
mod branches;
#[cfg(test)]
mod cache_tests;
mod context;
#[cfg(test)]
mod context_tests;
mod fuse;
#[cfg(test)]
mod gate_tests;
#[cfg(test)]
mod group_tests;
mod guarded;
#[cfg(all(
    test,
    any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu")
))]
mod join_tests;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
mod layout;
mod matrix;
#[cfg(test)]
mod mean_tests;
mod opening;
#[cfg(test)]
mod pair_tests;
#[cfg(test)]
mod panel_tests;
mod pinned;
#[cfg(test)]
mod post_tests;
#[cfg(test)]
mod residency;
#[cfg(test)]
mod rms_tests;
mod schedule;
#[cfg(all(
    test,
    any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu")
))]
mod select_tests;
#[cfg(test)]
mod small_tests;
mod storage;
#[cfg(test)]
mod tile_tests;
mod transpose;
mod winograd;

use crate::{
    Result, Tensor,
    backend::{Backend, Executable, ImportedPlan, Plan},
};
pub(crate) use abi::{launch_verified, verify_signatures};
use anyhow::{Context, ensure};
pub(crate) use batch::BatchWeights;
pub(crate) use context::Restore;
use cudarc::{
    driver::{
        CudaContext, CudaGraph, CudaModule, CudaSlice, CudaStream, DevicePtr,
        sys::{self, CUgraphInstantiate_flags, CUstreamCaptureMode},
    },
    nvrtc::Ptx,
};
pub(crate) use pinned::OutputStorage;
pub use pinned::PinnedInput;
#[cfg(test)]
pub(crate) use residency::verify as verify_graph;
use schedule::Launch;
use std::{collections::HashMap, sync::Arc};
use storage::Storage;

const KERNELS: &str = include_str!("kernels.ptx");
const TENSOR: &str = include_str!("tensor.ptx");

pub(crate) use opening::stream::{NeedsHostWeights, StreamModel};

/// An initializer uploaded before the importer's slot numbers are known.
struct Resident {
    slot: Arc<std::sync::OnceLock<usize>>,
    data: CudaSlice<f32>,
    // The logical row stride for a packed BF16 matrix. None means FP32.
    packed_columns: Option<usize>,
}

struct Device {
    resident: Vec<Resident>,
    cached: batch::Shared,
    tensor: Option<Arc<CudaModule>>,
    ctx: Arc<CudaContext>,
    module: Arc<CudaModule>,
}

// Keep the caller's context guard alive until compilation has finished.
// If compilation fails, drop the device before restoring the caller.
struct Bound {
    device: Device,
    _caller: Option<context::Restore>,
}

// Device setup can finish on a worker. Do not retain a caller's
// thread-local context guard across the public DynamicDevice boundary.
#[doc(hidden)]
pub struct DynamicContext {
    pub(crate) ctx: Arc<CudaContext>,
    restore: Option<Restore>,
}

fn dynamic_context(ctx: Arc<CudaContext>) -> crate::backend::DynamicDevice {
    crate::backend::DynamicDevice::Cuda(DynamicContext { ctx, restore: None })
}

impl Drop for DynamicContext {
    fn drop(&mut self) {
        self.restore = Restore::bind(&self.ctx).unwrap_or_default();
    }
}

/// Run a session on CUDA device zero. Use `CUDA_VISIBLE_DEVICES` to select the GPU.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cuda;

impl Backend for Cuda {
    fn batch_factory(&self) -> Option<crate::backend::BatchFactory> {
        Some(Box::new(|| crate::Session::builder().with_backend(Cuda)))
    }

    fn dynamic_device(&self) -> Result<crate::backend::DynamicDevice> {
        let (_caller, ctx) = graph_context()?;
        Ok(dynamic_context(ctx))
    }

    fn image_input_limit(&self) -> usize {
        64 * 1024 * 1024
    }

    fn image_workspace(&self) -> u64 {
        // Amortize graph replay and readback across dense image tiles.
        128 * 1024 * 1024
    }

    fn prepare(&self) -> Option<Box<dyn Backend>> {
        opening::start()
    }

    fn prepare_batch(&self, state: &crate::backend::BatchState) -> Option<Box<dyn Backend>> {
        state
            .cuda
            .as_ref()
            .and_then(opening::resume)
            .or_else(opening::start)
    }

    fn compile_batch(
        &self,
        plan: ImportedPlan,
        weights: &mut crate::backend::BatchWeights<'_>,
    ) -> Result<Box<dyn Executable>> {
        Self::imported(plan, load, false, Some(weights))
    }

    fn compile(&self, plan: &Plan) -> Result<Box<dyn Executable>> {
        Self::direct(plan, load)
    }

    fn compile_imported(&self, plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        Self::imported(plan, load, false, None)
    }
}

impl Cuda {
    fn direct(plan: &Plan, open: impl FnOnce() -> Result<Bound>) -> Result<Box<dyn Executable>> {
        let (io, lookups) = plan.direct_io()?;
        let (ops, words) = schedule::lower(plan, &lookups)?;
        let bound = open()?;
        Ok(io.wrap(Program::build(plan, bound.device, ops, words)?))
    }

    fn imported(
        plan: ImportedPlan,
        open: impl FnOnce() -> Result<Bound>,
        has_packed_weights: bool,
        weights: Option<&mut crate::backend::BatchWeights<'_>>,
    ) -> Result<Box<dyn Executable>> {
        let mut batch = batch::Compile::new(&plan.0, weights);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
        let (plan, layouts) = {
            let mut plan = plan;
            let layouts =
                layout::fuse_selectable(&mut plan.0, !has_packed_weights && !batch.packed());
            (plan, layouts)
        };
        let (uses, counts) = fuse::consumers(&plan.0);
        let mut plan = storage::prepare(plan)?;
        let (mut ops, words) = schedule::lower(&plan, &[])?;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
        layout::apply(&plan, &mut ops, layouts);
        // Select the weight representation before combining an ordinary
        // FP32 projection with its following row operations.
        winograd::pack_batch(&uses, &mut plan, &mut ops, &batch);
        let bound = open()?;
        let mut device = bound.device;
        let tensor = device.ctx.compute_capability()? >= (8, 0);
        // An older device can still have packed linear projections.
        // Restore those before considering the new grid's linear kernels.
        batch.install(
            &device,
            &uses,
            &mut plan,
            if tensor { &mut ops } else { &mut [] },
        )?;
        for Resident {
            slot,
            data,
            packed_columns,
        } in &device.resident
        {
            if let (Some(n), Some(&id)) = (packed_columns, slot.get()) {
                matrix::install(&uses, &mut plan, &mut ops, id, *n, data.len(), |words| {
                    // Only a changed layout needs the original constant back.
                    // Drain its upload stream before expanding any bits.
                    let packed = data.slice(..words.len());
                    synchronized(data.stream(), || {
                        data.stream().memcpy_dtoh(&packed, words)?;
                        Ok(())
                    })
                })?;
            }
        }
        if tensor {
            batch.prepare_pack(&uses, &mut plan, &ops, matrix::panel_shape)?;
            matrix::pack(&uses, &mut plan, &mut ops);
        }
        let mut launches = fuse::fuse(&counts, ops);
        fuse::class_tables(&mut plan, &uses, &mut launches);
        fuse::column_means(&plan, &uses, &mut launches);
        fuse::decomposed_norms(&plan, &uses, &words, &mut launches);
        if uses[plan.input] == 1 && counts.first() == Some(&1) {
            fuse::planar_rgb(&mut plan, &mut launches);
        }
        batch.prepare_pack(&uses, &mut plan, &launches, matrix::linear_shape)?;
        matrix::pack_linear(&uses, &mut plan, &mut launches);
        fuse::select_panels(&mut plan, &uses, &mut launches);
        let (mut launches, workspace) = device.tile(launches, plan.slots.len())?;
        fuse::transpose_products(&uses, &mut launches);
        let workspace = workspace.max(guarded::prepare(&mut plan, &mut launches));
        batch.bind(&mut device, &mut plan, &launches)?;
        let mut program = Program::upload(&plan, device, launches, words, workspace)?;
        batch.save(&mut program, &plan);
        // The stream has finished reading the weights. Release them before
        // allocating page-locked host storage for the output tensors.
        let shapes = std::mem::take(&mut plan.output_shapes);
        drop(plan);
        program.readback = pinned::Readback::new(program.stream.context(), shapes);
        Ok(program)
    }
}

// CUDA graph objects are not internally synchronized. The session uniquely
// owns this graph, only replays it through &mut self, and waits before return.
pub(crate) struct Replay(pub(crate) CudaGraph);
// SAFETY: moving an idle graph between threads is allowed. No shared access
// escapes this module. cudarc rebinds the stream's context on the new thread.
unsafe impl Send for Replay {}

struct Program {
    name: String,
    // Drop the graph before the module and all buffers referenced by it.
    graph: Option<Replay>,
    _module: Arc<CudaModule>,
    _tensor: Option<Arc<CudaModule>>,
    _layouts: Option<CudaSlice<u32>>,
    index_error: Option<CudaSlice<u32>>,
    dynamic_indices: bool,
    slots: Storage,
    input: usize,
    input_len: usize,
    repeats: usize,
    // Device slot and logical float count per tile, in ONNX output order.
    outputs: Vec<(usize, usize)>,
    readback: Option<pinned::Readback>,
    stream: Arc<CudaStream>,
    // Must be dropped last, after cudarc's own destructors have run.
    restore: Option<context::Restore>,
}

// Both gather and remap pass their indices as the second buffer. Constant
// indices are checked or generated at import, or validated by direct_io.
// Initializers never enter the reuse pool. Keep the kernel's flag alive in
// all cases, but only clear and read it when indices can change between runs.
fn dynamic_indices(plan: &Plan, launches: &[Launch]) -> bool {
    launches
        .iter()
        .any(|op| op.needs_index_flag() && plan.slots[op.buffers[1]].initial.is_none())
}

fn open_context() -> Result<(context::Restore, Arc<CudaContext>)> {
    let caller = context::Restore::loading()?;
    let mut version = 0;
    // SAFETY: the version query accepts a writable int before initialization.
    // Check before cudarc tries to resolve newer graph API entry points.
    unsafe { sys::cuDriverGetVersion(&mut version) }.result()?;
    ensure!(
        version >= 12000,
        "Steelix requires a CUDA 12 or newer driver"
    );
    let ctx = CudaContext::new(0).context("could not initialize CUDA device 0")?;
    ensure!(
        ctx.compute_capability()? >= (7, 5),
        "Steelix requires CUDA compute capability 7.5 or newer"
    );
    Ok((caller, ctx))
}

fn graph_context() -> Result<(Restore, Arc<CudaContext>)> {
    let (caller, ctx) = open_context()?;
    // SAFETY: each compiled plan owns disjoint writable buffers. Shared
    // constants finish uploading before any other stream can read them.
    unsafe { ctx.disable_event_tracking() };
    Ok((caller, ctx))
}

fn fixed_module(ctx: &Arc<CudaContext>) -> Result<Arc<CudaModule>> {
    ctx.load_module(Ptx::from_src(KERNELS))
        .context("could not load Steelix CUDA kernels")
}

fn load() -> Result<Bound> {
    let (caller, ctx) = graph_context()?;
    let module = fixed_module(&ctx)?;
    Ok(Bound {
        device: Device {
            ctx,
            module,
            resident: Vec::new(),
            cached: Default::default(),
            tensor: None,
        },
        _caller: Some(caller),
    })
}

// A host slice may be needed until the last submitted transfer completes,
// including on a partial failure or unwind. Bind before taking any host
// pointers. A deferred context error must not skip the stream wait.
pub(crate) fn synchronized<T>(
    stream: &CudaStream,
    submit: impl FnOnce() -> Result<T>,
) -> Result<T> {
    struct Drain<'a> {
        stream: &'a CudaStream,
        status: &'a mut Result<(), cudarc::driver::DriverError>,
    }

    impl Drop for Drain<'_> {
        fn drop(&mut self) {
            // SAFETY: the live stream's context was bound on this thread
            // before submission. No operation changes the current context.
            *self.status = unsafe { sys::cuStreamSynchronize(self.stream.cu_stream()) }.result();
        }
    }

    stream.context().check_err()?;
    let _caller = context::Restore::bind(stream.context())?;
    let mut status = Ok(());
    let guard = Drain {
        stream,
        status: &mut status,
    };
    let result = submit();
    drop(guard);
    let value = result?;
    status.context("CUDA stream synchronization failed")?;
    stream.context().check_err()?;
    Ok(value)
}

impl Device {
    fn tile(&self, launches: Vec<Launch>, scratch: usize) -> Result<(Vec<Launch>, usize)> {
        let processors = self
            .ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        Ok(matrix::split(launches, scratch, processors as u32))
    }
}

impl Program {
    fn build(
        plan: &Plan,
        device: Device,
        launches: Vec<Launch>,
        words: Vec<u32>,
    ) -> Result<Box<Self>> {
        let (launches, workspace) = device.tile(launches, plan.slots.len())?;
        Self::upload(plan, device, launches, words, workspace)
    }

    fn upload(
        plan: &Plan,
        device: Device,
        mut launches: Vec<Launch>,
        words: Vec<u32>,
        workspace: usize,
    ) -> Result<Box<Self>> {
        let Device {
            ctx,
            module,
            resident,
            cached,
            tensor,
        } = device;
        matrix::pair_keys(&mut launches, &plan.outputs);
        let workspace = workspace.max(matrix::private_gates(
            &mut launches,
            &plan.outputs,
            plan.slots.len(),
        ));
        abi::verify(&[KERNELS, TENSOR], &launches)?;
        let name = format!("{} (CUDA)", ctx.name()?);
        let stream = ctx.new_stream()?;
        let tensor = launches
            .iter()
            .any(Launch::tensor)
            .then(|| tensor.map_or_else(|| ctx.load_module(Ptx::from_src(TENSOR)), Ok))
            .transpose()
            .context("could not load Steelix tensor kernels")?;
        // Resolve each distinct kernel before stream capture. The program
        // keeps the modules alive and needs no per-launch function clones.
        let expand = launches
            .iter()
            .any(winograd::selected)
            .then(|| module.load_function("wino_expand"))
            .transpose()?;
        let mut functions = HashMap::new();
        for op in &launches {
            if let std::collections::hash_map::Entry::Vacant(slot) = functions.entry(op.entry) {
                let source = if op.tensor() {
                    tensor.as_ref().unwrap()
                } else {
                    &module
                };
                slot.insert(source.load_function(op.entry).with_context(|| op.entry)?);
            }
        }
        let pack = if launches
            .iter()
            .any(|op| op.entry == "matmul_panels_checked")
        {
            Some(
                tensor
                    .as_ref()
                    .unwrap()
                    .load_function("pack_panel_weights")?,
            )
        } else {
            None
        };
        // Keep staging and storage alive until this stream drains, even on
        // failure or unwind. Guarded packing writes resident weights here,
        // but their allocations are freed on the opening stream.
        let mut staging = Vec::new();
        let mut storage = None;
        let (layouts, index_error) = synchronized(&stream, || {
            let slots = Storage::upload(
                &stream,
                plan,
                &launches,
                workspace,
                expand.as_ref(),
                &mut staging,
                (resident, cached),
            )
            .context("could not allocate CUDA plan storage")?;
            let slots = storage.insert(slots);
            if let Some(pack) = &pack {
                guarded::upload(&stream, pack, slots, &launches)?;
            }
            let layouts = (!words.is_empty())
                .then(|| stream.clone_htod(&words))
                .transpose()?;
            let index_error = launches
                .iter()
                .any(Launch::needs_index_flag)
                .then(|| stream.alloc_zeros(1))
                .transpose()?;
            Ok((layouts, index_error))
        })
        .context("CUDA upload failed")?;
        drop(staging);
        let slots = storage.context("missing CUDA plan storage")?;
        let graph = capture(
            &stream,
            &functions,
            &slots,
            layouts.as_ref(),
            index_error.as_ref(),
            &launches[slots.parts.len()..],
        )?;
        Ok(Box::new(Self {
            name,
            graph,
            _module: module,
            _tensor: tensor,
            _layouts: layouts,
            index_error,
            dynamic_indices: dynamic_indices(plan, &launches),
            slots,
            input: plan.input,
            input_len: plan.input_shape.iter().product(),
            repeats: 1,
            outputs: plan
                .outputs
                .iter()
                .zip(&plan.output_shapes)
                .map(|(&slot, shape)| (slot, shape.iter().product()))
                .collect(),
            readback: None,
            stream,
            restore: None,
        }))
    }
}

fn capture(
    stream: &Arc<CudaStream>,
    functions: &HashMap<&str, cudarc::driver::CudaFunction>,
    slots: &Storage,
    layouts: Option<&CudaSlice<u32>>,
    index_error: Option<&CudaSlice<u32>>,
    launches: &[Launch],
) -> Result<Option<Replay>> {
    if launches.is_empty() {
        return Ok(None);
    }
    let mut branches = branches::Branches::plan(launches, slots);
    stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let result = launches.iter().enumerate().try_for_each(|(i, op)| {
        if i != 0
            && let Some(branches) = &mut branches
        {
            branches.advance(stream)?;
        }
        // Consuming each view keeps its guard tied to the backing allocation.
        let mut pointers: smallvec::SmallVec<[_; 11]> = op
            .buffers
            .iter()
            .map(|&id| slots.binding(id).view_ptr(stream))
            .collect();
        if let Some(start) = op.layout {
            pointers.push(layouts.unwrap().slice(start..).view_ptr(stream));
        }
        if op.needs_index_flag() {
            pointers.push(index_error.unwrap().device_ptr(stream));
        }
        // SAFETY: verify checked the ABI including the optional pointers.
        // Validated shapes bound accesses. Storage and branch dependencies
        // protect every live range through the final graph replay.
        unsafe {
            launch_verified(
                stream,
                &functions[op.entry],
                op.blocks,
                op.threads,
                &pointers,
                &op.params,
            )
        }
        .with_context(|| op.entry)
    });
    // Always leave capture mode, even after a failed launch.
    let graph = stream.end_capture(CUgraphInstantiate_flags(0));
    result?;
    let graph = graph?.context("empty CUDA capture")?;
    #[cfg(test)]
    residency::verify(&graph, launches.len())?;
    Ok(Some(Replay(graph)))
}

impl Drop for Program {
    fn drop(&mut self) {
        // A session can be moved to another thread solely for destruction.
        self.restore = context::Restore::bind(self.stream.context()).unwrap_or_default();
    }
}

impl Executable for Program {
    fn device_name(&self) -> &str {
        &self.name
    }

    fn lends_outputs(&self) -> bool {
        self.readback.is_some()
    }

    fn prepare_repeats(&mut self, repeats: usize) -> bool {
        if repeats < 2 || self.repeats != 1 || self.input_len.checked_mul(repeats).is_none() {
            return false;
        }
        let Some(pages) = &mut self.readback else {
            return false;
        };
        if pages.expand(repeats).is_none() {
            return false;
        }
        self.repeats = repeats;
        true
    }

    fn run_borrowed<'a>(
        &'a mut self,
        input: &[f32],
        outputs: &'a mut [Tensor],
    ) -> Result<&'a [Tensor]> {
        self.run_feeds(input, &[], outputs)
    }

    fn borrows_feeds(&self) -> bool {
        self.repeats == 1 && !self.slots.parts.is_empty()
    }

    fn run_feeds<'a>(
        &'a mut self,
        input: &[f32],
        feeds: &[(usize, &[f32])],
        outputs: &'a mut [Tensor],
    ) -> Result<&'a [Tensor]> {
        if !feeds.is_empty() {
            ensure!(self.borrows_feeds(), "unexpected CUDA input views");
            let mut end = 0;
            for &(start, src) in feeds {
                ensure!(
                    start >= end && start <= input.len() && src.len() <= input.len() - start,
                    "invalid CUDA input view"
                );
                end = start + src.len();
            }
        }
        if self.lends_outputs() {
            self.submit(input, feeds, &mut [])?;
            return Ok(self.readback.as_ref().unwrap().views());
        }
        self.submit(input, feeds, outputs)?;
        Ok(outputs)
    }

    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        self.submit(input, &[], outputs)
    }
}

impl Program {
    fn submit(
        &mut self,
        input: &[f32],
        feeds: &[(usize, &[f32])],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        ensure!(
            input.len() == self.input_len * self.repeats,
            "CUDA input length does not match the plan"
        );
        ensure!(
            (outputs.is_empty() && self.lends_outputs())
                || (outputs.len() == self.outputs.len()
                    && self
                        .outputs
                        .iter()
                        .zip(outputs.iter())
                        .all(|(&(_, len), out)| out.data.len() == len * self.repeats)),
            "CUDA output buffers do not match the plan"
        );
        let mut error = [0u32];
        synchronized(&self.stream, || {
            // Gather only stores 1 on error. Keep it set across every replay.
            if self.dynamic_indices
                && let Some(flag) = &mut self.index_error
            {
                self.stream.memset_zeros(flag)?;
            }
            for tile in 0..self.repeats {
                if self.input_len != 0 {
                    let start = tile * self.input_len;
                    let src = &input[start..start + self.input_len];
                    self.slots
                        .write_input(&self.stream, self.input, src, feeds)?;
                }
                if let Some(graph) = &self.graph {
                    graph.0.launch()?;
                }
                // This stream finishes all tile copies before reusing the device slots.
                let mut offset = 0;
                for (i, &(id, len)) in self.outputs.iter().enumerate() {
                    if len == 0 {
                        continue;
                    }
                    let (base, start) = if outputs.is_empty() {
                        let pages = self.readback.as_mut().unwrap();
                        let start = offset + tile * len;
                        offset += self.repeats * len;
                        (pages.as_mut_ptr(), start)
                    } else {
                        (outputs[i].data.as_mut_ptr(), tile * len)
                    };
                    // SAFETY: expand reserves consecutive tiles per pinned output.
                    // Caller Vec lengths were checked above. Borrow only this tile,
                    // never a full slice containing a pending DMA destination.
                    // Both allocations stay live until the drain, even on failure.
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(start), len) };
                    self.stream
                        .memcpy_dtoh(&self.slots.view(id).slice(..len), dst)?;
                }
            }
            if self.dynamic_indices
                && let Some(flag) = &self.index_error
            {
                self.stream.memcpy_dtoh(flag, &mut error)?;
            }
            Ok(())
        })
        .context("CUDA execution failed")?;
        ensure!(error[0] == 0, "CUDA gather or remap index out of bounds");
        Ok(())
    }
}

#[test]
fn only_variable_indices_require_error_readback() -> Result<()> {
    use crate::backend::{Op, Slot, Step};

    let empty = Slot {
        size: 2,
        initial: None,
    };
    let mut plan = Plan {
        slots: vec![empty; 4],
        input: 0,
        input_shape: vec![2],
        outputs: vec![2],
        output_shapes: vec![vec![2]],
        steps: vec![Step {
            op: Op::Gather {
                width: 2,
                indices: 2,
                inner: 1,
            },
            src: vec![0, 1],
            dst: 2,
            len: 2,
        }],
    };
    let checked = |plan: &Plan| -> Result<bool> {
        let (_, lookups) = plan.direct_io()?;
        let (ops, _) = schedule::lower(plan, &lookups)?;
        Ok(dynamic_indices(plan, &ops))
    };
    plan.slots[1].initial = Some(vec![0., -1.]);
    assert!(!checked(&plan)?);
    plan.steps.push(Step {
        op: Op::Remap { inner: 1 },
        src: vec![2, 1],
        dst: 3,
        len: 2,
    });
    plan.outputs[0] = 3;
    assert!(!checked(&plan)?);
    plan.steps[1].src[1] = plan.input;
    assert!(checked(&plan)?);
    plan.slots[1].initial = Some(vec![0., 2.]);
    assert!(checked(&plan).is_err());
    Ok(())
}
