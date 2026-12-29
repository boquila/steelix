//! NVIDIA CUDA backend for fixed-shape plans on Windows and Linux.
//!
//! Enable `cuda` and call `Session::builder().with_backend(steelix::cuda::Cuda)`.
//! The driver compiles the bundled Rust kernels for the first visible GPU.
//! Unsupported operations and missing drivers return errors at model load.

mod schedule;

use crate::{
    Result, Tensor,
    backend::{Backend, Executable, ImportedPlan, Plan},
};
use anyhow::{Context, ensure};
use cudarc::{
    driver::{
        CudaContext, CudaGraph, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
        sys::{self, CUgraphInstantiate_flags, CUstreamCaptureMode},
    },
    nvrtc::Ptx,
};
use schedule::Launch;
use std::sync::Arc;

/// Run a session on CUDA device zero. Use `CUDA_VISIBLE_DEVICES` to select the GPU.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cuda;

impl Backend for Cuda {
    fn compile(&self, plan: &Plan) -> Result<Box<dyn Executable>> {
        let (io, lookups) = plan.direct_io()?;
        Ok(io.wrap(Program::build(plan, &lookups)?))
    }

    fn compile_imported(&self, plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        Program::build(&plan.finish()?, &[])
    }
}

// CUDA graph objects are not internally synchronized. The session uniquely
// owns this graph, only replays it through &mut self, and waits before return.
struct Replay(CudaGraph);
// SAFETY: moving an idle graph between threads is allowed. No shared access
// escapes this module. cudarc rebinds the stream's context on the new thread.
unsafe impl Send for Replay {}

struct Program {
    name: String,
    // Drop the graph before the module and all buffers referenced by it.
    graph: Option<Replay>,
    _module: Arc<CudaModule>,
    _layouts: Option<CudaSlice<u32>>,
    index_error: Option<CudaSlice<u32>>,
    slots: Vec<CudaSlice<f32>>,
    input: usize,
    outputs: Vec<usize>,
    stream: Arc<CudaStream>,
}

impl Program {
    fn build(plan: &Plan, lookups: &[(usize, usize)]) -> Result<Box<dyn Executable>> {
        // Validate the entire schedule before touching a driver or allocating.
        let (launches, words) = schedule::lower(plan, lookups)?;
        // SAFETY: ask cudarc to probe the installed driver before its lazy
        // symbol loader, which panics when the library is absent.
        ensure!(unsafe { sys::is_culib_present() }, "CUDA driver not found");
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
        let name = format!("{} (CUDA)", ctx.name()?);
        // SAFETY: all allocations, transfers and kernels stay on this one
        // private stream. Cross-stream events cannot be captured in our graph.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let module = ctx
            .load_module(Ptx::from_src(include_str!("kernels.ptx")))
            .context("could not load Steelix CUDA kernels")?;
        let slots = plan
            .slots
            .iter()
            .map(|slot| match &slot.initial {
                Some(data) if !data.is_empty() => stream.clone_htod(data),
                _ => stream.alloc_zeros(slot.size.max(1)),
            })
            .collect::<Result<Vec<_>, _>>()
            .context("could not allocate CUDA plan storage")?;
        let layouts = (!words.is_empty())
            .then(|| stream.clone_htod(&words))
            .transpose()?;
        let index_error = launches
            .iter()
            .any(|op| op.entry == "gather")
            .then(|| stream.alloc_zeros(1))
            .transpose()?;
        let graph = capture(
            &stream,
            &module,
            &slots,
            layouts.as_ref(),
            index_error.as_ref(),
            &launches,
        )?;
        Ok(Box::new(Self {
            name,
            graph,
            _module: module,
            _layouts: layouts,
            index_error,
            slots,
            input: plan.input,
            outputs: plan.outputs.clone(),
            stream,
        }))
    }
}

fn capture(
    stream: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    slots: &[CudaSlice<f32>],
    layouts: Option<&CudaSlice<u32>>,
    index_error: Option<&CudaSlice<u32>>,
    launches: &[Launch],
) -> Result<Option<Replay>> {
    stream.synchronize()?;
    if launches.is_empty() {
        return Ok(None);
    }
    let functions = launches
        .iter()
        .map(|op| module.load_function(op.entry).with_context(|| op.entry))
        .collect::<Result<Vec<_>>>()?;
    stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let result = launches
        .iter()
        .zip(&functions)
        .try_for_each(|(op, function)| {
            let descriptor = op.layout.map(|start| layouts.unwrap().slice(start..));
            let mut kernel = stream.launch_builder(function);
            for &id in &op.buffers {
                kernel.arg(&slots[id]);
            }
            if let Some(view) = &descriptor {
                kernel.arg(view);
            }
            if op.entry == "gather" {
                kernel.arg(index_error.unwrap());
            }
            for word in &op.params {
                kernel.arg(word);
            }
            let config = LaunchConfig {
                grid_dim: (op.blocks, 1, 1),
                block_dim: (op.threads, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: lower supplies the Rust kernel ABI (sources, destination,
            // then 32-bit scalars) and launch geometry. Checked plans bound every
            // access and separate destinations from sources. The graph retains
            // device addresses, owned by Program for the lifetime of the graph.
            unsafe { kernel.launch(config) }.with_context(|| op.entry)?;
            Ok::<_, crate::Error>(())
        });
    // Always leave capture mode, even after a failed launch.
    let graph = stream.end_capture(CUgraphInstantiate_flags(0));
    result?;
    Ok(Some(Replay(graph?.context("empty CUDA capture")?)))
}

impl Drop for Program {
    fn drop(&mut self) {
        // A session can be moved to another thread solely for destruction.
        let _ = self.stream.context().bind_to_thread();
    }
}

impl Executable for Program {
    fn device_name(&self) -> &str {
        &self.name
    }

    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        let mut error = [0u32];
        let submitted = (|| {
            if !input.is_empty() {
                self.stream
                    .memcpy_htod(input, &mut self.slots[self.input])?;
            }
            if let Some(flag) = &mut self.index_error {
                self.stream.memset_zeros(flag)?;
            }
            if let Some(graph) = &self.graph {
                graph.0.launch()?;
            }
            for (&id, output) in self.outputs.iter().zip(outputs) {
                let dst = output.as_mut_slice();
                if !dst.is_empty() {
                    let src = self.slots[id].slice(..dst.len());
                    self.stream.memcpy_dtoh(&src, dst)?;
                }
            }
            if let Some(flag) = &self.index_error {
                self.stream.memcpy_dtoh(flag, &mut error)?;
            }
            Ok::<_, cudarc::driver::DriverError>(())
        })();
        // Even a partially submitted run may still reference host memory.
        let finished = self.stream.synchronize();
        submitted.context("CUDA submission failed")?;
        finished.context("CUDA execution failed")?;
        ensure!(error[0] == 0, "CUDA gather or remap index out of bounds");
        Ok(())
    }
}
