//! Browser WebGPU yields to JavaScript for device creation and readback.
use super::{ImportedPlan, Result, Runner, Tensor, Wgpu, w};
use crate::{
    Session,
    onnx::Model,
    session::{self, ModelMetadata, SessionBuilder, SessionInputs, SessionOutputs},
    value::Outlet,
};
use anyhow::{Context, ensure};
use futures_channel::oneshot;
use prost::Message;

/// A browser WebGPU session with the same model inputs and outputs as [Session].
pub struct WebGpuSession {
    inputs: session::Inputs,
    outputs: Vec<Outlet>,
    values: Vec<Tensor>,
    metadata: ModelMetadata,
    repeats: usize,
    runner: Program,
}

enum Program {
    Direct(Box<Runner>),
    If(Box<session::Branches<WebGpuSession>>),
}

// Unmap even if the caller drops the future while the map is pending.
struct Readback<'a>(&'a w::Buffer);
impl Drop for Readback<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

impl SessionBuilder {
    /// Compile for browser WebGPU using this builder's input shapes and batch size.
    pub async fn commit_webgpu_from_memory(self, bytes: &[u8]) -> Result<WebGpuSession> {
        self.webgpu(bytes, None).await
    }

    /// Supply external files by ONNX location, as for the Wasm CPU.
    #[cfg(target_os = "unknown")]
    pub async fn commit_webgpu_from_memory_with_weights(
        self,
        bytes: &[u8],
        weights: &[(&str, &[u8])],
    ) -> Result<WebGpuSession> {
        self.webgpu(bytes, Some(weights)).await
    }

    async fn webgpu(
        self,
        bytes: &[u8],
        weights: crate::import::Weights<'_>,
    ) -> Result<WebGpuSession> {
        let instance = w::Instance::new(w::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .context("requesting a browser WebGPU adapter")?;
        ensure!(
            adapter.get_info().backend == w::Backend::BrowserWebGpu,
            "expected browser WebGPU"
        );
        let available = adapter.limits();
        let (device, queue) = adapter
            .request_device(&w::DeviceDescriptor {
                required_limits: w::Limits {
                    max_buffer_size: available.max_buffer_size,
                    max_storage_buffer_binding_size: available.max_storage_buffer_binding_size,
                    max_compute_workgroup_storage_size: available
                        .max_compute_workgroup_storage_size,
                    ..Default::default()
                },
                ..Default::default()
            })
            .await?;
        let scope = device.push_error_scope(w::ErrorFilter::Validation);
        let result = self.specialize(
            || Ok(Model::decode(bytes)?),
            weights,
            |graph, repeats| {
                let (plan, mut inputs, mut outputs) = graph.into_parts();
                if repeats > 1 {
                    inputs.outlets = session::expand(&inputs.outlets, repeats)?;
                    outputs = session::expand(&outputs, repeats)?;
                }
                let runner = Wgpu::imported(ImportedPlan(plan), || {
                    Ok((adapter.clone(), device.clone(), queue.clone()))
                })?;
                let values = outputs
                    .iter()
                    .map(|o| {
                        let mut value = Tensor::buffer(o);
                        value.prepare(o.element_type());
                        value
                    })
                    .collect();
                Ok(WebGpuSession {
                    inputs,
                    outputs,
                    values,
                    repeats,
                    runner: Program::Direct(runner),
                    metadata: ModelMetadata::default(),
                })
            },
            |mut branches| {
                let (inputs, outputs) = branches.ports(|s| (&mut s.inputs, &s.outputs))?;
                Ok(WebGpuSession {
                    inputs,
                    outputs,
                    values: Vec::new(),
                    repeats: 1,
                    metadata: ModelMetadata::default(),
                    runner: Program::If(Box::new(branches)),
                })
            },
        );
        if let Some(error) = scope.pop().await {
            anyhow::bail!("WebGPU validation: {error}")
        }
        let (mut session, metadata) = result?;
        session.metadata = metadata;
        Ok(session)
    }
}

impl WebGpuSession {
    /// Load a standalone ONNX graph. An unavailable adapter is an error.
    pub async fn from_memory(bytes: &[u8]) -> Result<Self> {
        Session::builder().commit_webgpu_from_memory(bytes).await
    }

    /// The first input in graph order.
    pub fn input(&self) -> &Outlet {
        &self.inputs.outlets[0]
    }

    pub fn inputs(&self) -> &[Outlet] {
        &self.inputs.outlets
    }

    pub fn outputs(&self) -> &[Outlet] {
        &self.outputs
    }

    pub fn metadata(&self) -> Result<&ModelMetadata> {
        Ok(&self.metadata)
    }

    pub fn execution_batch_size(&self) -> usize {
        self.input().shape().first().copied().unwrap_or(1) / self.repeats
    }

    pub fn device_name(&self) -> &str {
        match &self.runner {
            Program::Direct(runner) => &runner.name,
            Program::If(branches) => branches.primary.device_name(),
        }
    }

    /// Run one contiguous FP32 input. Use [Self::run] for named or typed feeds.
    pub async fn infer(&mut self, data: &[f32]) -> Result<&[Tensor]> {
        let input = self.inputs.single(data)?;
        Ok(self.run((None, input)).await?.0)
    }

    /// Validate and pack feeds exactly as [Session::run] does, then await GPU readback.
    pub async fn run<'a>(&mut self, values: impl SessionInputs<'a>) -> Result<SessionOutputs<'_>> {
        let feeds = values.as_feeds()?;
        let data = self.inputs.prepare(feeds.as_ref())?;
        let (runner, values) = match &mut self.runner {
            Program::Direct(runner) => (runner, &mut self.values),
            Program::If(branches) => {
                let arm = branches.select(data)?;
                arm.inputs.validate(data)?;
                let Program::Direct(runner) = &mut arm.runner else {
                    unreachable!()
                };
                (runner, &mut arm.values)
            }
        };
        let width = data.len() / self.repeats;
        for i in 0..self.repeats {
            runner
                .dispatch(&data[i * width..(i + 1) * width], values, i, self.repeats)
                .await?;
        }
        for out in values.iter_mut() {
            out.convert()?;
        }
        Ok(SessionOutputs(values, &self.outputs))
    }
}

impl Runner {
    async fn dispatch(
        &self,
        input: &[f32],
        outputs: &mut [Tensor],
        sample: usize,
        repeats: usize,
    ) -> Result<()> {
        let scope = self.device.push_error_scope(w::ErrorFilter::Validation);
        self.queue
            .write_buffer(&self.buffers[self.input], 0, bytemuck::cast_slice(input));
        let encoder = self.device.create_command_encoder(&Default::default());
        let slice = self.submit(encoder, outputs.iter().map(|o| o.data.len() / repeats));
        let (send, ready) = oneshot::channel();
        slice.map_async(w::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        let _readback = Readback(&self.readback);
        if let Some(error) = scope.pop().await {
            anyhow::bail!("WebGPU validation: {error}")
        }
        ready.await??;
        {
            let view = slice.get_mapped_range()?;
            let mut bytes = &view[..];
            for out in outputs {
                let n = out.data.len() / repeats;
                let dst = bytemuck::cast_slice_mut(&mut out.data[sample * n..(sample + 1) * n]);
                let (data, rest) = bytes.split_at(dst.len());
                dst.copy_from_slice(data);
                bytes = rest;
            }
        }
        Ok(())
    }
}
