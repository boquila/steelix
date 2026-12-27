//! Browser WebGPU yields to JavaScript for device creation and readback.
use super::{ImportedPlan, Result, Runner, Tensor, Wgpu, w};
use crate::{
    TensorRef, import,
    onnx::Model,
    value::{ElementType, Outlet},
};
use anyhow::{Context, ensure};
use futures_channel::oneshot;
use prost::Message;

/// A browser WebGPU session for one contiguous FP32 input and FP32 outputs.
pub struct WebGpuSession {
    input: Outlet,
    outputs: Vec<Outlet>,
    values: Vec<Tensor>,
    runner: Box<Runner>,
}

// Unmap even if the caller drops the future while the map is pending.
struct Readback<'a>(&'a w::Buffer);
impl Drop for Readback<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

impl WebGpuSession {
    /// Load a standalone ONNX graph. An unavailable adapter is an error.
    pub async fn from_memory(bytes: &[u8]) -> Result<Self> {
        let mut graph =
            import::load_from(Model::decode(bytes)?, None, None, None, &Default::default())?;
        ensure!(
            graph.inputs.len() == 1
                && graph.inputs[0].element_type() == ElementType::Float32
                && graph
                    .outputs
                    .iter()
                    .all(|o| o.element_type() == ElementType::Float32),
            "browser WebGPU requires one FP32 input and FP32 outputs"
        );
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
        let runner = Wgpu::imported(ImportedPlan(graph.plan), || Ok((adapter, device, queue)))?;
        if let Some(error) = scope.pop().await {
            anyhow::bail!("WebGPU validation: {error}")
        }
        Ok(Self {
            input: graph.inputs.remove(0),
            values: graph.outputs.iter().map(Tensor::buffer).collect(),
            outputs: graph.outputs,
            runner,
        })
    }

    pub fn input(&self) -> &Outlet {
        &self.input
    }

    pub fn outputs(&self) -> &[Outlet] {
        &self.outputs
    }

    pub fn device_name(&self) -> &str {
        &self.runner.name
    }

    /// Borrow the results in ONNX graph order until the next call.
    pub async fn infer(&mut self, input: &[f32]) -> Result<&[Tensor]> {
        TensorRef::from_slice(self.input.shape(), input)?;
        let r = &self.runner;
        let scope = r.device.push_error_scope(w::ErrorFilter::Validation);
        r.queue
            .write_buffer(&r.buffers[r.input], 0, bytemuck::cast_slice(input));
        let mut encoder = r.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for step in &r.steps {
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.group, &[]);
                pass.dispatch_workgroups(step.grid[0], step.grid[1], 1);
            }
        }
        let mut offset = 0;
        for (&id, out) in r.outputs.iter().zip(&self.values) {
            let size = out.data.len() as u64 * 4;
            encoder.copy_buffer_to_buffer(&r.buffers[id], 0, &r.readback, offset, size);
            offset += size;
        }
        r.queue.submit([encoder.finish()]);
        let slice = r.readback.slice(..offset);
        let (send, ready) = oneshot::channel();
        slice.map_async(w::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        let _readback = Readback(&r.readback);
        if let Some(error) = scope.pop().await {
            anyhow::bail!("WebGPU validation: {error}")
        }
        ready.await??;
        {
            let view = slice.get_mapped_range()?;
            let mut bytes = &view[..];
            for out in &mut self.values {
                let dst = bytemuck::cast_slice_mut(&mut out.data);
                let (data, rest) = bytes.split_at(dst.len());
                dst.copy_from_slice(data);
                bytes = rest;
            }
        }
        Ok(&self.values)
    }
}
