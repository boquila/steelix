//! Shapes and dispatch counts change on the device. Only growing storage
//! or retrying publication requires a new recording.
use super::*;
use crate::dynamic::gpu::Schedule;
use naga::valid::{Capabilities as Caps, ValidationFlags, Validator};
use rayon::prelude::*;

pub(crate) struct DynamicReplay {
    runner: Runner,
    keys: HashMap<&'static str, usize>,
    set: Option<vk::DescriptorSet>,
    recorded: bool,
}

impl DynamicReplay {
    pub(crate) fn new(
        plan: &Schedule,
        source: &str,
        name: &str,
        input: usize,
    ) -> Result<Option<Self>> {
        let output = usize::try_from(plan.buffers[4].size())?;
        let Some(staging) = Staging::pair(&plan.device, input, output) else {
            return Ok(None);
        };
        let (mut replay, _) = Replay::new(&plan.queue, name, staging, SmallVec::new(), 1, 5, 16)?;
        let mut module = naga::front::wgsl::parse_str(source)?;
        // WGPU needs a separate group to unbind writable indirect arguments.
        // Vulkan uses explicit barriers, so all five bindings can share set 0.
        for (_, v) in module.global_variables.iter_mut() {
            if let Some(binding) = &mut v.binding
                && binding.group == 1
            {
                binding.group = 0;
                binding.binding = 4;
            }
        }
        let caps = Caps::FLOAT64 | Caps::SHADER_INT64 | Caps::IMMEDIATES;
        let info = Validator::new(ValidationFlags::all(), caps).validate(&module)?;
        let mut keys = HashMap::new();
        let mut shaders = Vec::new();
        for d in plan.dispatches(false) {
            keys.entry(d.kernel).or_insert_with(|| {
                shaders.push((d.kernel, d.clear()));
                shaders.len() - 1
            });
        }
        replay.pipelines.resize(shaders.len(), vk::Pipeline::null());
        let device = &replay.raw;
        let layout = replay.pipeline_layout;
        replay.pipelines.par_iter_mut().zip(shaders).try_for_each(
            |(handle, (kernel, clear))| -> Result<()> {
                let options = naga::back::spv::PipelineOptions {
                    shader_stage: naga::ShaderStage::Compute,
                    entry_point: kernel.into(),
                };
                let code = Replay::write_spirv(&module, &info, (1, 0), clear, Some(&options))?;
                *handle =
                    Replay::pipeline(device, layout, &code, &std::ffi::CString::new(kernel)?)?;
                Ok(())
            },
        )?;
        replay.upload.initialize();
        Arc::get_mut(&mut replay.readback).unwrap().0.initialize();
        Ok(Some(Self {
            runner: Runner(Some(Box::new(replay))),
            keys,
            set: None,
            recorded: false,
        }))
    }

    pub(crate) fn name(&self) -> &str {
        self.runner.device_name()
    }

    // Reserve the matching host storage before committing a larger GPU
    // buffer. If allocation fails, the previous recording is still usable.
    pub(crate) fn resize(&mut self, device: &w::Device, output: u64) -> Result<()> {
        let r = self
            .runner
            .0
            .as_mut()
            .context("Vulkan submission status unknown")?;
        let output = usize::try_from(output)?;
        if output != r.readback.0.len {
            let mut slot = Staging::readback(device, output).context("Vulkan output staging")?;
            slot.initialize();
            r.readback = Arc::new(Readback(slot));
        }
        self.recorded = false;
        Ok(())
    }

    pub(crate) fn submit(
        &mut self,
        plan: &Schedule,
        input: &[f32],
        publish_only: bool,
    ) -> Result<&[u32]> {
        if !self.recorded {
            self.record(plan, publish_only)?;
            self.recorded = !publish_only;
        }
        self.runner
            .submit(if publish_only { &[] } else { input }, &[])?;
        if publish_only {
            // Complete the resize here so the next run only submits work.
            self.record(plan, false)?;
            self.recorded = true;
        }
        let replay = self.runner.0.as_ref().unwrap();
        Ok(bytemuck::cast_slice(replay.readback.as_ref().as_ref()))
    }

    fn record(&mut self, plan: &Schedule, publish_only: bool) -> Result<()> {
        let r = self
            .runner
            .0
            .as_mut()
            .context("Vulkan submission status unknown")?;
        let d = &r.raw;
        let cmd = r.commands;
        // The previous fence has completed. Initialize raw scratch storage
        // and finish any outstanding WGPU copies before returning to Vulkan.
        if r.buffers.as_slice() != plan.buffers {
            let scope = crate::gpu::ErrorScopes::new(&plan.device);
            let mut encoder = plan.device.create_command_encoder(&Default::default());
            for (i, start) in [(0, plan.permanent), (3, 0), (4, 0)] {
                if r.buffers.get(i) != Some(&plan.buffers[i]) {
                    encoder.clear_buffer(&plan.buffers[i], start, None);
                }
            }
            plan.queue.submit([encoder.finish()]);
            scope.check()?;
            plan.device.poll(w::PollType::wait_indefinitely())?;
        }
        // SAFETY: Release old references only after discarding all recorded commands.
        unsafe {
            d.reset_command_pool(r.pool, vk::CommandPoolResetFlags::empty())?;
        }
        r.buffers.clear();
        r.buffers.extend(plan.buffers.iter().cloned());
        let mut ranges = [vk::DescriptorBufferInfo::default(); 5];
        for (range, b) in ranges.iter_mut().zip(&r.buffers) {
            range.buffer = raw_buffer(b)?;
            range.range = b.size();
        }
        let output = usize::try_from(ranges[4].range)?;
        ensure!(
            output == r.readback.0.len,
            "mismatched Vulkan output staging"
        );
        let set = r.descriptors(self.set, ranges.into_iter())?;
        self.set = Some(set);
        r.begin((!publish_only).then_some((ranges[0].buffer, 0)))?;
        let stages = Stage::COMPUTE_SHADER | Stage::DRAW_INDIRECT;
        let readers = Access::SHADER_READ | Access::SHADER_WRITE | Access::INDIRECT_COMMAND_READ;
        // SAFETY: prepare initializes all consumed three-word grids and
        // caps every dimension at 65535. Barriers order each write against
        // the next shader and any subsequent indirect argument reads.
        unsafe {
            r.bind(set);
            for step in plan.dispatches(publish_only) {
                r.barrier(stages, stages, Access::SHADER_WRITE, readers);
                d.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    r.pipelines[self.keys[step.kernel]],
                );
                d.cmd_push_constants(
                    cmd,
                    r.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&step.args),
                );
                if let Some(n) = step.direct {
                    d.cmd_dispatch(cmd, n, 1, 1);
                } else {
                    let offset = u64::from(step.args[2]) * 12;
                    ensure!(offset + 12 <= ranges[4].range, "invalid indirect grid");
                    d.cmd_dispatch_indirect(cmd, ranges[4].buffer, offset);
                }
            }
        }
        r.finish(std::iter::once((ranges[4], output)))
    }
}
