//! Session creation only. A single mapped WGPU buffer serves all large
//! weight uploads. No raw Vulkan handles are used until the final poll.
use super::{Plan, Result, ensure, vk, w};
use std::sync::mpsc::sync_channel;

const PAGE: usize = 8 << 20;

// A reusable staging allocation is optional. Only try it when there is
// more than a page to upload, before taking any host-side constants.
fn page(device: &w::Device) -> Option<w::Buffer> {
    let oom = device.push_error_scope(w::ErrorFilter::OutOfMemory);
    let validation = device.push_error_scope(w::ErrorFilter::Validation);
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: PAGE as u64,
        usage: w::BufferUsages::MAP_WRITE | w::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    let invalid = pollster::block_on(validation.pop());
    let exhausted = pollster::block_on(oom.pop());
    (invalid.is_none() && exhausted.is_none()).then_some(buffer)
}

pub(super) fn upload(
    p: &mut Plan,
    ranges: &[vk::DescriptorBufferInfo],
    filters: &std::collections::HashMap<usize, [usize; 2]>,
    device: &w::Device,
    queue: &w::Queue,
    storage: &w::Buffer,
) -> Result<()> {
    // All ranges fit in the already allocated storage buffer.
    let mut total = 0u64;
    for (slot, region) in p.slots.iter().zip(ranges) {
        if let Some(data) = &slot.initial {
            ensure!(data.len() == slot.size, "invalid constant length");
            total += region.range;
        }
    }

    // Take and transform just the current filter. Drop it before
    // advancing to the next slot, also on the queue-write fallback.
    let constants = p
        .slots
        .iter_mut()
        .zip(ranges)
        .enumerate()
        .filter_map(|(id, (slot, region))| slot.initial.take().map(|data| (id, data, region)))
        .map(|(id, data, region)| -> Result<_> {
            let data = if let Some(&dims) = filters.get(&id) {
                crate::gpu::winograd::expand(dims, &data)?
            } else {
                data
            };
            ensure!(data.len() as u64 * 4 == region.range, "wrong upload size");
            Ok((data, region))
        });
    if total > PAGE as u64
        && let Some(staging) = page(device)
    {
        let (tx, rx) = sync_channel(1);
        let mut view = staging.get_mapped_range_mut(..)?;
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut used = 0;
        for entry in constants {
            let (data, region) = entry?;
            let mut offset = region.offset;
            let mut bytes = bytemuck::cast_slice::<f32, u8>(&data);
            while !bytes.is_empty() {
                if used == PAGE {
                    // Submit only after unmapping and wait for the completed
                    // copy and a successful remap before overwriting this page.
                    drop(view);
                    staging.unmap();
                    queue.submit([encoder.finish()]);
                    let done = tx.clone();
                    staging.map_async(w::MapMode::Write, .., move |result| {
                        let _ = done.send(result);
                    });
                    device.poll(w::PollType::wait_indefinitely())?;
                    rx.recv()??;
                    view = staging.get_mapped_range_mut(..)?;
                    encoder = device.create_command_encoder(&Default::default());
                    used = 0;
                }
                // Tensor sizes, offsets and page boundaries are four-byte
                // aligned. A constant can cross any number of pages.
                let count = bytes.len().min(PAGE - used);
                view.slice(used..used + count)
                    .copy_from_slice(&bytes[..count]);
                encoder.copy_buffer_to_buffer(&staging, used as u64, storage, offset, count as u64);
                bytes = &bytes[count..];
                used += count;
                offset += count as u64;
            }
        }
        drop(view);
        staging.unmap();
        queue.submit([encoder.finish()]);
    } else {
        let mut pending = 0;
        for entry in constants {
            let (data, region) = entry?;
            let mut offset = region.offset;
            for chunk in bytemuck::cast_slice::<f32, u8>(&data).chunks(PAGE) {
                queue.write_buffer(storage, offset, chunk);
                offset += chunk.len() as u64;
                pending += chunk.len();
                if pending >= PAGE {
                    queue.submit([]);
                    device.poll(w::PollType::wait_indefinitely())?;
                    pending = 0;
                }
            }
        }
        queue.submit([]);
    }
    device.poll(w::PollType::wait_indefinitely())?;
    Ok(())
}

// Coherent I/O maps are optional. If the driver declines them, recover the
// uploaded constants for portable WGPU. Winograd slots now contain the full
// transform and finish() will leave them alone. Never read scratch regions.
pub(super) fn restore(
    p: &mut Plan,
    ranges: &[vk::DescriptorBufferInfo],
    prefix: u64,
    device: &w::Device,
    queue: &w::Queue,
    storage: &w::Buffer,
) -> Result<()> {
    for (slot, region) in p.slots.iter_mut().zip(ranges) {
        if region.range == 0 || region.offset >= prefix {
            continue;
        }
        ensure!(
            region.range <= prefix - region.offset,
            "invalid constant range"
        );
        let mut data = vec![0f32; region.range as usize / 4];
        let mut offset = region.offset;
        for chunk in bytemuck::cast_slice_mut::<f32, u8>(&mut data).chunks_mut(PAGE) {
            let end = offset + chunk.len() as u64;
            let (tx, rx) = sync_channel(1);
            let oom = device.push_error_scope(w::ErrorFilter::OutOfMemory);
            let validation = device.push_error_scope(w::ErrorFilter::Validation);
            w::util::DownloadBuffer::read_buffer(
                device,
                queue,
                &storage.slice(offset..end),
                move |result| {
                    let _ = tx.send(result);
                },
            );
            let invalid = pollster::block_on(validation.pop());
            let exhausted = pollster::block_on(oom.pop());
            if let Some(error) = invalid.or(exhausted) {
                return Err(error.into());
            }
            device.poll(w::PollType::wait_indefinitely())?;
            chunk.copy_from_slice(&rx.recv()??);
            offset = end;
        }
        slot.size = data.len();
        slot.initial = Some(data);
    }
    Ok(())
}
