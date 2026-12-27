//! While the CPU fills one page, WGPU can upload the other.
//! No raw Vulkan handles are used until the final poll.
use super::{Plan, Result, ensure, vk, w};
use std::sync::mpsc::sync_channel;

const STAGING_BYTES: usize = 8 << 20;
const PAGE: usize = STAGING_BYTES / 2;

// Allocate both pages before taking constants so queue writes remain a fallback.
fn page(device: &w::Device, mapped: bool, bytes: usize) -> Option<w::Buffer> {
    let oom = device.push_error_scope(w::ErrorFilter::OutOfMemory);
    let validation = device.push_error_scope(w::ErrorFilter::Validation);
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: bytes as u64,
        usage: w::BufferUsages::MAP_WRITE | w::BufferUsages::COPY_SRC,
        mapped_at_creation: mapped,
    });
    let invalid = pollster::block_on(validation.pop());
    let exhausted = pollster::block_on(oom.pop());
    (invalid.is_none() && exhausted.is_none()).then_some(buffer)
}

fn upload_bytes<'a>(
    data: &'a [f32],
    dims: Option<&[usize; 2]>,
    expected: u64,
    scratch: &'a mut Vec<f32>,
) -> Result<&'a [u8]> {
    let values = if let Some(&shape) = dims {
        crate::gpu::winograd::expand_into(shape, data, scratch)?;
        scratch.as_slice()
    } else {
        data
    };
    ensure!(values.len() as u64 * 4 == expected, "wrong upload size");
    Ok(bytemuck::cast_slice(values))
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

    // Release each original constant after copying it. Reuse the expanded
    // filter storage across slots, including on the queue-write fallback.
    let constants = p
        .slots
        .iter_mut()
        .zip(ranges)
        .enumerate()
        .filter(|(_, (_, region))| region.range > 0)
        .filter_map(|(id, (slot, region))| slot.initial.take().map(|data| (id, data, region)));
    let mut scratch = Vec::new();
    // Keep two upload pages within half the weight size. For small
    // uploads both pages then fit in one 4 MiB Vulkan allocation.
    let bytes = if total < (4 * PAGE) as u64 {
        PAGE / 2
    } else {
        PAGE
    };
    if total > STAGING_BYTES as u64
        && let Some(mut staging) = page(device, true, bytes)
        && let Some(mut spare) = page(device, false, bytes)
    {
        let (tx, rx) = sync_channel(1);
        let mut view = staging.get_mapped_range_mut(..)?;
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut used = 0;
        for (id, data, region) in constants {
            let mut input = upload_bytes(&data, filters.get(&id), region.range, &mut scratch)?;
            let mut offset = region.offset;
            while !input.is_empty() {
                if used == bytes {
                    drop(view);
                    staging.unmap();
                    // Wait for the previous copy before reusing its page.
                    let done = tx.clone();
                    spare.map_async(w::MapMode::Write, .., move |result| {
                        let _ = done.send(result);
                    });
                    device.poll(w::PollType::wait_indefinitely())?;
                    rx.recv()??;
                    queue.submit([encoder.finish()]);
                    std::mem::swap(&mut staging, &mut spare);
                    view = staging.get_mapped_range_mut(..)?;
                    encoder = device.create_command_encoder(&Default::default());
                    used = 0;
                }
                // Tensor sizes, offsets and page boundaries are four-byte
                // aligned. A constant can cross any number of pages.
                let count = input.len().min(bytes - used);
                view.slice(used..used + count)
                    .copy_from_slice(&input[..count]);
                encoder.copy_buffer_to_buffer(&staging, used as u64, storage, offset, count as u64);
                input = &input[count..];
                used += count;
                offset += count as u64;
            }
        }
        drop(view);
        staging.unmap();
        queue.submit([encoder.finish()]);
    } else {
        let mut pending = 0;
        for (id, data, region) in constants {
            let input = upload_bytes(&data, filters.get(&id), region.range, &mut scratch)?;
            let mut offset = region.offset;
            for chunk in input.chunks(STAGING_BYTES) {
                queue.write_buffer(storage, offset, chunk);
                offset += chunk.len() as u64;
                pending += chunk.len();
                if pending >= STAGING_BYTES {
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
        for chunk in bytemuck::cast_slice_mut::<f32, u8>(&mut data).chunks_mut(STAGING_BYTES) {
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

#[test]
fn filter_upload_reuses_storage_and_overwrites_every_coefficient() -> Result<()> {
    let mut scratch = Vec::new();
    let mut allocation = None;
    for shape @ [k, n] in [[64, 64], [32, 32], [32, 64]] {
        let data = vec![1. / k as f32; 9 * k * n];
        let expected = crate::gpu::winograd::expand(shape, &data)?;
        scratch.fill(f32::NAN);
        let bytes = upload_bytes(
            &data,
            Some(&shape),
            (expected.len() * 4) as u64,
            &mut scratch,
        )?;
        assert_eq!(bytes, bytemuck::cast_slice::<f32, u8>(&expected));
        let current = (scratch.as_ptr(), scratch.capacity());
        assert_eq!(*allocation.get_or_insert(current), current);
    }
    let raw = [-0.0, 1.0];
    let bytes = upload_bytes(&raw, None, 8, &mut scratch)?;
    assert_eq!(bytes.as_ptr(), raw.as_ptr().cast());
    assert!(upload_bytes(&raw, None, 4, &mut scratch).is_err());
    Ok(())
}
