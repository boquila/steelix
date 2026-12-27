//! Upload fixed-plan constants and support restoring them for portable WGPU.
use super::{Plan, Result, ensure, vk, w};
use crate::gpu::upload::STAGING_BYTES;
use std::sync::mpsc::sync_channel;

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
        .filter_map(|(id, (slot, region))| {
            slot.initial
                .take()
                .map(|data| (region.offset, (id, data, region.range)))
        });
    crate::gpu::upload::weights(
        device,
        queue,
        storage,
        total,
        constants,
        |(id, data, len), scratch| upload_bytes(data, filters.get(id), *len, scratch),
    )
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
