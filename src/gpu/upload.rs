//! Stream constants in bounded pages. The CPU fills one while WGPU
//! uploads the other. The iterator releases each source after its copy.
use super::{Result, w};
use std::sync::mpsc::sync_channel;

pub(super) const STAGING_BYTES: usize = 8 << 20;
const PAGE: usize = STAGING_BYTES / 2;

// Allocate both pages before taking constants so queue writes remain a fallback.
fn page(device: &w::Device, mapped: bool, bytes: usize) -> Option<w::Buffer> {
    let scope = super::ErrorScopes::new(device);
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: bytes as u64,
        usage: w::BufferUsages::MAP_WRITE | w::BufferUsages::COPY_SRC,
        mapped_at_creation: mapped,
    });
    scope.check().ok()?;
    Some(buffer)
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn invalid_allocation_does_not_poison_the_device() -> Result<()> {
    let (_, device, _) = super::Wgpu::open()?;
    // A mapped buffer requires a multiple of four bytes.
    assert!(page(&device, true, 3).is_none());
    let valid = page(&device, true, 4).expect("valid allocation after failure");
    valid.unmap();
    Ok(())
}

pub(crate) fn weights<T, S: Default>(
    device: &w::Device,
    queue: &w::Queue,
    storage: &w::Buffer,
    total: u64,
    constants: impl Iterator<Item = (u64, T)>,
    mut unpack: impl for<'a> FnMut(&'a T, &'a mut S) -> Result<&'a [u8]>,
) -> Result<()> {
    let mut scratch = S::default();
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
        for (mut offset, data) in constants {
            let mut input = unpack(&data, &mut scratch)?;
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
        for (mut offset, data) in constants {
            let input = unpack(&data, &mut scratch)?;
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
