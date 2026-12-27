//! Write Vulkan dispatch sizes in the same scan that counts distinct rows.
//! The table travels with the row map, so both have identical lifetimes.
use super::{Command, Kernel, Plan};
use crate::{backend::Op, gpu::runs};
use ash::vk;

#[derive(Default)]
pub(super) struct Dispatches {
    map: usize,
    first: usize,
    pub(super) widths: Vec<usize>,
}

fn shape(command: &Command<'_>) -> Option<(usize, usize)> {
    let step = match command.kernel {
        Kernel::Compact(step) => step,
        Kernel::Bfloat(step, store) | Kernel::Projection(step, store) if store.compact() => step,
        _ => return None,
    };
    let Op::MatMul { m, n, .. } = step.op else {
        return None;
    };
    Some((m, n))
}

impl Dispatches {
    pub(super) fn reserve(p: &mut Plan, commands: &[Command<'_>]) -> Self {
        let Some((map, rows, first)) = commands.iter().find_map(|s| {
            if let Kernel::RowIndex { rows, tokens } = s.kernel {
                Some((s.dst, rows, runs::index_size(rows, tokens)))
            } else {
                None
            }
        }) else {
            return Self::default();
        };
        let mut widths = Vec::new();
        for cmd in commands {
            if let Some((m, n)) = shape(cmd) {
                assert_eq!(m, rows);
                assert_eq!(cmd.src.last(), Some(&map));
                if !widths.contains(&n) {
                    widths.push(n);
                }
            }
        }
        assert_eq!(p.slots[map].size, first);
        p.slots[map].size += widths.len() * 3;
        Self { map, first, widths }
    }

    pub(super) fn offset(
        &self,
        step: &Command<'_>,
        ranges: &[vk::DescriptorBufferInfo],
    ) -> Option<u64> {
        let (_, n) = shape(step)?;
        let i = self.widths.iter().position(|&w| w == n)?;
        let offset = (self.first + 3 * i) as u64 * 4;
        let region = ranges[self.map];
        assert!(offset + 12 <= region.range);
        Some(region.offset + offset)
    }
}

#[test]
#[ignore = "requires a Vulkan WGPU adapter"]
fn scan_dispatches_both_grid_orders_and_updates_on_replay() -> crate::Result<()> {
    use crate::{
        backend::{Executable, Slot, Step},
        gpu::Wgpu,
    };
    let (adapter, device, queue) = Wgpu::open()?;
    let info = adapter.get_info();
    if info.backend != wgpu::Backend::Vulkan {
        return Ok(());
    }

    let (m, k, tokens) = (384, 32, 128);
    let len = runs::index_size(m, tokens);
    let slot = |size| Slot {
        size,
        initial: None,
    };
    let zeros = |size| Slot {
        size,
        initial: Some(vec![0.; size]),
    };
    let mut p = Plan {
        slots: vec![slot(m * k), zeros(m), zeros(m * tokens), slot(m), slot(len)],
        steps: vec![],
        input: 0,
        input_shape: vec![m, k],
        // Expose the two records from the extended map in the test only.
        outputs: vec![4],
        output_shapes: vec![vec![len + 6]],
    };
    let mut steps = Vec::new();
    for n in [256, 4096, 256] {
        let w = p.slots.len();
        let mut weights = zeros(k * n);
        weights.initial.as_mut().unwrap()[..n].fill(1.);
        p.slots.extend([weights, slot(m * n)]);
        steps.push(Step {
            op: Op::MatMul { m, k, n },
            src: vec![0, w],
            dst: w + 1,
            len: m * n,
        });
        p.outputs.push(w + 1);
        p.output_shapes.push(vec![m, n]);
    }
    let mut commands = Vec::from(runs::map([0, 1, 2], 3, m, tokens, 1, k));
    for step in &steps {
        commands.push(Command {
            kernel: Kernel::Compact(step),
            src: vec![0, step.src[1], 4].into(),
            dst: step.dst,
        });
    }
    // Only the activation buffer fits. The map contains indirect
    // dispatch records whose offsets must move with the activations.
    let mut limits = device.limits();
    limits.max_buffer_size = 7 << 20;
    let layout = super::Layout::plan(&p, &commands, &limits)?.unwrap();
    assert!(layout.size > limits.max_buffer_size);
    let mut exec = super::compile_with_limits(
        &mut p,
        &commands,
        &device,
        &queue,
        &info.name,
        &limits,
        |d, i, o| super::Cache::default().pair(d, i, o),
    )?
    .unwrap();
    assert_eq!(p.slots[4].size, len + 6);
    let mut x = vec![0.; m * k];
    for count in [31usize, 32, 33, 31] {
        // Each of the last two sequences forces exactly one new run.
        for i in 0..m {
            x[i * k] = 1. + i.min(count - 3) as f32;
        }
        let result = exec.run_borrowed(&x, &mut [])?;
        let map: Vec<_> = result[0].as_slice().iter().map(|v| v.to_bits()).collect();
        let groups = count.div_ceil(32) as u32;
        assert_eq!(map[0], count as u32);
        assert_eq!(map[len - 1], count as u32);
        assert_eq!(&map[len..], &[4, groups, 1, groups, 64, 1]);
        for (tensor, n) in result[1..].iter().zip([256, 4096, 256]) {
            for (i, row) in tensor.as_slice().chunks_exact(n).enumerate() {
                assert!(row.iter().all(|&z| z == x[i * k]));
            }
        }
    }
    Ok(())
}
