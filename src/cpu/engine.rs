#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use super::weights::Format;
use super::weights::Packing;
use super::{copy, dispatch};
use crate::{Result, backend::*, value::Tensor};
use rayon::prelude::*;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
vectorized!();
mod fourier;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod gate;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod heads;
mod memory;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
pub(super) mod ops;
mod pipeline;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod post;
mod sequence;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod stitch;
mod traffic;
mod transform;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use super::pack;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod simd;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) use simd::{
    attention_rows,
    gather::gather_rows,
    temporal::{convolve_rows, short_matrix, snake_row},
};

pub(super) struct Cpu {
    pub threads: usize,
}
#[derive(Clone, Copy)]
enum Kernel {
    Generic,
    Gather,
    CheckedRemap(usize),
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    NeonConv,
    Slice(usize),
    Magnitude(fourier::Magnitude),
    ResizeConcat,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Stitch {
        start: usize,
        pitch: usize,
        sigmoid: bool,
    },
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Joined,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Upsample(usize),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Subpixel(usize),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    ChannelsFirst,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Vectorized,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Rotated(heads::Layout),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    SplitHeads(usize),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Interleaved(usize),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Pool(usize),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Window {
        groups: usize,
        heads: usize,
    },
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Projected(post::Finish, Panels),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    SwiGlu,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Projection(Panels),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Compact(gate::Part, Panels),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Prefix(usize),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    NormResidual(crate::backend::post::Residual),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    TanhGeluGate {
        gate_first: bool,
    },
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Winograd,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Transpose {
        rows: usize,
        cols: usize,
    },
}
enum Entry {
    Copy,
    Views,
    Permute(Op),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Planar(Box<simd::stem::Planar>),
}
struct Runner {
    pool: dispatch::Dispatch,
    slots: Vec<Vec<f32>>,
    steps: Vec<memory::Command>,
    kernels: Vec<Kernel>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    scratch: Vec<f32>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    row_map: simd::projection::RowMap,
    input: memory::Target,
    input_transform: Entry,
    bound: Vec<(usize, usize)>,
    copied: Vec<(usize, usize)>,
}
// Integer max over magnitudes vectorizes and catches NaNs as well as infinities.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn magnitude_bits(values: &[f32]) -> u32 {
    #[inline]
    fn scan(values: &[f32]) -> u32 {
        values.iter().map(|x| x.abs().to_bits()).fold(0, u32::max)
    }
    vectorized! {
        fn native(values: &[f32]) -> u32 {
            scan(values)
        }
    }
    if v::enabled() {
        // SAFETY: the CPU supports the vector width used by this engine.
        unsafe { native(values) }
    } else {
        scan(values)
    }
}

// Dense tiles multiply by zero at the border. Fall back to skipping taps
// if that product could introduce NaN or erase a negative zero.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn safe_padding(c: Conv, slots: &[Slot], src: &[usize]) -> bool {
    if c.groups != 1
        || (0..2).all(|axis| {
            c.pad[axis] == 0
                && c.output[axis + 1]
                    .saturating_sub(1)
                    .saturating_mul(c.stride[axis])
                    .saturating_add(c.kernel[axis])
                    <= c.input[axis + 1]
        })
    {
        return true;
    }
    let (Some(w), Some(b)) = (&slots[src[1]].initial, &slots[src[2]].initial) else {
        return false;
    };
    magnitude_bits(w) < f32::INFINITY.to_bits()
        && b.iter().all(|v| v.to_bits() != (-0.0f32).to_bits())
}

// A fourth input on imported CPU convolutions supplies a residual in
// output order. Keep the sum after the convolution and before ReLU.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn fuse_residuals(graph: &mut Plan) {
    let uses = graph.uses();
    let mut steps = Vec::<Step>::with_capacity(graph.steps.len());
    for step in std::mem::take(&mut graph.steps) {
        if let Some(last) = steps.last_mut()
            && let Op::Conv(c) = &mut last.op
            && matches!(c.activation, Activation::Identity)
            && uses[last.dst] == 1
            && step.len == last.len
        {
            if let Op::Binary {
                kind: Binary::Add,
                shape,
                a,
                b,
            } = &step.op
                && simd::wide(*c)
                && graph.slots[last.src[1]].initial.is_some()
                && last.src.len() == 3
                && a == b
                && shape
                    .iter()
                    .zip(a)
                    .all(|(&n, &stride)| n == 1 || stride != 0)
                && let Some(i) = step.src.iter().position(|&id| id == last.dst)
                && safe_padding(*c, &graph.slots, &last.src)
            {
                last.src.push(step.src[1 - i]);
                last.dst = step.dst;
                continue;
            }
            if matches!(step.op, Op::Unary(Activation::Relu)) && step.src[0] == last.dst {
                c.activation = Activation::Relu;
                last.dst = step.dst;
                continue;
            }
        }
        steps.push(step);
    }
    graph.steps = steps;
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Panels {
    Direct,
    Whole48,
    Whole64,
    Strip32,
    Strip128,
    Paired(simd::projection::Slabs),
}

// A retained matrix still has its original logical size before packing.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn matrix(slot: &Slot, k: usize, n: usize) -> bool {
    k.checked_mul(n) == Some(slot.size)
        && slot
            .initial
            .as_ref()
            .is_some_and(|x| x.is_empty() || x.len() == slot.size)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn panels(m: usize, k: usize, n: usize, workers: usize) -> Panels {
    if m >= 128
        && k >= 768
        && n >= 512
        && n.is_multiple_of(64)
        && let Some(rows) = simd::projection::Slabs::plan(m, n / 64, workers)
        && rows.has_full_blocks()
    {
        Panels::Paired(rows)
    } else if (128..512).contains(&m) && k >= 768 && n.is_multiple_of(256) {
        if k >= 1024 && n.is_multiple_of(1024) {
            Panels::Strip128
        } else {
            Panels::Strip32
        }
    } else {
        Panels::Direct
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn packed_projection(
    kernel: Kernel,
    [m, k, n]: [usize; 3],
    workers: usize,
    masked: bool,
    words: usize,
) -> Kernel {
    // A fused store already chose its layout before the graph was lowered.
    let mut layout = match kernel {
        Kernel::Projected(_, layout) => layout,
        _ => panels(m, k, n, workers),
    };
    // For ordinary FP32 panels, keep a whole output band in registers
    // through K when its weights fit in 512 KiB and bands divide evenly
    // across workers. Keep row splits, K strips and compressed weights as planned.
    if layout == Panels::Direct
        && !masked
        && m >= 128
        && (256..=2048).contains(&k)
        && n >= 256
        && n.is_multiple_of(32)
        && k.checked_mul(n) == Some(words)
        && words < 16 * 1024 * 1024
    {
        if n.is_multiple_of(64) && (n / 64).is_multiple_of(workers) {
            layout = Panels::Whole64;
        } else if n.is_multiple_of(48) && (n / 48).is_multiple_of(workers) {
            layout = Panels::Whole48;
        }
    }
    // Skipped rows still use the original packed panels. Only the dense
    // fallback of a shared row scan takes the new schedule.
    match kernel {
        Kernel::Projected(op, _) => Kernel::Projected(op, layout),
        Kernel::Compact(part, _) => Kernel::Compact(part, layout),
        _ if masked && gate::eligible(m, k, n) => Kernel::Compact(gate::Part::First, layout),
        _ => Kernel::Projection(layout),
    }
}

impl Cpu {
    #[cfg(test)]
    pub(super) fn compile_imported(&self, plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        self.compile_with(plan, &mut Packing::default())
    }

    pub(super) fn compile_with(
        &self,
        mut plan: ImportedPlan,
        packing: &mut Packing,
    ) -> Result<Box<dyn Executable>> {
        ops::fuse_scales(&mut plan.0);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if v::enabled() {
            attention::fuse_transposed(&mut plan.0);
            rotary::fuse(&mut plan.0);
            crate::backend::attention::fuse(&mut plan.0);
            crate::backend::post::fuse(&mut plan.0);
            fuse_residuals(&mut plan.0);
        }
        // A sole input permutation can read the caller's slice directly.
        // Match before reuse, when input and temporary slots are distinct.
        let graph = &mut plan.0;
        let transform = if let Some(first) = graph.steps.first()
            && matches!(first.op, Op::Permute { .. })
            && first.src == [graph.input]
            && !graph.outputs.contains(&graph.input)
            && !graph.steps[1..]
                .iter()
                .any(|s| s.src.contains(&graph.input))
        {
            graph.input = first.dst;
            let op = graph.steps.remove(0).op;
            // The RGB stem packs its first pair into the input kernel. It
            // may become eligible only after increasing the batch size.
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if v::enabled()
                && let [a, b, ..] = graph.steps.as_slice()
                && matches!(a.op, Op::Conv(c) if c.input[3] == 3 && c.stride == [2, 2])
                && matches!(b.op, Op::Conv(c) if c.stride == [2, 2])
            {
                packing.exclude(a.src[1])?;
                packing.exclude(b.src[1])?;
            }
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let entry = if v::enabled()
                && let Some(filter) = simd::stem::Planar::take(graph, &op)
            {
                Entry::Planar(Box::new(filter))
            } else {
                Entry::Permute(op)
            };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let entry = Entry::Permute(op);
            entry
        } else {
            Entry::Copy
        };
        let inputs = if matches!(transform, Entry::Copy) {
            memory::input_views(graph)
        } else {
            Vec::new()
        };
        let transform = if inputs.is_empty() {
            transform
        } else {
            Entry::Views
        };
        let mut kernels = traffic::fuse(graph);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if v::enabled() {
            stitch::fuse(graph, &mut kernels);
            post::fuse(graph, &mut kernels, self.threads);
            simd::transpose::fuse(graph, &mut kernels);
            gate::fuse(graph, &mut kernels);
            heads::interleave(graph, &mut kernels);
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let mut kernels = heads::fuse(graph, kernels);
        pipeline::group(graph, &mut kernels);
        let layout = memory::Layout::imported(&mut plan.0, &kernels, inputs)?;
        self.build(plan.0, transform, kernels, layout, packing)
    }

    #[cfg(test)]
    fn compile(&self, p: &Plan) -> Result<Box<dyn Executable>> {
        self.compile_owned(p.clone())
    }

    pub(super) fn compile_owned(&self, p: Plan) -> Result<Box<dyn Executable>> {
        let (io, lookups) = p.direct_io()?;
        let mut kernels = vec![Kernel::Generic; p.steps.len()];
        for (i, width) in lookups {
            if matches!(p.steps[i].op, Op::Remap { .. }) {
                kernels[i] = Kernel::CheckedRemap(width);
            }
        }
        Ok(io.wrap(self.build(
            p,
            Entry::Copy,
            kernels,
            memory::Layout::default(),
            &mut Packing::default(),
        )?))
    }

    #[allow(unused_mut)]
    fn build(
        &self,
        mut p: Plan,
        input_transform: Entry,
        mut kernels: Vec<Kernel>,
        mut layout: memory::Layout,
        packing: &mut Packing,
    ) -> Result<Box<dyn Executable>> {
        #[cfg(not(target_family = "wasm"))]
        let pool = super::pool(self.threads)?;
        #[cfg(target_family = "wasm")]
        anyhow::ensure!(self.threads <= 1, "browser CPU supports one thread");
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let mut scratch = if let Entry::Planar(ref plan) = input_transform {
            plan.scratch_len(pool.current_num_threads())
        } else {
            0
        };
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        // Enter the session pool once for the full packing pass.
        pool.install(|| -> Result<()> {
            if !v::enabled() {
                return Ok(());
            }
            // Masked sequences often contain runs of identical padded rows.
            // Scan standalone projections only when attention uses a mask.
            // Multi-projection groups can amortize the scan on their own.
            let masked = p
                .steps
                .iter()
                .any(|s| matches!(s.op, Op::MultiHeadAttention { .. }));
            let uses = p.uses();
            let mut shared = std::collections::HashMap::new();
            for (index, s) in p.steps.iter_mut().enumerate() {
                if matches!(kernels[index], Kernel::Generic)
                    && let Op::Permute { shape, strides } = &s.op
                    && let Some(kernel) = heads::transpose_layout(shape, strides, s.len)
                {
                    kernels[index] = kernel;
                    continue;
                }
                if matches!(kernels[index], Kernel::SplitHeads(_))
                    && let Op::Attention64 { tokens, .. } = s.op
                {
                    let head = tokens * 64;
                    scratch =
                        scratch.max(3 * head * (s.len / head).min(pool.current_num_threads()));
                    continue;
                }
                if let Op::DepthTranspose {
                    input: [b, h, w, c],
                    output,
                } = s.op
                    && c.is_multiple_of(16)
                    && h.checked_mul(2) == Some(output[1])
                    && w.checked_mul(2) == Some(output[2])
                    && output[0] == b
                    && output[3] == c
                    && uses[s.src[1]] == 1
                    && let Some(weights) = &mut p.slots[s.src[1]].initial
                    && c.checked_mul(16) == Some(weights.len())
                {
                    simd::transpose::pack(weights);
                    if !matches!(kernels[index], Kernel::Joined) {
                        kernels[index] = Kernel::Vectorized;
                    }
                    continue;
                }
                if let Op::LayerNorm { width, .. } = s.op
                    && width >= 32
                    && width.is_multiple_of(16)
                {
                    kernels[index] = Kernel::Vectorized;
                    continue;
                }
                if matches!(kernels[index], Kernel::TanhGeluGate { .. } | Kernel::SwiGlu) {
                    // Both weights are private and both widths fill complete panels.
                    let Op::MatMul { k, n, .. } = s.op else {
                        unreachable!()
                    };
                    for &id in &s.src[1..3] {
                        let w = p.slots[id].initial.as_mut().unwrap();
                        let range = packing.pack(id, Format::Projection(k, n), || {
                            pack::projection::<{ v::NARROW }>(w, k, n, k * n)
                        })?;
                        layout.packed(id, range);
                    }
                    continue;
                }
                let projection = match s.op {
                    Op::MatMul { m, k, n } => Some((m, k, n)),
                    Op::MaxProjection { rows, k, n }
                        if n > 0 && rows == 64 && s.len.is_multiple_of(n) =>
                    {
                        Some((s.len / n, k, n))
                    }
                    _ => None,
                };
                // Narrow row selections still benefit from parallel packed
                // columns when both matrix dimensions are wide.
                if let Some((m, k, n)) = projection
                    && !matches!(kernels[index], Kernel::Window { .. })
                    && n >= 32
                    && (m >= 8
                        || matches!(s.op, Op::MaxProjection { .. })
                        || m > 0 && k >= 192 && n >= 192)
                    && uses[s.src[1]] == 1
                    && k > 0
                    && let Some(weights) = &mut p.slots[s.src[1]].initial
                    && (k.checked_mul(n) == Some(weights.len())
                        || packing.previous(s.src[1]).is_some())
                    && m.checked_mul(n) == Some(s.len)
                    && let Some(capacity) = n
                        .checked_next_multiple_of(32)
                        .and_then(|v| v.checked_mul(k))
                {
                    let range = packing.pack(s.src[1], Format::Projection(k, n), || {
                        pack::projection::<{ v::NARROW }>(weights, k, n, capacity)
                    })?;
                    let words = range.len();
                    layout.packed(s.src[1], range);
                    kernels[index] = if matches!(s.op, Op::MatMul { .. }) {
                        packed_projection(
                            kernels[index],
                            [m, k, n],
                            pool.current_num_threads(),
                            masked,
                            words,
                        )
                    } else {
                        Kernel::Vectorized
                    };
                }
                if let Op::Conv(mut c) = s.op {
                    if matches!(kernels[index], Kernel::Generic) && s.src.len() == 3 {
                        if !safe_padding(c, &p.slots, &s.src) {
                            // Retain the original values for the next padding check.
                            packing.exclude(s.src[1])?;
                            continue;
                        }
                        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                        if neon::eligible(c) {
                            kernels[index] = Kernel::NeonConv;
                            continue;
                        }
                    }
                    // NHWC stores each horizontal stride as one contiguous channel
                    // block, even when adjacent windows overlap.
                    let stride = c.stride[1];
                    if c.groups == 1
                        && stride > 1
                        && c.kernel[1].is_multiple_of(stride)
                        && c.pad[1] == 0
                        && c.input[2].is_multiple_of(stride)
                        && c.input[3] <= 4096 / stride
                    {
                        c.input[2] /= stride;
                        c.input[3] *= stride;
                        c.kernel[1] /= stride;
                        c.stride[1] = 1;
                        s.op = Op::Conv(c);
                    }
                    if c.groups != 1 {
                        if c.groups == c.input[3] && c.groups == c.output[3] {
                            kernels[index] = Kernel::Vectorized;
                        }
                        continue;
                    }
                    if !c.output[3].is_multiple_of(8) && !simd::wide(c) {
                        continue;
                    }
                    let id = s.src[1];
                    let Some(weights) = p.slots[id].initial.as_mut() else {
                        // Custom plans may supply weights at runtime. Keep their original layout.
                        continue;
                    };
                    if matches!(kernels[index], Kernel::Generic) {
                        kernels[index] = Kernel::Vectorized;
                    }
                    if uses[id] == 1
                        && simd::winograd::eligible(c)
                        && packing.winograd(id, c, weights, simd::winograd::pack)?
                    {
                        scratch = scratch.max(simd::winograd::size(c, pool.current_num_threads()));
                        kernels[index] = Kernel::Winograd;
                        continue;
                    }
                    let n = c.output[3];
                    // A single complete panel already has the required order.
                    if matches!(n, 8 | 16 | 32) {
                        continue;
                    }
                    if let Some(&slot) = shared.get(&(id, n, simd::wide(c))) {
                        s.src[1] = slot;
                        continue;
                    }
                    let width = if (simd::wide(c) && n > 16) || n.is_multiple_of(32) {
                        32
                    } else if n.is_multiple_of(16) {
                        16
                    } else {
                        8
                    };
                    let dense = |data: &[f32]| match width {
                        32 => pack::dense::<32>(data, n),
                        16 => pack::dense::<16>(data, n),
                        _ => pack::dense::<8>(data, n),
                    };
                    let range = if uses[id] == 1 {
                        packing.pack(id, Format::Convolution(n, width), || {
                            let (panels, range) = dense(weights);
                            *weights = panels;
                            range
                        })?
                    } else {
                        // Other consumers may require the original layout.
                        let (panels, range) = dense(weights);
                        s.src[1] = p.slots.len();
                        shared.insert((id, n, simd::wide(c)), s.src[1]);
                        p.slots.push(Slot {
                            size: range.len(),
                            initial: Some(panels),
                        });
                        range
                    };
                    layout.packed(s.src[1], range);
                }
            }
            Ok(())
        })?;
        packing.resolve(&p, |slot, range| layout.retained(slot, range))?;
        let (input, steps) = layout.lower(&mut p, &mut kernels)?;
        // Borrow session-owned result buffers as working storage. Constants,
        // aliases and oversized slots stay in the arena and use a readback copy.
        let (mut bound, mut copied) = (Vec::new(), Vec::new());
        for (i, &id) in p.outputs.iter().enumerate() {
            let slot = &mut p.slots[id];
            if slot.initial.is_none()
                && p.outputs.iter().filter(|&&s| s == id).count() == 1
                && p.output_shapes
                    .get(i)
                    .and_then(|shape| shape.iter().try_fold(1usize, |x, &v| x.checked_mul(v)))
                    == Some(slot.size)
            {
                slot.size = 0;
                bound.push((i, id));
            } else {
                copied.push((i, id));
            }
        }
        let slots = p
            .slots
            .into_iter()
            .map(|s| s.initial.unwrap_or_else(|| vec![0.; s.size]))
            .collect();
        Ok(Box::new(Runner {
            #[cfg(not(target_family = "wasm"))]
            pool: dispatch::Dispatch::new(pool),
            #[cfg(target_family = "wasm")]
            pool: dispatch::Dispatch,
            slots,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            row_map: simd::projection::RowMap::new(
                steps
                    .iter()
                    .zip(&kernels)
                    .filter_map(|(step, kernel)| match (&step.op, kernel) {
                        (
                            Op::MatMul { m, .. },
                            Kernel::Compact(..) | Kernel::TanhGeluGate { .. },
                        ) => Some(*m),
                        _ => None,
                    })
                    .max()
                    .unwrap_or_default(),
            ),
            steps,
            kernels,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            scratch: vec![0.; scratch],
            input,
            input_transform,
            bound,
            copied,
        }))
    }
}
// A kernel can unwind while the output vectors serve as temporary slots.
// Track only the completed swaps so even a failed binding is reversible.
struct OutputBuffers<'a> {
    slots: &'a mut [Vec<f32>],
    outputs: &'a mut [Tensor],
    bound: &'a [(usize, usize)],
}

impl<'a> OutputBuffers<'a> {
    fn bind(
        slots: &'a mut [Vec<f32>],
        outputs: &'a mut [Tensor],
        pairs: &'a [(usize, usize)],
    ) -> Self {
        let mut buffers = Self {
            slots,
            outputs,
            bound: &[],
        };
        for (k, &(i, id)) in pairs.iter().enumerate() {
            std::mem::swap(&mut buffers.slots[id], &mut buffers.outputs[i].data);
            buffers.bound = &pairs[..=k];
        }
        buffers
    }
}

impl Drop for OutputBuffers<'_> {
    fn drop(&mut self) {
        for &(i, id) in self.bound.iter().rev() {
            std::mem::swap(&mut self.slots[id], &mut self.outputs[i].data);
        }
    }
}

impl Executable for Runner {
    fn batch_slots(&mut self, _access: crate::backend::BatchAccess) -> Option<&mut [Vec<f32>]> {
        Some(&mut self.slots)
    }
    fn take_batch_weights(&mut self, old: &mut dyn Executable, state: &BatchState) {
        if let Some(weights) = &state.cpu {
            weights.take(&mut self.slots, old);
        }
    }

    fn device_name(&self) -> &str {
        "CPU"
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        self.run_feeds(input, &[], outputs).map(|_| ())
    }
    fn borrows_feeds(&self) -> bool {
        matches!(self.input_transform, Entry::Views)
    }
    fn run_feeds<'a>(
        &'a mut self,
        input: &[f32],
        feeds: &[(usize, &[f32])],
        outputs: &'a mut [Tensor],
    ) -> Result<&'a [Tensor]> {
        let mut result = Ok(());
        self.pool.infer(|| {
            let buffers = OutputBuffers::bind(&mut self.slots, outputs, &self.bound);
            let target = &mut buffers.slots[self.input.owner][self.input.range.clone()];
            match &self.input_transform {
                Entry::Views => (),
                Entry::Copy => copy(&mut target[..input.len()], input),
                Entry::Permute(op) => execute(op, |_| input, &mut target[..input.len()]),
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                Entry::Planar(filter) => unsafe { filter.run(input, target, &mut self.scratch) },
            }
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let rows = &mut self.row_map;
            for (s, &_kernel) in self.steps.iter().zip(&self.kernels) {
                let (dst, src) = s.split(buffers.slots, input, feeds);
                match (_kernel, &s.op) {
                    (Kernel::CheckedRemap(width), Op::Remap { inner }) => {
                        if src(1)[..s.len / inner]
                            .iter()
                            .any(|&v| v.fract() != 0. || v as usize >= width)
                        {
                            result = Err(anyhow::anyhow!("remap index out of bounds"));
                            return;
                        }
                        execute(&s.op, src, dst);
                        continue;
                    }
                    (Kernel::Gather, op) => {
                        result = super::gather(op, src(0), src(1), dst);
                        if result.is_err() {
                            return;
                        }
                        continue;
                    }
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    (Kernel::NeonConv, Op::Conv(c)) => {
                        neon::run(*c, src(0), src(1), src(2), &mut dst[..s.len]);
                        continue;
                    }
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    (Kernel::Prefix(width), _) => {
                        let len = rows.prefix(s.len, width);
                        execute(&s.op, src, &mut dst[..len]);
                        continue;
                    }
                    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                    (Kernel::NormResidual(side), Op::RmsNorm { width, epsilon }) => {
                        sequence::rms_residual(
                            *width,
                            *epsilon,
                            std::array::from_fn(src),
                            side,
                            dst,
                        );
                        continue;
                    }
                    (Kernel::Slice(from), Op::Permute { .. }) => {
                        let source = &src(0)[from..];
                        execute(&s.op, |_| source, &mut dst[..s.len]);
                        continue;
                    }
                    (
                        Kernel::Magnitude(magnitude),
                        Op::Fourier {
                            len,
                            hop,
                            frames,
                            signal,
                            window,
                        },
                    ) => {
                        magnitude(
                            [*len, *hop, *frames, *signal],
                            src(0),
                            window.then(|| src(1)),
                            &mut dst[..s.len],
                        );
                        continue;
                    }
                    (Kernel::ResizeConcat, Op::Resize { input, scale }) => {
                        traffic::resize_concat(*input, *scale, src(0), src(1), &mut dst[..s.len]);
                        continue;
                    }
                    _ => {}
                }
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                if !matches!(_kernel, Kernel::Generic) {
                    // SAFETY: only SIMD hosts select these kernels at load time.
                    unsafe {
                        match s.op {
                            Op::Permute { .. } => {
                                let Kernel::Transpose { rows, cols } = _kernel else {
                                    unreachable!()
                                };
                                heads::transpose(rows, cols, src(0), dst);
                            }
                            Op::MaxPool { .. } => {
                                let Kernel::Pool(from) = _kernel else {
                                    unreachable!()
                                };
                                simd::pool::run(&s.op, from, src(0), dst);
                            }
                            Op::Attention64 {
                                tokens,
                                queries,
                                scale,
                            } => {
                                if let Kernel::SplitHeads(heads) = _kernel {
                                    simd::split::run(
                                        tokens,
                                        heads,
                                        scale,
                                        [src(0), src(1), src(2)],
                                        &mut dst[..s.len],
                                        &mut self.scratch,
                                    );
                                    continue;
                                }
                                let Kernel::Interleaved(heads) = _kernel else {
                                    unreachable!()
                                };
                                simd::attention64::<6>(
                                    tokens,
                                    queries,
                                    heads,
                                    [src(0), src(1), src(2)],
                                    scale,
                                    dst,
                                )
                            }
                            Op::DepthTranspose { input, .. } => {
                                if matches!(_kernel, Kernel::Joined) {
                                    simd::transpose::run::<true>(
                                        input,
                                        src(0),
                                        src(1),
                                        src(2),
                                        &mut dst[..s.len],
                                    );
                                } else {
                                    simd::transpose::run::<false>(
                                        input,
                                        src(0),
                                        src(1),
                                        &[],
                                        &mut dst[..s.len],
                                    );
                                }
                            }
                            Op::Copy { .. } => {
                                stitch::write(&s.op, _kernel, src(0), &mut dst[..s.len])
                            }
                            Op::Conv(c) => {
                                let params = (src(2), (s.src.len() == 4).then(|| src(3)));
                                let dst = &mut dst[..s.len];
                                if let Kernel::Upsample(width) = _kernel {
                                    simd::resize::upsample(
                                        c,
                                        width,
                                        [src(0), src(3)],
                                        src(1),
                                        src(2),
                                        dst,
                                    )
                                } else if matches!(_kernel, Kernel::Joined) {
                                    let mut parts = [src(0); 4];
                                    for i in 3..s.src.len() {
                                        parts[i - 2] = src(i);
                                    }
                                    simd::joined(c, &parts[..s.src.len() - 2], src(1), src(2), dst)
                                } else if let Kernel::Subpixel(rows) = _kernel {
                                    simd::subpixel(c, rows, src(0), src(1), src(2), dst);
                                } else if matches!(_kernel, Kernel::ChannelsFirst) {
                                    simd::channels_first(c, src(0), src(1), src(2), dst);
                                } else if matches!(_kernel, Kernel::Winograd) {
                                    simd::winograd::run(
                                        c,
                                        src(0),
                                        src(1),
                                        params,
                                        dst,
                                        &mut self.scratch,
                                    );
                                } else {
                                    simd::conv(c, src(0), src(1), params, dst);
                                }
                            }
                            Op::Rotary { prefix, period, .. } => {
                                let Kernel::Rotated(layout) = _kernel else {
                                    unreachable!()
                                };
                                heads::run(
                                    layout,
                                    prefix,
                                    period,
                                    [src(0), src(1), src(2)],
                                    &mut dst[..s.len],
                                )
                            }
                            Op::LayerNorm { width, epsilon } => simd::normalize(
                                width,
                                epsilon,
                                src(0),
                                src(1),
                                src(2),
                                &mut dst[..s.len],
                            ),
                            Op::MatMul { m, k, n } => {
                                let target = &mut dst[..s.len];
                                let panels = match _kernel {
                                    Kernel::SwiGlu => {
                                        simd::projection::swiglu(
                                            [m, k, n],
                                            std::array::from_fn(src),
                                            target,
                                        );
                                        continue;
                                    }
                                    Kernel::TanhGeluGate { gate_first } => {
                                        simd::projection::gate_pair(
                                            rows,
                                            [m, k, n],
                                            [src(0), src(1), src(2)],
                                            gate_first,
                                            target,
                                        );
                                        continue;
                                    }
                                    Kernel::Window { groups, heads } => {
                                        simd::window::run(
                                            [groups, heads, m],
                                            [src(0), src(1), src(2), src(3)],
                                            (s.src.len() == 5).then(|| src(4)),
                                            target,
                                        );
                                        continue;
                                    }
                                    Kernel::Projected(op, layout) => {
                                        simd::projected(op, layout, [m, k, n], src, target);
                                        continue;
                                    }
                                    Kernel::Compact(part, _)
                                        if gate::run(
                                            part,
                                            rows,
                                            [m, k, n],
                                            src(0),
                                            src(1),
                                            target,
                                        ) =>
                                    {
                                        continue;
                                    }
                                    Kernel::Compact(_, layout) | Kernel::Projection(layout) => {
                                        layout
                                    }
                                    _ => unreachable!("missing projection schedule"),
                                };
                                simd::linear::<false>(panels, [m, k, n], src(0), src(1), target);
                            }
                            Op::MaxProjection { rows, k, n } => simd::linear::<true>(
                                Panels::Direct,
                                [s.len / n * rows, k, n],
                                src(0),
                                src(1),
                                &mut dst[..s.len],
                            ),
                            _ => unreachable!(),
                        }
                    }
                    continue;
                }
                execute(&s.op, src, &mut dst[..s.len]);
            }
            for &(i, id) in &self.copied {
                let out = &mut buffers.outputs[i].data;
                let n = out.len();
                copy(out, &buffers.slots[id][..n]);
            }
        });
        result?;
        Ok(outputs)
    }
}

fn activate(a: Activation, v: f32) -> f32 {
    match a {
        Activation::Identity => v,
        Activation::Sigmoid => 1. / (1. + (-v).exp()),
        Activation::Silu => v / (1. + (-v).exp()),
        Activation::HardSwish => v * (v * (1. / 6.) + 0.5).clamp(0., 1.),
        Activation::Relu => v.max(0.),
    }
}
pub(crate) fn index(mut i: usize, shape: &[usize], strides: &[usize]) -> usize {
    let mut j = 0;
    for (&d, &s) in shape.iter().zip(strides).rev() {
        j += i % d * s;
        i /= d;
    }
    j
}
pub(crate) fn execute<'a>(op: &Op, src: impl Fn(usize) -> &'a [f32], dst: &mut [f32]) {
    evaluate(op, src(0), &src, dst);
}

// Read the first input directly. Share one operator implementation and
// its Rayon jobs across the different closures used by import and inference.
fn evaluate<'a>(op: &Op, x: &[f32], src: &dyn Fn(usize) -> &'a [f32], dst: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if wasm::run(op, x, src, dst) {
        return;
    }
    match *op {
        Op::HalfProjection { k, n, fp16 } => {
            let weights = &src(1)[..k * n.div_ceil(32) * 16];
            #[cfg(target_arch = "x86_64")]
            let can_unpack = !fp16 || !v::NARROW || is_x86_feature_detected!("f16c");
            #[cfg(target_arch = "aarch64")]
            let can_unpack = true;
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if can_unpack && v::enabled() {
                // SAFETY: Complete 32-column panels and the matching conversion ISA.
                unsafe {
                    let shape = [dst.len() / n, k, n];
                    if fp16 {
                        simd::fp16(shape, x, weights, dst);
                    } else {
                        simd::linear::<false>(Panels::Direct, shape, x, weights, dst);
                    }
                }
                return;
            }
            dst.par_iter_mut().enumerate().for_each(|(i, out)| {
                *out = x[i / n * k..][..k]
                    .iter()
                    .enumerate()
                    .map(|(j, &a)| a * super::quant::half(weights, k, i % n, j, fp16))
                    .sum();
            });
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        Op::QuantizationRange { len } if len.is_multiple_of(16) && v::enabled() => {
            let (lo, hi) = x[..len]
                .par_chunks(32768)
                // SAFETY: Complete vectors, dispatched to the active SIMD engine.
                .map(|part| unsafe { simd::range(part) })
                .reduce(|| (0., 0.), |(lo, hi), (a, b)| (lo.min(a), hi.max(b)));
            super::quant::parameters(lo, hi, dst);
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        Op::LinearQuantization {
            width: 1, signed, ..
        } if dst.len().is_multiple_of(16) && v::enabled() => {
            let (scale, zero) = (src(1)[0], src(2)[0]);
            dst.par_chunks_mut(16384)
                .zip(x.par_chunks(16384))
                .for_each(|(dst, x)| {
                    // SAFETY: Each chunk spans complete SIMD vectors.
                    unsafe {
                        simd::quantize(&x[..dst.len()], scale, zero, signed, dst);
                    }
                });
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        Op::MatMulInteger {
            m,
            k,
            n,
            row_zero: false,
            column_zero: false,
        } if k <= super::quant::EXACT_K
            && m.is_multiple_of(4)
            && n.is_multiple_of(16)
            && v::enabled() =>
        {
            // SAFETY: The tile covers four rows in one matrix and sixteen whole columns.
            unsafe {
                simd::centered([m, k, n], x, src(1), [src(2)[0], src(3)[0]], dst);
            }
        }
        Op::PackedGather { .. }
        | Op::Gather { .. }
        | Op::GatherRows { .. }
        | Op::GatherElements { .. } => {
            super::gather(op, x, src(1), dst).expect("constant indices checked before folding")
        }
        Op::MatMulNBits { .. }
        | Op::QuantizationRange { .. }
        | Op::LinearQuantization { .. }
        | Op::PackedMatMulInteger { .. }
        | Op::MatMulInteger { .. } => super::quant::run(op, x, src, dst),
        Op::RmsNorm { width, epsilon } => sequence::rms(width, epsilon, x, src(1), dst),
        Op::CumSum { width, inner } => sequence::cumsum(width, inner, x, dst),
        Op::RotaryEmbedding {
            heads,
            width,
            positions,
        } => sequence::rotary(heads, width, positions, [x, src(1), src(2), src(3)], dst),
        Op::CacheAppend(cache) => sequence::append(cache, [x, src(1), src(2)], dst),
        Op::CausalAttention {
            cache,
            heads,
            scale,
            window,
            softcap,
        } => {
            sequence::causal(
                cache,
                heads,
                scale,
                window,
                softcap,
                [x, src(1), src(2), src(3)],
                dst,
            );
        }
        Op::MultiHeadAttention {
            batch,
            tokens,
            heads,
            kv_heads,
            width,
            scale,
        } => sequence::attention(
            [batch, tokens, heads, kv_heads, width],
            scale,
            [x, src(1), src(2), src(3)],
            dst,
        ),
        Op::GridSample { .. }
        | Op::Reduce { .. }
        | Op::LayerNorm { .. }
        | Op::TopK { .. }
        | Op::Remap { .. }
        | Op::Upsample { .. }
        | Op::UpsampleAligned { .. }
        | Op::UpsampleArgMax { .. }
        | Op::DepthTranspose { .. }
        | Op::Frames { .. }
        | Op::Fourier { .. }
        | Op::Map(_) => ops::execute(op, x, src, dst),
        Op::Conv(c) => conv(c, x, src(1), src(2), dst),
        Op::Unary(a) => {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if matches!(a, Activation::Silu | Activation::Sigmoid)
                && dst.len().is_multiple_of(16)
                && v::enabled()
            {
                // SAFETY: CPU capability checked above, full vectors only.
                unsafe { simd::sigmoid(a, x, dst) };
                return;
            }
            dst.par_iter_mut()
                .with_min_len(16384)
                .zip(x)
                .for_each(|(o, &v)| *o = activate(a, v));
        }
        Op::Where {
            ref shape,
            ref strides,
        } => {
            let (yes, no) = (src(1), src(2));
            dst.par_iter_mut()
                .with_min_len(4096)
                .enumerate()
                .for_each(|(i, v)| {
                    *v = if x[index(i, shape, &strides[0])] != 0. {
                        yes[index(i, shape, &strides[1])]
                    } else {
                        no[index(i, shape, &strides[2])]
                    }
                });
        }
        Op::Binary {
            kind,
            ref shape,
            ref a,
            ref b,
        } => {
            let y = src(1);
            let prelu = |v: f32, w: f32| if v < 0. { v * w } else { v };
            let f = |v: f32, w: f32| match kind {
                Binary::Add => v + w,
                Binary::Sub => v - w,
                Binary::Mul => v * w,
                Binary::Div => v / w,
                Binary::IntDiv => (v / w).trunc(),
                Binary::Max => v.max(w),
                Binary::PRelu => prelu(v, w),
                Binary::IntPow => v.powf(w).trunc(),
                Binary::Pow => {
                    if w == 2. {
                        v * v
                    } else {
                        v.powf(w)
                    }
                }
                Binary::GreaterEqual => (v >= w) as u8 as f32,
                Binary::Equal => (v == w) as u8 as f32,
                Binary::And => (v != 0. && w != 0.) as u8 as f32,
                Binary::Xor => ((v != 0.) ^ (w != 0.)) as u8 as f32,
                Binary::Mod => v - w * (v / w).floor(),
                Binary::Fmod => v % w,
                Binary::Greater => (v > w) as u8 as f32,
                Binary::Less => (v < w) as u8 as f32,
            };
            match kind {
                Binary::Add => broadcast(x, y, dst, shape, a, b, |x, y| x + y),
                Binary::Mul => broadcast(x, y, dst, shape, a, b, |x, y| x * y),
                Binary::Sub => broadcast(x, y, dst, shape, a, b, |x, y| x - y),
                Binary::Div => broadcast(x, y, dst, shape, a, b, |x, y| x / y),
                Binary::PRelu => broadcast(x, y, dst, shape, a, b, prelu),
                _ => broadcast(x, y, dst, shape, a, b, f),
            }
        }
        Op::Permute {
            ref shape,
            ref strides,
        } => {
            if let [_, h, w, 3] = shape.as_slice()
                && strides.as_slice() == [3 * h * w, *w, 1, h * w]
            {
                let plane = h * w;
                dst.par_chunks_exact_mut(w * 3)
                    .enumerate()
                    .for_each(|(i, row)| {
                        let start = i / h * 3 * plane + i % h * w;
                        let r = &x[start..][..*w];
                        let g = &x[start + plane..][..*w];
                        let b = &x[start + 2 * plane..][..*w];
                        for (j, pixel) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                            *pixel = [r[j], g[j], b[j]];
                        }
                    });
                return;
            }
            let last = shape.len().saturating_sub(1);
            let width = shape.last().copied().unwrap_or(1);
            let stride = strides.last().copied().unwrap_or(1);
            dst.par_chunks_mut(width)
                .with_min_len((4096 / width).max(1))
                .enumerate()
                .for_each(|(row, out)| {
                    let base = index(row, &shape[..last], &strides[..last]);
                    if stride == 1 {
                        out.copy_from_slice(&x[base..base + width])
                    } else {
                        for (j, v) in out.iter_mut().enumerate() {
                            *v = x[base + j * stride];
                        }
                    }
                });
        }
        Op::Copy {
            rows,
            width,
            from,
            to,
            src_pitch,
            dst_pitch,
        } => {
            if rows == 1 {
                copy(&mut dst[to..to + width], &x[from..from + width]);
            } else {
                dst.par_chunks_mut(dst_pitch)
                    .with_min_len((8192 / dst_pitch).max(1))
                    .enumerate()
                    .for_each(|(i, row)| {
                        let start = i * src_pitch + from;
                        row[to..to + width].copy_from_slice(&x[start..start + width]);
                    });
            }
        }
        Op::ResizeSum {
            output: [_, _, w, c],
            ref scales,
        } => {
            let inputs = [x, src(1), if scales.len() == 3 { src(2) } else { &[] }];
            dst.par_chunks_exact_mut(w * c)
                .enumerate()
                .for_each(|(row, out)| {
                    let pixel = |i: usize, j: usize| {
                        let [sy, sx] = scales[i];
                        let start = (row / sy * (w / sx) + j / sx) * c;
                        &inputs[i][start..start + c]
                    };
                    for (j, p) in out.chunks_exact_mut(c).enumerate() {
                        let a = pixel(0, j);
                        let b = pixel(1, j);
                        if scales.len() == 3 {
                            let d = pixel(2, j);
                            for k in 0..c {
                                p[k] = a[k] + b[k] + d[k];
                            }
                        } else {
                            for k in 0..c {
                                p[k] = a[k] + b[k];
                            }
                        }
                    }
                });
        }
        Op::Resize {
            input: [_, _, w, c],
            scale: [sy, sx],
        } => {
            dst.par_chunks_mut(w * sx * c)
                .enumerate()
                .for_each(|(i, row)| {
                    let start = i / sy * w * c;
                    for (j, p) in row.chunks_exact_mut(c).enumerate() {
                        let k = start + j / sx * c;
                        p.copy_from_slice(&x[k..k + c]);
                    }
                });
        }
        Op::MaxPool {
            average,
            input: [_, h, w, c],
            output: [_, oh, ow, _],
            kernel: [kh, kw],
            stride: [sy, sx],
            pad: [py, px],
        } => {
            dst.par_chunks_mut(ow * c).enumerate().for_each(|(i, row)| {
                for (j, p) in row.chunks_exact_mut(c).enumerate() {
                    p.fill(if average { 0. } else { f32::NEG_INFINITY });
                    for y in (i % oh * sy).saturating_sub(py)
                        ..(i % oh * sy + kh).saturating_sub(py).min(h)
                    {
                        for u in
                            (j * sx).saturating_sub(px)..(j * sx + kw).saturating_sub(px).min(w)
                        {
                            let k = ((i / oh * h + y) * w + u) * c;
                            for (v, &t) in p.iter_mut().zip(&x[k..k + c]) {
                                // Match the vector kernel on equal zeros and NaNs.
                                if average {
                                    *v += t;
                                } else if t > *v {
                                    *v = t;
                                }
                            }
                        }
                    }
                    if average {
                        for v in p {
                            *v /= (kh * kw) as f32;
                        }
                    }
                }
            });
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        Op::Attention64 {
            tokens,
            queries,
            scale,
        } => {
            // SAFETY: CPU compilation selects this only on SIMD hosts.
            unsafe {
                if queries < 8 {
                    simd::attention64::<1>(tokens, queries, 1, [x, src(1), src(2)], scale, dst)
                } else {
                    simd::attention64::<6>(tokens, queries, 1, [x, src(1), src(2)], scale, dst)
                }
            }
        }
        #[cfg(all(
            feature = "wgpu",
            not(any(target_arch = "x86_64", target_arch = "aarch64"))
        ))]
        Op::Attention64 { .. } => unreachable!("only the WGPU backend fuses Attention64"),
        #[cfg(all(
            feature = "wgpu",
            not(any(target_arch = "x86_64", target_arch = "aarch64"))
        ))]
        Op::Attention32 { .. } => unreachable!("only the WGPU backend fuses Attention32"),
        Op::Rotary {
            width,
            period,
            prefix,
        } => transform::rotate(width, period, prefix, x, src(1), src(2), dst),
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        Op::Attention32 { tokens } => {
            // SAFETY: only the SIMD importer creates this internal step.
            // The kernel checks the buffer lengths before loading vectors.
            unsafe {
                simd::attention(tokens, x, src(1), src(2), src(3)[0], dst);
            }
        }
        #[cfg(all(
            feature = "wgpu",
            not(any(target_arch = "x86_64", target_arch = "aarch64"))
        ))]
        Op::BiasGelu { .. } | Op::BiasResidual { .. } => {
            unreachable!("only WGPU fuses projection post-ops on this target")
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        Op::BiasGelu { width, kind } => {
            // SAFETY: this internal step is only created on SIMD hosts.
            unsafe { simd::map_rows::<true>(kind, x, &src(1)[..width], dst) }
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        Op::BiasResidual { width, scaled } => {
            post::residual(
                x,
                &src(1)[..width],
                src(2),
                scaled.then(|| &src(3)[..width]),
                dst,
            );
        }
        Op::MaxProjection { rows, k, n } => {
            let weights = src(1);
            // Keep a small tile on the stack. Each weight load contributes
            // to four rows, even when packing or SIMD is unavailable.
            const TILE: usize = 128;
            dst.par_chunks_exact_mut(n)
                .enumerate()
                .for_each(|(batch, output)| {
                    let base = batch * rows * k;
                    output
                        .par_chunks_mut(TILE)
                        .enumerate()
                        .for_each(|(panel, peak)| {
                            let col = panel * TILE;
                            peak.fill(f32::NEG_INFINITY);
                            for block in x[base..base + rows * k].chunks(4 * k) {
                                let mut acc = [[0f32; TILE]; 4];
                                for t in 0..k {
                                    let w = &weights[t * n + col..][..peak.len()];
                                    for (row, sum) in block.chunks_exact(k).zip(&mut acc) {
                                        let a = row[t];
                                        for (v, &b) in sum.iter_mut().zip(w) {
                                            *v += a * b;
                                        }
                                    }
                                }
                                for row in &acc[..block.len() / k] {
                                    for (v, &a) in peak.iter_mut().zip(row) {
                                        *v = v.max(a);
                                    }
                                }
                            }
                        });
                });
        }
        Op::MatMul { m, k, n } => {
            let y = src(1);
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if v::enabled() && (n >= 16 || n > 0 && k >= 64) {
                // SAFETY: CPU capability checked above. The kernel checks all buffer lengths.
                unsafe { simd::matmul(m, k, n, x, y, dst) };
                return;
            }
            dst.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
                row.fill(0.);
                for l in 0..k {
                    let start = (i / m * k + l) * n;
                    let a = x[i * k + l];
                    for (o, &b) in row.iter_mut().zip(&y[start..start + n]) {
                        *o += a * b
                    }
                }
            });
        }
        Op::GlobalAveragePool { spatial } => {
            dst.par_iter_mut()
                .zip(x.par_chunks_exact(spatial))
                .for_each(|(v, row)| {
                    *v = row.iter().sum::<f32>() / spatial as f32;
                });
        }
        Op::Softmax { axis, inner } => {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if v::enabled() && inner == 1 && axis >= 16 {
                // SAFETY: the CPU supports SIMD and the kernel handles tails.
                unsafe { simd::softmax(axis, x, dst) };
                return;
            }
            dst.par_chunks_mut(axis * inner)
                .enumerate()
                .for_each(|(i, row)| {
                    let input = &x[i * axis * inner..];
                    for j in 0..inner {
                        let mut max = f32::NEG_INFINITY;
                        for k in 0..axis {
                            max = max.max(input[k * inner + j]);
                        }
                        let mut sum = 0.;
                        for k in 0..axis {
                            let p = k * inner + j;
                            row[p] = (input[p] - max).exp();
                            sum += row[p];
                        }
                        for k in 0..axis {
                            row[k * inner + j] /= sum;
                        }
                    }
                });
        }
    }
}

fn conv(c: Conv, x: &[f32], weights: &[f32], bias: &[f32], dst: &mut [f32]) {
    let [_, h, w, ic] = c.input;
    let [_, oh, ow, oc] = c.output;
    let [kh, kw] = c.kernel;
    let [sy, sx] = c.stride;
    let [py, px] = c.pad;
    let dot = |sum, x: &[f32], w: &[f32]| x.iter().zip(w).fold(sum, |a, (&x, &w)| a + x * w);
    if oc == 1 && c.kernel == [1, 1] && c.stride == [1, 1] && c.pad == [0, 0] && (h, w) == (oh, ow)
    {
        dst.par_iter_mut()
            .with_min_len(512)
            .zip(x.par_chunks_exact(ic))
            .for_each(|(v, row)| *v = activate(c.activation, dot(bias[0], row, weights)));
        return;
    }
    let cin = ic / c.groups;
    let cout = oc / c.groups;
    dst.par_chunks_mut(ow * oc)
        .enumerate()
        .for_each(|(i, row)| {
            for (j, p) in row.chunks_exact_mut(oc).enumerate() {
                p.copy_from_slice(&bias[..oc]);
                for r in 0..kh {
                    let y = (i % oh * sy + r).wrapping_sub(py);
                    if y >= h {
                        continue;
                    }
                    for s in 0..kw {
                        let u = (j * sx + s).wrapping_sub(px);
                        if u >= w {
                            continue;
                        }
                        let base = ((i / oh * h + y) * w + u) * ic;
                        // A single output makes both channel rows contiguous.
                        // Accumulate in tap order without updating a slice per input.
                        if oc == 1 {
                            let off = (r * kw + s) * ic;
                            p[0] = dot(p[0], &x[base..base + ic], &weights[off..off + ic]);
                            continue;
                        }
                        for g in 0..c.groups {
                            if cout == 16 {
                                let mut acc: [f32; 16] =
                                    p[g * 16..(g + 1) * 16].try_into().unwrap();
                                for k in 0..cin {
                                    let a = x[base + g * cin + k];
                                    let off = ((r * kw + s) * cin + k) * oc + g * 16;
                                    let row = &weights[off..off + 16];
                                    for q in 0..16 {
                                        acc[q] += a * row[q];
                                    }
                                }
                                p[g * 16..(g + 1) * 16].copy_from_slice(&acc);
                                continue;
                            }
                            for k in 0..cin {
                                let a = x[base + g * cin + k];
                                let off = ((r * kw + s) * cin + k) * oc + g * cout;
                                for (v, &b) in p[g * cout..(g + 1) * cout]
                                    .iter_mut()
                                    .zip(&weights[off..off + cout])
                                {
                                    *v += a * b
                                }
                            }
                        }
                    }
                }
                for v in p {
                    *v = activate(c.activation, *v);
                }
            }
        });
}

fn broadcast(
    x: &[f32],
    y: &[f32],
    dst: &mut [f32],
    shape: &[usize],
    a: &[usize],
    b: &[usize],
    f: impl Fn(f32, f32) -> f32 + Sync,
) {
    // Collapse a contiguous or scalar suffix so ordinary broadcasts
    // only need to calculate offsets once per row.
    let mut end = shape.len();
    let mut width = 1;
    let last = shape.iter().rposition(|&n| n > 1);
    let sa = last.map_or(0, |i| a[i]);
    let sb = last.map_or(0, |i| b[i]);
    while end > 0 && (shape[end - 1] == 1 || a[end - 1] == width * sa && b[end - 1] == width * sb) {
        end -= 1;
        width *= shape[end];
    }
    let chunk = if end == 0 { 16384 } else { width };
    dst.par_chunks_mut(chunk)
        .with_min_len((4096 / chunk).max(1))
        .enumerate()
        .for_each(|(i, out)| {
            let base = |s: &[usize], step| {
                if end == 0 {
                    i * chunk * step
                } else {
                    index(i, &shape[..end], &s[..end])
                }
            };
            let x = &x[base(a, sa)..];
            let y = &y[base(b, sb)..];
            let len = out.len();
            match (sa, sb) {
                (1, 1) => {
                    let x = &x[..len];
                    let y = &y[..len];
                    for j in 0..len {
                        out[j] = f(x[j], y[j]);
                    }
                }
                (1, 0) => {
                    let x = &x[..len];
                    let w = y[0];
                    for j in 0..len {
                        out[j] = f(x[j], w);
                    }
                }
                (0, 1) => {
                    let y = &y[..len];
                    let v = x[0];
                    for j in 0..len {
                        out[j] = f(v, y[j]);
                    }
                }
                (0, 0) => out.fill(f(x[0], y[0])),
                _ => {
                    for (j, value) in out.iter_mut().enumerate() {
                        *value = f(x[j * sa], y[j * sb]);
                    }
                }
            }
        });
}

#[test]
fn output_bindings_reverse_on_unwind() {
    let mut slots = vec![vec![1.], vec![2.]];
    let mut tensors = [Tensor {
        typed: Default::default(),
        shape: vec![1],
        data: vec![3.],
    }];
    for pairs in [&[(0, 1)][..], &[(0, 1), (1, 0)]] {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let buffers = OutputBuffers::bind(&mut slots, &mut tensors, pairs);
            assert_eq!(buffers.slots[1], [3.]);
            panic!("simulated kernel failure");
        }));
        assert!(result.is_err());
        assert_eq!(slots, [vec![1.], vec![2.]]);
        assert_eq!(tensors[0].as_slice(), [3.]);
    }
}
