//! Batch independent samples. Each occupies a contiguous outer block even
//! when an internal transpose or reshape moved the original leading axis.
use crate::{
    Result,
    backend::{Op, Plan},
};
use anyhow::{bail, ensure};

// Choose a divisor before lowering large feature maps. The requested
// batch still validates input overrides. No padding or second model decode.
pub(super) fn input_tile(model: &crate::onnx::Model, batch: usize, limit: usize) -> Option<usize> {
    let graph = model.graph.as_ref()?;
    let [x] = graph.inputs.as_slice() else {
        return None;
    };
    let x_type = x.ty.as_ref()?.tensor.as_ref()?;
    let [one, c, h, w] = x_type.shape.as_ref()?.dims.as_slice() else {
        return None;
    };
    if one.value != Some(1) || x_type.elem != 1 {
        return None;
    }
    let size = |d: &crate::onnx::Dim| usize::try_from(d.value?).ok().filter(|&v| v != 0);
    let input = size(c)?.checked_mul(size(h)?)?.checked_mul(size(w)?)?;
    let cap = limit / size_of::<f32>() / input;
    if batch <= cap {
        return None;
    }
    // One table and an optional image must fit together within the input
    // size. The imported single-sample plan still has to pass independent().
    let mut table = false;
    let mut remaining = input;
    for y in &graph.outputs {
        let ty = y.ty.as_ref()?.tensor.as_ref()?;
        let (single, dims) = ty.shape.as_ref()?.dims.split_first()?;
        if single.value != Some(1) || ty.elem != 1 {
            return None;
        }
        match dims {
            [_, _] if !table => table = true,
            [_, _, _] if graph.outputs.len() == 2 => {}
            _ => return None,
        }
        let words = dims
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(size(d)?))?;
        remaining = remaining.checked_sub(words)?;
    }
    if !table {
        return None;
    }
    let first = graph.nodes.first()?;
    if first.op != "Conv"
        || first.input.first()? != &x.name
        || graph
            .nodes
            .iter()
            .any(|n| n.attrs.iter().any(|a| a.g.is_some()))
    {
        return None;
    }
    (2..=cap.min(4)).rev().find(|&n| batch.is_multiple_of(n))
}

// When the model also returns an image, smaller tiles require an extra
// host copy of that result. Keep the full batch if the convolution outputs
// already fit the backend's target at the proposed tile size.
pub(super) fn input_group(p: &Plan, batch: usize, tile: usize, workspace: u64) -> usize {
    if p.outputs.len() > 1 && workspace != 0 {
        let words = workspace / size_of::<f32>() as u64 / tile as u64;
        if !p
            .steps
            .iter()
            .any(|s| matches!(s.op, Op::Conv(_)) && s.len as u64 > words)
        {
            return batch;
        }
    }
    tile
}

// For fixed single-image exports with dense outputs, avoid keeping large
// full-resolution feature maps live for the entire batch.
pub(super) fn image_tile(graph: &crate::import::Loaded, workspace: u64) -> Option<usize> {
    if !graph.specialized
        || graph.conditional
        || graph.inputs.len() != 1
        || graph.inputs[0].element_type() != crate::value::ElementType::Float32
    {
        return None;
    }
    let p = &graph.plan;
    let [batch, _, h, w] = p.input_shape[..] else {
        return None;
    };
    let mut outputs = 0usize;
    for shape in &p.output_shapes {
        let [_, c, oh, ow] = shape[..] else {
            return None;
        };
        if oh < h || ow < w {
            return None;
        }
        outputs = outputs.saturating_add(c * oh * ow);
    }
    let peak = p.steps.iter().map(|s| s.len).max()? / batch;
    if outputs < p.slots[p.input].size / batch || peak < 1 << 20 {
        return None;
    }
    // Amortize GPU submissions over up to four images. Reuse the same
    // compiled plan for every tile without a separate tail or padding.
    let cap = (workspace / (peak as u64 * 4)).clamp(1, 4) as usize;
    (batch > cap).then(|| (1..=cap).rev().find(|&n| batch.is_multiple_of(n)).unwrap())
}

pub(crate) fn independent(plan: &mut Plan, batch: usize) -> Result<()> {
    let slots = &plan.slots;
    let stride = |id: usize| {
        if slots[id].initial.is_some() {
            0
        } else {
            slots[id].size
        }
    };
    ensure!(
        batch > 1
            && !plan.steps.is_empty()
            && plan.input_shape.first() == Some(&1)
            && plan.outputs.iter().all(|&id| stride(id) > 0)
            && plan.output_shapes.iter().all(|s| s.first() == Some(&1))
            // Before fusion, only logical indices must fit. ImportedPlan::finish
            // checks every physical buffer against the original storage limit.
            && slots
                .iter()
                .all(|s| s.initial.is_some() || s.size <= u32::MAX as usize / batch),
        "sample outputs or allocation limits prevent joint execution"
    );
    // Rewrite descriptors only. Unsupported steps leave the original plan
    // intact for sequential execution, without cloning weights or tensors.
    let mut steps = plan.steps.clone();
    for step in &mut steps {
        let x = stride(step.src[0]);
        let shared = step.src[1..].iter().all(|&id| stride(id) == 0);
        ensure!(
            x != 0
                || matches!(step.op, Op::Binary { .. } | Op::Where { .. })
                || (!shared && matches!(step.op, Op::Gather { .. } | Op::Remap { .. })),
            "constant input"
        );
        match &mut step.op {
            Op::Fourier { .. } if shared => {}
            Op::Conv(c) if shared => {
                c.input[0] *= batch;
                c.output[0] *= batch;
            }
            Op::MaxPool { input, output, .. }
            | Op::DepthTranspose { input, output }
            | Op::Upsample { input, output }
            | Op::UpsampleAligned { input, output }
            | Op::UpsampleArgMax { input, output, .. }
                if shared =>
            {
                input[0] *= batch;
                output[0] *= batch;
            }
            Op::Resize { input, .. } => input[0] *= batch,
            // All resized inputs must advance to the next image. A constant
            // map would need a separate broadcast stride.
            Op::ResizeSum { output, .. } if step.src.iter().all(|&id| stride(id) > 0) => {
                output[0] *= batch;
            }
            Op::Copy {
                rows,
                src_pitch,
                dst_pitch,
                ..
            } if *rows * *src_pitch == x && *rows * *dst_pitch == step.len => *rows *= batch,
            // Replace an unused singleton axis where possible to retain
            // rank-specific fast paths, including the RGB input transform.
            Op::Permute { shape, strides } if shape.first() == Some(&1) => {
                shape[0] = batch;
                strides[0] = x;
            }
            Op::Permute { shape, strides } if shape.len() < 8 => {
                shape.insert(0, batch);
                strides.insert(0, x);
            }
            Op::Where { shape, strides } if shape.first() == Some(&1) => {
                shape[0] = batch;
                for (s, &id) in strides.iter_mut().zip(&step.src) {
                    s[0] = stride(id);
                }
            }
            Op::Where { shape, strides } if shape.len() < 8 => {
                shape.insert(0, batch);
                for (s, &id) in strides.iter_mut().zip(&step.src) {
                    s.insert(0, stride(id));
                }
            }
            Op::Binary { shape, a, b, .. } if shape.first() == Some(&1) => {
                shape[0] = batch;
                a[0] = x;
                b[0] = stride(step.src[1]);
            }
            Op::Binary { shape, a, b, .. } if shape.len() < 8 => {
                shape.insert(0, batch);
                a.insert(0, x);
                b.insert(0, stride(step.src[1]));
            }
            // A shared matrix projects more rows. Two dynamic operands
            // repeat the entire original list of matrix products.
            Op::MatMul { m, k, n }
                if shared && step.len == *m * *n && slots[step.src[1]].size == *k * *n =>
            {
                *m *= batch
            }
            Op::MatMul { .. } if !shared => {}
            Op::LayerNorm { .. } | Op::Gather { .. } if shared => {}
            Op::GatherElements { .. } | Op::GridSample { .. } if !shared => {}
            // The input is one table per sample. A fixed table shares
            // all rows, while a variable table needs batch-relative indices.
            Op::Gather {
                width,
                indices,
                inner,
            } if !shared
                && stride(step.src[1]) == *indices
                && slots[step.src[0]].size == *width * *inner =>
            {
                if x == 0 {
                    *indices *= batch;
                } else if *inner == 1 {
                    step.op = Op::GatherElements {
                        width: *width,
                        count: *indices,
                        inner: 1,
                    };
                } else {
                    step.op = Op::GatherRows {
                        width: *width,
                        indices: *indices,
                        inner: *inner,
                    };
                }
            }
            // A fixed table is shared across the full list of sample indices.
            Op::Remap { inner }
                if x == 0 && !shared && stride(step.src[1]) == step.len / *inner => {}
            // A static tile map repeats unchanged in every sample. Negative
            // indices denote padding and must keep the original zero fill.
            Op::Remap { inner }
                if shared
                    && slots[step.src[1]]
                        .initial
                        .as_deref()
                        .is_some_and(|indices| indices.iter().all(|&v| v >= 0.)) =>
            {
                step.op = Op::Gather {
                    width: x / *inner,
                    indices: step.len / *inner,
                    inner: *inner,
                };
            }
            Op::Unary(_)
            | Op::Map(_)
            | Op::Softmax { .. }
            | Op::Frames { .. }
            | Op::GlobalAveragePool { .. }
            | Op::Reduce { .. }
            | Op::TopK { .. } => {}
            _ => bail!("unsupported independent step {:?}", step.op),
        }
        step.len *= batch;
    }
    plan.steps = steps;
    for slot in &mut plan.slots {
        if slot.initial.is_none() {
            slot.size *= batch;
        }
    }
    plan.input_shape[0] = batch;
    for shape in &mut plan.output_shapes {
        shape[0] = batch;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Activation, ImportedPlan, MAX_ELEMENTS, Slot, Step};

    #[test]
    fn resized_sums_advance_only_per_sample_maps() -> crate::Result<()> {
        let map = Slot {
            size: 6,
            initial: None,
        };
        let mut p = Plan {
            input: 0,
            input_shape: vec![1, 2, 3, 1],
            outputs: vec![2],
            output_shapes: vec![vec![1, 2, 3, 1]],
            slots: vec![
                map.clone(),
                Slot {
                    size: 1,
                    initial: Some(vec![2.]),
                },
                map,
            ],
            steps: vec![Step {
                op: Op::ResizeSum {
                    output: [1, 2, 3, 1],
                    scales: vec![[1, 1], [2, 3]],
                },
                src: vec![0, 1],
                dst: 2,
                len: 6,
            }],
        };
        assert!(independent(&mut p, 2).is_err());
        p.slots[1].initial = None;
        p.steps.insert(
            0,
            Step {
                op: Op::MaxPool {
                    average: false,
                    input: [1, 2, 3, 1],
                    output: [1, 1, 1, 1],
                    kernel: [2, 3],
                    stride: [1; 2],
                    pad: [0; 2],
                },
                src: vec![0],
                dst: 1,
                len: 1,
            },
        );
        independent(&mut p, 2)?;
        assert!(matches!(
            p.steps[1].op,
            Op::ResizeSum {
                output: [2, 2, 3, 1],
                ..
            }
        ));
        use crate::{Tensor, backend::Backend, cpu::Cpu};
        let mut exec = Cpu::default().compile_imported(ImportedPlan(p))?;
        let mut out = [Tensor::from_array(([2, 2, 3, 1], vec![0.; 12]))?];
        exec.run(
            &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
            &mut out,
        )?;
        assert_eq!(
            out[0].as_slice(),
            &[7., 8., 9., 10., 11., 12., 19., 20., 21., 22., 23., 24.]
        );
        Ok(())
    }

    #[test]
    fn expanding_metadata_never_allocates_an_oversized_buffer() {
        let n = MAX_ELEMENTS / 4 + 1;
        let mut p = Plan {
            input: 0,
            input_shape: vec![1, n],
            outputs: vec![1],
            output_shapes: vec![vec![1, n]],
            slots: vec![
                Slot {
                    size: n,
                    initial: None
                };
                2
            ],
            steps: vec![Step {
                op: Op::Unary(Activation::Relu),
                src: vec![0],
                dst: 1,
                len: n,
            }],
        };
        assert!(independent(&mut p, 128).is_err());
        independent(&mut p, 4).unwrap();
        assert!(ImportedPlan(p).finish().is_err());
    }
}
