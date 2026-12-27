//! Batch a verified single-sample plan when ONNX shape inference rejects
//! a larger batch. A sample is always a contiguous outer block, even when
//! an internal transpose or reshape moved the model's original leading axis.
use crate::{
    Result,
    backend::{Op, Plan},
};
use anyhow::{bail, ensure};

// For fixed single-image exports with dense outputs, avoid keeping large
// full-resolution feature maps live for the entire batch.
pub(super) fn stream_images(graph: &crate::import::Loaded) -> bool {
    if !graph.specialized
        || graph.conditional
        || graph.inputs.len() != 1
        || graph.inputs[0].element_type() != crate::value::ElementType::Float32
    {
        return false;
    }
    let plan = &graph.plan;
    let [batch, _, h, w] = plan.input_shape[..] else {
        return false;
    };
    let outputs = plan.output_shapes.iter().try_fold(0usize, |n, shape| {
        let [_, c, oh, ow] = shape[..] else {
            return None;
        };
        (oh >= h && ow >= w).then(|| n.saturating_add(c * oh * ow))
    });
    outputs.is_some_and(|n| n >= plan.slots[plan.input].size / batch)
        && plan.steps.iter().any(|s| {
            matches!(&s.op, Op::Conv(c)
            if c.output[1..3] == [h, w] && s.len / batch >= 1 << 20)
        })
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
