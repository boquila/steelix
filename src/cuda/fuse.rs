use super::{
    matrix::{DOT_GROUP, NO_BIAS},
    schedule::{ADD, DIV, ERF_GELU, GELU, Launch, MUL, TANH_GELU},
};
use crate::backend::Plan;

// The packing passes inspect uses by slot. Fusion needs each step's
// output count in launch order. Both include retained outputs.
pub(super) fn consumers(plan: &Plan) -> (Vec<usize>, Vec<usize>) {
    let uses = plan.uses();
    let counts = plan.steps.iter().map(|s| uses[s.dst]).collect();
    (uses, counts)
}

// Upload NCHW pixels into the slot that would have held the permuted RGB
// data. Discard the permutation only if both logical values have one consumer.
pub(super) fn planar_rgb(plan: &mut Plan, ops: &mut Vec<Launch>) {
    use crate::backend::Op;
    let [first, second, ..] = &plan.steps[..] else {
        return;
    };
    let (Op::Permute { shape, strides }, Op::Conv(c)) = (&first.op, &second.op) else {
        return;
    };
    let [permute, conv, ..] = &mut ops[..] else {
        return;
    };
    let [_, h, w, channels] = c.input;
    if permute.entry == "permute"
        && conv.entry == "conv_rgb"
        && first.src == [plan.input]
        && second.src[0] == first.dst
        && shape.as_slice() == c.input
        && channels == 3
        && strides.as_slice() == [3 * h * w, w, 1, h * w]
    {
        plan.input = first.dst;
        conv.params[3] = 1;
        ops.remove(0);
    }
}

// The column mean uses the same warp sum and rounded FP32 division.
// Only consume a private sum divided by its exact constant width.
pub(super) fn column_means(plan: &Plan, uses: &[usize], ops: &mut Vec<Launch>) {
    ops.dedup_by(|divide, sum| {
        if sum.entry == "reduce_columns"
            && divide.entry == "binary_rows"
            && let &[len, width, _, 0] = sum.params.as_slice()
            && let &[x, tmp] = sum.buffers.as_slice()
            && let &[src, divisor, dst] = divide.buffers.as_slice()
            && src == tmp
            && dst != x
            && divide.params == [len, DIV, len, 1]
            && plan.slots[divisor].initial.as_deref() == Some(&[width as f32][..])
            && uses[tmp] == 1
        {
            sum.params[3] = 1;
            sum.buffers[1] = dst;
            true
        } else {
            false
        }
    });
}

// Run while each original step still corresponds to exactly one launch.
pub(super) fn fuse(counts: &[usize], ops: Vec<Launch>) -> Vec<Launch> {
    if ops.len() != counts.len() {
        return ops;
    }

    let mut result = Vec::with_capacity(ops.len());
    let mut iter = ops.into_iter();
    while let Some(op) = iter.next() {
        let i = counts.len() - iter.len() - 1;
        // Some graphs normalize two heads before rotating either of them.
        // Each private normalized result is consumed by its own rotation.
        if let [other, first, second, ..] = iter.as_slice()
            && counts[i] == 1
            && counts[i + 1] == 1
            && let Some(a) = normalized_rotation(&op, first)
            && let Some(b) = normalized_rotation(other, second)
            && !other.buffers.contains(a.buffers.last().unwrap())
        {
            result.extend([a, b]);
            let _ = iter.nth(2);
        } else if let Some((fused, count)) = chain(&op, iter.as_slice(), &counts[i..]) {
            result.push(fused);
            let _ = iter.nth(count - 1);
        } else {
            result.push(op);
        }
    }
    result
}

// A 256-channel row fits in eight registers per lane, including the
// elements paired by rotation. Preserve the FP32 rounding between steps.
fn normalized_rotation(norm: &Launch, rotation: &Launch) -> Option<Launch> {
    if norm.entry != "rms_norm_unrolled" || rotation.entry != "rotary_embedding" {
        return None;
    }
    let &[rows, 256, epsilon] = norm.params.as_slice() else {
        return None;
    };
    let &[pairs, heads, 256, positions] = rotation.params.as_slice() else {
        return None;
    };
    let &[x, scale, tmp] = norm.buffers.as_slice() else {
        return None;
    };
    let &[src, pos, cos, sin, dst] = rotation.buffers.as_slice() else {
        return None;
    };
    if src != tmp || pairs != rows * 128 || [x, scale, pos, cos, sin].contains(&dst) {
        return None;
    }
    Some(Launch {
        entry: "rms_rotary_embedding",
        blocks: norm.blocks,
        threads: norm.threads,
        buffers: vec![x, scale, pos, cos, sin, dst],
        params: vec![rows, heads, positions, epsilon],
        layout: None,
    })
}

// A private pointwise convolution can store each half-row into a
// separate buffer, or write [batch, 2, width, channels] directly.
// Keep short products on the small-grid path and require a complete
// partition so a four-float store never straddles the two groups.
fn paired_outputs(op: &Launch, rest: &[Launch], uses: usize) -> Option<(Launch, usize)> {
    let &[m, k, n, kind] = op.params.as_slice() else {
        return None;
    };
    let &[x, weights, bias, tmp] = op.buffers.as_slice() else {
        return None;
    };
    if op.blocks < 96 || k > DOT_GROUP || kind == NO_BIAS || !n.is_multiple_of(8) {
        return None;
    }
    let half = n / 2;
    let first = rest.first()?;
    let &[src, left] = first.buffers.as_slice() else {
        return None;
    };
    if src != tmp || op.buffers.contains(&left) {
        return None;
    }
    let (right, width) = match (uses, first.entry) {
        (1, "transpose_vectors") => {
            let &[w, 2, inner, len] = first.params.as_slice() else {
                return None;
            };
            if w == 0 || !m.is_multiple_of(w) || inner != half / 4 || len != m * n {
                return None;
            }
            (left, w)
        }
        (2, "copy_vectors") => {
            let other = rest.get(1)?;
            let &[src, right] = other.buffers.as_slice() else {
                return None;
            };
            if other.entry != "copy_vectors"
                || src != tmp
                || right == left
                || op.buffers.contains(&right)
                || first.params != [m * half, half, 0, 0, n, half]
                || other.params != [m * half, half, half, 0, n, half]
            {
                return None;
            }
            (right, 0)
        }
        _ => return None,
    };
    Some((
        Launch {
            entry: "matmul_pair",
            blocks: op.blocks,
            threads: op.threads,
            buffers: vec![x, weights, bias, left, right],
            params: vec![m, k, n, kind, width],
            layout: None,
        },
        uses,
    ))
}

fn chain(a: &Launch, rest: &[Launch], counts: &[usize]) -> Option<(Launch, usize)> {
    let b = rest.first()?;
    if a.entry == "matmul_pipeline" && matches!(b.entry, "copy_vectors" | "transpose_vectors") {
        return paired_outputs(a, rest, counts[0]);
    }
    if counts[0] != 1 {
        return None;
    }
    if a.entry == "channel_scale" && counts[1] == 1 {
        return gated_projection(a, b, rest.get(1)?).map(|op| (op, 2));
    }
    if a.entry == "rms_norm_unrolled" {
        if let Some(fused) = normalized_rotation(a, b) {
            return Some((fused, 1));
        }
        let &[x, scale, tmp] = a.buffers.as_slice() else {
            return None;
        };
        let &[skip, norm, dst] = b.buffers.as_slice() else {
            return None;
        };
        let len = a.params[0] * a.params[1];
        if b.entry != "binary_rows"
            || b.params != [len, ADD, len, len]
            || norm != tmp
            || skip == tmp
            || dst == scale
        {
            return None;
        }
        return Some((
            Launch {
                entry: "rms_norm_residual",
                blocks: a.blocks,
                threads: a.threads,
                buffers: vec![x, scale, skip, dst],
                params: a.params.clone(),
                layout: None,
            },
            1,
        ));
    }
    if a.entry == "matmul_pipeline" && b.entry == "elementwise_chain" {
        return projection(a, b).map(|op| (op, 1));
    }
    if matches!(a.entry, "matmul_pipeline" | "linear" | "matmul_small")
        && b.entry == "binary_rows"
        && counts[1] == 1
    {
        let (tail, consumed) = elementwise(b, &rest[1..], &counts[1..])?;
        return projection(a, &tail).map(|op| (op, 1 + consumed));
    }
    elementwise(a, rest, counts)
}

fn elementwise(a: &Launch, rest: &[Launch], counts: &[usize]) -> Option<(Launch, usize)> {
    let b = rest.first()?;
    let (len, kind, x, y, period, tmp) = match (a.entry, &a.params[..], &a.buffers[..]) {
        ("binary_rows", &[n, k @ (ADD | MUL), left, w], &[x, y, t]) if left == n => {
            (n, k, x, y, w, t)
        }
        ("map_values", &[n, TANH_GELU, ..], &[x, t]) => (n, TANH_GELU, x, x, n, t),
        _ => return None,
    };
    if b.params.first() != Some(&len) || b.buffers.first() != Some(&tmp) {
        return None;
    }
    let (post, z, width, mut dst) = match (b.entry, &b.params[..], &b.buffers[..]) {
        ("activation", &[_, k], &[_, dst]) => (k + 3, x, len, dst),
        ("map_values", &[_, k @ (GELU | TANH_GELU | ERF_GELU), ..], &[_, dst]) => (k, x, len, dst),
        ("binary_rows", &[_, k @ (ADD | MUL), left, w], &[_, z, dst])
            if left == len && z != tmp =>
        {
            (k, z, w, dst)
        }
        _ => return None,
    };
    let mut residual = None;
    if let Some(c) = rest.get(1)
        && counts[1] == 1
        && post == MUL
        && c.entry == "binary_rows"
        && c.params == [len, ADD, len, len]
        && let &[src, skip, out] = c.buffers.as_slice()
        && src == dst
        && skip != dst
        && skip != tmp
    {
        residual = Some(skip);
        dst = out;
    }
    // A lane can replace its own element, but never an operand broadcast
    // to other lanes.
    if (dst == y && period != len) || (dst == z && width != len) {
        return None;
    }
    let add = u32::from(residual.is_some());
    let op = Launch {
        entry: "elementwise_chain",
        blocks: a.blocks,
        threads: a.threads,
        buffers: vec![x, y, z, residual.unwrap_or(x), dst],
        params: vec![len, kind, period, post, width, add],
        layout: None,
    };
    Some((op, 1 + add as usize))
}

// A row bias and either activation or per-channel scaling plus a residual can
// run on the product held in registers. Do not overwrite any input that
// another tile could still be reading.
fn projection(product: &Launch, tail: &Launch) -> Option<Launch> {
    let &[m, k, n, NO_BIAS] = product.params.as_slice() else {
        return None;
    };
    let &[x, weights, _, tmp] = product.buffers.as_slice() else {
        return None;
    };
    let &[src, bias, scale, skip, dst] = tail.buffers.as_slice() else {
        return None;
    };
    let len = m * n;
    if src != tmp || [x, weights, bias].contains(&dst) {
        return None;
    }
    if matches!(product.entry, "linear" | "matmul_small") {
        let &[size, ADD, width, post @ 3..=7, period, 0] = tail.params.as_slice() else {
            return None;
        };
        if (size, width, period) != (len, n, len) {
            return None;
        }
        // A convolution starts the linear reduction with its bias.
        // MatMul adds it after completing the product on either kernel.
        let activation = post - 3;
        let kind = if product.entry == "linear" {
            6 + activation
        } else {
            activation
        };
        return Some(Launch {
            entry: product.entry,
            blocks: product.blocks,
            threads: product.threads,
            buffers: vec![x, weights, bias, dst],
            params: vec![m, k, n, kind],
            layout: None,
        });
    }
    if k <= DOT_GROUP {
        return None;
    }
    let (scale, skip, post) = if tail.params == [len, ADD, n, GELU, len, 0] {
        (bias, bias, GELU)
    } else if tail.params == [len, ADD, n, MUL, n, 1] && ![scale, skip].contains(&dst) {
        (scale, skip, MUL)
    } else {
        return None;
    };
    Some(Launch {
        entry: "matmul_post",
        blocks: product.blocks,
        threads: product.threads,
        buffers: vec![x, weights, bias, scale, skip, dst],
        params: vec![m, k, n, post],
        layout: None,
    })
}

// Read the per-sample gate while loading a matrix tile. A tile may span
// multiple samples. Leave small grids available to the split-K scheduler.
fn gated_projection(scale: &Launch, product: &Launch, add: &Launch) -> Option<Launch> {
    let &[len, sample, channels] = scale.params.as_slice() else {
        return None;
    };
    let &[m, k, n, 0] = product.params.as_slice() else {
        return None;
    };
    if product.entry != "matmul_pipeline"
        || product.blocks < 128
        || k != channels
        || m * k != len
        || !sample.is_multiple_of(k)
        || add.entry != "binary_rows"
        || add.params != [m * n, ADD, m * n, m * n]
    {
        return None;
    }
    let &[x, gate, scaled] = scale.buffers.as_slice() else {
        return None;
    };
    let &[input, weights, bias, projected] = product.buffers.as_slice() else {
        return None;
    };
    let &[src, skip, dst] = add.buffers.as_slice() else {
        return None;
    };
    // Matrix reads overlap other blocks' stores. Require a disjoint output
    // and a residual that survives removal of the two intermediates.
    if input != scaled
        || src != projected
        || [scaled, projected].contains(&skip)
        || [x, gate, weights, bias, skip].contains(&dst)
    {
        return None;
    }
    Some(Launch {
        entry: "matmul_gated_residual",
        blocks: product.blocks,
        threads: product.threads,
        buffers: vec![x, gate, weights, bias, skip, dst],
        params: vec![m, k, n, sample / k],
        layout: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result, Tensor,
        backend::{Backend, Binary, ImportedPlan, Op, Slot, Step},
        cuda::{Cuda, schedule, storage},
    };

    // Two rows share bias and scale. The residual is the original input.
    fn residual() -> Plan {
        let mut slots = vec![
            Slot {
                size: 6,
                initial: None
            };
            6
        ];
        for (i, values) in [(1, [2., -1., 3.]), (2, [2., 4., -1.])] {
            slots[i] = Slot {
                size: 3,
                initial: Some(values.to_vec()),
            };
        }
        let binary = |kind, x, y, dst| Step {
            op: Op::Binary {
                kind,
                shape: vec![2, 3],
                a: vec![3, 1],
                b: vec![if y == 0 { 3 } else { 0 }, 1],
            },
            src: vec![x, y],
            dst,
            len: 6,
        };
        Plan {
            slots,
            input: 0,
            input_shape: vec![2, 3],
            outputs: vec![5],
            output_shapes: vec![vec![2, 3]],
            steps: vec![
                binary(Binary::Add, 0, 1, 3),
                binary(Binary::Mul, 3, 2, 4),
                binary(Binary::Add, 4, 0, 5),
            ],
        }
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn planar_input_can_reuse_a_slot_unless_it_is_retained() -> Result<()> {
        use crate::backend::{Activation, Conv};
        let (b, h, w) = (2, 5, 24);
        let input = [b, h, w, 3];
        let output = [b, 3, 12, 4];
        let src_len = input.iter().product();
        let len = output.iter().product();
        let mut weights = vec![0.; 27 * 4];
        // Select a different channel at the center of each patch.
        for j in 0..4 {
            weights[(12 + j % 3) * 4 + j] = 1.;
        }
        let empty = |size| Slot {
            size,
            initial: None,
        };
        let constant = |v: Vec<f32>| Slot {
            size: v.len(),
            initial: Some(v),
        };
        let x: Vec<_> = (0..src_len).map(|i| i as f32).collect();
        let original = Plan {
            slots: vec![
                empty(src_len),
                empty(src_len),
                constant(weights),
                constant(vec![0.; 4]),
                empty(len),
            ],
            input: 0,
            input_shape: vec![b, 3, h, w],
            outputs: vec![4],
            output_shapes: vec![output.to_vec()],
            steps: vec![
                Step {
                    op: Op::Permute {
                        shape: input.to_vec(),
                        strides: vec![3 * h * w, w, 1, h * w],
                    },
                    src: vec![0],
                    dst: 1,
                    len: src_len,
                },
                Step {
                    op: Op::Conv(Conv {
                        input,
                        output,
                        kernel: [3, 3],
                        stride: [2, 2],
                        pad: [1, 1],
                        groups: 1,
                        activation: Activation::Identity,
                    }),
                    src: vec![1, 2, 3],
                    dst: 4,
                    len,
                },
            ],
        };
        for (keep_input, keep_permuted) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let mut plan = original.clone();
            if keep_input {
                plan.outputs.push(0);
                plan.output_shapes.push(plan.input_shape.clone());
            }
            if keep_permuted {
                plan.outputs.push(1);
                plan.output_shapes.push(input.to_vec());
            }
            let (uses, counts) = consumers(&plan);
            assert_eq!(
                (uses[plan.input] == 1, counts[0]),
                (!keep_input, 1 + usize::from(keep_permuted))
            );
            let mut out = plan
                .output_shapes
                .iter()
                .map(|shape| Tensor::from_array((shape.clone(), vec![0.; shape.iter().product()])))
                .collect::<Result<Vec<_>>>()?;
            Cuda.compile_imported(ImportedPlan(plan))?
                .run(&x, &mut out)?;
            for (i, &v) in out[0].as_slice().iter().enumerate() {
                let row = i / 4 / 12;
                let plane = row / 3 * 3 + i % 4 % 3;
                let offset = plane * h * w + row % 3 * 2 * w + i / 4 % 12 * 2;
                assert_eq!(v, x[offset]);
            }
            if keep_input {
                assert_eq!(out[1].as_slice(), x);
            }
            if keep_permuted {
                assert_eq!(out.last().unwrap().as_slice()[1], x[h * w]);
            }
        }
        Ok(())
    }

    #[test]
    fn folds_only_through_unretained_intermediates() -> Result<()> {
        for retain_scale in [false, true] {
            let mut plan = residual();
            if retain_scale {
                plan.outputs.push(4);
                plan.output_shapes.push(vec![2, 3]);
            }
            let (_, counts) = consumers(&plan);
            assert_eq!(counts, [1, 1 + usize::from(retain_scale), 1]);
            let plan = storage::prepare(ImportedPlan(plan))?;
            let ops = fuse(&counts, schedule::lower(&plan, &[])?.0);
            assert_eq!(ops.len(), plan.outputs.len());
            assert_eq!(ops[0].entry, "elementwise_chain");
            assert_eq!(ops[0].params, [6, 0, 3, 2, 3, u32::from(!retain_scale)]);
            assert_eq!(ops[0].buffers[4], *plan.outputs.last().unwrap());
            if retain_scale {
                assert_eq!(ops[1].entry, "binary_rows");
                assert_eq!(
                    ops[1].buffers,
                    [plan.outputs[1], plan.input, plan.outputs[0]]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_broadcast_left_inputs_and_aliased_broadcast_writes() -> Result<()> {
        let plan = residual();
        let (_, counts) = consumers(&plan);
        let (mut ops, _) = schedule::lower(&plan, &[])?;
        for i in [0, 1] {
            ops[i].params[2] = 3;
            assert!(chain(&ops[0], &ops[1..], &counts).is_none());
            ops[i].params[2] = 6;
        }
        for dst in [1, 2] {
            ops[2].buffers[2] = dst;
            assert!(chain(&ops[0], &ops[1..], &counts).is_none());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn fused_bias_scale_residual_matches_row_arithmetic() -> Result<()> {
        let mut program = Cuda.compile_imported(ImportedPlan(residual()))?;
        let mut outputs = [Tensor::from_array(([2, 3], vec![f32::NAN; 6]))?];
        program.run(&[1., 2., -3., 4., -5., 6.], &mut outputs)?;
        assert_eq!(outputs[0].as_slice(), [7., 6., -3., 16., -29., -3.]);
        Ok(())
    }
}
