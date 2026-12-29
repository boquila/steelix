use super::schedule::Launch;
use crate::backend::Plan;

// Call only on the importer's logical plan, before finish() reuses slots.
// uses() includes retained outputs. Public physical plans pass &[] to fuse.
pub(super) fn single_use(plan: &Plan) -> Vec<bool> {
    let uses = plan.uses();
    plan.steps.iter().map(|s| uses[s.dst] == 1).collect()
}

// Run immediately after lowering, before any other schedule optimization.
pub(super) fn fuse(last: &[bool], ops: Vec<Launch>) -> Vec<Launch> {
    if ops.len() != last.len() {
        return ops;
    }

    let mut result = Vec::with_capacity(ops.len());
    let mut iter = ops.into_iter();
    while let Some(op) = iter.next() {
        let i = last.len() - iter.len() - 1;
        if let Some((fused, count)) = chain(&op, iter.as_slice(), &last[i..]) {
            result.push(fused);
            let _ = iter.nth(count - 1);
        } else {
            result.push(op);
        }
    }
    result
}

fn chain(a: &Launch, rest: &[Launch], last: &[bool]) -> Option<(Launch, usize)> {
    let b = rest.first()?;
    if !last[0] {
        return None;
    }
    let (len, kind, x, y, period, tmp) = match (a.entry, &a.params[..], &a.buffers[..]) {
        ("binary_rows", &[n, k @ (0 | 2), left, w], &[x, y, t]) if left == n => (n, k, x, y, w, t),
        ("map_values", &[n, 16, ..], &[x, t]) => (n, 16, x, x, n, t),
        _ => return None,
    };
    if b.params.first() != Some(&len) || b.buffers.first() != Some(&tmp) {
        return None;
    }
    let (post, z, width, mut dst) = match (b.entry, &b.params[..], &b.buffers[..]) {
        ("activation", &[_, k], &[_, dst]) => (k + 3, x, len, dst),
        ("map_values", &[_, k @ (15..=17), ..], &[_, dst]) => (k, x, len, dst),
        ("binary_rows", &[_, k @ (0 | 2), left, w], &[_, z, dst]) if left == len && z != tmp => {
            (k, z, w, dst)
        }
        _ => return None,
    };
    let mut residual = None;
    if let Some(c) = rest.get(1)
        && last[1]
        && post == 2
        && c.entry == "binary_rows"
        && c.params == [len, 0, len, len]
        && let &[src, skip, out] = c.buffers.as_slice()
        && src == dst
        && skip != dst
        && skip != tmp
    {
        residual = Some(skip);
        dst = out;
    }
    // Slot reuse can make the final store alias an earlier source. Each
    // lane can replace its own element, but never a broadcast operand.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result, Tensor,
        backend::{Backend, Binary, ImportedPlan, Op, Slot, Step},
        cuda::{Cuda, schedule},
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
    fn folds_only_through_unretained_intermediates() -> Result<()> {
        for retain_scale in [false, true] {
            let mut plan = residual();
            if retain_scale {
                plan.outputs.push(4);
                plan.output_shapes.push(vec![2, 3]);
            }
            let single = single_use(&plan);
            assert_eq!(single, [true, !retain_scale, true]);
            let plan = ImportedPlan(plan).finish()?;
            let ops = fuse(&single, schedule::lower(&plan, &[])?.0);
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
        let single = single_use(&plan);
        let (mut ops, _) = schedule::lower(&plan, &[])?;
        for i in [0, 1] {
            ops[i].params[2] = 3;
            assert!(chain(&ops[0], &ops[1..], &single).is_none());
            ops[i].params[2] = 6;
        }
        for dst in [1, 2] {
            ops[2].buffers[2] = dst;
            assert!(chain(&ops[0], &ops[1..], &single).is_none());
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
