//! Fold layout changes around rotary embeddings and attention before slot reuse.
use super::schedule::Launch;
use crate::backend::{
    Op, Plan, attention,
    rotary::{self, Layout},
};

#[derive(Clone, Copy)]
pub(super) enum Heads {
    Rotary(Layout),
    Interleaved(usize),
}

pub(super) fn fuse(plan: &mut Plan) -> Vec<(usize, Heads)> {
    rotary::fuse(plan);
    // The shared matcher can also produce a causal cache operation for a
    // single query over more than 320 keys. Keep those plans unfused.
    if !plan.steps.iter().any(|s| {
        matches!(
            s.op,
            Op::Softmax {
                axis: 321..=2048,
                inner: 1
            }
        )
    }) {
        attention::fuse(plan);
    }
    if !plan
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::Rotary { width: 64, .. } | Op::Attention64 { .. }))
    {
        return Vec::new();
    }
    let uses = plan.uses();
    let producer = plan.producers();
    let mut skip = vec![false; plan.steps.len()];
    let mut layouts = vec![None; plan.steps.len()];
    // Start at the final scale. Refuse to drop a retained or shared result.
    for i in (0..plan.steps.len()).rev() {
        if skip[i] {
            continue;
        }
        if let Some((value, heads)) = attention::interleaved(plan, i, &uses, &producer)
            && !skip[value]
            && !skip[i + 1]
        {
            plan.steps[i].src[2] = plan.steps[value].src[0];
            plan.steps[i].dst = plan.steps[i + 1].dst;
            skip[value] = true;
            skip[i + 1] = true;
            layouts[i] = Some(Heads::Interleaved(heads));
        } else if let Some((step, layout, chain)) = rotary::pattern(plan, i, &uses, &producer)
            && chain.iter().all(|&j| !skip[j])
        {
            for j in chain {
                skip[j] = true;
            }
            layouts[i] = Some(Heads::Rotary(layout));
            plan.steps[i] = step;
        }
    }
    let mut drops = skip.iter();
    plan.steps.retain(|_| !*drops.next().unwrap());
    // Slots may move in finish(). Surviving steps retain their order.
    layouts
        .into_iter()
        .zip(skip)
        .filter_map(|(layout, drop)| (!drop).then_some(layout))
        .enumerate()
        .filter_map(|(i, layout)| layout.map(|l| (i, l)))
        .collect()
}

// The scalar rotation path is the default for direct plans and other widths.
// Specialize the marked launches before any lowering pass changes their order.
pub(super) fn apply(plan: &Plan, ops: &mut [Launch], layouts: Vec<(usize, Heads)>) {
    for (i, layout) in layouts {
        let layout = match layout {
            Heads::Interleaved(heads) => {
                debug_assert_eq!(ops[i].entry, "attention64");
                ops[i].params[2] = heads as u32;
                continue;
            }
            Heads::Rotary(layout) => layout,
        };
        let step = &plan.steps[i];
        let Op::Rotary {
            width: 64,
            period,
            prefix,
        } = step.op
        else {
            unreachable!("only 64-channel rotations are marked")
        };
        let tokens = (period + prefix) / 64;
        let flags = u32::from(layout.transpose) | (u32::from(layout.scale.is_some()) << 1);
        let op = &mut ops[i];
        op.entry = "rotary_heads";
        op.blocks = (step.len / 64 / tokens * tokens.div_ceil(16)) as u32;
        op.threads = 128;
        op.params = vec![
            layout.heads as u32,
            tokens as u32,
            (prefix / 64) as u32,
            flags,
            layout.scale.unwrap_or(1.).to_bits(),
        ];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result, Tensor,
        backend::{Backend, ImportedPlan},
        cpu::Cpu,
        cuda::{Cuda, schedule},
    };

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn interleaved_attention_matches_cpu_at_tile_edges() -> Result<()> {
        for (batch, heads, tokens, queries) in [(2, 3, 137, 17), (1, 2, 320, 8), (2, 1, 255, 1)] {
            let p = attention::interleaved_plan(batch, heads, tokens, queries, 0.125);
            let n = batch * heads * queries * 64;
            let values = (0..batch * tokens * heads * 64)
                .map(|i| (i * 13 % 97) as f32 * 0.021 - 1.)
                .collect::<Vec<_>>();
            let mut cpu = Cpu { threads: 1 }.compile(&p)?;
            let mut cuda = Cuda.compile_imported(ImportedPlan(p))?;
            let mut expected = [Tensor::from_array((
                [batch, queries, heads, 64],
                vec![0.; n],
            ))?];
            let mut result = [Tensor::from_array((
                [batch, queries, heads, 64],
                vec![f32::NAN; n],
            ))?];
            cpu.run(&values, &mut expected)?;
            cuda.run(&values, &mut result)?;
            for (&x, &y) in expected[0].as_slice().iter().zip(result[0].as_slice()) {
                assert!((x - y).abs() <= 2e-5 * (1. + x.abs()), "CPU {x}, CUDA {y}");
            }
        }
        Ok(())
    }

    #[test]
    fn folds_only_permutations_with_single_use_results() -> Result<()> {
        for (mut plan, _) in rotary::head_cases() {
            let layouts = fuse(&mut plan);
            assert_eq!(layouts.len(), 1);
            let plan = ImportedPlan(plan).finish()?;
            let (mut launches, _) = schedule::lower(&plan, &[])?;
            apply(&plan, &mut launches, layouts);
            assert_eq!(launches.len(), 2);
            assert_eq!(launches[1].entry, "rotary_heads");
        }
        let (mut p, _) = rotary::head_plan(17, 64, true);
        p.outputs.push(p.steps[1].dst);
        p.output_shapes.push(vec![2, 3, 17, 64]);
        assert!(fuse(&mut p).is_empty());
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn fused_rotations_match_cpu_across_prefixes_and_layouts() -> Result<()> {
        let (mut small, values) = rotary::head_plan(17, 320, true);
        if let Op::Rotary { width, .. } = &mut small.steps[2].op {
            *width = 8;
        }
        for (p, x) in rotary::head_cases().chain([(small, values)]) {
            let shape = p.output_shapes[0].clone();
            let mut cpu = Cpu { threads: 1 }.compile(&p)?;
            let mut gpu = Cuda.compile_imported(ImportedPlan(p))?;
            let mut reference = [Tensor::from_array((
                shape.clone(),
                vec![f32::NAN; x.len()],
            ))?];
            let mut result = [Tensor::from_array((shape, vec![f32::NAN; x.len()]))?];
            cpu.run(&x, &mut reference)?;
            gpu.run(&x, &mut result)?;
            for (&a, &b) in reference[0].as_slice().iter().zip(result[0].as_slice()) {
                assert!((a - b).abs() <= 2e-6 * (1. + a.abs()), "CPU {a}, CUDA {b}");
            }
        }
        Ok(())
    }
}
