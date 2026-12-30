//! Fuse private channel joins, rotations and attention layouts before slot reuse.
use super::schedule::Launch;
use crate::backend::{MAX_ELEMENTS, Op, Plan, attention, rotary};

#[derive(Clone, Copy)]
pub(super) enum Layout {
    Rotary(rotary::Layout),
    Joined([u32; 2]),
    Selected,
    Interleaved(usize),
    Split(attention::Split, usize),
}

#[cfg(test)]
pub(super) fn fuse(plan: &mut Plan) -> Vec<(usize, Layout)> {
    fuse_selectable(plan, true)
}

// A staged exact panel is still absent from the logical weight slot.
// Never let row selection turn it into a smaller ordinary FP32 product.
pub(super) fn fuse_selectable(plan: &mut Plan, allow_selection: bool) -> Vec<(usize, Layout)> {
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
    // Select constant rows before private pointwise projections. This
    // can expose a single query without dropping any keys or values.
    let select =
        allow_selection && plan.steps.iter().any(|s| {
            matches!(s.op, Op::Gather { width, indices, .. } if indices > 0 && indices <= width / 2)
                && plan.slots[s.src[1]].initial.is_some()
        }) && super::matrix::tiled_projections(plan);
    if select {
        crate::backend::post::fuse(plan);
    }
    let has_copies = plan.steps.windows(2).any(|p| {
        matches!(p[0].op, Op::Copy { width, dst_pitch, .. } if width < dst_pitch)
            && matches!(p[1].op, Op::Conv(_))
    });
    if !has_copies
        && !select
        && !plan
            .steps
            .iter()
            .any(|s| matches!(s.op, Op::Rotary { width: 64, .. } | Op::Attention64 { .. }))
    {
        return Vec::new();
    }
    // Count writes and remember the last first-operand reader. A second
    // projection can read the original parts without a graph-wide search.
    let mut access = Vec::new();
    if has_copies {
        access.resize(plan.slots.len(), (0, 0));
        for (i, step) in plan.steps.iter().enumerate() {
            access[step.dst].0 += 1;
            if let Some(&id) = step.src.first() {
                access[id].1 = i;
            }
        }
    }
    let mut uses = plan.uses();
    let producer = plan.producers();
    let mut skip = vec![false; plan.steps.len()];
    let mut layouts = vec![None; plan.steps.len()];
    // Start at the final scale. Refuse to drop a retained or shared result.
    for i in (0..plan.steps.len()).rev() {
        if skip[i] {
            continue;
        }
        if select && matches!(plan.steps[i].op, Op::MatMul { m: 1..=15, .. }) {
            layouts[i] = Some(Layout::Selected);
        } else if let Some(split) = attention::split(plan, i, &uses)
            && !skip[i - 9..=i + 1].contains(&true)
            && layouts[i - 9..=i + 1].iter().all(Option::is_none)
        {
            // Keep the first copy as the preparation launch. Its source
            // list keeps both multipliers live through storage planning.
            let start = i - 9;
            let mut stride = split.groups;
            if let Some((front, back)) = batch_major(plan, start, i, &uses, split)
                && !skip[front..=back].contains(&true)
                && layouts[front..=back].iter().all(Option::is_none)
            {
                plan.steps[front + 1].src[0] = plan.steps[front].src[0];
                plan.steps[back - 1].dst = plan.steps[back].dst;
                skip[front] = true;
                skip[back] = true;
                stride = split.heads;
            }
            plan.steps[start].src.extend([split.q_scale, split.k_scale]);
            plan.steps[start].dst = plan.steps[i].src[0];
            plan.steps[i].dst = plan.steps[i + 1].dst;
            skip[start + 1..i].fill(true);
            skip[i + 1] = true;
            layouts[start] = Some(Layout::Split(split, stride));
            // Values and outputs must traverse tokens at the same stride.
            layouts[i] = Some(Layout::Interleaved(stride));
        } else if let Some((value, heads)) = attention::interleaved(plan, i, &uses, &producer)
            && !skip[value]
            && !skip[i + 1]
        {
            plan.steps[i].src[2] = plan.steps[value].src[0];
            plan.steps[i].dst = plan.steps[i + 1].dst;
            skip[value] = true;
            skip[i + 1] = true;
            layouts[i] = Some(Layout::Interleaved(heads));
        } else if let Some((step, layout, chain)) = rotary::pattern(plan, i, &uses, &producer)
            && chain.iter().all(|&j| !skip[j])
        {
            for j in chain {
                skip[j] = true;
            }
            layouts[i] = Some(Layout::Rotary(layout));
            plan.steps[i] = step;
        } else if let Some((src, widths)) = joined(plan, i, i, &uses, &access, &producer) {
            let cat = plan.steps[i].src[0];
            let (count, end) = access[cat];
            if uses[cat] == 2 {
                // Both readers must independently match the same copies.
                // Never remove a retained result or a shared source write.
                if end <= i
                    || skip[end]
                    || layouts[end].is_some()
                    || plan.steps[end].src.first() != Some(&cat)
                    || plan.steps[end].dst == plan.steps[i].dst
                {
                    continue;
                }
                let Some((other, second)) = joined(plan, end, i, &uses, &access, &producer) else {
                    continue;
                };
                plan.steps[end].src = other;
                layouts[end] = Some(Layout::Joined(second));
                // One copy formerly read each source. Two projections now
                // read it, so upstream private-result fusions must see both.
                for id in std::iter::once(&src[0]).chain(&src[3..]) {
                    uses[*id] += 1;
                }
            }
            skip[i - count..i].fill(true);
            plan.steps[i].src = src;
            layouts[i] = Some(Layout::Joined(widths));
        }
    }
    let mut drops = skip.iter();
    plan.steps.retain(|_| !*drops.next().unwrap());
    // Index the surviving launches in their new order.
    layouts
        .into_iter()
        .zip(skip)
        .filter_map(|(layout, drop)| (!drop).then_some(layout))
        .enumerate()
        .filter_map(|(i, layout)| layout.map(|l| (i, l)))
        .collect()
}

// Two row-wise projections commute with a sample/token transpose.
// The inner split has already proved Q, K, V, both scales and the return
// layout. Require every additional intermediate to be private as well.
fn batch_major(
    p: &Plan,
    start: usize,
    i: usize,
    uses: &[usize],
    split: attention::Split,
) -> Option<(usize, usize)> {
    use crate::backend::{Binary, Step};
    let front = start.checked_sub(3)?;
    let [to_tokens, left, pre] = p.steps.get(front..start)? else {
        return None;
    };
    let [out, right, post, to_batch] = p.steps.get(i + 1..=i + 4)? else {
        return None;
    };
    let batch = split.groups / split.heads;
    let width = split.heads * 64;
    let rows = batch * split.tokens;
    let transpose = |s: &Step, a: usize, b: usize| {
        s.src.len() == 1
            && s.len == rows * width
            && matches!(&s.op, Op::Permute { shape, strides }
                if shape.len() == strides.len() && super::transpose::dimensions(shape, strides)
                    == Some([a as u32, b as u32, width as u32]))
    };
    let projection = |src: usize, mul: &Step, add: &Step, cols: usize| {
        let &[x, w] = mul.src.as_slice() else {
            return false;
        };
        let &[lhs, rhs] = add.src.as_slice() else {
            return false;
        };
        let Op::Binary {
            kind: Binary::Add,
            shape,
            a,
            b,
        } = &add.op
        else {
            return false;
        };
        let (bias, data, repeated) = if lhs == mul.dst {
            (rhs, a, b)
        } else if rhs == mul.dst {
            (lhs, b, a)
        } else {
            return false;
        };
        x == src
            && p.slots[w].initial.is_some()
            && p.slots[bias].initial.is_some()
            && matches!(mul.op, Op::MatMul {m,k,n} if (m,k,n) == (rows,width,cols))
            && mul.len == rows * cols
            && add.len == mul.len
            && shape.last() == Some(&cols)
            && attention::contiguous(shape, data, 1)
            && repeated.len() == shape.len()
            && matches!(repeated.as_slice(), [outer @ .., 1] if outer.iter().all(|&s| s == 0))
    };
    (batch > 1
        && transpose(to_tokens, batch, split.tokens)
        && transpose(to_batch, split.tokens, batch)
        && projection(to_tokens.dst, left, pre, 3 * width)
        && projection(out.dst, right, post, width)
        && pre.dst == split.input
        && uses[pre.dst] == 3
        && to_batch.src == [post.dst]
        && [to_tokens, left, out, right, post]
            .iter()
            .all(|s| uses[s.dst] == 1))
    .then_some((front, i + 4))
}

// Only erase a concatenation which completely fills a private slot directly
// before its pointwise convolution. Keep split-K parallelism on long dots.
fn joined(
    plan: &Plan,
    i: usize,
    copies_end: usize,
    uses: &[usize],
    access: &[(usize, usize)],
    last: &[Option<usize>],
) -> Option<(Vec<usize>, [u32; 2])> {
    let step = &plan.steps[i];
    let Op::Conv(c) = step.op else { return None };
    let &[cat, weight, bias] = step.src.as_slice() else {
        return None;
    };
    let [batch, h, w, k] = c.input;
    let rows = batch.checked_mul(h)?.checked_mul(w)?;
    let n = c.output[3];
    let (count, _) = *access.get(cat)?;
    // This pass runs before device discovery. Leave up to 1.5 waves
    // on a 256-SM device available to the split-K scheduler.
    let large = rows.div_ceil(64).checked_mul(n.div_ceil(64))? > 384;
    if c.groups != 1
        || c.kernel != [1, 1]
        || c.stride != [1, 1]
        || c.pad != [0, 0]
        || c.input[..3] != c.output[..3]
        || rows < 16
        || n < 16
        || !n.is_multiple_of(4)
        || (k >= super::matrix::SPLIT_K_MIN as usize && !large)
        || !k.is_multiple_of(16)
        || !(2..=8).contains(&count)
        // Preserve the smaller tiles on short grids.
        || (count > 3 && (uses[cat] != 1
            || rows.div_ceil(64).checked_mul(n.div_ceil(64))? <= 384))
        || !(uses[cat] == 1 || (large && uses[cat] == 2))
        || cat == plan.input
        || plan.slots[cat].initial.is_some()
        || plan.slots[cat].size > MAX_ELEMENTS
        || plan.slots[cat].size != rows.checked_mul(k)?
        || plan.slots[weight].size != k.checked_mul(n)?
        || plan.slots[bias].size != n
        || step.len != rows.checked_mul(n)?
        || plan.slots[step.dst].size != step.len
        || step.src.contains(&step.dst)
    {
        return None;
    }

    // Require a complete, ordered partition. Each source row starts at
    // channel zero, so a 16-channel tile can never straddle two sources.
    let start = copies_end.checked_sub(count)?;
    let mut sources = [0; 8];
    let mut widths = [0; 2];
    let mut offset = 0usize;
    for (j, copy) in plan.steps[start..copies_end].iter().enumerate() {
        let Op::Copy {
            rows: r,
            width,
            from: 0,
            to,
            src_pitch,
            dst_pitch,
        } = copy.op
        else {
            return None;
        };
        let &[id] = copy.src.as_slice() else {
            return None;
        };
        if copy.dst != cat
            || copy.len != plan.slots[cat].size
            || r != rows
            || width == 0
            || !width.is_multiple_of(16)
            || src_pitch != width
            || dst_pitch != k
            || to != offset
            || plan.slots[id].size != rows.checked_mul(width)?
            || last[id].is_some_and(|t| t >= start)
            || step.src.contains(&id)
            || sources[..j].contains(&id)
            || id == step.dst
        {
            return None;
        }
        // The wider join has one leading width and a uniform tail.
        if count > 3 && j > 1 && width != widths[1] as usize {
            return None;
        }
        if j < 2 {
            widths[j] = width as u32;
        }
        offset = offset.checked_add(width)?;
        sources[j] = id;
    }
    if offset != k {
        return None;
    }
    let mut src = Vec::with_capacity(count + 2);
    src.extend([sources[0], weight, bias]);
    src.extend_from_slice(&sources[1..count]);
    Some((src, widths))
}

// Specialize the marked launches before any lowering pass changes their order.
pub(super) fn apply(plan: &Plan, ops: &mut [Launch], layouts: Vec<(usize, Layout)>) {
    for (i, layout) in layouts {
        let layout = match layout {
            Layout::Split(split, stride) => {
                let mut buffers = plan.steps[i].src.clone();
                buffers.extend_from_slice(&plan.steps[i + 1].src);
                let groups = split.groups as u32;
                let tokens = split.tokens as u32;
                ops[i] = Launch {
                    entry: "split_heads64",
                    threads: 256,
                    blocks: groups * tokens.div_ceil(32),
                    buffers,
                    params: vec![tokens, stride as u32, split.heads as u32],
                    layout: None,
                };
                continue;
            }
            Layout::Interleaved(heads) => {
                debug_assert_eq!(ops[i].entry, "attention64");
                ops[i].params[2] = heads as u32;
                continue;
            }
            Layout::Selected => {
                // Every tiny product came from a larger, unbatched tiled
                // product. The tile masks partial rows, including m == 1.
                let step = &plan.steps[i];
                let Op::MatMul { m, k, n } = step.op else {
                    unreachable!()
                };
                let x = step.src[0];
                debug_assert_eq!(m * n, step.len);
                ops[i] = Launch {
                    entry: "matmul_pipeline",
                    threads: 128,
                    blocks: n.div_ceil(64) as u32,
                    buffers: vec![x, step.src[1], x, step.dst],
                    params: vec![m as u32, k as u32, n as u32, super::matrix::NO_BIAS],
                    layout: None,
                };
                continue;
            }
            Layout::Joined(widths) => {
                let step = &plan.steps[i];
                let [a, weight, bias, b, rest @ ..] = step.src.as_slice() else {
                    unreachable!("missing joined channels")
                };
                let op = &mut ops[i];
                debug_assert_eq!(op.entry, "matmul_pipeline");
                if rest.len() >= 2 {
                    // Fixed ABI. The kernel never reads the trailing aliases.
                    op.entry = "matmul_uniform";
                    op.buffers.clear();
                    op.buffers.extend([*a, *b]);
                    op.buffers.extend_from_slice(rest);
                    op.buffers.resize(8, *a);
                    op.buffers.extend([*weight, *bias, step.dst]);
                    op.params.extend(widths);
                    continue;
                }
                op.entry = "matmul_join";
                op.buffers.clear();
                op.buffers
                    .extend([*a, *b, *rest.first().unwrap_or(a), *weight, *bias, step.dst]);
                op.params.extend(widths);
                continue;
            }
            Layout::Rotary(layout) => layout,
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
        cuda::{Cuda, schedule, storage},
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

    // Negate the query input so a swapped output or a repeated query is visible.
    // Separate but identical tables force the ordinary two-launch reference.
    fn paired_heads(tokens: usize, prefix: usize, scale: bool, shared: bool) -> (Plan, Vec<f32>) {
        let (mut q, x) = rotary::head_plan(tokens, prefix * 64, false);
        let (mut k, _) = rotary::head_plan(tokens, prefix * 64, true);
        if !scale {
            for p in [&mut q, &mut k] {
                p.outputs[0] = p.steps.pop().unwrap().src[0];
            }
        }
        q.steps[0].op = Op::Map(crate::backend::Map::Neg);
        let base = q.slots.len();
        let source = k.steps[0].dst;
        let tables = &q.steps[2].src[1..];
        for step in &mut k.steps[1..] {
            for id in &mut step.src {
                if *id == source {
                    *id = q.input;
                } else if !shared || !tables.contains(id) {
                    *id += base;
                }
            }
            step.dst += base;
        }
        q.slots.extend(k.slots);
        q.steps.extend(k.steps.into_iter().skip(1));
        q.outputs.push(k.outputs[0] + base);
        q.output_shapes.extend(k.output_shapes);
        (q, x)
    }

    #[test]
    fn paired_heads_require_matching_tables_layout_and_scale() -> Result<()> {
        use crate::cuda::{KERNELS, abi, fuse as kernels};
        for (tokens, prefix, scale) in [(7, 6, false), (17, 0, true), (33, 5, true)] {
            let (mut p, _) = paired_heads(tokens, prefix, scale, true);
            let layouts = fuse(&mut p);
            let (_, counts) = kernels::consumers(&p);
            let lower = || -> Result<_> {
                let (mut ops, _) = schedule::lower(&p, &[])?;
                apply(&p, &mut ops, layouts.clone());
                Ok(ops)
            };
            let ops = kernels::fuse(&counts, lower()?);
            abi::verify(&[KERNELS], &ops)?;
            assert_eq!(ops.len(), 2);
            let pair = &ops[1];
            assert_eq!(pair.entry, "rotary_pair");
            assert_eq!(pair.threads, 128);
            assert_eq!(pair.blocks as usize, 6 * tokens.div_ceil(16));
            assert_eq!(&pair.buffers[..4], &[1, 0, 2, 3]);
            assert_eq!(&pair.buffers[4..], p.outputs.as_slice());
            assert_eq!(pair.params[2], prefix as u32);
            assert_eq!(pair.params[3], 2 * u32::from(scale));
            let edits: &[fn(&mut Launch, &mut Launch)] = &[
                |_, k| k.blocks *= 2,
                |_, k| k.params[2] += 1,
                |_, k| k.params[3] ^= 1,
                |_, k| k.params[4] ^= 1,
                |_, k| k.buffers.swap(1, 2),
                |q, k| k.buffers[0] = q.buffers[3],
                |q, k| k.buffers[3] = q.buffers[0],
                |q, k| k.buffers[3] = q.buffers[3],
            ];
            for edit in edits {
                let mut ops = lower()?;
                let [_, q, k] = ops.as_mut_slice() else {
                    unreachable!()
                };
                edit(q, k);
                assert_eq!(kernels::fuse(&counts, ops).len(), 3);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn paired_heads_match_separate_rotations_bitwise() -> Result<()> {
        for (tokens, prefix, scale) in [(7, 6, false), (17, 0, true), (33, 5, true)] {
            let (p, mut x) = paired_heads(tokens, prefix, scale, true);
            let (r, _) = paired_heads(tokens, prefix, scale, false);
            let empty = || {
                p.output_shapes
                    .iter()
                    .map(|s| Tensor::from_array((s.clone(), vec![f32::NAN; x.len()])))
                    .collect::<Result<Vec<_>>>()
            };
            let (mut a, mut b) = (empty()?, empty()?);
            let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
            let mut reference = Cuda.compile_imported(ImportedPlan(r))?;
            for _ in 0..2 {
                fused.run(&x, &mut a)?;
                reference.run(&x, &mut b)?;
                for (u, v) in a.iter().zip(&b) {
                    for (&left, &right) in u.as_slice().iter().zip(v.as_slice()) {
                        assert!(right.is_finite());
                        assert_eq!(left.to_bits(), right.to_bits());
                    }
                }
                x.rotate_left(13);
            }
        }
        Ok(())
    }

    #[test]
    fn folds_only_permutations_with_single_use_results() -> Result<()> {
        for (mut plan, _) in rotary::head_cases() {
            let layouts = fuse(&mut plan);
            assert_eq!(layouts.len(), 1);
            let plan = storage::prepare(ImportedPlan(plan))?;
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

    fn biased_split(batch: usize, heads: usize, tokens: usize) -> Plan {
        use crate::backend::{Binary, Slot, Step};
        let mut p = attention::split_plan(batch, heads, tokens);
        let width = 3 * heads * 64;
        let len = batch * tokens * width;
        let bias = p.slots.len();
        p.slots.push(Slot {
            size: width,
            initial: Some((0..width).map(|i| (i % 71) as f32 * 0.007 - 0.2).collect()),
        });
        let dst = p.slots.len();
        p.slots.push(Slot {
            size: len,
            initial: None,
        });
        for step in &mut p.steps[..3] {
            step.src[0] = dst;
        }
        p.steps.insert(
            0,
            Step {
                op: Op::Binary {
                    kind: Binary::Add,
                    shape: vec![batch * tokens, width],
                    a: vec![0, 1],
                    b: vec![width, 1],
                },
                src: vec![bias, p.input],
                dst,
                len,
            },
        );
        p
    }

    fn projected_split(b: usize, h: usize, t: usize) -> Plan {
        use crate::backend::{Binary, Slot, Step};
        let mut p = biased_split(b, h, t);
        let (m, n) = (b * t, h * 64);
        let len = m * n;
        let mut slot = |size: usize, seed: usize| {
            let id = p.slots.len();
            let initial = (seed != 0).then(|| {
                (0..size)
                    .map(|j| ((j * seed % 101) as f32 - 50.) / 2048.)
                    .collect()
            });
            p.slots.push(Slot { size, initial });
            id
        };
        let input = slot(len, 0);
        let first = slot(len, 0);
        let second = slot(len, 0);
        let biased = slot(len, 0);
        let back = slot(len, 0);
        let dst = slot(len, 0);
        p.steps.splice(
            0..0,
            [
                Step {
                    op: Op::Permute {
                        shape: vec![t, b, n],
                        strides: vec![n, t * n, 1],
                    },
                    src: vec![input],
                    dst: first,
                    len,
                },
                Step {
                    op: Op::MatMul { m, k: n, n: 3 * n },
                    src: vec![first, slot(3 * n * n, 17)],
                    dst: p.input,
                    len: 3 * len,
                },
            ],
        );
        p.steps.extend([
            Step {
                op: Op::MatMul { m, k: n, n },
                src: vec![p.outputs[0], slot(n * n, 23)],
                dst: second,
                len,
            },
            Step {
                op: Op::Binary {
                    kind: Binary::Add,
                    shape: vec![t, b, n],
                    a: vec![b * n, n, 1],
                    b: vec![0, 0, 1],
                },
                src: vec![second, slot(n, 37)],
                dst: biased,
                len,
            },
            Step {
                op: Op::Permute {
                    shape: vec![b, t, n],
                    strides: vec![n, b * n, 1],
                },
                src: vec![biased],
                dst: back,
                len,
            },
            Step {
                op: Op::Binary {
                    kind: Binary::Add,
                    shape: vec![m, n],
                    a: vec![n, 1],
                    b: vec![n, 1],
                },
                src: vec![input, back],
                dst,
                len,
            },
        ]);
        p.input = input;
        p.input_shape = vec![b, t, n];
        p.outputs[0] = dst;
        p.output_shapes[0] = p.input_shape.clone();
        p
    }

    #[test]
    fn sample_major_attention_requires_private_inverse_transposes() -> Result<()> {
        use crate::cuda::{fuse as kernels, matrix};
        let plan = projected_split(2, 6, 137);
        let mut p = plan.clone();
        let layouts = fuse(&mut p);
        let (uses, counts) = kernels::consumers(&p);
        let (mut launches, _) = schedule::lower(&p, &[])?;
        apply(&p, &mut launches, layouts);
        matrix::pack(&uses, &mut p, &mut launches);
        let ops = kernels::fuse(&counts, launches);
        let [left, prep, att, right] = ops.as_slice() else {
            panic!("expected four launches")
        };
        assert_eq!(left.buffers[0], plan.input);
        assert_eq!(prep.entry, "attention_inputs");
        assert_eq!(prep.params, [137, 6, 6]);
        assert_eq!(prep.blocks, 12 * 5);
        assert_eq!(att.params[2], 6);
        assert_eq!(right.entry, "matmul_panels_post");
        assert_eq!(right.buffers.last(), Some(&plan.outputs[0]));
        let unchanged = |mut p: Plan| {
            let layouts = fuse(&mut p);
            assert!(matches!(p.steps[0].op, Op::Permute { .. }));
            assert!(
                layouts
                    .iter()
                    .all(|(_, l)| !matches!(l, Layout::Split(_, 6)))
            );
        };
        for i in [0, 1, 2, 13, 14, 15] {
            let mut p = plan.clone();
            p.outputs.push(p.steps[i].dst);
            p.output_shapes.push(vec![p.steps[i].len]);
            unchanged(p);
        }
        let mut other = plan.clone();
        other.steps[17].src[0] = other.steps[14].dst;
        unchanged(other);
        for i in [0, 16] {
            let mut p = plan.clone();
            let Op::Permute { shape, strides } = &mut p.steps[i].op else {
                unreachable!()
            };
            *strides = vec![shape[1] * 384, 384, 1];
            unchanged(p);
        }
        let mut bad = plan.clone();
        let Op::Binary { b, .. } = &mut bad.steps[15].op else {
            unreachable!()
        };
        b[1] = 384;
        unchanged(bad);
        let mut bad = plan;
        let Op::MatMul { m, k, .. } = &mut bad.steps[1].op else {
            unreachable!()
        };
        std::mem::swap(m, k);
        unchanged(bad);
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn sample_major_attention_matches_explicit_transposes() -> Result<()> {
        for (batch, heads, tokens) in [(2, 2, 137), (3, 6, 257)] {
            let p = projected_split(batch, heads, tokens);
            let n = batch * heads * tokens * 64;
            let output = || Tensor::from_array(([batch, tokens, heads * 64], vec![f32::NAN; n]));
            let (mut expected, mut actual) = (
                [
                    output()?,
                    Tensor::from_array(([tokens, batch, heads * 64], vec![f32::NAN; n]))?,
                ],
                [output()?],
            );
            let mut explicit = p.clone();
            explicit.outputs.push(p.steps[0].dst);
            explicit.output_shapes.push(vec![tokens, batch, heads * 64]);
            let mut a = Cuda.compile_imported(ImportedPlan(explicit))?;
            let mut b = Cuda.compile_imported(ImportedPlan(p))?;
            for seed in [11, 37] {
                let x: Vec<_> = (0..n)
                    .map(|i| ((i * seed + i / 7) % 131) as f32 * 0.007 - 0.4)
                    .collect();
                a.run(&x, &mut expected)?;
                b.run(&x, &mut actual)?;
                for (&u, &v) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
                    assert!(u.is_finite());
                    assert_eq!(u.to_bits(), v.to_bits());
                }
            }
        }
        Ok(())
    }

    fn rotary_attention(tokens: usize, scale: bool) -> Plan {
        use crate::backend::{Slot, Step};
        let (mut p, _) = paired_heads(tokens, 5, scale, true);
        let dst = p.slots.len();
        let len = 6 * tokens * 64;
        let mut src = std::mem::take(&mut p.outputs);
        src.push(p.input);
        p.slots.push(Slot {
            size: len,
            initial: None,
        });
        p.steps.push(Step {
            op: Op::Attention64 {
                tokens,
                queries: tokens,
                scale: -0.375,
            },
            src,
            dst,
            len,
        });
        p.outputs.push(dst);
        p.output_shapes = vec![vec![2, 3, tokens, 64]];
        p
    }

    #[test]
    fn packed_keys_require_matching_private_attention() -> Result<()> {
        use crate::cuda::{KERNELS, abi, fuse as kernels, matrix};
        for (p, entry, threads) in [
            (rotary_attention(159, true), "rotary_pair_packed", 256),
            (rotary_attention(256, false), "rotary_pair_packed", 256),
            (biased_split(3, 5, 257), "attention_inputs_packed", 288),
            (rotary_attention(288, false), "rotary_pair_packed", 288),
            (biased_split(2, 3, 289), "attention_inputs_packed", 320),
            (biased_split(2, 3, 320), "attention_inputs_packed", 320),
        ] {
            let lower = |processors| -> Result<_> {
                let mut p = p.clone();
                let layouts = fuse(&mut p);
                let (mut ops, _) = schedule::lower(&p, &[])?;
                apply(&p, &mut ops, layouts);
                let ops = kernels::fuse(&kernels::consumers(&p).1, ops);
                Ok(matrix::split(ops, p.slots.len(), processors).0)
            };
            let mut ops = lower(1)?;
            let i = ops.len() - 1;
            let blocks = ops[i].blocks;
            matrix::pair_keys(&mut ops, &p.outputs);
            abi::verify(&[KERNELS], &ops)?;
            assert_eq!(ops[i - 1].entry, entry);
            assert_eq!(ops[i].entry, "attention64_packed");
            assert_eq!((ops[i].blocks, ops[i].threads), (blocks, threads));
            let mut narrow = lower(2048)?;
            assert_eq!(narrow[i].entry, "attention64");
            matrix::pair_keys(&mut narrow, &p.outputs);
            assert_eq!(narrow[i - 1].entry, entry);
            assert_eq!(narrow[i].entry, "attention64_packed");
            assert_eq!((narrow[i].blocks, narrow[i].threads), (blocks, threads));
            for case in 0..8 {
                let mut ops = lower(1)?;
                let mut outputs = p.outputs.clone();
                let key = ops[i].buffers[1];
                match case {
                    0 => ops[i].blocks -= 1,
                    1 => outputs.push(key),
                    2 => ops[i].params[1] -= 1,
                    3 => ops[i - 1].blocks += 1,
                    4 => ops[i].buffers.swap(0, 1),
                    5 => ops[i].buffers[2] = key,
                    6 => ops[i - 1].buffers[0] = key,
                    _ => ops.extend(lower(1)?),
                }
                let before = ops[i - 1].entry;
                matrix::pair_keys(&mut ops, &outputs);
                assert_eq!(ops[i - 1].entry, before, "case {case}");
                assert_ne!(ops[i].entry, "attention64_packed", "case {case}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn packed_rotary_keys_match_visible_transpose_bitwise() -> Result<()> {
        for (tokens, scale) in [
            (159, true),
            (201, false),
            (257, false),
            (288, true),
            (301, true),
        ] {
            let mut p = rotary_attention(tokens, scale);
            // Increase the batch axis of the paired-head fixture so the
            // ordinary scheduler uses wide attention on a full-size GPU.
            let len = 8 * 3 * tokens * 64;
            p.input_shape[0] = 8;
            p.output_shapes[0][0] = 8;
            p.slots[p.input].size = len;
            for step in &mut p.steps {
                if let Op::Permute { shape, .. } | Op::Binary { shape, .. } = &mut step.op {
                    shape[0] *= 4;
                }
                step.len = len;
                p.slots[step.dst].size = len;
            }
            let mut visible = p.clone();
            visible.outputs.push(p.steps.last().unwrap().src[1]);
            visible.output_shapes.push(vec![8, 3, 64, tokens]);
            let empty = || Tensor::from_array(([8, 3, tokens, 64], vec![f32::NAN; len]));
            let mut expected = [
                empty()?,
                Tensor::from_array(([8, 3, 64, tokens], vec![f32::NAN; len]))?,
            ];
            let mut actual = [empty()?];
            let mut reference = Cuda.compile_imported(ImportedPlan(visible))?;
            let mut packed = Cuda.compile_imported(ImportedPlan(p))?;
            for seed in [11, 37] {
                let x: Vec<_> = (0..len)
                    .map(|i| ((i * seed + i / 7) % 131) as f32 * 0.007 - 0.4)
                    .collect();
                reference.run(&x, &mut expected)?;
                packed.run(&x, &mut actual)?;
                for (&a, &b) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
                    assert!(a.is_finite());
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn attention_inputs_require_private_bias_first_and_disjoint_writes() -> Result<()> {
        use crate::cuda::fuse as kernels;
        let mut p = biased_split(2, 3, 137);
        let layouts = fuse(&mut p);
        let (_, counts) = kernels::consumers(&p);
        let lower = || -> Result<_> {
            let (mut ops, _) = schedule::lower(&p, &[])?;
            apply(&p, &mut ops, layouts.clone());
            Ok(ops)
        };
        let ops = kernels::fuse(&counts, lower()?);
        let [prep, att] = ops.as_slice() else {
            panic!("expected two launches")
        };
        assert_eq!(prep.entry, "attention_inputs");
        assert_eq!(prep.params, [137, 6, 3]);
        assert_eq!((prep.blocks, prep.threads), (30, 256));
        assert_eq!(&prep.buffers[..2], &[p.input, p.steps[0].src[0]]);
        assert_eq!(&prep.buffers[2..4], &p.steps[1].src[1..]);
        assert_eq!(&prep.buffers[4..], &att.buffers[..3]);
        assert_eq!(att.params[2], 6);
        assert_eq!(att.buffers[3], p.outputs[0]);
        assert_eq!(kernels::fuse(&[2, 1, 1], lower()?).len(), 3);
        let mut reversed = lower()?;
        reversed[0].buffers.swap(0, 1);
        reversed[0].params.swap(2, 3);
        assert_eq!(kernels::fuse(&counts, reversed).len(), 3);
        let mut broadcast = lower()?;
        broadcast[0].params[2] *= 2;
        assert_eq!(kernels::fuse(&counts, broadcast).len(), 3);
        for (dst, alias) in [(3, p.input), (4, prep.buffers[1]), (5, prep.buffers[4])] {
            let mut bad = lower()?;
            bad[1].buffers[dst] = alias;
            assert_eq!(kernels::fuse(&counts, bad).len(), 3);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn attention_inputs_match_explicit_bias_and_two_scales() -> Result<()> {
        for (batch, heads, tokens) in [
            (1, 5, 128),
            (2, 3, 137),
            (5, 5, 257),
            (3, 7, 289),
            (3, 2, 320),
        ] {
            let p = biased_split(batch, heads, tokens);
            let n = batch * heads * tokens * 64;
            let blank = || Tensor::from_array(([tokens, batch, heads, 64], vec![f32::NAN; n]));
            let (mut expected, mut actual) = ([blank()?], [blank()?]);
            let mut explicit = Cuda.compile(&p)?;
            let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
            for seed in [17, 47] {
                let x: Vec<_> = (0..3 * n)
                    .map(|i| ((i * seed + i / 7) % 103) as f32 * 0.003 - 0.17)
                    .collect();
                explicit.run(&x, &mut expected)?;
                fused.run(&x, &mut actual)?;
                for (&a, &b) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
                    assert!(a.is_finite());
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn split_heads_preserve_scales_and_token_order() -> Result<()> {
        for (batch, heads, t) in [(1, 2, 128), (2, 3, 137), (3, 2, 320)] {
            let mut p = attention::split_plan(batch, heads, t);
            let mut visible = p.clone();
            visible.outputs.push(p.steps[7].dst);
            visible.output_shapes.push(vec![batch, heads, t, 64]);
            assert!(fuse(&mut visible).is_empty());
            let layouts = fuse(&mut p);
            let p = storage::prepare(ImportedPlan(p))?;
            let (mut ops, _) = schedule::lower(&p, &[])?;
            apply(&p, &mut ops, layouts);
            let [prep, att] = ops.as_slice() else {
                panic!("expected two launches")
            };
            let groups = (batch * heads) as u32;
            assert_eq!(prep.entry, "split_heads64");
            assert_eq!(prep.params, [t as u32, groups, heads as u32]);
            assert_eq!(prep.blocks, groups * (t as u32).div_ceil(32));
            assert_eq!(&prep.buffers[3..], &att.buffers[..3]);
            assert_eq!(prep.buffers[0], p.input);
            assert_eq!(att.entry, "attention64");
            assert_eq!(att.params[2], groups);
            assert_eq!(att.buffers[3], p.outputs[0]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn split_heads_match_explicit_cuda_scaling() -> Result<()> {
        for (batch, heads, t) in [(1, 2, 128), (2, 3, 137), (4, 3, 257), (3, 2, 320)] {
            let p = attention::split_plan(batch, heads, t);
            let mut visible = p.clone();
            visible.outputs.push(p.steps[9].dst);
            visible.output_shapes.push(vec![batch, heads, t, 64]);
            let mut expected = visible
                .output_shapes
                .iter()
                .map(|s| Tensor::from_array((s.clone(), vec![f32::NAN; s.iter().product()])))
                .collect::<Result<Vec<_>>>()?;
            let n = batch * heads * t * 64;
            let mut actual = [Tensor::from_array((
                p.output_shapes[0].clone(),
                vec![f32::NAN; n],
            ))?];
            let mut explicit = Cuda.compile_imported(ImportedPlan(visible))?;
            let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
            for seed in [29, 37] {
                let input: Vec<_> = (0..3 * n)
                    .map(|i| ((i * seed + i / 7) % 137) as f32 * 0.003 - 0.18)
                    .collect();
                explicit.run(&input, &mut expected)?;
                fused.run(&input, &mut actual)?;
                for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                    assert!(a.is_finite());
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
        Ok(())
    }
}
