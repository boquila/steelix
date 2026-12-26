//! Process a single head directly from [token,batch,3,head,64].
//! Scale Q and K separately and transpose K while gathering. Retain
//! only one head per worker, then write [token,batch,head,64] in place.
use super::*;

pub(in crate::cpu) fn fuse(p: &mut Plan, kernels: &mut Vec<Kernel>) {
    if !p
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::Attention64 { .. }))
    {
        return;
    }
    let uses = p.uses();
    let mut drop = vec![false; p.steps.len()];
    for i in 9..p.steps.len().saturating_sub(1) {
        if !matches!(p.steps[i].op, Op::Attention64 { .. })
            || kernels[i - 9..=i + 1]
                .iter()
                .any(|k| !matches!(k, Kernel::Generic))
        {
            continue;
        }
        let Some(split) = attention::split(p, i, &uses) else {
            continue;
        };
        let dst = p.steps[i + 1].dst;
        let s = &mut p.steps[i];
        debug_assert_eq!(s.len, split.groups * split.tokens * 64);
        s.src = vec![split.input, split.q_scale, split.k_scale];
        s.dst = dst;
        kernels[i] = Kernel::SplitHeads(split.heads);
        drop[i - 9..i].fill(true);
        drop[i + 1] = true;
    }
    let mut keep = drop.iter();
    p.steps.retain(|_| !*keep.next().unwrap());
    let mut keep = drop.into_iter();
    kernels.retain(|_| !keep.next().unwrap());
}

vectorized! {
    pub(in crate::cpu) fn run(
        tokens: usize,
        heads: usize,
        scale: f32,
        [x, q_scale, k_scale]: [&[f32]; 3],
        dst: &mut [f32],
        scratch: &mut [f32],
    ) {
        assert!((128..=320).contains(&tokens) && heads > 0);
        let stride = tokens * 64;
        let groups = dst.len() / stride;
        assert!(
            groups > 0
                && groups.is_multiple_of(heads)
                && dst.len() == groups * stride
                && x.len() >= dst.len().checked_mul(3).unwrap()
        );
        let pitch = groups * 64;
        let size = 3 * stride;
        let parts = groups.min(scratch.len() / size);
        assert!(parts > 0);
        let factors = [q_scale[0], k_scale[0]];
        let output = Output(dst.as_mut_ptr());
        scratch[..parts * size]
            .par_chunks_exact_mut(size)
            .enumerate()
            .for_each(|(part, tmp)| {
                let (q, kv) = tmp.split_at_mut(stride);
                let (k, v) = kv.split_at_mut(stride);
                // SAFETY: each group selects one valid batch and head. All input
                // rows have three head blocks and each output group owns disjoint
                // columns for every token, even in the final overlapping query tile.
                unsafe {
                    let qs = v::splat(factors[0]);
                    let ks = v::splat(factors[1]);
                    for g in part * groups / parts..(part + 1) * groups / parts {
                        let col = (g / heads * 3 * heads + g % heads) * 64;
                        let mut tile = [[v::zero(); 16]; 4];
                        for base in (0..tokens).step_by(16) {
                            let count = (tokens - base).min(16);
                            for i in 0..count {
                                let t = base + i;
                                let src = x.as_ptr().add(t * 3 * pitch + col);
                                for (j, block) in tile.iter_mut().enumerate() {
                                    let p = src.add(j * 16);
                                    let offset = t * 64 + j * 16;
                                    v::store(q.as_mut_ptr().add(offset), v::mul(v::load(p), qs));
                                    block[i] = v::mul(v::load(p.add(heads * 64)), ks);
                                    v::store(
                                        v.as_mut_ptr().add(offset),
                                        v::load(p.add(heads * 128)),
                                    );
                                }
                            }
                            let mask = ((1u32 << count) - 1) as u16;
                            for (j, block) in tile.iter_mut().enumerate() {
                                heads::transpose16(block);
                                for (i, &value) in block.iter().enumerate() {
                                    let p = k.as_mut_ptr().add((j * 16 + i) * tokens + base);
                                    v::mask_store(p, mask, value);
                                }
                            }
                        }
                        attention_head::<6>(
                            tokens,
                            tokens,
                            [64, pitch],
                            [q, k, v],
                            scale,
                            output.ptr().add(g * 64),
                        );
                    }
                }
            });
    }
}

#[test]
fn split_heads_match_visible_permutations_on_reused_scratch() -> Result<()> {
    if !v::enabled() {
        return Ok(());
    }
    for (batch, heads, tokens, threads) in [
        (1, 2, 128, 1),
        (2, 3, 145, 4),
        (2, 5, 257, 3),
        (1, 3, 319, 4),
        (1, 3, 320, 8),
    ] {
        let p = attention::split_plan(batch, heads, tokens);
        let mut claimed = p.clone();
        let mut marks = vec![Kernel::Generic; p.steps.len()];
        marks[2] = Kernel::Slice(0);
        fuse(&mut claimed, &mut marks);
        assert_eq!(claimed.steps.len(), 11);
        let mut fused = p.clone();
        let marks = traffic::fuse(&mut fused);
        assert!(matches!(marks.as_slice(),[Kernel::SplitHeads(h)] if *h==heads));
        assert_eq!(fused.steps[0].dst, p.outputs[0]);
        assert_eq!(fused.steps[0].src, [0, 1, 2]);
        let cpu = Cpu { threads };
        let mut reference = cpu.compile(&p)?;
        let mut optimized = cpu.compile_imported(ImportedPlan(p))?;
        let n = batch * heads * tokens * 64;
        let out = || Tensor::from_array(([tokens, batch, heads, 64], vec![f32::NAN; n]));
        let mut expected = [out()?];
        let mut actual = [out()?];
        for seed in [11usize, 29] {
            let x = (0..3 * n)
                .map(|i| ((i * seed + i / 7) % 173) as f32 * 0.0061 - 0.5)
                .collect::<Vec<_>>();
            reference.run(&x, &mut expected)?;
            optimized.run(&x, &mut actual)?;
            for (&a, &b) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
                assert!(
                    a.is_finite() && a.to_bits() == b.to_bits(),
                    "{batch}x{heads}x{tokens}: {a} versus {b}"
                );
            }
        }
    }
    Ok(())
}
