use super::*;

pub(super) fn residual(
    x: &[f32],
    bias: &[f32],
    skip: &[f32],
    scale: Option<&[f32]>,
    dst: &mut [f32],
) {
    let width = bias.len();
    dst.par_chunks_exact_mut(width)
        .with_min_len((4096 / width).max(1))
        .zip(x.par_chunks_exact(width))
        .zip(skip.par_chunks_exact(width))
        .for_each(|((out, row), residual)| {
            if let Some(s) = scale {
                for i in 0..width {
                    out[i] = (row[i] + bias[i]) * s[i] + residual[i];
                }
            } else {
                for i in 0..width {
                    out[i] = (row[i] + bias[i]) + residual[i];
                }
            }
        });
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Finish {
    Bias { first: bool },
    Gelu(Map),
    Residual(bool),
}

// Combine private projections with their final stores before slot reuse.
pub(super) fn fuse(plan: &mut Plan, kernels: &mut Vec<Kernel>, workers: usize) {
    if workers == 0
        || !plan.steps.iter().any(|s| {
            matches!(
                s.op,
                Op::BiasGelu { .. }
                    | Op::BiasResidual { .. }
                    | Op::Unary(Activation::Sigmoid)
                    | Op::Binary {
                        kind: Binary::Add,
                        ..
                    }
            )
        })
        || plan
            .steps
            .iter()
            .any(|s| matches!(s.op, Op::MultiHeadAttention { .. }))
    {
        return;
    }
    let uses = plan.uses();
    let mut drop = vec![false; plan.steps.len()];
    for i in 1..plan.steps.len() {
        if drop[i - 1] {
            continue;
        }
        // Decide before memory assignment, while all seven values still
        // have distinct logical slots and all earlier annotations are known.
        if let Op::MatMul { m, k, n } = plan.steps[i - 1].op
            && m >= 8
            && k > 0
            && n >= 32
            && n.is_multiple_of(32)
            && i + 6 <= plan.steps.len()
            && kernels[i - 1..i + 6]
                .iter()
                .all(|op| matches!(op, Kernel::Generic))
            && k <= 2048
            && n / 32 >= workers
            && let Some([gate_bias, up_bias]) =
                crate::backend::post::swiglu(&plan.steps[i - 1..i + 6], &plan.slots, &uses)
        {
            let seq = &mut plan.steps[i - 1..i + 6];
            let up = seq[1].src[1];
            seq[0].src.extend_from_slice(&[up, gate_bias, up_bias]);
            seq[0].dst = seq[6].dst;
            kernels[i - 1] = Kernel::SwiGlu;
            drop[i..i + 6].fill(true);
            continue;
        }
        let [mat, next] = &mut plan.steps[i - 1..=i] else {
            unreachable!()
        };
        if matches!(kernels[i - 1..=i], [Kernel::Generic, Kernel::Generic])
            && let Some((kernel, bias)) = match_store(mat, next, &uses, &plan.slots, workers)
        {
            mat.src.push(bias);
            mat.src.extend_from_slice(&next.src[2..]);
            mat.dst = next.dst;
            kernels[i - 1] = kernel;
            drop[i] = true;
        }
    }
    let mut skip = drop.iter();
    plan.steps.retain(|_| !*skip.next().unwrap());
    let mut skip = drop.iter();
    kernels.retain(|_| !*skip.next().unwrap());
}

fn match_store(
    mat: &Step,
    post: &Step,
    uses: &[usize],
    slots: &[Slot],
    workers: usize,
) -> Option<(Kernel, usize)> {
    let Op::MatMul { m, k, n } = mat.op else {
        return None;
    };
    let &[x, w] = mat.src.as_slice() else {
        return None;
    };
    let (&[raw, bias], rest) = post.src.split_first_chunk::<2>()?;
    if m < 8
        || k == 0
        || n == 0
        || !n.is_multiple_of(32)
        || uses[mat.dst] != 1
        || uses[w] != 1
        || slots[x].size != m.checked_mul(k)?
        || slots[w].initial.as_ref()?.len() != k.checked_mul(n)?
        || slots[w].size != k.checked_mul(n)?
        || slots[mat.dst].size != mat.len
        || slots[post.dst].size != mat.len
        || slots[mat.dst].initial.is_some()
        || slots[post.dst].initial.is_some()
        || mat.len != m.checked_mul(n)?
        || post.len != mat.len
        || mat.src.contains(&post.dst)
        || post.src.contains(&post.dst)
    {
        return None;
    }
    let (bias, op) = match post.op {
        Op::Binary {
            kind: Binary::Add, ..
        } => {
            let (id, first) = crate::backend::post::row_bias(mat, post, n)?;
            if slots[id].initial.as_ref()?.len() != n {
                return None;
            }
            (id, Finish::Bias { first })
        }
        Op::BiasGelu {
            width,
            kind: kind @ (Map::Gelu | Map::ErfGelu),
        } if raw == mat.dst && width == n && rest.is_empty() => (bias, Finish::Gelu(kind)),
        Op::BiasResidual { width, scaled }
            if raw == mat.dst
                && width == n
                && rest.len() == 1 + usize::from(scaled)
                && slots[rest[0]].size == mat.len
                && (!scaled || slots[rest[1]].size == n) =>
        {
            (bias, Finish::Residual(scaled))
        }
        _ => return None,
    };
    if slots[bias].size != n {
        return None;
    }
    let layout = panels(m, k, n, workers);
    matches!(layout, Panels::Direct | Panels::Paired(_))
        .then_some((Kernel::Projected(op, layout), bias))
}

#[cfg(test)]
mod swiglu_tests {
    use super::*;
    use crate::backend::post::swiglu_plan;

    #[test]
    fn swiglu_keeps_observed_values_and_preselected_kernels() {
        let (p, _) = swiglu_plan(11, 25, 96);
        let rewritten = |mut p: Plan, selected: bool| {
            let mut k = vec![Kernel::Generic; p.steps.len()];
            if selected {
                k[3] = Kernel::Vectorized;
            }
            fuse(&mut p, &mut k, 2);
            assert_eq!(p.steps.len(), k.len());
            p.steps.len()
        };
        assert_eq!(rewritten(p.clone(), false), 1);
        assert_eq!(rewritten(p.clone(), true), 7);
        let mut observed = p;
        observed.outputs.push(10);
        assert_eq!(rewritten(observed, false), 7);
        assert_eq!(rewritten(swiglu_plan(7, 25, 96).0, false), 7);
        assert_eq!(rewritten(swiglu_plan(11, 25, 65).0, false), 7);
    }

    #[test]
    fn swiglu_matches_separate_sigmoid_and_multiply_bitwise() -> Result<()> {
        if !is_x86_feature_detected!("avx512f") {
            return Ok(());
        }
        let cpu = Cpu { threads: 2 };
        for (m, k, n, compressed) in [
            (11, 25, 96, 0),
            (13, 29, 64, 1),
            (17, 63, 128, 2),
            (18, 32, 64, 3),
            (384, 256, 128, 0),
        ] {
            let (mut plan, x) = swiglu_plan(m, k, n);
            // Exercise all combinations of compact and FP32 packed constants.
            for (id, slot) in [1, 2].into_iter().zip(&mut plan.slots[1..3]) {
                for (i, v) in slot.initial.as_mut().unwrap().iter_mut().enumerate() {
                    let value = ((i * id * 7 + i / 5) % 103) as f32 * 0.0017 - 0.079;
                    *v = if compressed & id != 0 {
                        f32::from_bits(value.to_bits() & 0xffff0000)
                    } else {
                        value
                    };
                }
            }
            let mut observed = plan.clone();
            let mut marks = vec![Kernel::Generic; observed.steps.len()];
            fuse(&mut observed, &mut marks, 2);
            assert_eq!(marks.len(), 1);
            let shape = plan.output_shapes[0].clone();
            let mut expected = [Tensor::from_array((shape.clone(), vec![f32::NAN; m * n]))?];
            let mut actual = [Tensor::from_array((shape, vec![f32::NAN; m * n]))?];
            let mut explicit = cpu.compile(&plan)?;
            let mut optimized = cpu.compile_imported(ImportedPlan(plan))?;
            for input in [
                x,
                (0..m * k).map(|i| (i % 37) as f32 * 0.021 - 0.31).collect(),
            ] {
                explicit.run(&input, &mut expected)?;
                optimized.run(&input, &mut actual)?;
                for (&a, &b) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
                    assert!(
                        a.is_finite() && a.to_bits() == b.to_bits(),
                        "{m}x{k}x{n}: {a} != {b}"
                    );
                }
            }
        }
        Ok(())
    }
}
