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
    Gelu(Map),
    Residual(bool),
}

// Work before slot reuse. The original post-op matcher has already
// checked the exact broadcast strides and arithmetic order.
pub(super) fn fuse(plan: &mut Plan, kernels: &mut Vec<Kernel>, workers: usize) {
    if workers == 0
        || !plan
            .steps
            .iter()
            .any(|s| matches!(s.op, Op::BiasGelu { .. } | Op::BiasResidual { .. }))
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
        let [mat, next] = &mut plan.steps[i - 1..=i] else {
            unreachable!()
        };
        if matches!(kernels[i - 1..=i], [Kernel::Generic, Kernel::Generic])
            && let Some(kernel) = match_store(mat, next, &uses, &plan.slots, workers)
        {
            mat.src.extend_from_slice(&next.src[1..]);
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
) -> Option<Kernel> {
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
        || raw != mat.dst
        || uses[raw] != 1
        || uses[w] != 1
        || slots[x].size != m.checked_mul(k)?
        || slots[w].initial.as_ref()?.len() != k.checked_mul(n)?
        || slots[w].size != k.checked_mul(n)?
        || slots[raw].size != mat.len
        || slots[post.dst].size != mat.len
        || slots[raw].initial.is_some()
        || slots[post.dst].initial.is_some()
        || slots[bias].size != n
        || mat.len != m.checked_mul(n)?
        || post.len != mat.len
        || mat.src.contains(&post.dst)
        || post.src.contains(&post.dst)
    {
        return None;
    }
    let op = match post.op {
        Op::BiasGelu {
            width,
            kind: kind @ (Map::Gelu | Map::ErfGelu),
        } if width == n && rest.is_empty() => Finish::Gelu(kind),
        Op::BiasResidual { width, scaled }
            if width == n
                && rest.len() == 1 + usize::from(scaled)
                && slots[rest[0]].size == mat.len
                && (!scaled || slots[rest[1]].size == n) =>
        {
            Finish::Residual(scaled)
        }
        _ => return None,
    };
    match panels(m, k, n, workers) {
        layout @ (Panels::Direct | Panels::Paired(_)) => Some(Kernel::Projected(op, layout)),
        Panels::Strip32 | Panels::Strip128 => None,
    }
}
