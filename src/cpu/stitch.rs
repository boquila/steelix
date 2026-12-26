//! Flatten nested row concatenations into their final output. When an
//! activation separates them, apply it as each span is written.
use super::*;

pub(super) fn fuse(p: &mut Plan, kernels: &mut Vec<Kernel>) {
    let uses = p.uses();
    let mut drop = vec![false; p.steps.len()];
    for dst in 0..p.steps.len() {
        let outer = &p.steps[dst];
        let Op::Copy {
            rows: batch,
            width: span,
            src_pitch,
            from: 0,
            to: start,
            dst_pitch: pitch,
        } = outer.op
        else {
            continue;
        };
        if !p.outputs.contains(&outer.dst)
            || span != src_pitch
            || span < 8192
            || batch * pitch != outer.len
            || start + span > pitch
        {
            continue;
        }
        let mut id = outer.src[0];
        if uses[id] != 1 {
            continue;
        }
        let act = p.steps[..dst]
            .iter()
            .rposition(|s| s.dst == id && matches!(s.op, Op::Unary(Activation::Sigmoid)));
        if let Some(i) = act {
            id = p.steps[i].src[0];
            if uses[id] != 1 {
                continue;
            }
        }
        let writers: Vec<_> = p.steps[..dst]
            .iter()
            .enumerate()
            .filter(|(_, s)| s.dst == id)
            .map(|(i, _)| i)
            .collect();
        if writers.len() < 2 {
            continue;
        }
        let Op::Copy {
            rows,
            dst_pitch: cols,
            ..
        } = p.steps[writers[0]].op
        else {
            continue;
        };
        if !rows.is_multiple_of(batch) || cols * (rows / batch) != span {
            continue;
        }
        let mut end = 0;
        if !writers.iter().all(|&i| {
            let s = &p.steps[i];
            if let Op::Copy {
                rows: r,
                width,
                from: 0,
                to,
                src_pitch,
                dst_pitch,
            } = s.op
                && matches!(kernels[i], Kernel::Generic)
                && r == rows
                && dst_pitch == cols
                && src_pitch == width
                && to == end
                && width.is_multiple_of(16)
            {
                end += width;
                true
            } else {
                false
            }
        }) || end != cols
        {
            continue;
        }
        let (target, len) = (outer.dst, outer.len);
        for i in writers {
            p.steps[i].dst = target;
            p.steps[i].len = len;
            kernels[i] = Kernel::Stitch {
                start,
                pitch,
                sigmoid: act.is_some(),
            };
        }
        drop[dst] = true;
        if let Some(i) = act {
            drop[i] = true
        }
    }
    let mut keep = drop.iter();
    p.steps.retain(|_| !*keep.next().unwrap());
    let mut keep = drop.iter();
    kernels.retain(|_| !*keep.next().unwrap());
}

vectorized! {
    pub(super) fn write(op: &Op, kernel: Kernel, x: &[f32], dst: &mut [f32]) {
        let Op::Copy {
            rows,
            width,
            to,
            dst_pitch,
            ..
        } = *op
        else {
            unreachable!()
        };
        let Kernel::Stitch {
            start,
            pitch,
            sigmoid,
        } = kernel
        else {
            unreachable!()
        };
        let channels = rows / (dst.len() / pitch);
        dst.par_chunks_exact_mut(pitch)
            .zip(x.par_chunks_exact(channels * width))
            .for_each(|(batch, input)| {
                batch[start..][..channels * dst_pitch]
                    .par_chunks_exact_mut(dst_pitch)
                    .zip(input.par_chunks_exact(width))
                    .with_min_len((4096 / width).max(1))
                    .for_each(|(row, v)| {
                        let part = &mut row[to..to + width];
                        if sigmoid {
                            simd::sigmoid_strip(v, part)
                        } else {
                            part.copy_from_slice(v);
                        }
                    });
            });
    }
}
