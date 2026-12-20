//! Remove full-tensor rearrangements before temporary slots are reused.
use super::*;

pub(super) fn fuse(plan: &mut Plan) -> Vec<Kernel> {
    let uses = plan.uses();
    let mut kernels = Vec::with_capacity(plan.steps.len());
    let mut remaining = std::mem::take(&mut plan.steps).into_iter();
    while let Some(mut step) = remaining.next() {
        let mut kernel = Kernel::Generic;
        if uses[step.dst] == 1 {
            if let [a, b, ..] = remaining.as_slice()
                && resize_pair(&step, a, b)
            {
                step.src.push(b.src[0]);
                step.dst = a.dst;
                step.len = a.len;
                kernel = Kernel::ResizeConcat;
                let _ = remaining.nth(1);
            }
            #[cfg(target_arch = "x86_64")]
            if let Some(next) = remaining.as_slice().first()
                && let Some(rows) = shuffle_rows(&step, next)
                && plan.slots[step.src[1]].initial.is_some()
                && is_x86_feature_detected!("avx512f")
            {
                step.dst = next.dst;
                kernel = Kernel::Subpixel(rows);
                let _ = remaining.next();
            }
        }
        plan.steps.push(step);
        kernels.push(kernel);
    }
    kernels
}

// Require two full, adjacent channel spans that exactly cover every pixel.
fn resize_pair(resize: &Step, a: &Step, b: &Step) -> bool {
    let Op::Resize { input, .. } = resize.op else {
        return false;
    };
    let c = input[3];
    let pixels = resize.len / c;
    let pitch = a.len / pixels;
    let span = |s: &Step, offset: usize, n: usize| {
        matches!(s.op, Op::Copy {rows, width, from: 0, to, src_pitch, dst_pitch}
            if rows == pixels && width == n && to == offset && src_pitch == n && dst_pitch == pitch)
    };
    a.dst == b.dst
        && a.len == b.len
        && a.src == [resize.dst]
        && pitch > c
        && pixels * pitch == a.len
        && span(a, 0, c)
        && span(b, c, pitch - c)
}

pub(super) fn resize_concat(
    [batch, h, w, c]: [usize; 4],
    [sy, sx]: [usize; 2],
    x: &[f32],
    y: &[f32],
    dst: &mut [f32],
) {
    let row_len = dst.len() / (batch * h * sy);
    let pitch = row_len / (w * sx);
    let other = pitch - c;
    dst.par_chunks_exact_mut(row_len)
        .enumerate()
        .for_each(|(i, row)| {
            let source = &x[i / sy * w * c..];
            let skip = &y[i * w * sx * other..];
            for (j, group) in row.chunks_exact_mut(pitch * sx).enumerate() {
                let pixel = &source[j * c..][..c];
                for (u, out) in group.chunks_exact_mut(pitch).enumerate() {
                    let start = (j * sx + u) * other;
                    out[..c].copy_from_slice(pixel);
                    out[c..].copy_from_slice(&skip[start..][..other]);
                }
            }
        });
}

// The importer lowers a non-overlapping transposed convolution to a
// pointwise convolution and [B,H,W,Y,X,C] -> [B,H,Y,W,X,C]. Each Y
// subrow must consist entirely of complete packed channel panels.
#[cfg(target_arch = "x86_64")]
fn shuffle_rows(step: &Step, next: &Step) -> Option<usize> {
    let Op::Conv(c) = step.op else { return None };
    let Op::Permute { shape, strides } = &next.op else {
        return None;
    };
    let &[b, h, sy, w, sx, channels] = shape.as_slice() else {
        return None;
    };
    let row = sx * channels;
    let n = sy * row;
    (step.src.len() == 3
        && next.src == [step.dst]
        && step.len == next.len
        && c.kernel == [1, 1]
        && c.stride == [1, 1]
        && c.pad == [0, 0]
        && simd::wide(c)
        && c.output == [b, h, w, n]
        && c.input[..3] == [b, h, w]
        && sy > 1
        && row.is_multiple_of(32)
        && strides.as_slice() == [h * w * n, w * n, row, n, channels, 1])
    .then_some(sy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(len: usize) -> Vec<f32> {
        (0..len).map(|i| (i % 71) as f32 * 0.03 - 1.).collect()
    }

    fn graph(sizes: &[usize], constants: &[usize], steps: Vec<Step>) -> Plan {
        let last = sizes.len() - 1;
        Plan {
            slots: sizes
                .iter()
                .enumerate()
                .map(|(i, &size)| Slot {
                    size,
                    initial: constants.contains(&i).then(|| values(size)),
                })
                .collect(),
            steps,
            input: 0,
            input_shape: vec![sizes[0]],
            outputs: vec![last],
            output_shapes: vec![vec![sizes[last]]],
        }
    }

    fn parity(plan: &Plan) {
        let cpu = Cpu { threads: 2 };
        let input = values(plan.slots[0].size);
        let run = |mut exec: Box<dyn Executable>| {
            let mut out = Tensor {
                name: "result".into(),
                shape: plan.output_shapes[0].clone(),
                data: vec![0.; plan.slots[plan.outputs[0]].size],
            };
            exec.run(&input, std::slice::from_mut(&mut out)).unwrap();
            out.data
        };
        assert_eq!(
            run(cpu.compile_imported(ImportedPlan(plan.clone())).unwrap()),
            run(cpu.compile(plan).unwrap()),
        );
    }

    #[test]
    fn resize_concat_preserves_batches_and_unequal_channels() {
        let span = |src, to, width| Step {
            op: Op::Copy {
                rows: 72,
                width,
                from: 0,
                to,
                src_pitch: width,
                dst_pitch: 5,
            },
            src: vec![src],
            dst: 3,
            len: 360,
        };
        let resize = Step {
            op: Op::Resize {
                input: [2, 2, 3, 2],
                scale: [2, 3],
            },
            src: vec![0],
            dst: 2,
            len: 144,
        };
        let mut p = graph(
            &[24, 216, 144, 360],
            &[1],
            vec![resize, span(2, 0, 2), span(1, 2, 3)],
        );
        assert!(matches!(
            fuse(&mut p.clone()).as_slice(),
            [Kernel::ResizeConcat]
        ));
        parity(&p);
        p.outputs.push(2);
        assert_eq!(fuse(&mut p.clone()).len(), 3);
        p.outputs.pop();
        p.steps[2] = span(1, 2, 2);
        assert_eq!(fuse(&mut p).len(), 3);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn subpixel_matches_packed_conv_with_partial_final_tile() {
        let c = Conv {
            input: [2, 2, 11, 5],
            output: [2, 2, 11, 192],
            kernel: [1, 1],
            stride: [1, 1],
            pad: [0, 0],
            groups: 1,
            activation: Activation::Silu,
        };
        let conv = Step {
            op: Op::Conv(c),
            src: vec![0, 1, 2],
            dst: 3,
            len: 8448,
        };
        let perm = Step {
            op: Op::Permute {
                shape: vec![2, 2, 3, 11, 2, 32],
                strides: vec![4224, 2112, 64, 192, 32, 1],
            },
            src: vec![3],
            dst: 4,
            len: 8448,
        };
        assert_eq!(shuffle_rows(&conv, &perm), Some(3));
        // Trailing padding does not appear in c.pad, which holds the starting offsets.
        let trailing_pad = Step {
            op: Op::Conv(Conv {
                input: [2, 1, 10, 5],
                ..c
            }),
            ..conv.clone()
        };
        assert_eq!(shuffle_rows(&trailing_pad, &perm), None);
        let mut p = graph(&[220, 960, 192, 8448, 8448], &[1, 2], vec![conv, perm]);
        if is_x86_feature_detected!("avx512f") {
            assert!(matches!(
                fuse(&mut p.clone()).as_slice(),
                [Kernel::Subpixel(3)]
            ));
            parity(&p);
        }
        p.steps[0].src.push(0);
        assert_eq!(shuffle_rows(&p.steps[0], &p.steps[1]), None);
        p.steps[0].src.pop();
        if let Op::Permute { strides, .. } = &mut p.steps[1].op {
            strides.swap(1, 2);
        }
        assert_eq!(shuffle_rows(&p.steps[0], &p.steps[1]), None);
    }
}
