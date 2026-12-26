//! Remove full-tensor rearrangements before temporary slots are reused.
use super::*;

pub(super) fn fuse(plan: &mut Plan) -> Vec<Kernel> {
    let uses = plan.uses();
    let mut kernels = Vec::with_capacity(plan.steps.len());
    let mut remaining = std::mem::take(&mut plan.steps).into_iter();
    while let Some(mut step) = remaining.next() {
        let mut kernel = Kernel::Generic;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if matches!(step.op, Op::RmsNorm { .. })
            && let Some(add) = remaining.as_slice().first()
            && let Some((skip, side)) =
                crate::backend::post::rms_residual(&step, add, &uses, &plan.slots)
        {
            step.src.push(skip);
            step.dst = add.dst;
            remaining.next();
            plan.steps.push(step);
            kernels.push(Kernel::NormResidual(side));
            continue;
        }
        // The layout conversion may be scheduled after unrelated branches.
        // Match only the exact, private NHWC value before assigning storage.
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if let Op::Permute { shape, strides } = &step.op
            && let &[b, n, h, w] = shape.as_slice()
            && strides.as_slice() == [h * w * n, 1, w * n, n]
            && let [src] = step.src[..]
            && uses[src] == 1
            && n >= 32
            && n.is_multiple_of(16)
            && (h * w).is_multiple_of(16)
            && v::enabled()
            && let Some(i) = plan.steps.iter().rposition(|s| s.dst == src)
            && matches!(kernels[i], Kernel::Generic)
            && let Op::Conv(c) = plan.steps[i].op
            && c.output == [b, h, w, n]
            && c.input[..3] == [b, h, w]
            && c.kernel == [1, 1]
            && c.stride == [1, 1]
            && c.pad == [0, 0]
            && simd::wide(c)
            && let [_, weight, _] = plan.steps[i].src[..]
            && plan.slots[weight].initial.is_some()
            && step.len == plan.steps[i].len
            && step.len == b * h * w * n
        {
            plan.steps[i].dst = step.dst;
            kernels[i] = Kernel::ChannelsFirst;
            continue;
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if matches!(
            step.op,
            Op::Binary {
                kind: Binary::Add,
                ..
            }
        ) && v::enabled()
            && let Some((out, op, n)) =
                simd::window::pattern(&step, remaining.as_slice(), &uses, &plan.slots)
        {
            let _ = remaining.nth(n - 1);
            plan.steps.push(out);
            kernels.push(op);
            continue;
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if uses[step.dst] == 1
            && v::enabled()
            && let Some((conv, n)) = joined(&step, remaining.as_slice(), &plan.slots)
        {
            let _ = remaining.nth(n - 1);
            plan.steps.push(conv);
            kernels.push(Kernel::Joined);
            continue;
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if let Op::MaxPool {
            input: [b, _, _, c],
            output: [batch, _, _, n],
            ..
        } = step.op
            && b == batch
            && c == n
            && c > 0
            && step.src.len() == 1
            && step.src[0] != step.dst
            && v::enabled()
        {
            if let Some(count) = split_pool(
                &step,
                remaining.as_slice(),
                uses[step.dst],
                plan,
                &mut kernels,
            ) {
                let _ = remaining.nth(count - 1);
                continue;
            }
            if c.is_multiple_of(16) {
                kernel = Kernel::Pool(0);
            }
        }
        if uses[step.dst] == 1 {
            // The final butterfly already has the real and imaginary values.
            // Avoid materializing the complex tensor just to take its norm.
            if let Op::Fourier { len, .. } = step.op
                && let Some(mag) = remaining.as_slice().first()
                && matches!(
                    mag.op,
                    Op::Reduce {
                        kind: Reduction::L2,
                        width: 2,
                        inner: 1
                    }
                )
                && mag.src == [step.dst]
                && mag.len * 2 == step.len
            {
                step.dst = mag.dst;
                step.len = mag.len;
                plan.steps.push(step);
                kernels.push(Kernel::Magnitude(fourier::magnitude(len)));
                remaining.next();
                continue;
            }
            if let [a, b, ..] = remaining.as_slice()
                && resize_pair(&step, a, b)
            {
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                if v::enabled()
                    && uses[a.dst] == 1
                    && let Some(conv) = remaining.as_slice().get(2)
                    && let Op::Resize {
                        input: [batch, h, w, channels],
                        scale: [2, 2],
                    } = step.op
                    && w.is_multiple_of(4)
                    && let Op::Conv(c) = conv.op
                    && conv.src.len() == 3
                    && conv.src[0] == a.dst
                    && plan.slots[conv.src[1]].initial.is_some()
                    && simd::wide(c)
                    && c.kernel == [1, 1]
                    && c.pad == [0, 0]
                    && c.stride == [1, 1]
                    && c.input[..3] == [batch, h * 2, w * 2]
                    && c.output[..3] == c.input[..3]
                    && c.output[3].is_multiple_of(32)
                    && c.input[3] > channels
                    && c.input.iter().product::<usize>() == a.len
                {
                    let mut next = conv.clone();
                    next.src[0] = step.src[0];
                    next.src.push(b.src[0]);
                    plan.steps.push(next);
                    kernels.push(Kernel::Upsample(channels));
                    let _ = remaining.nth(2);
                    continue;
                }
                step.src.push(b.src[0]);
                step.dst = a.dst;
                step.len = a.len;
                kernel = Kernel::ResizeConcat;
                let _ = remaining.nth(1);
            }
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if let Some(next) = remaining.as_slice().first()
                && let Some(rows) = shuffle_rows(&step, next)
                && plan.slots[step.src[1]].initial.is_some()
                && v::enabled()
            {
                step.dst = next.dst;
                kernel = Kernel::Subpixel(rows);
                let _ = remaining.next();
            }
        }
        plan.steps.push(step);
        kernels.push(kernel);
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if v::enabled() {
        simd::split::fuse(plan, &mut kernels);
    }
    unpack_heads(plan, &mut kernels);
    kernels
}

// A transpose of [tokens, batch*heads, width] can read a strided row
// slice directly. Split the flattened head axis at sample boundaries so
// that crossing a batch also skips the other slices of the packed input.
fn unpack_heads(plan: &mut Plan, kernels: &mut Vec<Kernel>) {
    if !plan
        .steps
        .iter()
        .any(|s| matches!(s.op,Op::Copy{width,src_pitch,..} if src_pitch>width))
    {
        return;
    }
    let uses = plan.uses();
    let mut copies = vec![None; plan.slots.len()];
    let mut skip = vec![false; plan.steps.len()];
    for (i, (s, kernel)) in plan.steps.iter_mut().zip(kernels.iter_mut()).enumerate() {
        if !matches!(kernel, Kernel::Generic) {
            continue;
        }
        if let Op::Copy {
            rows,
            width,
            from,
            to: 0,
            src_pitch,
            dst_pitch,
        } = s.op
            && uses[s.dst] == 1
            && width == dst_pitch
            && src_pitch > width
            && from <= src_pitch - width
            && s.len == rows * width
            && plan.slots[s.dst].size == s.len
            && plan.slots[s.src[0]].size == rows * src_pitch
        {
            copies[s.dst] = Some((i, s.src[0], rows, width, src_pitch, from));
        }
        let Op::Permute { shape, strides } = &mut s.op else {
            continue;
        };
        let Some((copy, input, rows, channels, pitch, from)) = copies[s.src[0]] else {
            continue;
        };
        let &[groups, tokens, width] = shape.as_slice() else {
            continue;
        };
        if !rows.is_multiple_of(tokens)
            || !channels.is_multiple_of(width)
            || s.len != rows * channels
            || strides.as_slice() != [width, groups * width, 1]
        {
            continue;
        }
        let batch = rows / tokens;
        let heads = channels / width;
        *shape = vec![batch, heads, tokens, width];
        *strides = vec![pitch, width, batch * pitch, 1];
        s.src[0] = input;
        *kernel = Kernel::Slice(from);
        skip[copy] = true;
    }
    let mut remove = skip.iter();
    plan.steps.retain(|_| !*remove.next().unwrap());
    let mut remove = skip.into_iter();
    kernels.retain(|_| !remove.next().unwrap());
}

// Each channel is independent. Pool directly into private channel slices
// only when these adjacent copies account for every use, including outputs.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn split_pool(
    pool: &Step,
    rest: &[Step],
    count: usize,
    plan: &mut Plan,
    kernels: &mut Vec<Kernel>,
) -> Option<usize> {
    let Op::MaxPool {
        output: [b, h, w, c],
        ..
    } = pool.op
    else {
        return None;
    };
    let pixels = b.checked_mul(h)?.checked_mul(w)?;
    if !(1..=8).contains(&count)
        || pixels.checked_mul(c)? != pool.len
        || plan.slots[pool.dst].size != pool.len
    {
        return None;
    }
    let parts = rest.get(..count)?;
    for (i, s) in parts.iter().enumerate() {
        let Op::Copy {
            rows,
            width,
            from,
            to: 0,
            src_pitch,
            dst_pitch,
        } = s.op
        else {
            return None;
        };
        if s.src != [pool.dst]
            || rows != pixels
            || src_pitch != c
            || dst_pitch != width
            || width == 0
            || !width.is_multiple_of(16)
            || from.checked_add(width)? > c
            || s.len != pixels.checked_mul(width)?
            || plan.slots[s.dst].size != s.len
            || plan.slots[s.dst].initial.is_some()
            || s.dst == pool.dst
            || pool.src.contains(&s.dst)
            || parts[..i].iter().any(|other| other.dst == s.dst)
        {
            return None;
        }
    }
    for s in parts {
        let Op::Copy { from, width, .. } = s.op else {
            unreachable!()
        };
        let mut step = pool.clone();
        let Op::MaxPool { output, .. } = &mut step.op else {
            unreachable!()
        };
        output[3] = width;
        step.dst = s.dst;
        step.len = s.len;
        plan.steps.push(step);
        kernels.push(Kernel::Pool(from));
    }
    Some(count)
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
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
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

// Fold a contiguous channel concatenation into its only 1x1 consumer.
// Keep the original fragment order so every accumulator sees the same K order.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn joined(first: &Step, rest: &[Step], slots: &[Slot]) -> Option<(Step, usize)> {
    let Op::Copy {
        rows,
        width,
        from: 0,
        to: 0,
        src_pitch,
        dst_pitch,
    } = first.op
    else {
        return None;
    };
    if !rows.is_multiple_of(8)
        || width == 0
        || src_pitch != width
        || !dst_pitch.is_multiple_of(width)
        || rows * dst_pitch != first.len
    {
        return None;
    }
    let parts = dst_pitch / width;
    if !(2..=4).contains(&parts) || rest.len() < parts {
        return None;
    }
    let next = &rest[parts - 1];
    let Op::Conv(c) = next.op else { return None };
    if next.src.len() != 3
        || next.src[0] != first.dst
        || slots[next.src[1]].initial.is_none()
        || !simd::wide(c)
        || c.input[3] != dst_pitch
        || !c.output[3].is_multiple_of(32)
        || c.input[..3] != c.output[..3]
        || c.output[3] * rows != next.len
        || c.pad != [0, 0]
        || c.kernel != [1, 1]
        || c.stride != [1, 1]
    {
        return None;
    }
    let mut step = next.clone();
    step.src[0] = first.src[0];
    for (i, s) in rest[..parts - 1].iter().enumerate() {
        if s.dst != first.dst
            || s.len != first.len
            || !matches!(s.op,Op::Copy{
            rows:r,width:w,from:0,to,src_pitch:a,dst_pitch:b
        } if rows==r && w==width && to==(i+1)*width && a==width && b==dst_pitch)
        {
            return None;
        }
        step.src.push(s.src[0]);
    }
    Some((step, parts))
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
            let mut out: Vec<_> = plan
                .output_shapes
                .iter()
                .map(|shape| Tensor {
                    typed: Default::default(),
                    shape: shape.clone(),
                    data: vec![f32::NAN; shape.iter().product()],
                })
                .collect();
            exec.run(&input, &mut out).unwrap();
            out.into_iter().map(|v| v.data).collect::<Vec<_>>()
        };
        assert_eq!(
            run(cpu.compile_imported(ImportedPlan(plan.clone())).unwrap()),
            run(cpu.compile(plan).unwrap()),
        );
    }

    fn observe(p: &mut Plan, id: usize) {
        p.outputs.push(id);
        p.output_shapes.push(vec![p.slots[id].size]);
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn pooling_writes_private_channel_slices_and_keeps_observers() {
        if !v::enabled() {
            return;
        }
        for (average, c) in [(true, 48), (false, 35)] {
            let rows = 2 * 4 * 3;
            let part = |dst, from, width| Step {
                op: Op::Copy {
                    rows,
                    width,
                    from,
                    to: 0,
                    src_pitch: c,
                    dst_pitch: width,
                },
                src: vec![1],
                dst,
                len: rows * width,
            };
            let mut p = graph(
                &[2 * 5 * 4 * c, rows * c, rows * 16, rows * 16],
                &[],
                vec![
                    Step {
                        op: Op::MaxPool {
                            average,
                            input: [2, 5, 4, c],
                            output: [2, 4, 3, c],
                            kernel: [2, 2],
                            stride: [1, 1],
                            pad: [0, 0],
                        },
                        src: vec![0],
                        dst: 1,
                        len: rows * c,
                    },
                    part(2, c - 16, 16),
                    part(3, 0, 16),
                ],
            );
            observe(&mut p, 2);
            parity(&p);
            let mut q = p.clone();
            assert!(
                matches!(fuse(&mut q).as_slice(), [Kernel::Pool(from), Kernel::Pool(0)] if *from == c - 16)
            );
            assert_eq!(q.steps[0].dst, 2);
            assert_eq!(q.steps[1].src, [0]);
            assert!(matches!(
                q.steps[0].op,
                Op::MaxPool {
                    output: [2, 4, 3, 16],
                    ..
                }
            ));
            // A malformed second copy must leave the entire pool intact.
            let mut wrong = p.clone();
            if let Op::Copy { from, .. } = &mut wrong.steps[2].op {
                *from = usize::MAX;
            }
            assert_eq!(fuse(&mut wrong).len(), 3);
            let mut alias = p.clone();
            alias.steps[2].dst = 2;
            assert_eq!(fuse(&mut alias).len(), 3);
            observe(&mut p, 1);
            parity(&p);
            let kernels = fuse(&mut p);
            assert_eq!(kernels.len(), 3);
            assert_eq!(matches!(kernels[0], Kernel::Pool(0)), c.is_multiple_of(16));
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn pooling_preserves_padded_divisors_nans_and_signed_zeros() {
        if !v::enabled() {
            return;
        }
        let mut x = values(2 * 4 * 5 * 35);
        for (i, p) in x.as_chunks_mut::<35>().0.iter_mut().enumerate() {
            p[3] = -0.;
            p[4] = f32::NAN;
            p[5] = if i.is_multiple_of(3) { f32::NAN } else { -42. };
            p[6] = f32::NEG_INFINITY;
            p[7] = if i.is_multiple_of(2) {
                f32::INFINITY
            } else {
                -1.
            };
            p[8] = if i.is_multiple_of(2) { -0. } else { 0. };
            p[9] = -p[8];
            p[34] = 1.;
        }
        for (kernel, stride, pad, [oh, ow]) in [
            ([2, 2], [1, 1], [0, 0], [3, 4]),
            ([3, 2], [2, 1], [1, 1], [2, 6]),
            ([2, 2], [2, 2], [2, 2], [4, 4]),
        ] {
            for average in [true, false] {
                let mut op = Op::MaxPool {
                    average,
                    input: [2, 4, 5, 35],
                    output: [2, oh, ow, 35],
                    kernel,
                    stride,
                    pad,
                };
                let mut full = vec![0.; 2 * oh * ow * 35];
                execute(&op, |_| &x, &mut full);
                let Op::MaxPool { output, .. } = &mut op else {
                    unreachable!()
                };
                output[3] = 32;
                let mut actual = vec![f32::NAN; 2 * oh * ow * 32];
                // SAFETY: the selected SIMD features detected. The unaligned slice ends at the last input lane.
                unsafe {
                    simd::pool::run(&op, 3, &x, &mut actual);
                }
                for (a, b) in actual
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(full.as_chunks::<35>().0)
                {
                    for (&got, &expected) in a.iter().zip(&b[3..]) {
                        if expected.is_nan() {
                            assert!(got.is_nan());
                        } else {
                            assert_eq!(got.to_bits(), expected.to_bits());
                        }
                    }
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn projection_bias_checks_broadcast_shape_and_both_operand_orders() {
        let (m, k, n) = (21, 43, 64);
        for first in [false, true] {
            let matrix = vec![7 * n, n, 1];
            let row = vec![0, 0, 1];
            let (a, b, src) = if first {
                (row, matrix, vec![3, 2])
            } else {
                (matrix, row, vec![2, 3])
            };
            let p = graph(
                &[m * k, k * n, m * n, n, m * n],
                &[1, 3],
                vec![
                    Step {
                        op: Op::MatMul { m, k, n },
                        src: vec![0, 1],
                        dst: 2,
                        len: m * n,
                    },
                    Step {
                        op: Op::Binary {
                            kind: Binary::Add,
                            shape: vec![3, 7, n],
                            a,
                            b,
                        },
                        src,
                        dst: 4,
                        len: m * n,
                    },
                ],
            );
            let fused = |mut p: Plan| {
                let mut kernels = vec![Kernel::Generic; p.steps.len()];
                post::fuse(&mut p, &mut kernels, 2);
                matches!(kernels.as_slice(),[Kernel::Projected(post::Finish::Bias{first:f},_)] if *f==first)
                    && p.steps[0].src == [0, 1, 3]
                    && p.steps[0].dst == 4
            };
            assert!(fused(p.clone()));
            if v::enabled() {
                parity(&p);
            }
            let mut observed = p.clone();
            observe(&mut observed, 2);
            assert!(!fused(observed));
            let mut dynamic = p.clone();
            dynamic.slots[3].initial = None;
            assert!(!fused(dynamic));
            for bad in 0..4 {
                let mut wrong = p.clone();
                if let Op::Binary { shape, a, b, .. } = &mut wrong.steps[1].op {
                    let (matrix, row) = if first { (b, a) } else { (a, b) };
                    match bad {
                        0 => shape[0] = 4,
                        1 => matrix[1] = 1,
                        2 => row[0] = n,
                        _ => row[2] = 0,
                    }
                }
                assert!(!fused(wrong));
            }
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn projection_stores_require_exact_operands_and_no_raw_observer() {
        for (m, k, n, paired) in [(17, 33, 64, false), (385, 769, 512, true)] {
            for (op, src) in [
                (
                    Op::BiasGelu {
                        width: n,
                        kind: Map::Gelu,
                    },
                    vec![2, 3],
                ),
                (
                    Op::BiasGelu {
                        width: n,
                        kind: Map::ErfGelu,
                    },
                    vec![2, 3],
                ),
                (
                    Op::BiasResidual {
                        width: n,
                        scaled: true,
                    },
                    vec![2, 3, 4, 5],
                ),
                (
                    Op::BiasResidual {
                        width: n,
                        scaled: false,
                    },
                    vec![2, 3, 4],
                ),
            ] {
                let mut p = graph(
                    &[m * k, k * n, m * n, n, m * n, n, m * n],
                    &[1, 3, 4, 5],
                    vec![
                        Step {
                            op: Op::MatMul { m, k, n },
                            src: vec![0, 1],
                            dst: 2,
                            len: m * n,
                        },
                        Step {
                            op,
                            src,
                            dst: 6,
                            len: m * n,
                        },
                    ],
                );
                for v in p.slots[5].initial.as_mut().unwrap() {
                    *v *= -0.5;
                }
                let fused = |mut p: Plan| {
                    let mut kernels = vec![Kernel::Generic; p.steps.len()];
                    post::fuse(&mut p, &mut kernels, 2);
                    matches!(kernels.as_slice(), [Kernel::Projected(_, layout)]
                        if matches!(layout, Panels::Paired(_)) == paired)
                };
                assert!(fused(p.clone()));
                for id in [1, 2] {
                    let mut shared = p.clone();
                    observe(&mut shared, id);
                    assert!(!fused(shared));
                }
                for &id in &p.steps[1].src[1..] {
                    let mut wrong = p.clone();
                    wrong.slots[id].size -= 1;
                    assert!(!fused(wrong));
                }
                let mut dynamic = p.clone();
                dynamic.slots[1].initial = None;
                assert!(!fused(dynamic));
                let mut alias = p.clone();
                alias.steps[1].src[1] = 2;
                assert!(!fused(alias));
                if v::enabled() && (!paired || p.steps[1].src.len() == 4) {
                    parity(&p);
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn projection_stores_reject_batched_matrices_and_partial_panels() {
        for (batch, n) in [(2, 64), (1, 48)] {
            let (m, k) = (17, 33);
            let len = batch * m * n;
            let mut p = graph(
                &[batch * m * k, batch * k * n, len, n, len],
                &[1, 3],
                vec![
                    Step {
                        op: Op::MatMul { m, k, n },
                        src: vec![0, 1],
                        dst: 2,
                        len,
                    },
                    Step {
                        op: Op::BiasGelu {
                            width: n,
                            kind: Map::Gelu,
                        },
                        src: vec![2, 3],
                        dst: 4,
                        len,
                    },
                ],
            );
            let mut kernels = vec![Kernel::Generic; 2];
            post::fuse(&mut p, &mut kernels, 2);
            assert!(matches!(
                kernels.as_slice(),
                [Kernel::Generic, Kernel::Generic]
            ));
            assert_eq!(p.steps.len(), 2);
        }
    }

    fn span(src: usize, dst: usize, rows: usize, width: usize, to: usize, pitch: usize) -> Step {
        Step {
            op: Op::Copy {
                rows,
                width,
                from: 0,
                to,
                src_pitch: width,
                dst_pitch: pitch,
            },
            src: vec![src],
            dst,
            len: rows * pitch,
        }
    }

    #[test]
    fn transpose_packed_heads_requires_private_complete_slices() {
        let mut p = graph(
            &[240, 80, 80],
            &[],
            vec![
                Step {
                    op: Op::Copy {
                        rows: 10,
                        width: 8,
                        from: 8,
                        to: 0,
                        src_pitch: 24,
                        dst_pitch: 8,
                    },
                    src: vec![0],
                    dst: 1,
                    len: 80,
                },
                Step {
                    op: Op::Permute {
                        shape: vec![4, 5, 4],
                        strides: vec![4, 16, 1],
                    },
                    src: vec![1],
                    dst: 2,
                    len: 80,
                },
            ],
        );
        parity(&p);
        assert!(matches!(
            fuse(&mut p.clone()).as_slice(),
            [Kernel::Slice(8)]
        ));
        // A 16-wide group would cross two nonadjacent input rows.
        let mut wide = p.clone();
        wide.steps[1].op = Op::Permute {
            shape: vec![1, 5, 16],
            strides: vec![16, 16, 1],
        };
        assert_eq!(fuse(&mut wide).len(), 2);
        observe(&mut p, 1);
        parity(&p);
        assert_eq!(fuse(&mut p).len(), 2);
    }

    #[test]
    fn planar_stem_crosses_samples_and_restarts_inside_a_sample() {
        // Nine output rows on two workers. The second stripe begins at
        // row two of the middle sample and must regenerate its top halo.
        let a = Conv {
            input: [3, 12, 32, 3],
            output: [3, 6, 16, 16],
            kernel: [3, 3],
            stride: [2, 2],
            pad: [1, 1],
            groups: 1,
            activation: Activation::Silu,
        };
        let b = Conv {
            input: a.output,
            output: [3, 3, 8, 32],
            activation: Activation::Relu,
            ..a
        };
        let p = graph(
            &[3456, 3456, 432, 16, 4608, 4608, 32, 2304],
            &[2, 3, 5, 6],
            vec![
                Step {
                    op: Op::Permute {
                        shape: a.input.to_vec(),
                        strides: vec![1152, 32, 1, 384],
                    },
                    src: vec![0],
                    dst: 1,
                    len: 3456,
                },
                Step {
                    op: Op::Conv(a),
                    src: vec![1, 2, 3],
                    dst: 4,
                    len: 4608,
                },
                Step {
                    op: Op::Conv(b),
                    src: vec![4, 5, 6],
                    dst: 7,
                    len: 2304,
                },
            ],
        );
        parity(&p);
        let mut observed = p.clone();
        observe(&mut observed, 4);
        parity(&observed);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            // Matching itself is safe to exercise without SIMD.
            let take = |mut plan: Plan, wrong_layout: bool| {
                plan.input = 1;
                let mut transform = plan.steps.remove(0).op;
                if wrong_layout && let Op::Permute { strides, .. } = &mut transform {
                    strides.swap(1, 3);
                }
                simd::stem::Planar::take(&mut plan, &transform).is_some_and(|entry| {
                    assert!(entry.scratch_len(64) <= 4608);
                    true
                })
            };
            assert!(take(p.clone(), false));
            assert!(!take(p, true));
            assert!(!take(observed, false));
        }
    }

    #[test]
    fn resized_channels_share_work_across_pixels_and_respect_observers() {
        let c = Conv {
            input: [2, 6, 16, 11],
            output: [2, 6, 16, 64],
            kernel: [1, 1],
            stride: [1, 1],
            pad: [0, 0],
            groups: 1,
            activation: Activation::Silu,
        };
        let mut p = graph(
            &[240, 1152, 960, 2112, 704, 64, 12288],
            &[1, 4, 5],
            vec![
                Step {
                    op: Op::Resize {
                        input: [2, 3, 8, 5],
                        scale: [2, 2],
                    },
                    src: vec![0],
                    dst: 2,
                    len: 960,
                },
                span(2, 3, 192, 5, 0, 11),
                span(1, 3, 192, 6, 5, 11),
                Step {
                    op: Op::Conv(c),
                    src: vec![3, 4, 5],
                    dst: 6,
                    len: 12288,
                },
            ],
        );
        parity(&p);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if v::enabled() {
            assert!(matches!(
                fuse(&mut p.clone()).as_slice(),
                [Kernel::Upsample(5)]
            ));
        }
        observe(&mut p, 3);
        assert!(matches!(
            fuse(&mut p.clone()).as_slice(),
            [Kernel::ResizeConcat, Kernel::Generic]
        ));
        parity(&p);
        observe(&mut p, 2);
        assert_eq!(fuse(&mut p.clone()).len(), 4);
        parity(&p);
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn channels_first_keeps_planes_and_independent_branches() {
        if !v::enabled() {
            return;
        }
        // The last tile in every sample contains just sixteen pixels.
        // Only the packed filter is padded in the final 16-channel panel.
        let [b, h, w, k] = [2, 17, 16, 13];
        for (n, activation) in [
            (32, Activation::Silu),
            (48, Activation::Relu),
            (80, Activation::Identity),
        ] {
            let c = Conv {
                input: [b, h, w, k],
                output: [b, h, w, n],
                kernel: [1, 1],
                stride: [1, 1],
                pad: [0, 0],
                groups: 1,
                activation,
            };
            let input = b * h * w * k;
            let len = b * h * w * n;
            let mut p = graph(
                &[input, k * n, n, len, input, len],
                &[1, 2],
                vec![
                    Step {
                        op: Op::Conv(c),
                        src: vec![0, 1, 2],
                        dst: 3,
                        len,
                    },
                    Step {
                        op: Op::Map(Map::Neg),
                        src: vec![0],
                        dst: 4,
                        len: input,
                    },
                    Step {
                        op: Op::Permute {
                            shape: vec![b, n, h, w],
                            strides: vec![h * w * n, 1, w * n, n],
                        },
                        src: vec![3],
                        dst: 5,
                        len,
                    },
                ],
            );
            observe(&mut p, 4);
            parity(&p);
            let mut q = p.clone();
            assert!(matches!(
                fuse(&mut q).as_slice(),
                [Kernel::ChannelsFirst, Kernel::Generic]
            ));
            assert_eq!(q.steps[0].dst, 5);
            let mut wrong = p.clone();
            if let Op::Permute { strides, .. } = &mut wrong.steps[2].op {
                strides.swap(1, 3);
            }
            assert_eq!(fuse(&mut wrong).len(), 3);
            let mut residual = p.clone();
            residual.steps[0].src.push(0);
            assert_eq!(fuse(&mut residual).len(), 3);
            observe(&mut p, 3);
            parity(&p);
            assert_eq!(fuse(&mut p).len(), 3);
        }
    }

    #[test]
    fn pointwise_keeps_fragment_order_and_observed_concats() {
        // Eight-pixel tiles straddle the two twelve-pixel samples.
        for parts in 2..=4 {
            let channels = parts * 5;
            let c = Conv {
                input: [2, 3, 4, channels],
                output: [2, 3, 4, 64],
                kernel: [1, 1],
                stride: [1, 1],
                pad: [0, 0],
                groups: 1,
                activation: Activation::Silu,
            };
            let mut steps: Vec<_> = (0..parts)
                .map(|i| span(i, 4, 24, 5, i * 5, channels))
                .collect();
            steps.push(Step {
                op: Op::Conv(c),
                src: vec![4, 5, 6],
                dst: 7,
                len: 1536,
            });
            let mut p = graph(
                &[120, 120, 120, 120, 24 * channels, channels * 64, 64, 1536],
                &[1, 2, 3, 5, 6],
                steps,
            );
            for (i, slot) in p.slots.iter_mut().enumerate().take(parts).skip(1) {
                slot.initial.as_mut().unwrap().rotate_left(11 * i);
            }
            parity(&p);
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            {
                let matches = |q: &Plan| joined(&q.steps[0], &q.steps[1..], &q.slots).is_some();
                assert!(matches(&p));
                let mut gap = p.clone();
                gap.steps[1] = span(1, 4, 24, 5, 4, channels);
                assert!(!matches(&gap));
                let mut residual = p.clone();
                residual.steps[parts].src.push(0);
                assert!(!matches(&residual));
                if v::enabled() {
                    assert!(matches!(fuse(&mut p.clone()).as_slice(), [Kernel::Joined]));
                }
            }
            observe(&mut p, 4);
            assert_eq!(fuse(&mut p.clone()).len(), parts + 1);
            parity(&p);
        }
    }

    #[test]
    fn nested_concat_preserves_neighbor_spans_and_optional_sigmoid() {
        for sigmoid in [false, true] {
            // Two rows per sample flatten into an 8192-element span between
            // unequal prefix and suffix slices of the final result.
            let mut steps = vec![span(0, 2, 4, 16, 0, 4096), span(1, 2, 4, 4080, 16, 4096)];
            if sigmoid {
                steps.push(Step {
                    op: Op::Unary(Activation::Sigmoid),
                    src: vec![2],
                    dst: 3,
                    len: 16384,
                });
            }
            let mid = if sigmoid { 3 } else { 2 };
            steps.extend([
                span(4, 6, 2, 5, 0, 8200),
                span(mid, 6, 2, 8192, 5, 8200),
                span(5, 6, 2, 3, 8197, 8200),
            ]);
            let p = graph(&[64, 16320, 16384, 16384, 10, 6, 16400], &[1, 4, 5], steps);
            parity(&p);
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let count = |mut plan: Plan| {
                let mut kernels = fuse(&mut plan);
                stitch::fuse(&mut plan, &mut kernels);
                assert_eq!(kernels.len(), plan.steps.len());
                kernels
                    .iter()
                    .filter(|k| {
                        if let Kernel::Stitch {
                            start,
                            pitch,
                            sigmoid: s,
                        } = k
                        {
                            assert_eq!((*start, *pitch, *s), (5, 8200, sigmoid));
                            true
                        } else {
                            false
                        }
                    })
                    .count()
            };
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            {
                assert_eq!(count(p.clone()), 2);
                let mut unaligned = p.clone();
                unaligned.steps[0] = span(0, 2, 4, 15, 0, 4096);
                unaligned.steps[1] = span(1, 2, 4, 4081, 15, 4096);
                assert_eq!(count(unaligned), 0);
            }
            for id in 2..=mid {
                let mut observed = p.clone();
                observe(&mut observed, id);
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                assert_eq!(count(observed.clone()), 0);
                parity(&observed);
            }
        }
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

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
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
        if v::enabled() {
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
