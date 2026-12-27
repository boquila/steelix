use super::*;

// Apply this only on CPU, where multiplication and addition keep their
// separate roundings. A WGSL driver may contract them across a large offset.
pub(crate) fn fuse_scales(plan: &mut Plan) {
    if !plan
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::Map(Map::HardSwish)))
    {
        return;
    }
    let uses = plan.uses();
    let mut steps = Vec::with_capacity(plan.steps.len());
    for step in std::mem::take(&mut plan.steps) {
        if let Some(fused) = affine_swish(&steps, &step, &plan.slots, &uses) {
            steps.truncate(steps.len() - 4);
            steps.push(fused);
        } else {
            steps.push(step);
        }
    }
    plan.steps = steps;
}

// Keep the scale and offset on either side of the activation separate.
// Folding them into neighboring filters would change rounding at the clamp.
fn affine_swish(previous: &[Step], end: &Step, slots: &[Slot], uses: &[usize]) -> Option<Step> {
    let [.., scale, shift, swish, gain] = previous else {
        return None;
    };
    if !matches!(swish.op, Op::Map(Map::HardSwish))
        || ![scale, shift, swish, gain]
            .iter()
            .all(|s| uses[s.dst] == 1 && s.len == end.len)
        || swish.src != [shift.dst]
    {
        return None;
    }
    let factor = |s: &Step, add: bool| {
        let Op::Binary { kind, .. } = s.op else {
            return None;
        };
        if !matches!((kind, add), (Binary::Mul, false) | (Binary::Add, true)) {
            return None;
        }
        let &[a, b] = s.src.as_slice() else {
            return None;
        };
        let (input, scalar) = if slots[a].size == 1 { (b, a) } else { (a, b) };
        let &[value] = slots[scalar].initial.as_deref()? else {
            return None;
        };
        (slots[input].size == end.len && value.is_finite()).then_some((input, value))
    };
    let (input, a) = factor(scale, false)?;
    let (x, b) = factor(shift, true)?;
    let (y, c) = factor(gain, false)?;
    let (z, d) = factor(end, true)?;
    (x == scale.dst && y == swish.dst && z == gain.dst).then(|| Step {
        op: Op::Map(Map::AffineHardSwish([a, b, c, d])),
        src: vec![input],
        len: end.len,
        dst: end.dst,
    })
}

const PANEL: usize = 64;

// Specialize the inner loop so each panel can stay in registers.
fn reduce_panel<const MAX: bool>(part: &mut [f32], input: &[f32], inner: usize, start: usize) {
    let initial = if MAX { f32::NEG_INFINITY } else { 0. };
    let reduce = |v: f32, a: f32| {
        if !MAX {
            v + a
        } else if a > v {
            a
        } else {
            v
        }
    };
    if part.len() == PANEL {
        let mut total = [initial; PANEL];
        for row in input.chunks_exact(inner) {
            let segment = &row[start..start + PANEL];
            for j in 0..PANEL {
                total[j] = reduce(total[j], segment[j]);
            }
        }
        part.copy_from_slice(&total);
    } else {
        part.fill(initial);
        for row in input.chunks_exact(inner) {
            for (v, &a) in part.iter_mut().zip(&row[start..]) {
                *v = reduce(*v, a);
            }
        }
    }
}

pub(super) fn execute<'a>(op: &Op, x: &[f32], src: &dyn Fn(usize) -> &'a [f32], dst: &mut [f32]) {
    match *op {
        Op::Map(f) => {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if v::enabled()
                && matches!(
                    f,
                    Map::Erf
                        | Map::Gelu
                        | Map::ErfGelu
                        | Map::TanhGelu
                        | Map::Tanh
                        | Map::Exp
                        | Map::HardSwish
                        | Map::AffineHardSwish(_)
                )
                && dst.len().is_multiple_of(16)
            {
                // SAFETY: feature detected and input and output contain whole vectors.
                unsafe { simd::map(f, x, dst) };
                return;
            }
            dst.par_iter_mut()
                .with_min_len(4096)
                .zip(x)
                .for_each(|(o, &v)| {
                    *o = match f {
                        Map::Abs => v.abs(),
                        Map::Neg => -v,
                        Map::Sin => v.sin(),
                        Map::Cos => v.cos(),
                        Map::Exp => v.exp(),
                        Map::Log => v.ln(),
                        Map::Sqrt => v.sqrt(),
                        Map::Tanh => v.tanh(),
                        Map::ClassIndex(k) => {
                            if v >= 0. && v < k as f32 && v == v.trunc() {
                                v
                            } else {
                                -1.
                            }
                        }
                        Map::Reciprocal => v.recip(),
                        Map::Floor => v.floor(),
                        Map::Ceil => v.ceil(),
                        Map::Trunc => v.trunc(),
                        Map::UInt8 => {
                            // Power-of-two scaling stays exact even outside the i32 range.
                            let t = v.trunc();
                            t - (t / 256.).floor() * 256.
                        }
                        Map::Erf => libm::erff(v),
                        Map::Gelu => {
                            0.5 * v * (1. + libm::erff(v * std::f32::consts::FRAC_1_SQRT_2))
                        }
                        Map::TanhGelu => {
                            0.5 * v * (1. + (0.7978846 * (v + 0.044715 * v * v * v)).tanh())
                        }
                        Map::ErfGelu => v * (1. + libm::erff(v / std::f32::consts::SQRT_2)) * 0.5,
                        Map::Bool => (v != 0.) as u8 as f32,
                        Map::Not => (v == 0.) as u8 as f32,
                        Map::Clip(lo, hi) => v.max(lo).min(hi),
                        Map::HardSigmoid(alpha, beta) => (v * alpha + beta).clamp(0., 1.),
                        Map::HardSwish => activate(Activation::HardSwish, v),
                        Map::AffineHardSwish([a, b, c, d]) => {
                            activate(Activation::HardSwish, v * a + b) * c + d
                        }
                    }
                });
        }
        Op::LayerNorm { width, epsilon } => {
            let (scale, bias) = (src(1), src(2));
            dst.par_chunks_exact_mut(width)
                .zip(x.par_chunks_exact(width))
                .for_each(|(out, row)| {
                    let mean = row.iter().sum::<f32>() / width as f32;
                    let var =
                        row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
                    let inv = (var + epsilon).sqrt().recip();
                    for i in 0..width {
                        out[i] = (row[i] - mean) * inv * scale[i] + bias[i];
                    }
                });
        }
        Op::Reduce { kind, width, inner } => {
            let maximum = matches!(kind, Reduction::Max) && inner >= PANEL;
            if maximum || (inner > 1 && matches!(kind, Reduction::Mean | Reduction::Sum)) {
                dst.par_chunks_mut(inner).enumerate().for_each(|(i, out)| {
                    let input = &x[i * inner * width..][..inner * width];
                    // Split channels so each reduction keeps its original order.
                    out.par_chunks_mut(PANEL)
                        .enumerate()
                        .for_each(|(panel, part)| {
                            let start = panel * PANEL;
                            if maximum {
                                reduce_panel::<true>(part, input, inner, start);
                            } else {
                                reduce_panel::<false>(part, input, inner, start);
                            }
                            if matches!(kind, Reduction::Mean) {
                                for v in part {
                                    *v /= width as f32;
                                }
                            }
                        });
                });
                return;
            }
            // Balance the number of input elements without splitting a sum.
            dst.par_iter_mut()
                .with_min_len((4096 / width).clamp(1, 128))
                .enumerate()
                .for_each(|(i, v)| {
                    let base = i / inner * width * inner + i % inner;
                    let mut sum = 0.;
                    let mut max = f32::NEG_INFINITY;
                    let mut index = 0;
                    for k in 0..width {
                        let a = x[base + k * inner];
                        match kind {
                            Reduction::Max | Reduction::ArgMax => {
                                if a > max {
                                    max = a;
                                    index = k;
                                }
                            }
                            Reduction::L2 => sum += a * a,
                            _ => sum += a,
                        }
                    }
                    *v = match kind {
                        Reduction::L2 => sum.sqrt(),
                        Reduction::Mean => sum / width as f32,
                        Reduction::Sum => sum,
                        Reduction::Max => max,
                        Reduction::ArgMax => index as f32,
                    };
                });
        }
        Op::TopK { width, k } => {
            dst.par_chunks_exact_mut(k)
                .zip(x.par_chunks_exact(width))
                .for_each(|(out, row)| {
                    let mut used = 0;
                    let score = |j: usize| row[j].max(f32::NEG_INFINITY);
                    for i in 0..row.len() {
                        let v = score(i);
                        if used == k && v <= score(out[k - 1] as usize) {
                            continue;
                        }
                        let j = out[..used].partition_point(|&p| score(p as usize) >= v);
                        if j < k {
                            out.copy_within(j..used.min(k - 1), j + 1);
                            out[j] = i as f32;
                            used = (used + 1).min(k);
                        }
                    }
                });
        }
        Op::Frames {
            signal,
            frames,
            len,
            hop,
            left,
        } => {
            dst.par_chunks_exact_mut(len)
                .enumerate()
                .for_each(|(i, row)| {
                    let start = i % frames * hop;
                    let lo = left.saturating_sub(start).min(len);
                    let hi = (left + signal).saturating_sub(start).min(len);
                    row[..lo].fill(0.);
                    row[hi..].fill(0.);
                    if hi > lo {
                        let offset = i / frames * signal + start + lo - left;
                        row[lo..hi].copy_from_slice(&x[offset..offset + hi - lo]);
                    }
                });
        }
        Op::Remap { inner } => {
            let map = src(1);
            dst.par_chunks_exact_mut(inner)
                .with_min_len((4096 / inner).max(1))
                .zip(map)
                .for_each(|(out, &v)| {
                    if v < 0. {
                        out.fill(0.)
                    } else {
                        let j = v as usize * inner;
                        out.copy_from_slice(&x[j..j + inner]);
                    }
                });
        }
        Op::GridSample {
            image: [c, h, w],
            points,
            align_corners,
        } => {
            let area = h * w;
            let grid = src(1);
            let position = |g: f32, n: usize| {
                if align_corners {
                    (g + 1.) * (n - 1) as f32 * 0.5
                } else {
                    ((g + 1.) * n as f32 - 1.) * 0.5
                }
            };
            // Compute corners once per point. Keep the two adjacent pixels
            // independent so boundary samples still include their in-bounds part.
            dst.par_chunks_exact_mut(c * points)
                .enumerate()
                .for_each(|(batch, out)| {
                    let image = &x[batch * c * area..];
                    let coords = &grid[batch * points * 2..][..points * 2];
                    for (p, &[gx, gy]) in coords.as_chunks::<2>().0.iter().enumerate() {
                        let column = out[p..].iter_mut().step_by(points);
                        let (u, v) = (position(gx, w), position(gy, h));
                        if !(u > -1. && u < w as f32 && v > -1. && v < h as f32) {
                            column.for_each(|y| *y = 0.);
                            continue;
                        }
                        let (left, top) = (u.floor() as i32, v.floor() as i32);
                        let (dx, dy) = (u - left as f32, v - top as f32);
                        let pixel = |col: i32, row: i32| {
                            let (col, row) = (col as usize, row as usize);
                            (col < w && row < h).then(|| row * w + col)
                        };
                        let a = pixel(left, top);
                        let b = pixel(left + 1, top);
                        let d = pixel(left, top + 1);
                        let e = pixel(left + 1, top + 1);
                        for (y, plane) in column.zip(image.chunks_exact(area)) {
                            let sample = |j: Option<usize>| j.map_or(0., |i| plane[i]);
                            let upper = sample(a) * (1. - dx) + sample(b) * dx;
                            let lower = sample(d) * (1. - dx) + sample(e) * dx;
                            *y = upper * (1. - dy) + lower * dy;
                        }
                    }
                });
        }
        Op::Gather {
            inner,
            width,
            indices,
        }
        | Op::GatherRows {
            inner,
            width,
            indices,
        } => {
            let ix = src(1);
            let period = if matches!(op, Op::GatherRows { .. }) {
                dst.len() / inner
            } else {
                indices
            };
            dst.par_chunks_exact_mut(inner)
                .with_min_len((4096 / inner).max(1))
                .enumerate()
                .for_each(|(i, out)| {
                    let j = ix[i % period] as isize;
                    let j = if j < 0 { j + width as isize } else { j } as usize;
                    assert!(j < width, "gather index out of bounds");
                    let off = (i / indices * width + j) * inner;
                    out.copy_from_slice(&x[off..off + inner]);
                });
        }
        Op::GatherElements {
            width,
            inner,
            count,
        } => {
            let ix = src(1);
            dst.par_iter_mut()
                .with_min_len(4096)
                .enumerate()
                .for_each(|(i, v)| {
                    let j = ix[i] as isize;
                    let j = if j < 0 { j + width as isize } else { j } as usize;
                    assert!(j < width, "gather index out of bounds");
                    *v = x[(i / inner / count * width + j) * inner + i % inner];
                });
        }
        Op::DepthTranspose {
            input: [_, h, w, c],
            output: [_, oh, ow, _],
        } => {
            let weights = src(1);
            dst.par_chunks_exact_mut(c)
                .with_min_len(64)
                .enumerate()
                .for_each(|(i, out)| {
                    let (y, u) = (i / ow % oh, i % ow);
                    out.fill(0.);
                    for r in ((y + 1) % 2..4).step_by(2) {
                        let a = (y + 1).wrapping_sub(r) / 2;
                        if a >= h {
                            continue;
                        }
                        for q in ((u + 1) % 2..4).step_by(2) {
                            let b = (u + 1).wrapping_sub(q) / 2;
                            if b >= w {
                                continue;
                            }
                            let base = ((i / (oh * ow) * h + a) * w + b) * c;
                            for j in 0..c {
                                out[j] += x[base + j] * weights[j * 16 + r * 4 + q];
                            }
                        }
                    }
                });
        }
        Op::Upsample { input, output } => bilinear::<false, false>(input, output, x, dst),
        Op::UpsampleAligned { input, output } => bilinear::<true, false>(input, output, x, dst),
        Op::UpsampleArgMax {
            input,
            output,
            align_corners,
        } => {
            if align_corners {
                bilinear::<true, true>(input, output, x, dst)
            } else {
                bilinear::<false, true>(input, output, x, dst)
            }
        }
        Op::Fourier {
            len,
            hop,
            frames,
            signal,
            window,
        } => {
            super::fourier::spectrum::<false>(
                [len, hop, frames, signal],
                x,
                window.then(|| src(1)),
                dst,
            );
        }
        _ => unreachable!(),
    }
}

fn bilinear<const ALIGNED: bool, const ARGMAX: bool>(
    [_, h, w, c]: [usize; 4],
    [_, oh, ow, channels]: [usize; 4],
    x: &[f32],
    dst: &mut [f32],
) {
    let pos = |i: usize, n: usize, m: usize| {
        // Preserve unchanged axes exactly, even when i*n would round.
        if n == m {
            return (i, i, 0.);
        }
        let p = if ALIGNED {
            i as f32 * (n - 1) as f32 / (m - 1).max(1) as f32
        } else {
            (i as f32 + 0.5) * n as f32 / m as f32 - 0.5
        }
        .clamp(0., (n - 1) as f32);
        (p as usize, (p as usize + 1).min(n - 1), p.fract())
    };
    dst.par_chunks_exact_mut(ow * channels)
        .enumerate()
        .for_each(|(i, row)| {
            let (y0, y1, dy) = pos(i % oh, h, oh);
            let base = i / oh * h * w;
            let source = |y: usize, col: usize| &x[(base + y * w + col) * c..][..c];
            for (j, out) in row.chunks_exact_mut(channels).enumerate() {
                let (x0, x1, dx) = pos(j, w, ow);
                let (a, b) = (source(y0, x0), source(y0, x1));
                let (d, e) = (source(y1, x0), source(y1, x1));
                let mut best = f32::NEG_INFINITY;
                let mut index = 0;
                for k in 0..c {
                    let top = a[k] * (1. - dx) + b[k] * dx;
                    let bottom = d[k] * (1. - dx) + e[k] * dx;
                    let v = top * (1. - dy) + bottom * dy;
                    if ARGMAX {
                        if v > best {
                            best = v;
                            index = k;
                        }
                    } else {
                        out[k] = v;
                    }
                }
                if ARGMAX {
                    out[0] = index as f32;
                }
            }
        });
}

#[test]
fn channel_max_keeps_the_first_tie_and_skips_nan() {
    const N: usize = 67;
    let mut x = [-7.; 3 * N];
    x[63] = -0.;
    x[N + 63] = 0.;
    x[64] = f32::NAN;
    x[N + 64] = -2.;
    x[3 * N - 1] = 5.;
    let mut y = [0.; N];
    super::execute(
        &Op::Reduce {
            kind: Reduction::Max,
            width: 3,
            inner: N,
        },
        |_| &x,
        &mut y,
    );
    assert_eq!(y[63].to_bits(), (-0.0f32).to_bits());
    assert_eq!(&y[64..], &[-2., -7., 5.]);
}

#[test]
fn full_and_partial_sum_panels_keep_the_reduction_order() {
    for inner in [7, 64, 127, 128, 200] {
        let x: Vec<_> = (0..2 * 5 * inner)
            .map(|i| [1e10, 1., -1e10, 0.25, -0.5][i / inner % 5] * (1 + i % inner) as f32)
            .collect();
        let mut y = vec![f32::NAN; 2 * inner];
        for kind in [Reduction::Sum, Reduction::Mean] {
            super::execute(
                &Op::Reduce {
                    kind,
                    width: 5,
                    inner,
                },
                |_| &x,
                &mut y,
            );
            for (i, &v) in y.iter().enumerate() {
                let sum: f32 = (0..5)
                    .map(|k| x[(i / inner * 5 + k) * inner + i % inner])
                    .sum();
                assert_eq!(
                    v,
                    if matches!(kind, Reduction::Sum) {
                        sum
                    } else {
                        sum / 5.
                    }
                );
            }
        }
    }
}
