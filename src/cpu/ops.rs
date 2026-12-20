use super::*;

pub(super) fn execute<'a>(op: &Op, src: impl Fn(usize) -> &'a [f32], dst: &mut [f32]) {
    let x = src(0);
    match *op {
        Op::Map(f) => {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx512f")
                && matches!(
                    f,
                    Map::Erf | Map::Gelu | Map::ErfGelu | Map::TanhGelu | Map::Exp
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
                        Map::Floor => v.floor(),
                        Map::Ceil => v.ceil(),
                        Map::Trunc => v.trunc(),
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
            if inner > 1 && matches!(kind, Reduction::Mean | Reduction::Sum) {
                dst.par_chunks_mut(inner).enumerate().for_each(|(i, out)| {
                    let input = &x[i * inner * width..][..inner * width];
                    // Split channels, never the reduction axis. Each sum has
                    // the original floating-point order even for one sample.
                    out.par_chunks_mut(128)
                        .enumerate()
                        .for_each(|(panel, part)| {
                            let start = panel * 128;
                            part.fill(0.);
                            for row in input.chunks_exact(inner) {
                                for (v, &a) in part.iter_mut().zip(&row[start..]) {
                                    *v += a;
                                }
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
            dst.par_iter_mut()
                .with_min_len(128)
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
        Op::Gather {
            inner,
            width,
            indices,
        } => {
            let ix = src(1);
            dst.par_chunks_exact_mut(inner)
                .with_min_len((4096 / inner).max(1))
                .enumerate()
                .for_each(|(i, out)| {
                    let j = ix[i % indices] as isize;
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
        Op::Upsample {
            input: [_, h, w, c],
            output: [_, oh, ow, _],
        } => {
            let pos = |i: usize, n: usize, m: usize| {
                let p = ((i as f32 + 0.5) * n as f32 / m as f32 - 0.5).clamp(0., (n - 1) as f32);
                (p as usize, (p as usize + 1).min(n - 1), p.fract())
            };
            dst.par_chunks_exact_mut(c)
                .with_min_len(64)
                .enumerate()
                .for_each(|(i, out)| {
                    let (y0, y1, dy) = pos(i / ow % oh, h, oh);
                    let (x0, x1, dx) = pos(i % ow, w, ow);
                    let base = i / (oh * ow) * h * w;
                    for (j, v) in out.iter_mut().enumerate() {
                        let sample = |y: usize| {
                            x[(base + y * w + x0) * c + j] * (1. - dx)
                                + x[(base + y * w + x1) * c + j] * dx
                        };
                        *v = sample(y0) * (1. - dy) + sample(y1) * dy;
                    }
                });
        }
        Op::Fourier {
            len,
            hop,
            frames,
            signal,
            window,
        } => {
            let window = window.then(|| src(1));
            dst.par_chunks_exact_mut(len + 2)
                .enumerate()
                .for_each(|(i, out)| {
                    let base = i / frames * signal + i % frames * hop;
                    let mut buf = [[0f32; 2]; 1024];
                    for j in 0..len {
                        buf[j.reverse_bits() >> (usize::BITS - len.ilog2())][0] =
                            x[base + j] * window.map_or(1., |w| w[j]);
                    }
                    let mut half = 1;
                    while half < len {
                        for j in 0..half {
                            let (s, c) = (-std::f32::consts::PI * j as f32 / half as f32).sin_cos();
                            for k in (j..len).step_by(2 * half) {
                                let [a, b] = buf[k + half];
                                let [u, v] = buf[k];
                                let (r, t) = (a * c - b * s, a * s + b * c);
                                buf[k] = [u + r, v + t];
                                buf[k + half] = [u - r, v - t];
                            }
                        }
                        half *= 2;
                    }
                    out.copy_from_slice(&buf.as_flattened()[..len + 2]);
                });
        }
        _ => unreachable!(),
    }
}
