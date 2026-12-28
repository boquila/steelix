//! Sequence operators on contiguous, token-major activations.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use super::v;
use crate::backend::KvCache;
use rayon::prelude::*;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::backend::post::Residual;

// Keep about 32 KiB of contiguous output per task before splitting it.
// Tiny jobs on short sequences cost more to schedule than to compute.
const MIN_ELEMENTS: usize = 8192;

#[inline]
fn inverse_rms(row: &[f32], epsilon: f32) -> f32 {
    // Independent sums let the compiler vectorize across channels.
    let (blocks, tail) = row.as_chunks::<16>();
    let mut sums = [0.; 16];
    for block in blocks {
        for j in 0..16 {
            sums[j] += block[j] * block[j];
        }
    }
    let squares = tail
        .iter()
        .fold(sums.iter().sum::<f32>(), |acc, &v| acc + v * v);
    (squares / row.len() as f32 + epsilon).sqrt().recip()
}

pub(super) fn rms(width: usize, epsilon: f32, x: &[f32], scale: &[f32], dst: &mut [f32]) {
    let scale = &scale[..width];
    dst.par_chunks_exact_mut(width)
        .with_min_len((MIN_ELEMENTS / width).max(1))
        .zip(x.par_chunks_exact(width))
        .for_each(|(out, row)| {
            let inv = inverse_rms(row, epsilon);
            for j in 0..width {
                out[j] = row[j] * inv * scale[j];
            }
        });
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) fn rms_residual(
    width: usize,
    epsilon: f32,
    [x, scale, skip]: [&[f32]; 3],
    side: Residual,
    dst: &mut [f32],
) {
    let scale = &scale[..width];
    dst.par_chunks_exact_mut(width)
        .with_min_len((MIN_ELEMENTS / width).max(1))
        .zip(x.par_chunks_exact(width))
        .zip(skip.par_chunks_exact(width))
        .for_each(|((out, row), skip)| {
            let inv = inverse_rms(row, epsilon);
            let value = |j: usize| row[j] * inv * scale[j];
            match side {
                Residual::Left => {
                    for j in 0..width {
                        out[j] = skip[j] + value(j);
                    }
                }
                Residual::Right => {
                    for j in 0..width {
                        out[j] = value(j) + skip[j];
                    }
                }
            }
        });
}

pub(super) fn cumsum(width: usize, inner: usize, x: &[f32], dst: &mut [f32]) {
    let size = width * inner;
    for (out, row) in dst.chunks_exact_mut(size).zip(x.chunks_exact(size)) {
        for j in 0..inner {
            let mut sum = 0.;
            for i in (j..size).step_by(inner) {
                sum += row[i];
                out[i] = sum;
            }
        }
    }
}

pub(super) fn rotary(
    heads: usize,
    width: usize,
    positions: usize,
    [x, pos, cos, sin]: [&[f32]; 4],
    dst: &mut [f32],
) {
    assert!(positions > 0 && heads > 0 && width > 0 && width.is_multiple_of(2));
    let half = width / 2;
    dst.par_chunks_exact_mut(width)
        .with_min_len((MIN_ELEMENTS / width).max(1))
        .zip(x.par_chunks_exact(width))
        .enumerate()
        .for_each(|(i, (out, input))| {
            // The unsigned cast saturates negative position IDs to zero.
            let start = (pos[i / heads] as usize).min(positions - 1) * half;
            let c = &cos[start..][..half];
            let s = &sin[start..][..half];
            let (lo, hi) = input.split_at(half);
            let (a, b) = out.split_at_mut(half);
            for j in 0..half {
                a[j] = lo[j] * c[j] - hi[j] * s[j];
                b[j] = hi[j] * c[j] + lo[j] * s[j];
            }
        });
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn identical_rows(values: &[f32], width: usize) -> bool {
    // Bitwise comparisons preserve signed zeros and NaN payloads.
    let bits: &[u32] = bytemuck::cast_slice(values);
    bits[width..] == bits[..bits.len() - width]
}

pub(super) fn attention(
    [batch, tokens, heads, kv_heads, width]: [usize; 5],
    scale: f32,
    inputs: [&[f32]; 4],
    dst: &mut [f32],
) {
    let [q, k, v, bias] = inputs;
    assert!(
        batch > 0
            && tokens > 0
            && heads > 0
            && width > 0
            && kv_heads > 0
            && heads.is_multiple_of(kv_heads)
    );
    let size = |h: usize, d: usize| {
        [batch, tokens, h, d]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .unwrap()
    };
    let kv = size(kv_heads, width);
    assert!(
        size(heads, width) == dst.len()
            && q.len() >= dst.len()
            && k.len() >= kv
            && v.len() >= kv
            && bias.len() >= size(heads, tokens)
    );

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if kv_heads == 1
        && tokens <= 128
        && (tokens * heads).is_multiple_of(8)
        && width.is_multiple_of(32)
        && v::enabled()
    {
        let process = |first: usize, out: &mut [f32]| {
            let b = first / (tokens * heads);
            let start = b * tokens * width;
            // Each tile stays within a batch. All eight queries use the same
            // key and value rows, even when the tile spans several heads.
            let rows = [
                &q[first * width..][..8 * width],
                &k[start..][..tokens * width],
                &v[start..][..tokens * width],
                &bias[b * heads * tokens * tokens..][..heads * tokens * tokens],
            ];
            // SAFETY: SIMD is available. The slices above contain a full
            // tile, complete key/value panels, and every bias row in the batch.
            unsafe {
                super::simd::shared_kv(
                    [tokens, heads, width],
                    first % (tokens * heads),
                    scale,
                    rows,
                    out,
                )
            };
        };
        const GROUP: usize = 8;
        // Group only when an eight-query tile covers all heads and at
        // least 32 independent groups remain for the worker pool.
        if tokens.is_multiple_of(GROUP)
            && (2..=8).contains(&heads)
            && width >= 64
            && batch * tokens >= 32 * GROUP
        {
            let step = heads * width;
            dst.par_chunks_exact_mut(GROUP * step)
                .enumerate()
                .for_each(|(i, out)| {
                    let b = i / (tokens / GROUP);
                    let from = i * GROUP % tokens;
                    let start = i * GROUP * heads;
                    let queries = &q[start * width..][..GROUP * step];
                    let duplicate = identical_rows(queries, step)
                        && (0..heads).all(|head| {
                            let first = ((b * heads + head) * tokens + from) * tokens;
                            let scores = &bias[first..][..GROUP * tokens];
                            identical_rows(scores, tokens)
                        });
                    if duplicate {
                        // The first complete tile contains at least one result per head.
                        process(start, &mut out[..8 * width]);
                        let (seed, tail) = out.split_at_mut(step);
                        for row in tail.chunks_exact_mut(step) {
                            row.copy_from_slice(seed);
                        }
                    } else {
                        for (r, chunk) in out.chunks_exact_mut(8 * width).enumerate() {
                            process(start + r * 8, chunk);
                        }
                    }
                });
        } else {
            dst.par_chunks_exact_mut(8 * width)
                .enumerate()
                .for_each(|(i, out)| process(i * 8, out));
        }
        return;
    }
    portable([tokens, heads, kv_heads, width], scale, inputs, dst);
}

fn portable(
    [tokens, heads, kv_heads, width]: [usize; 4],
    scale: f32,
    [q, k, v, bias]: [&[f32]; 4],
    dst: &mut [f32],
) {
    dst.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(i, out)| {
            let head = i % heads;
            let token = i / heads % tokens;
            let batch = i / heads / tokens;
            let query = &q[i * width..][..width];
            let base = (batch * tokens * kv_heads + head / (heads / kv_heads)) * width;
            let offset = |j| base + j * kv_heads * width;
            let bias = &bias[((batch * heads + head) * tokens + token) * tokens..][..tokens];
            let score = |j: usize| {
                let key = &k[offset(j)..][..width];
                let dot = query.iter().zip(key).map(|(x, y)| x * y).sum::<f32>();
                dot * scale + bias[j]
            };
            weighted_sum(tokens, tokens, score, |j| &v[offset(j)..][..width], out);
        });
}

pub(super) fn append(cache: KvCache, [past, current, lengths]: [&[f32]; 3], dst: &mut [f32]) {
    let KvCache {
        total,
        tokens,
        heads,
        width,
    } = cache;
    let prev = total - tokens;
    dst.par_chunks_exact_mut(total * width)
        .with_min_len((MIN_ELEMENTS / (total * width)).max(1))
        .enumerate()
        .for_each(|(i, out)| {
            let b = i / heads;
            let cursor = ((lengths[b] + 1.) as usize)
                .min(total)
                .saturating_sub(tokens);
            let from = i * prev * width;
            out[..cursor * width].copy_from_slice(&past[from..][..cursor * width]);
            for t in 0..tokens {
                let src = ((b * tokens + t) * heads + i % heads) * width;
                let dst = (cursor + t) * width;
                out[dst..][..width].copy_from_slice(&current[src..][..width]);
            }
            out[(cursor + tokens) * width..].fill(0.);
        });
}

pub(super) fn causal(
    cache: KvCache,
    heads: usize,
    scale: f32,
    window: usize,
    softcap: f32,
    [q, k, v, lengths]: [&[f32]; 4],
    dst: &mut [f32],
) {
    let KvCache {
        total,
        tokens,
        heads: kv,
        width,
    } = cache;
    dst.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(i, out)| {
            let b = i / heads / tokens;
            let valid = ((lengths[b] + 1.) as usize).min(total);
            let end = valid.saturating_sub(tokens) + i / heads % tokens + 1;
            let start = end.saturating_sub(window);
            let base = ((b * kv + i % heads / (heads / kv)) * total + start) * width;
            let query = &q[i * width..][..width];
            let offset = |j| base + j * width;
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if width == 64
                && softcap == 0.
                && valid >= end
                && (128..=2048).contains(&(end - start))
                && v::enabled()
            {
                let span = base..offset(end - start);
                // SAFETY: complete query and value rows and matching key
                // rows fit the fixed softmax workspace on this SIMD host.
                return unsafe {
                    super::simd::decode64(scale, query, &k[span.clone()], &v[span], out)
                };
            }
            let score = |j: usize| {
                // Padded prompt rows contribute zero logits and no values.
                if j + start >= valid {
                    return 0.;
                }
                let key = &k[offset(j)..][..width];
                let dot = query.iter().zip(key).map(|(x, y)| x * y).sum::<f32>() * scale;
                if softcap > 0. {
                    softcap * (dot / softcap).tanh()
                } else {
                    dot
                }
            };
            weighted_sum(
                end - start,
                valid.min(end).saturating_sub(start),
                score,
                |j| &v[offset(j)..][..width],
                out,
            );
        });
}

fn weighted_sum<'a>(
    tokens: usize,
    values: usize,
    score: impl Fn(usize) -> f32,
    value: impl Fn(usize) -> &'a [f32],
    out: &mut [f32],
) {
    // Cache one softmax row. Unusually long rows recompute the tail
    // instead of growing the stack or allocating during inference.
    let mut cache = [0.; 2048];
    let mut peak = f32::NEG_INFINITY;
    for j in 0..tokens {
        let value = score(j);
        peak = peak.max(value);
        if let Some(slot) = cache.get_mut(j) {
            *slot = value;
        }
    }
    if peak == f32::NEG_INFINITY {
        out.fill(0.);
        return;
    }
    let mut sum = 0.;
    for j in 0..tokens {
        let p = if let Some(slot) = cache.get_mut(j) {
            *slot = (*slot - peak).exp();
            *slot
        } else {
            (score(j) - peak).exp()
        };
        sum += p;
    }
    out.fill(0.);
    for j in 0..values {
        let p = cache
            .get(j)
            .copied()
            .unwrap_or_else(|| (score(j) - peak).exp())
            / sum;
        let value = value(j);
        for d in 0..out.len() {
            out[d] += p * value[d];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        backend::{Map, Op},
        cpu::execute,
    };

    #[test]
    fn rms_and_strided_cumsum_reset_each_row() {
        let mut out = [0.; 8];
        rms(2, 0.5, &[2., 1., -1., 2.], &[2., -1.], &mut out[..4]);
        let inv = 3f32.sqrt().recip();
        assert_eq!(out[..4], [4. * inv, -inv, -2. * inv, -2. * inv]);
        cumsum(2, 2, &[1., 2., 3., 4., 5., 6., 7., 8.], &mut out);
        assert_eq!(out, [1., 2., 4., 6., 5., 6., 12., 14.]);
    }

    #[test]
    fn rotary_clamps_positions_and_reuses_them_across_heads() {
        let mut out = [0.; 16];
        let x = [
            1., 2., 3., 4., 5., 6., 7., 8., 1., 2., 3., 4., 5., 6., 7., 8.,
        ];
        rotary(
            2,
            4,
            2,
            [&x, &[-1., 99.], &[1., 1., 0., 1.], &[0., 0., 1., 0.]],
            &mut out,
        );
        assert_eq!(
            out,
            [
                1., 2., 3., 4., 5., 6., 7., 8., -3., 2., 1., 4., -7., 6., 5., 8.
            ]
        );
    }

    #[test]
    fn bias_follows_scale_and_kv_heads_repeat_in_groups() {
        let q = [1.; 16];
        let k = [0., 0., 2., 2., 0., 0., 2., 2.];
        let v = [1., 5., 3., 9., 10., 50., 30., 90.];
        // With scale 0.5, bias -1 cancels the dot difference. For the
        // second token, mask one column, alternating by query head.
        let mut bias = [0.; 32];
        for (i, rows) in bias.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            rows[1] = -1.;
            rows[2 + i % 2] = f32::MIN;
        }
        let mut out = [0.; 16];
        attention([2, 2, 4, 2, 1], 0.5, [&q, &k, &v, &bias], &mut out);
        assert_eq!(
            out,
            [
                2., 2., 7., 7., 3., 1., 9., 5., 20., 20., 70., 70., 30., 10., 90., 50.
            ]
        );
    }

    #[test]
    fn shared_kv_matches_portable_across_batches_and_query_tiles() {
        for [b, t, h, w] in [[2, 64, 3, 256], [1, 1, 8, 32], [2, 31, 8, 64]] {
            let values = |n: usize, seed: usize| {
                (0..n)
                    .map(|i| ((i * seed % 97) as f32 - 48.) / 64.)
                    .collect::<Vec<_>>()
            };
            let q = values(b * t * h * w, 7);
            let k = values(b * t * w, 11);
            let v = values(b * t * w, 19);
            let bias = values(b * h * t * t, 31);
            let inputs = [q.as_slice(), &k, &v, &bias];
            let mut expected = vec![0.; q.len()];
            let mut actual = vec![0.; q.len()];
            portable([t, h, 1, w], 0.0625, inputs, &mut expected);
            attention([b, t, h, 1, w], 0.0625, inputs, &mut actual);
            for (a, e) in actual.iter().zip(expected) {
                assert!((a - e).abs() < 1e-5);
            }
        }
    }

    #[test]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn repeated_queries_need_equal_bias_for_every_head_and_token() {
        let nan = f32::from_bits(0x7fc00000);
        assert!(identical_rows(&[nan, nan], 1));
        assert!(!identical_rows(
            &[nan, f32::from_bits(nan.to_bits() + 1)],
            1
        ));
        assert!(!identical_rows(&[0., -0.], 1));
        if !v::enabled() {
            return;
        }
        for h in [2, 3, 8] {
            let [b, t, w] = [4, 64, 64];
            let data = |n: usize, seed: usize| {
                (0..n)
                    .map(|i| ((i * seed % 97) as f32 - 48.) / 64.)
                    .collect::<Vec<_>>()
            };
            let mut q = data(b * t * h * w, 7);
            let k = data(b * t * w, 11);
            let v = data(b * t * w, 19);
            let mut bias = vec![0.; b * h * t * t];
            for group in q.chunks_exact_mut(8 * h * w) {
                for i in 1..8 {
                    group.copy_within(..h * w, i * h * w);
                }
            }
            // One group differs only in the last head's final mask entry.
            // A second differs only in its last query channel.
            bias[((b * h - 1) * t + 7) * t + t - 1] = 7.;
            q[16 * h * w - 1] += 6.;
            let mut expected = vec![f32::NAN; q.len()];
            let mut actual = vec![f32::NAN; q.len()];
            for sample in 0..b {
                // Smaller calls take the original eight-query path.
                let a = sample * t * h * w;
                let d = sample * t * w;
                let e = sample * h * t * t;
                attention(
                    [1, t, h, 1, w],
                    0.125,
                    [&q[a..], &k[d..], &v[d..], &bias[e..]],
                    &mut expected[a..a + t * h * w],
                );
            }
            attention([b, t, h, 1, w], 0.125, [&q, &k, &v, &bias], &mut actual);
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn tanh_gelu_matches_scalar_formula() {
        let x: [f32; 32] = std::array::from_fn(|i| (i as f32 - 16.) / 3.);
        let mut out = [0.; 32];
        execute(&Op::Map(Map::TanhGelu), |_| &x, &mut out);
        for (x, y) in x.into_iter().zip(out) {
            let expected = 0.5 * x * (1. + (0.7978846 * (x + 0.044715 * x * x * x)).tanh());
            assert!((y - expected).abs() < 1e-6);
        }
    }
}

#[test]
fn fully_masked_rows_use_zero_for_negative_infinity_only() {
    for w in [1, 32] {
        let q = vec![0.; 8 * w];
        let k = vec![0.; 8 * w];
        let v = vec![3.; 8 * w];
        let mut bias = [f32::MIN; 64];
        bias[..8].fill(f32::NEG_INFINITY);
        let mut out = vec![-1.; 8 * w];
        attention([1, 8, 1, 1, w], 1., [&q, &k, &v, &bias], &mut out);
        assert!(out[..w].iter().all(|&x| x == 0.));
        assert!(out[w..].iter().all(|&x| (x - 3.).abs() < 1e-6));
    }
}
