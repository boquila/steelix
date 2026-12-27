//! Fused Q @ KT, scalar multiplication, last-axis Softmax and multiplication by V.
//! Work by head and query tile so the score matrix never spans all queries.
use super::*;
use crate::{backend::Op, cpu};
use rayon::prelude::*;

pub(super) fn run(
    [groups, m, k, tokens, n]: [usize; 5],
    scale: f32,
    q: &[f32],
    kt: &[f32],
    v: &[f32],
    out: &mut [f32],
) -> Result<()> {
    ensure!(
        k > 0
            && tokens > 0
            && n > 0
            && q.len() == size(&[groups, m, k])?
            && kt.len() == size(&[groups, k, tokens])?
            && v.len() == size(&[groups, tokens, n])?
            && out.len() == size(&[groups, m, n])?,
        "invalid attention dimensions"
    );
    if out.is_empty() {
        return Ok(());
    }
    out.par_chunks_exact_mut(m * n)
        .enumerate()
        .for_each(|(g, dst)| {
            let q = &q[g * m * k..][..m * k];
            let keys = &kt[g * k * tokens..][..k * tokens];
            let vals = &v[g * tokens * n..][..tokens * n];
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if m >= 8 && (16..=1024).contains(&tokens) && (17..=32).contains(&n) {
                // Complete the second 16-lane vector once per head. The product
                // then uses the unmasked two-vector inner loop for every tile.
                let mut padded;
                let values = if n == 32 {
                    vals
                } else {
                    padded = vec![0.; tokens * 32];
                    for (to, from) in padded
                        .as_chunks_mut::<32>()
                        .0
                        .iter_mut()
                        .zip(vals.chunks_exact(n))
                    {
                        to[..n].copy_from_slice(from);
                    }
                    &padded
                };
                // Share long heads among workers. Keep short final tiles on the
                // same worker as their predecessor, so each has at least 8 rows.
                let tile = if m.is_multiple_of(128) { 128 } else { m };
                if dst
                    .par_chunks_exact_mut(tile * n)
                    .enumerate()
                    .all(|(i, rows)| {
                        let queries = &q[i * tile * k..][..tile * k];
                        cpu::attention_rows([k, tokens, n], scale, [queries, keys, values], rows)
                    })
                {
                    return;
                }
            }
            // Unusual widths and scalar targets still use bounded scratch.
            let tile = m.min((16384 / tokens).max(1));
            let mut scores = vec![0.; tile * tokens];
            let mut probs = vec![0.; tile * tokens];
            for (queries, result) in q.chunks(tile * k).zip(dst.chunks_mut(tile * n)) {
                let rows = queries.len() / k;
                let scores = &mut scores[..rows * tokens];
                let probs = &mut probs[..rows * tokens];
                cpu::execute(
                    &Op::MatMul {
                        m: rows,
                        k,
                        n: tokens,
                    },
                    |i| if i == 0 { queries } else { keys },
                    scores,
                );
                for s in scores.iter_mut() {
                    *s *= scale
                }
                cpu::execute(
                    &Op::Softmax {
                        axis: tokens,
                        inner: 1,
                    },
                    |_| scores,
                    probs,
                );
                cpu::execute(
                    &Op::MatMul {
                        m: rows,
                        k: tokens,
                        n,
                    },
                    |i| if i == 0 { probs } else { vals },
                    result,
                );
            }
        });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rectangular_attention_matches_independent_rows() -> Result<()> {
        for [groups, m, k, tokens, n] in [
            [2, 9, 7, 23, 19],
            [3, 16, 18, 64, 18],
            [1, 128, 5, 32, 32],
            [2, 3, 4, 5, 7],
            [1, 8, 2, 1024, 23],
        ] {
            let generate = |len: usize| {
                (0..len)
                    .map(|p| ((p * 37 % 97) as f32 - 48.) / 29.)
                    .collect::<Vec<_>>()
            };
            let q = generate(groups * m * k);
            let kt = generate(groups * k * tokens);
            let v = generate(groups * tokens * n);
            let mut out = vec![0.; groups * m * n];
            let scale = 0.37;
            run([groups, m, k, tokens, n], scale, &q, &kt, &v, &mut out)?;
            for g in 0..groups {
                for i in 0..m {
                    let mut row = (0..tokens)
                        .map(|t| {
                            (0..k)
                                .map(|d| q[(g * m + i) * k + d] * kt[(g * k + d) * tokens + t])
                                .sum::<f32>()
                                * scale
                        })
                        .collect::<Vec<_>>();
                    let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    for s in &mut row {
                        *s = (*s - peak).exp();
                    }
                    let sum = row.iter().sum::<f32>();
                    for j in 0..n {
                        let expected = (0..tokens)
                            .map(|t| row[t] * v[(g * tokens + t) * n + j])
                            .sum::<f32>()
                            / sum;
                        let actual = out[(g * m + i) * n + j];
                        assert!((actual - expected).abs() < 2e-5, "{actual} vs {expected}");
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn rejects_inconsistent_head_storage() {
        assert!(
            run(
                [1, 8, 4, 32, 18],
                1.,
                &[0.; 32],
                &[0.; 128],
                &[0.; 575],
                &mut [0.; 144]
            )
            .is_err()
        );
    }
}
