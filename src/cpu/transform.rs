use rayon::prelude::*;

pub(super) fn rotate(
    width: usize,
    period: usize,
    prefix: usize,
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    dst: &mut [f32],
) {
    let half = width / 2;
    dst.par_chunks_exact_mut(width)
        .with_min_len((4096 / width).max(1))
        .zip(x.par_chunks_exact(width))
        .enumerate()
        .for_each(|(i, (row, input))| {
            let position = i * width % (period + prefix);
            if position < prefix {
                row.copy_from_slice(input);
                return;
            }
            let base = position - prefix;
            let (c, d) = cos[base..base + width].split_at(half);
            let (s, t) = sin[base..base + width].split_at(half);
            let (lo, hi) = input.split_at(half);
            let (l, r) = row.split_at_mut(half);
            for j in 0..half {
                l[j] = lo[j] * c[j] + (-hi[j]) * s[j];
                r[j] = hi[j] * d[j] + lo[j] * t[j];
            }
        });
}
