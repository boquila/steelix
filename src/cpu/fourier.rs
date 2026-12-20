//! Evaluate four independent real Fourier transforms together. The same
//! butterfly runs across four frames, leaving each frame's FP32 order intact.
use rayon::prelude::*;

const LANES: usize = 4;
const MAX_LEN: usize = 1024;

// All supported lengths are powers of two up to 1024. The table for
// half-width h begins at h. Each frequency uses the original f32 formula.
static ROOTS: std::sync::LazyLock<[[f32; 2]; MAX_LEN]> = std::sync::LazyLock::new(|| {
    let mut table = [[0.; 2]; MAX_LEN];
    let mut half = 1;
    while half < MAX_LEN {
        for j in 0..half {
            let (s, c) = (-std::f32::consts::PI * j as f32 / half as f32).sin_cos();
            table[half + j] = [s, c];
        }
        half *= 2;
    }
    table
});

pub(super) fn spectrum<const MAGNITUDE: bool>(
    dims: [usize; 4],
    x: &[f32],
    window: Option<&[f32]>,
    dst: &mut [f32],
) {
    let [len, hop, frames, signal] = dims;
    let roots = &*ROOTS;
    let width = if MAGNITUDE { len / 2 + 1 } else { len + 2 };
    dst.par_chunks_mut(width * LANES)
        .enumerate()
        .for_each(|(i, group)| {
            // A final incomplete group leaves its unused lanes zeroed.
            let mut buf = [[[0.; LANES]; 2]; MAX_LEN];
            for (lane, _) in group.chunks_exact(width).enumerate() {
                let id = i * LANES + lane;
                let start = id / frames * signal + id % frames * hop;
                for (j, &v) in x[start..][..len.min(signal)].iter().enumerate() {
                    let t = j.reverse_bits() >> (usize::BITS - len.ilog2());
                    buf[t][0][lane] = v * window.map_or(1., |w| w[j]);
                }
            }
            let mut half = 1;
            while half < len {
                for tile in buf[..len].chunks_exact_mut(half * 2) {
                    let (left, right) = tile.split_at_mut(half);
                    for ((l, r), &[s, c]) in left.iter_mut().zip(right).zip(&roots[half..]) {
                        let [a, b] = *r;
                        let [u, v] = *l;
                        for k in 0..LANES {
                            let re = a[k] * c - b[k] * s;
                            let im = a[k] * s + b[k] * c;
                            l[0][k] = u[k] + re;
                            l[1][k] = v[k] + im;
                            r[0][k] = u[k] - re;
                            r[1][k] = v[k] - im;
                        }
                    }
                }
                half *= 2;
            }
            for (lane, out) in group.chunks_exact_mut(width).enumerate() {
                if MAGNITUDE {
                    for (to, [re, im]) in out.iter_mut().zip(&buf) {
                        *to = (re[lane] * re[lane] + im[lane] * im[lane]).sqrt();
                    }
                } else {
                    for (to, [re, im]) in out.as_chunks_mut::<2>().0.iter_mut().zip(&buf) {
                        *to = [re[lane], im[lane]];
                    }
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    // Compare every real and imaginary component to the scalar implementation.
    fn scalar(x: &[f32], window: Option<&[f32]>) -> Vec<f32> {
        let n = x.len();
        let mut buf = vec![[0.; 2]; n];
        for (i, &sample) in x.iter().enumerate() {
            let at = i.reverse_bits() >> (usize::BITS - n.ilog2());
            buf[at][0] = sample * window.map_or(1., |w| w[i]);
        }
        let mut half = 1;
        while half < n {
            for j in 0..half {
                let (s, c) = (-std::f32::consts::PI * j as f32 / half as f32).sin_cos();
                for i in (j..n).step_by(2 * half) {
                    let [a, b] = buf[i + half];
                    let [u, v] = buf[i];
                    let (r, t) = (a * c - b * s, a * s + b * c);
                    buf[i] = [u + r, v + t];
                    buf[i + half] = [u - r, v - t];
                }
            }
            half *= 2;
        }
        buf.as_flattened()[..n + 2].to_vec()
    }

    #[test]
    fn overlapping_frames_and_partial_groups_keep_scalar_order() {
        for power in 1..=10 {
            let n = 1 << power;
            let hop = n / 2;
            let frames = 3;
            let signal = n + hop * (frames - 1);
            let input = (0..signal * 3)
                .map(|i| (i % 37) as f32 / 13. - 1.)
                .collect::<Vec<_>>();
            let weights = (0..n).map(|i| (i % 7) as f32 / 9.).collect::<Vec<_>>();
            for window in [None, Some(weights.as_slice())] {
                let mut out = vec![f32::NAN; 3 * frames * (n + 2)];
                spectrum::<false>([n, hop, frames, signal], &input, window, &mut out);
                for (i, row) in out.chunks_exact(n + 2).enumerate() {
                    let pos = i / frames * signal + i % frames * hop;
                    assert_eq!(row, scalar(&input[pos..][..n], window));
                }
            }
        }
    }

    #[test]
    fn short_real_rows_can_return_magnitudes_directly() {
        let x: Vec<_> = (0..5 * 37).map(|i| (i as f32 - 15.) / 71.).collect();
        let mut output = vec![0.; 5 * 33];
        spectrum::<true>([64, 64, 1, 37], &x, None, &mut output);
        for (src, dst) in x.as_chunks::<37>().0.iter().zip(output.as_chunks::<33>().0) {
            let mut padded = [0.; 64];
            padded[..37].copy_from_slice(src);
            let fft = scalar(&padded, None);
            for (&actual, &[a, b]) in dst.iter().zip(fft.as_chunks::<2>().0) {
                assert_eq!(actual.to_bits(), (a * a + b * b).sqrt().to_bits());
            }
        }
    }
}
