//! Keep the scalar order of operations when processing four frames
//! together or using 16 SIMD lanes within a single frame.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use super::v;
use rayon::prelude::*;

const LANES: usize = 4;
const MAX_LEN: usize = 1024;

// A constant-folded sin_cos and the platform libm can differ by one
// bit. Generate the same coefficients for the table and scalar oracle.
#[inline(never)]
fn root(j: usize, half: usize) -> (f32, f32) {
    (-std::f32::consts::PI * j as f32 / half as f32).sin_cos()
}

// All supported lengths are powers of two up to 1024. The table for
// half-width h begins at h. Each frequency uses the original f32 formula.
static ROOTS: std::sync::LazyLock<[[f32; MAX_LEN]; 2]> = std::sync::LazyLock::new(|| {
    let mut table = [[0.; MAX_LEN]; 2];
    let mut half = 1;
    while half < MAX_LEN {
        for j in 0..half {
            let (s, c) = root(j, half);
            table[0][half + j] = s;
            table[1][half + j] = c;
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
                    for (i, (l, r)) in left.iter_mut().zip(right).enumerate() {
                        let s = roots[0][half + i];
                        let c = roots[1][half + i];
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

pub(super) type Magnitude = fn([usize; 4], &[f32], Option<&[f32]>, &mut [f32]);

pub(super) fn magnitude(len: usize) -> Magnitude {
    debug_assert!(len.is_power_of_two() && len <= MAX_LEN);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if len >= 256 && v::enabled() {
        return wide::magnitudes;
    }
    spectrum::<true>
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod wide {
    use super::v::Block;
    use super::*;

    // Selected once when the graph pairs a real transform with L2.
    pub(super) fn magnitudes(dims: [usize; 4], x: &[f32], window: Option<&[f32]>, dst: &mut [f32]) {
        let [len, hop, frames, signal] = dims;
        assert!((256..=MAX_LEN).contains(&len) && len.is_power_of_two());
        let valid = signal.min(len);
        let window = window.map(|w| &w[..valid]);
        let roots = &*ROOTS;
        dst.par_chunks_exact_mut(len / 2 + 1)
            .enumerate()
            .for_each(|(id, out)| {
                let start = id / frames * signal + id % frames * hop;
                // SAFETY: magnitude selects this path only with the required CPU features.
                unsafe { frame(len, &x[start..][..valid], window, out, roots) }
            });
    }

    vectorized! {
        #[inline]
        fn butterfly(re: &mut [Block], im: &mut [Block], a: usize, b: usize, s: Block, c: Block) {
            let x = v::sub(v::mul(re[b], c), v::mul(im[b], s));
            let y = v::add(v::mul(re[b], s), v::mul(im[b], c));
            re[b] = v::sub(re[a], x);
            im[b] = v::sub(im[a], y);
            re[a] = v::add(re[a], x);
            im[a] = v::add(im[a], y);
        }
    }

    vectorized! {
        fn frame(
            len: usize,
            data: &[f32],
            window: Option<&[f32]>,
            out: &mut [f32],
            roots: &[[f32; MAX_LEN]; 2],
        ) {
            let [sine, cosine] = roots;
            let block = len / 16;
            let shift = usize::BITS - block.ilog2();
            let zero = v::zero();
            let mut real = [zero; MAX_LEN / 16];
            let mut imag = [zero; MAX_LEN / 16];
            // The first four stages run across sixteen small transforms.
            // Bit-reverse the block index now and the lane index after
            // transposing. All input loads remain contiguous.
            for start in (0..block).step_by(16) {
                let mut re = [zero; 16];
                let mut im = [zero; 16];
                for (j, a) in re.iter_mut().enumerate() {
                    let at = (j.reverse_bits() >> (usize::BITS - 4)) * block + start;
                    if at < data.len() {
                        let mask = ((1u32 << (data.len() - at).min(16)) - 1) as u16;
                        // SAFETY: window and data have equal length. The
                        // mask excludes any samples beyond the input frame.
                        unsafe {
                            *a = v::maskz_load(mask, data.as_ptr().add(at));
                            if let Some(window) = window {
                                *a = v::mul(*a, v::maskz_load(mask, window.as_ptr().add(at)));
                            }
                        }
                    }
                }
                for h in [1, 2, 4, 8] {
                    for i in 0..8 {
                        let j = i % h;
                        let a = i / h * 2 * h + j;
                        let s = v::splat(sine[h + j]);
                        let c = v::splat(cosine[h + j]);
                        butterfly(&mut re, &mut im, a, a + h, s, c);
                    }
                }
                super::super::heads::transpose16(&mut re);
                super::super::heads::transpose16(&mut im);
                for i in 0..16 {
                    let at = (start + i).reverse_bits() >> shift;
                    real[at] = re[i];
                    imag[at] = im[i];
                }
            }
            let mut h = 1;
            while h < block {
                for start in (0..block).step_by(h * 2) {
                    for j in 0..h {
                        // SAFETY: h+j < block. The tables store a full vector
                        // for each block of frequencies up to MAX_LEN.
                        let (s, c) = unsafe {
                            (
                                v::load(sine.as_ptr().add(16 * (h + j))),
                                v::load(cosine.as_ptr().add(16 * (h + j))),
                            )
                        };
                        butterfly(&mut real, &mut imag, start + j, start + h + j, s, c);
                    }
                }
                h *= 2;
            }
            for (i, tile) in out.chunks_mut(16).enumerate() {
                let a = real[i];
                let b = imag[i];
                let mag = v::sqrt(v::add(v::mul(a, a), v::mul(b, b)));
                // SAFETY: the last partial tile writes only its live lane.
                unsafe {
                    v::mask_store(tile.as_mut_ptr(), ((1u32 << tile.len()) - 1) as u16, mag);
                }
            }
        }
    }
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
                let (s, c) = root(j, half);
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

    #[test]
    fn large_magnitudes_preserve_scalar_order_and_zero_padding() {
        for len in [256usize, 512, 1024] {
            for (signal, frames, hop) in [
                (1, 1, 1),
                (len - 17, 1, len),
                (len - 1, 1, len),
                (len + 126, 3, 63),
            ] {
                let x: Vec<_> = (0..signal * 2)
                    .map(|i| (i % 31) as f32 / 17. - 0.9)
                    .collect();
                let w: Vec<_> = (0..len).map(|i| (i % 11) as f32 / 7.).collect();
                for window in [None, Some(w.as_slice())] {
                    let mut out = vec![f32::NAN; 2 * frames * (len / 2 + 1)];
                    magnitude(len)([len, hop, frames, signal], &x, window, &mut out);
                    for (id, row) in out.chunks_exact(len / 2 + 1).enumerate() {
                        let mut samples = vec![0.; len];
                        let start = id / frames * signal + id % frames * hop;
                        let n = signal.min(len);
                        samples[..n].copy_from_slice(&x[start..][..n]);
                        let fft = scalar(&samples, window);
                        for (v, &[a, b]) in row.iter().zip(fft.as_chunks::<2>().0) {
                            assert_eq!(v.to_bits(), (a * a + b * b).sqrt().to_bits());
                        }
                    }
                }
            }
        }
    }
}
