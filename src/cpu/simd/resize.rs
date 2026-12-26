//! Project the low-resolution branch once, then finish the four output
//! pixels with their distinct high-resolution features. This keeps the
//! original accumulation order and avoids an expanded concatenation.
use super::*;

vectorized! {
    pub(in crate::cpu) fn upsample(
        c: Conv,
        wide: usize,
        features: [&[f32]; 2],
        weights: &[f32],
        bias: &[f32],
        dst: &mut [f32],
    ) {
        let [x, skip] = features;
        let [b, h, w, ic] = c.input;
        let oc = c.output[3];
        let other = ic - wide;
        assert!(
            ic > wide
                && wide > 0
                && h.is_multiple_of(2)
                && w.is_multiple_of(8)
                && oc.is_multiple_of(32)
                && x.len() >= b * h * w / 4 * wide
                && skip.len() >= b * h * w * other
                && weights.len() >= ic * oc
                && bias.len() >= oc
                && dst.len() == b * h * w * oc
        );
        dst.par_chunks_exact_mut(w * oc * 2)
            .enumerate()
            .for_each(|(i, out)| {
                // SAFETY: the tests above cover both source rows, each 32-wide
                // weight panel, and eight complete pixels per output strip.
                unsafe {
                    let input = x.as_ptr().add(i * w / 2 * wide);
                    for j in (0..oc).step_by(32) {
                        let b = bias.as_ptr().add(j);
                        let wp = weights.as_ptr().add(ic * j);
                        for base in (0..w).step_by(8) {
                            let mut low = [[v::load(b), v::load(b.add(16))]; 4];
                            let left = input.add(base / 2 * wide);
                            for k in 0..wide {
                                let lo = v::load(wp.add(32 * k));
                                let hi = v::load(wp.add(32 * k + 16));
                                for (pixel, sum) in low.iter_mut().enumerate() {
                                    let v = v::splat(*left.add(pixel * wide + k));
                                    sum[0] = v::fmadd(v, lo, sum[0]);
                                    sum[1] = v::fmadd(v, hi, sum[1]);
                                }
                            }
                            for row in 0..2 {
                                let mut acc: [[_; 2]; 8] =
                                    std::array::from_fn(|pixel| low[pixel / 2]);
                                let right = skip.as_ptr().add(((2 * i + row) * w + base) * other);
                                for k in 0..other {
                                    let lo = v::load(wp.add(32 * (wide + k)));
                                    let hi = v::load(wp.add(32 * (wide + k) + 16));
                                    for (pixel, sum) in acc.iter_mut().enumerate() {
                                        let v = v::splat(*right.add(pixel * other + k));
                                        sum[0] = v::fmadd(v, lo, sum[0]);
                                        sum[1] = v::fmadd(v, hi, sum[1]);
                                    }
                                }
                                for (pixel, sum) in acc.iter().enumerate() {
                                    let dest =
                                        out.as_mut_ptr().add((row * w + base + pixel) * oc + j);
                                    v::store(dest, finish(sum[0], c.activation));
                                    v::store(dest.add(16), finish(sum[1], c.activation));
                                }
                            }
                        }
                    }
                }
            });
    }
}
