//! Stride-two 4×4 depthwise transpose. Each output pixel sees at most
//! four inputs. Pack coefficients by tap to load adjacent channels together.
use super::*;

pub(in crate::cpu) fn pack(weights: &mut Vec<f32>) {
    let channels = weights.len() / 16;
    let mut packed = vec![0.; weights.len()];
    for (j, filter) in weights.as_chunks::<16>().0.iter().enumerate() {
        for (tap, &v) in filter.iter().enumerate() {
            packed[tap * channels + j] = v;
        }
    }
    *weights = packed;
}

#[target_feature(enable = "avx512f")]
pub(in crate::cpu) fn run(dims: [usize; 4], x: &[f32], weights: &[f32], dst: &mut [f32]) {
    let [_, h, w, c] = dims;
    let n = dims
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .unwrap();
    assert!(n > 0 && c.is_multiple_of(16) && x.len() >= n);
    assert_eq!(n.checked_mul(4), Some(dst.len()));
    assert_eq!(c.checked_mul(16), Some(weights.len()));

    dst.par_chunks_exact_mut(2 * w * c)
        .enumerate()
        .for_each(|(i, row)| {
            let y = i % (2 * h);
            let image = &x[i / (2 * h) * h * w * c..][..h * w * c];
            for (u, out) in row.chunks_exact_mut(c).enumerate() {
                let mut taps = [(image.as_ptr(), weights.as_ptr()); 4];
                let mut count = 0;
                for r in ((y + 1) % 2..4).step_by(2) {
                    let a = (y + 1).wrapping_sub(r) / 2;
                    if a >= h {
                        continue;
                    }
                    for q in ((u + 1) % 2..4).step_by(2) {
                        let b = (u + 1).wrapping_sub(q) / 2;
                        if b < w {
                            taps[count] = (
                                image[(a * w + b) * c..].as_ptr(),
                                weights[(4 * r + q) * c..].as_ptr(),
                            );
                            count += 1;
                        }
                    }
                }
                // SAFETY: every in-bounds pixel and tap contains c channels.
                // Full vectors fit, and the output row belongs to this worker.
                unsafe {
                    for j in (0..c).step_by(16) {
                        let mut sum = _mm512_setzero_ps();
                        for &(pixel, filter) in &taps[..count] {
                            let a = _mm512_loadu_ps(pixel.add(j));
                            let b = _mm512_loadu_ps(filter.add(j));
                            // Keep the scalar path's two rounding steps.
                            sum = _mm512_add_ps(sum, _mm512_mul_ps(a, b));
                        }
                        _mm512_storeu_ps(out.as_mut_ptr().add(j), sum);
                    }
                }
            }
        });
}

#[test]
fn packed_transpose_keeps_edges_and_batches_separate() {
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    for input in [[1, 1, 1, 16], [2, 3, 4, 32], [3, 4, 3, 48], [2, 1, 5, 64]] {
        let [b, h, w, c] = input;
        let output = [b, 2 * h, 2 * w, c];
        let values = |n, offset| {
            (0..n)
                .map(|i| ((i * offset) % 137usize) as f32 * 0.031 - 1.)
                .collect::<Vec<_>>()
        };
        let x = values(b * h * w * c, 43);
        let mut weights = values(16 * c, 19);
        let mut expected = vec![f32::NAN; 4 * x.len()];
        execute(
            &Op::DepthTranspose { input, output },
            |i| if i == 0 { &x } else { &weights },
            &mut expected,
        );
        pack(&mut weights);
        let mut actual = vec![f32::NAN; expected.len()];
        // SAFETY: feature detected above.
        unsafe {
            run(input, &x, &weights, &mut actual);
        }
        for (a, e) in actual.into_iter().zip(expected) {
            assert_eq!(a.to_bits(), e.to_bits());
        }
    }
}
