//! NHWC pooling over complete vectors from a contiguous channel range.
use super::*;

#[target_feature(enable = "avx512f")]
pub(in crate::cpu) fn run(op: &Op, from: usize, input: &[f32], dst: &mut [f32]) {
    let Op::MaxPool {
        average,
        input: [b, h, w, c],
        output: [batch, oh, ow, n],
        kernel: [kh, kw],
        stride: [sy, sx],
        pad: [py, px],
    } = *op
    else {
        unreachable!()
    };
    let size = |dims: [usize; 4]| dims.into_iter().try_fold(1, usize::checked_mul).unwrap();
    assert!(
        b == batch
            && ![b, oh, ow, n, kh, kw].contains(&0)
            && n.is_multiple_of(16)
            && from.checked_add(n).is_some_and(|end| end <= c)
            && input.len() >= size([b, h, w, c])
            && dst.len() == size([batch, oh, ow, n])
    );
    let rows = dst.par_chunks_exact_mut(n * ow).enumerate();
    if average
        && [kh, kw] == [2, 2]
        && [py, px] == [0, 0]
        && [sy, sx] == [1, 1]
        && oh + 1 == h
        && ow + 1 == w
    {
        rows.for_each(|(i, row)| {
            let vertical = c * w;
            let base = ((i / oh * h + i % oh) * w) * c + from;
            // SAFETY: every output has a complete 2x2 window. All four pixels
            // contain the validated range from..from+n, including the last lane.
            unsafe {
                for (col, out) in row.chunks_exact_mut(n).enumerate() {
                    for j in (0..n).step_by(16) {
                        let p = input.as_ptr().add(base + col * c + j);
                        // Start at positive zero just like the scalar sum, even for -0 inputs.
                        let mut v = _mm512_add_ps(_mm512_setzero_ps(), _mm512_loadu_ps(p));
                        v = _mm512_add_ps(v, _mm512_loadu_ps(p.add(c)));
                        v = _mm512_add_ps(v, _mm512_loadu_ps(p.add(vertical)));
                        v = _mm512_add_ps(v, _mm512_loadu_ps(p.add(vertical + c)));
                        _mm512_storeu_ps(
                            out.as_mut_ptr().add(j),
                            _mm512_mul_ps(v, _mm512_set1_ps(0.25)),
                        );
                    }
                }
            }
        });
        return;
    }
    // The importer only accepts padded averages that count padding in the divisor.
    let area = kh.checked_mul(kw).unwrap() as f32;
    rows.for_each(|(i, row)| {
        let first = (i % oh * sy).saturating_sub(py);
        let last = (i % oh * sy + kh).saturating_sub(py).min(h);
        for (j, out) in row.chunks_exact_mut(n).enumerate() {
            let x0 = (j * sx).saturating_sub(px);
            let end = (j * sx + kw).saturating_sub(px).min(w);
            // SAFETY: the loops clip both coordinates to the input sample.
            // Every vector ends within from..from+n and its own output pixel.
            unsafe {
                for d in (0..n).step_by(16) {
                    let mut v = if average {
                        _mm512_setzero_ps()
                    } else {
                        _mm512_set1_ps(f32::NEG_INFINITY)
                    };
                    for y in first..last {
                        for x in x0..end {
                            let off = ((i / oh * h + y) * w + x) * c + from + d;
                            let a = _mm512_loadu_ps(input.as_ptr().add(off));
                            // MAXPS keeps its second operand on NaN or equal zeros.
                            v = if average {
                                _mm512_add_ps(v, a)
                            } else {
                                _mm512_max_ps(a, v)
                            };
                        }
                    }
                    if average {
                        v = _mm512_div_ps(v, _mm512_set1_ps(area));
                    }
                    _mm512_storeu_ps(out.as_mut_ptr().add(d), v);
                }
            }
        }
    })
}
