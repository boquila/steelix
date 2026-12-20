use super::*;

// For wide projections, a complete weight panel can exceed the private
// cache. Visit consecutive panels together in 32 KiB strips and reuse the same
// input rows across all panels. Accumulate in output storage, in K order.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn blocked<const PANELS: usize>(
    m: usize,
    k: usize,
    n: usize,
    x: &[f32],
    weights: &[f32],
    dst: &mut [f32],
) {
    const STRIP: usize = 256;
    let out = Output(dst.as_mut_ptr());
    (0..n / (PANELS * 32)).into_par_iter().for_each(|group| {
        let first = group * PANELS;
        for base in (0..k).step_by(STRIP) {
            let end = (base + STRIP).min(k);
            for panel in first..first + PANELS {
                let b = &weights[panel * k * 32..(panel + 1) * k * 32];
                let col = panel * 32;
                // SAFETY: this worker owns these columns for all rows,
                // including across strips. Each panel holds k full vectors
                // of 32 weights and linear() checked both tensor lengths.
                unsafe {
                    for i in (0..m).step_by(8) {
                        let rows = (m - i).min(8);
                        let a = x.as_ptr().add(i * k);
                        let d = out.ptr().add(i * n + col);
                        if rows <= 2 {
                            for j in 0..rows {
                                strip::<1>(
                                    a.add(j * k),
                                    b.as_ptr(),
                                    d.add(j * n),
                                    k,
                                    n,
                                    1,
                                    base..end,
                                );
                            }
                        } else {
                            strip::<8>(a, b.as_ptr(), d, k, n, rows, base..end);
                        }
                    }
                }
            }
        }
    });
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn strip<const R: usize>(
    x: *const f32,
    b: *const f32,
    dst: *mut f32,
    k: usize,
    n: usize,
    rows: usize,
    range: std::ops::Range<usize>,
) {
    let mut acc = [[_mm512_setzero_ps(); 2]; R];
    // SAFETY: blocked() passes 1..=R valid rows and the strip never
    // crosses k. Replicate the last input for any unused accumulator.
    unsafe {
        if range.start != 0 {
            for (j, a) in acc.iter_mut().take(rows).enumerate() {
                let p = dst.add(j * n);
                a[0] = _mm512_loadu_ps(p);
                a[1] = _mm512_loadu_ps(p.add(16));
            }
        }
        for t in range {
            let w0 = _mm512_loadu_ps(b.add(t * 32));
            let w1 = _mm512_loadu_ps(b.add(t * 32 + 16));
            for (j, a) in acc.iter_mut().enumerate() {
                let v = _mm512_set1_ps(*x.add(j.min(rows - 1) * k + t));
                a[0] = _mm512_fmadd_ps(v, w0, a[0]);
                a[1] = _mm512_fmadd_ps(v, w1, a[1]);
            }
        }
        for (j, a) in acc.iter().take(rows).enumerate() {
            let p = dst.add(j * n);
            _mm512_storeu_ps(p, a[0]);
            _mm512_storeu_ps(p.add(16), a[1]);
        }
    }
}

#[test]
fn strips_match_unblocked_panels_for_full_and_partial_rows() {
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    let (k, n) = (531, 256);
    let values = |length| {
        (0..length)
            .map(|i| (i % 29) as f32 * 0.075 - 1.)
            .collect::<Vec<_>>()
    };
    let w = values(k * n);
    for m in 8..=16 {
        let x = values(k * m);
        let mut reference = vec![0.; m * n];
        let mut actual = vec![f32::NAN; m * n];
        // SAFETY: the feature check above covers all linear variants.
        unsafe {
            linear::<false, 0>(m, k, n, &x, &w, &mut reference);
            linear::<false, 1>(m, k, n, &x, &w, &mut actual);
            assert_eq!(actual, reference);
            actual.fill(f32::NAN);
            linear::<false, 4>(m, k, n, &x, &w, &mut actual);
        }
        assert_eq!(actual, reference);
    }
}
