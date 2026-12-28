//! Contiguous row kernels for variable-length sequences.
use super::v;
use rayon::prelude::*;

// A short projection may have too few rows to give each worker a tile.
// Partition its output columns and reuse the ordinary matrix microkernel.
vectorized! {
    pub(in crate::cpu) fn short_matrix(
        [m, k, n]: [usize; 3],
        x: &[f32],
        weights: &[f32],
        dst: &mut [f32],
    ) {
        assert!(m > 0 && k > 0 && n > 0 && n.is_multiple_of(64));
        assert_eq!(m.checked_mul(n), Some(dst.len()));
        assert_eq!(m.checked_mul(k), Some(x.len()));
        assert_eq!(k.checked_mul(n), Some(weights.len()));
        if m == 1 {
            dst.fill(0.);
            for (&a, row) in x.iter().zip(weights.chunks_exact(n)) {
                for (to, &w) in dst.iter_mut().zip(row) {
                    *to = a.mul_add(w, *to);
                }
            }
            return;
        }
        let output = super::Output(dst.as_mut_ptr());
        (0..n / 64).into_par_iter().for_each(|p| {
            let cols = p * 64..p * 64 + 64;
            // SAFETY: Each task owns exactly 64 consecutive columns in all
            // rows. The checked dimensions cover both products and stores.
            unsafe {
                let whole = m / 8 * 8;
                for i in (0..whole).step_by(8) {
                    super::write_columns::<8, 2>(
                        k,
                        [n, n],
                        cols.clone(),
                        &x[i * k..],
                        weights,
                        output.ptr().add(i * n),
                    );
                }
                for i in whole..m {
                    super::write_columns::<1, 4>(
                        k,
                        [n, n],
                        cols.clone(),
                        &x[i * k..],
                        weights,
                        output.ptr().add(i * n),
                    );
                }
            }
        });
    }
}

#[test]
fn short_products_preserve_accumulation_order() {
    if !v::enabled() {
        return;
    }
    let data = |n: usize| {
        (0..n)
            .map(|i| (i * 37 % 113) as f32 / 64. - 1.)
            .collect::<Vec<_>>()
    };
    for (m, k, n) in [(1, 131, 256), (17, 97, 320), (71, 53, 128)] {
        let x = data(m * k);
        let w = data(k * n);
        let mut y = vec![0.; m * n];
        // SAFETY: v::enabled checks this engine's feature set above.
        unsafe {
            short_matrix([m, k, n], &x, &w, &mut y);
        }
        for (i, &v) in y.iter().enumerate() {
            let expected =
                (0..k).fold(0., |sum, j| x[i / n * k + j].mul_add(w[j * n + i % n], sum));
            assert_eq!(v, expected);
        }
    }
}

vectorized! {
    pub(in crate::cpu) fn snake_row([frequency, gain]: [f32; 2], x: &[f32], dst: &mut [f32]) {
        use std::f32::consts::{FRAC_1_PI, PI};
        assert_eq!(x.len(), dst.len());
        let f = v::splat;
        for (src, out) in x.chunks(16).zip(dst.chunks_mut(16)) {
            let mask = ((1u32 << src.len()) - 1) as u16;
            // SAFETY: the same mask covers exactly the two equal-length views.
            unsafe {
                let a = v::maskz_load(mask, src.as_ptr());
                let phase = v::mul(a, f(frequency));
                let peak = v::reduce_max(v::max(v::abs(phase), v::zero()));
                if !peak.is_finite() || peak >= 8192. {
                    for (&u, y) in src.iter().zip(out) {
                        let s = (u * frequency).sin();
                        *y = u + gain * (s * s);
                    }
                    continue;
                }
                // Squaring removes the sign. Subtract the nearest multiple
                // of pi in two parts and expand sine on [-pi/2, pi/2].
                let q = v::round(v::mul(phase, f(FRAC_1_PI)));
                let r = v::fnmadd(q, f(PI), phase);
                let r = v::fmadd(q, f((PI as f64 - std::f64::consts::PI) as f32), r);
                let t = v::mul(r, r);
                let mut p = f(1. / 6227020800.);
                for c in [-1. / 39916800., 1. / 362880., -1. / 5040., 1. / 120., -1. / 6.] {
                    p = v::fmadd(p, t, f(c));
                }
                let s = v::fmadd(v::mul(r, t), p, r);
                let y = v::add(a, v::mul(f(gain), v::mul(s, s)));
                v::mask_store(out.as_mut_ptr(), mask, y);
            }
        }
    }
}

#[test]
fn grouped_dilated_windows_and_masked_tails() {
    if !v::enabled() {
        return;
    }
    let data = |n: usize| {
        (0..n)
            .map(|i| (i * 13 % 67) as f32 / 31. - 1.)
            .collect::<Vec<_>>()
    };
    for (length, dilation, groups, filters) in
        [(96usize, 1, 2, 8), (107, 3, 1, 13), (129, 5, 1, 17)]
    {
        let weights = data(groups * filters * 7 * 5);
        let bias = data(groups * filters);
        let stride = length.next_multiple_of(48) + 4 * dilation;
        let x = data(groups * 7 * stride);
        let mut y = vec![0.; groups * filters * length];
        // SAFETY: v::enabled checks this engine's feature set above.
        unsafe {
            convolve_rows(
                [length, filters, 7, 5, dilation],
                &x,
                &weights,
                Some(&bias),
                &mut y,
            );
        }
        for (f, row) in y.chunks_exact(length).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                let mut sum = 0.;
                for t in 0..35 {
                    let a = x[(f / filters * 7 + t / 5) * stride + j + t % 5 * dilation];
                    sum = a.mul_add(weights[f * 35 + t], sum);
                }
                assert_eq!(v, sum + bias[f]);
            }
        }
    }
}

vectorized! {
    pub(in crate::cpu) fn convolve_rows(
        [length, filters, depth, kernel, dilation]: [usize; 5],
        input: &[f32],
        weights: &[f32],
        bias: Option<&[f32]>,
        dst: &mut [f32],
    ) {
        assert!(kernel > 0 && length > 0 && filters > 0 && depth > 0);
        let rows = if v::NARROW { 4 } else { 8 };
        let count = dst.len() / length;
        let groups = count / filters;
        let k = depth.checked_mul(kernel).unwrap();
        let stride = length
            .checked_next_multiple_of(48)
            .unwrap()
            .checked_add((kernel - 1).checked_mul(dilation).unwrap())
            .unwrap();
        let pitch = depth.checked_mul(stride).unwrap();
        assert!(count > 0 && count.is_multiple_of(filters) && dst.len().is_multiple_of(length));
        assert!(groups == 1 || filters.is_multiple_of(rows));
        assert_eq!(groups.checked_mul(pitch), Some(input.len()));
        assert_eq!(count.checked_mul(k), Some(weights.len()));
        assert!(bias.is_none_or(|b| b.len() == count));
        dst.par_chunks_mut(rows * length)
            .enumerate()
            .for_each(|(i, out)| {
                let f = i * rows;
                let x = &input[f / filters * pitch..];
                let w = &weights[f * k..];
                let b = bias.map(|a| &a[f..]);
                let dims = [length, stride, depth, kernel, dilation];
                // SAFETY: Each block lies within one group. All its input rows,
                // filter taps and optional biases are present as checked above.
                unsafe {
                    if v::NARROW {
                        tile::<4, 1>(dims, x, w, b, out)
                    } else {
                        tile::<8, 3>(dims, x, w, b, out)
                    }
                }
            });
    }
}

vectorized! {
    unsafe fn tile<const R: usize, const V: usize>(
        [length, stride, depth, kernel, dilation]: [usize; 5],
        x: &[f32],
        weights: &[f32],
        bias: Option<&[f32]>,
        dst: &mut [f32],
    ) {
        let k = depth * kernel;
        // SAFETY: The caller pads each input row to a multiple of V*16
        // plus the maximum tap offset. Repeat a valid filter on a short
        // final tile, writing only rows that belong to this block.
        unsafe {
            let rows = dst.len() / length;
            let filters: [_; R] = std::array::from_fn(|r| r.min(rows - 1) * k);
            for j in (0..length).step_by(V * 16) {
                let mut sums = [[v::zero(); V]; R];
                for c in 0..depth {
                    let p = x.as_ptr().add(c * stride + j);
                    for t in 0..kernel {
                        let samples: [_; V] =
                            std::array::from_fn(|i| v::load(p.add(t * dilation + i * 16)));
                        for (r, row) in sums.iter_mut().enumerate() {
                            let w = v::splat(*weights.as_ptr().add(filters[r] + c * kernel + t));
                            for i in 0..V {
                                row[i] = v::fmadd(samples[i], w, row[i]);
                            }
                        }
                    }
                }
                for (r, row) in sums.iter().take(rows).enumerate() {
                    let b = v::splat(bias.map_or(0., |b| b[r]));
                    for (i, &v) in row.iter().enumerate() {
                        let col = j + i * 16;
                        if col < length {
                            let mask = ((1u32 << (length - col).min(16)) - 1) as u16;
                            v::mask_store(dst.as_mut_ptr().add(r * length + col), mask, v::add(v, b));
                        }
                    }
                }
            }
        }
    }
}
