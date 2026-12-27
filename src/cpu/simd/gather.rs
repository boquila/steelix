//! Multiply selected source rows by a shared weight panel and accumulate into
//! selected destination rows. Rows and columns both reuse loaded operands.
use super::{Block, v};

vectorized! {
    pub(in crate::cpu) fn gather_rows(
        [c, k]: [usize; 2],
        rows: &[(usize, usize)],
        x: &[f32],
        w: &[f32],
        dst: &mut [f32],
    ) {
        assert!(c > 0 && k > 0 && c.checked_mul(k) == Some(w.len()));
        let (inputs, outputs) = (x.len() / c, dst.len() / k);
        assert!(rows.iter().all(|&(i, j)| i < inputs && j < outputs));
        let mut col = 0;
        // SAFETY: Every selected input and output has a complete row. Each
        // invocation uses full vectors except for its masked final vector.
        unsafe {
            while col < k {
                let vectors = (k - col).div_ceil(16);
                let width = if v::NARROW { 1 } else { vectors.min(5) };
                let args = [c, k, col];
                match width {
                    5 => panel::<4, 5>(args, rows, x, w, dst),
                    4 => panel::<5, 4>(args, rows, x, w, dst),
                    3 => panel::<6, 3>(args, rows, x, w, dst),
                    2 => panel::<8, 2>(args, rows, x, w, dst),
                    _ => panel::<4, 1>(args, rows, x, w, dst),
                }
                col += width * 16;
            }
        }
    }
}

vectorized! {
    #[inline]
    unsafe fn panel<const R: usize, const V: usize>(
        [c, k, col]: [usize; 3],
        rows: &[(usize, usize)],
        x: &[f32],
        w: &[f32],
        dst: &mut [f32],
    ) {
        let masks: [_; V] = std::array::from_fn(|j| {
            let lanes = (k - col - j * 16).min(16);
            ((1u32 << lanes) - 1) as u16
        });
        for batch in rows.chunks(R) {
            // SAFETY: The caller checked the row numbers and column range.
            // Duplicate a valid source for the partial tile but never write
            // the padded lanes or the duplicate rows.
            unsafe {
                let pairs: [_; R] = std::array::from_fn(|i| batch[i.min(batch.len() - 1)]);
                let inputs = pairs.map(|(i, _)| x.as_ptr().add(i * c));
                let base = dst.as_mut_ptr();
                let outputs = pairs.map(|(_, i)| base.add(i * k + col));
                let mut sums: [[Block; V]; R] = std::array::from_fn(|i| {
                    std::array::from_fn(|j| v::maskz_load(masks[j], outputs[i].add(j * 16)))
                });
                for d in 0..c {
                    let weights: [_; V] = std::array::from_fn(|j| {
                        v::maskz_load(masks[j], w.as_ptr().add(d * k + col + j * 16))
                    });
                    for i in 0..R {
                        let a = v::splat(*inputs[i].add(d));
                        for j in 0..V {
                            sums[i][j] = v::fmadd(a, weights[j], sums[i][j]);
                        }
                    }
                }
                for i in 0..batch.len() {
                    for j in 0..V {
                        v::mask_store(outputs[i].add(j * 16), masks[j], sums[i][j]);
                    }
                }
            }
        }
    }
}
