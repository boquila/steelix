//! Gather rows, flatten each group and multiply without storing the expanded matrix.
use super::*;
use rayon::prelude::*;

#[cfg(test)]
fn run(table: &Value, indices: &Value, weights: &Value, bias: Option<&Value>) -> Result<Value> {
    product(table, indices, weights, bias, &mut Scratch::default())
}

pub(super) fn product(
    table: &Value,
    indices: &Value,
    weights: &Value,
    bias: Option<&Value>,
    scratch: &mut Scratch,
) -> Result<Value> {
    let (&[n, c], &[m, groups], &[depth, k]) = (
        table.shape.as_slice(),
        indices.shape.as_slice(),
        weights.shape.as_slice(),
    ) else {
        bail!("expected matrices for indexed multiplication")
    };
    let (x, ids, w) = (table.floats()?, indices.ints()?, weights.floats()?);
    ensure!(
        size(&[groups, c])? == depth
            && size(&table.shape)? == x.len()
            && size(&indices.shape)? == ids.len()
            && size(&weights.shape)? == w.len(),
        "invalid indexed matrix dimensions"
    );
    ensure!(
        bias.is_none_or(|b| math::column(b, k)),
        "expected Gemm column bias"
    );
    let bias = bias.map(Value::floats).transpose()?;
    let shape = Shape::from_slice(&[m, k]);
    let mut out = scratch.buffer::<f32>(size(&shape)?);
    if out.is_empty() || depth == 0 {
        for &idx in ids {
            axis(idx, n)?;
        }
        if let Some(b) = bias
            && k > 0
        {
            for row in out.chunks_exact_mut(k) {
                row.copy_from_slice(b);
            }
        }
        return Ok(scratch.value(shape, out));
    }

    // Multiplying zero by infinity or NaN must still produce NaN.
    let finite = w
        .iter()
        .fold(0u32, |acc, v| acc | u32::from(!v.is_finite()))
        == 0;
    let mut skip = scratch.take(n);
    skip.extend(
        x.chunks_exact(c)
            .map(|row| finite && row.iter().all(|&a| a == 0.)),
    );
    const TILE: usize = 128;
    out.par_chunks_mut(k.saturating_mul(TILE))
        .enumerate()
        .try_for_each(|(tile, dst)| -> Result<()> {
            let rows = dst.len() / k;
            let ids = &ids[tile * TILE * groups..][..rows * groups];
            let mut active = [(0usize, 0usize); TILE];
            // Group order preserves the reduction order of the flattened product.
            for (g, panel) in w.chunks_exact(c * k).enumerate() {
                let mut count = 0;
                for (i, group) in ids.chunks_exact(groups).enumerate() {
                    let j = axis(group[g], n)?;
                    if !skip[j] {
                        active[count] = (j, i);
                        count += 1;
                    }
                }
                if count != 0 {
                    accumulate([c, k], &active[..count], x, panel, dst);
                }
            }
            if let Some(b) = bias {
                for row in dst.chunks_exact_mut(k) {
                    for (v, &offset) in row.iter_mut().zip(b) {
                        *v += offset;
                    }
                }
            }
            Ok(())
        })?;
    scratch.recycle(skip);
    Ok(scratch.value(shape, out))
}

fn accumulate([c, k]: [usize; 2], rows: &[(usize, usize)], x: &[f32], w: &[f32], dst: &mut [f32]) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if k >= 16 && crate::cpu::gather_rows([c, k], rows, x, w, dst) {
        return;
    }
    for &(src, target) in rows {
        let row = &mut dst[target * k..][..k];
        for (&v, weight) in x[src * c..][..c].iter().zip(w.chunks_exact(k)) {
            for (o, &b) in row.iter_mut().zip(weight) {
                *o += v * b;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_product_matches_dense_reference() -> Result<()> {
        for (m, groups, c, k, sparse) in [
            (9, 3, 5, 7, false),
            (15, 2, 9, 16, false),
            (7, 4, 17, 29, true),
            (141, 5, 19, 36, true),
            (17, 3, 10, 63, false),
            (3, 2, 11, 72, false),
            (11, 6, 8, 144, true),
            (8, 2, 7, 163, false),
        ] {
            let n = 13;
            let values = |len| {
                (0..len)
                    .map(|i| (i * 13 % 41) as f32 / 32. - 0.5)
                    .collect::<Vec<_>>()
            };
            let mut x = values(n * c);
            if sparse {
                for row in x.chunks_exact_mut(c).step_by(2) {
                    row.fill(0.);
                }
            }
            let ids: Vec<_> = (0..m * groups)
                .map(|i| ((i * 11) % (2 * n)) as i64 - n as i64)
                .collect();
            let w = values(groups * c * k);
            let b = values(k);
            let result = run(
                &Value::new(vec![n, c], x.clone()),
                &Value::new(vec![m, groups], ids.clone()),
                &Value::new(vec![groups * c, k], w.clone()),
                Some(&Value::new(vec![k], b.clone())),
            )?;
            assert_eq!(result.shape.as_slice(), [m, k]);
            for (i, &v) in result.floats()?.iter().enumerate() {
                let mut expected = 0.;
                for t in 0..groups * c {
                    let src = ids[i / k * groups + t / c].rem_euclid(n as i64) as usize;
                    expected += x[src * c + t % c] * w[t * k + i % k];
                }
                assert_eq!(v, expected + b[i % k]);
            }
        }
        Ok(())
    }

    #[test]
    fn zero_rows_respect_nonfinite_weights_and_bounds() -> Result<()> {
        let x = Value::new(vec![2, 3], vec![0f32; 6]);
        let ids = |i: i64| Value::new(vec![1, 1], vec![i]);
        let mut w = vec![1f32; 3 * 17];
        w[3] = f32::INFINITY;
        w[16] = f32::NAN;
        let w = Value::new(vec![3, 17], w);
        let out = run(&x, &ids(-1), &w, None)?;
        for (i, v) in out.floats()?.iter().enumerate() {
            assert!(if matches!(i, 3 | 16) {
                v.is_nan()
            } else {
                *v == 0.
            });
        }
        assert!(run(&x, &ids(2), &w, None).is_err());
        assert!(run(&x, &ids(-3), &w, None).is_err());
        let empty = Value::new(vec![1, 0], Vec::<i64>::new());
        let weights = Value::new(vec![0, 3], Vec::<f32>::new());
        let bias = Value::new(vec![3], vec![1f32, 2., 3.]);
        assert_eq!(
            run(&x, &empty, &weights, Some(&bias))?.floats()?,
            bias.floats()?
        );
        Ok(())
    }
}
