use super::*;

pub(super) fn residual(
    x: &[f32],
    bias: &[f32],
    skip: &[f32],
    scale: Option<&[f32]>,
    dst: &mut [f32],
) {
    let width = bias.len();
    dst.par_chunks_exact_mut(width)
        .with_min_len((4096 / width).max(1))
        .zip(x.par_chunks_exact(width))
        .zip(skip.par_chunks_exact(width))
        .for_each(|((out, row), residual)| {
            if let Some(s) = scale {
                for i in 0..width {
                    out[i] = (row[i] + bias[i]) * s[i] + residual[i];
                }
            } else {
                for i in 0..width {
                    out[i] = (row[i] + bias[i]) + residual[i];
                }
            }
        });
}
