//! Detect a transpose of two contiguous axes, including flattened groups.
//! The input is [batch, m, n, inner] and output [batch, n, m, inner].

pub(super) fn dimensions(shape: &[usize], strides: &[usize]) -> Option<[u32; 3]> {
    let mut groups = [(0usize, 0usize); 4];
    let mut count = 0;
    for (&size, &stride) in shape.iter().zip(strides).rev() {
        if size == 1 {
            continue;
        }
        if let Some((width, pitch)) = groups[..count].last_mut()
            && *width * *pitch == stride
        {
            *width *= size;
        } else {
            *groups.get_mut(count)? = (size, stride);
            count += 1;
        }
    }
    let (inner, axes) = match &groups[..count] {
        [(width, 1), axes @ ..] => (*width, axes),
        axes => (1, axes),
    };
    let &[(m, sm), (n, sn), ref batch @ ..] = axes else {
        return None;
    };
    if sm != n * inner
        || sn != inner
        || batch.len() > 1
        || batch
            .first()
            .is_some_and(|&(_, stride)| stride != m * n * inner)
    {
        return None;
    }
    Some([m as u32, n as u32, inner as u32])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result, Tensor,
        backend::{Backend, Op, Plan, Slot, Step},
        cuda::Cuda,
    };

    #[test]
    fn collapse_only_dense_subspaces() {
        assert_eq!(
            dimensions(&[2, 3, 7, 5], &[105, 7, 1, 21]),
            Some([5, 21, 1])
        );
        assert_eq!(
            dimensions(&[2, 1, 5, 8, 2, 16], &[1280, 0, 32, 160, 16, 1]),
            Some([8, 5, 32])
        );
        assert_eq!(dimensions(&[3, 7], &[1, 4]), None);
        assert_eq!(dimensions(&[3, 7, 9], &[0, 1, 7]), None);
        assert_eq!(dimensions(&[2, 3, 7, 5], &[105, 35, 5, 1]), None);
        assert_eq!(dimensions(&[2, 3, 7, 5], &[1, 2, 6, 42]), None);
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn tiled_and_vector_transposes_preserve_every_word() -> Result<()> {
        for (m, n, inner) in [
            (35, 63, 1),
            (16, 32, 1),
            (3, 47, 20),
            (11, 19, 32),
            (7, 5, 1),
        ] {
            let len = 3 * m * n * inner;
            let x = (0..len)
                .map(|i| f32::from_bits((i as u32).wrapping_mul(0x9e3779b9)))
                .collect::<Vec<_>>();
            let shape = vec![3, n, m, inner];
            let plan = Plan {
                input: 0,
                input_shape: vec![3, m, n, inner],
                outputs: vec![1],
                output_shapes: vec![shape.clone()],
                slots: vec![
                    Slot {
                        size: len,
                        initial: None
                    };
                    2
                ],
                steps: vec![Step {
                    op: Op::Permute {
                        shape: shape.clone(),
                        strides: vec![m * n * inner, inner, n * inner, 1],
                    },
                    src: vec![0],
                    dst: 1,
                    len,
                }],
            };
            let mut out = [Tensor::from_array((shape, vec![0.; len]))?];
            Cuda.compile(&plan)?.run(&x, &mut out)?;
            for (i, y) in out[0].as_slice().iter().enumerate() {
                let cell = i / inner;
                let src =
                    (cell / (m * n) * m * n + cell % m * n + cell / m % n) * inner + i % inner;
                assert_eq!(y.to_bits(), x[src].to_bits());
            }
        }
        Ok(())
    }
}
