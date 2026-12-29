use super::matrix;
use crate::backend::{Op, Step};

#[test]
fn short_products_tile_each_batch_separately() {
    let (m, n) = (35, 36);
    for (k, processors, entry, blocks) in [
        (256, 3, "matmul_short", 3 * 3 * 2),
        (256, 2, "matmul_pipeline", 3),
        (272, 3, "matmul_pipeline", 3),
    ] {
        let step = Step {
            op: Op::MatMul { m, k, n },
            src: vec![0, 1],
            dst: 2,
            len: 3 * m * n,
        };
        let launch = matrix::dense(&step, m as u32, k as u32, n as u32, None).unwrap();
        let (ops, scratch) = matrix::split(vec![launch], 3, processors);
        assert_eq!(
            (ops[0].entry, ops[0].blocks, ops[0].threads),
            (entry, blocks, 128)
        );
        assert_eq!(scratch, 0);
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
mod attention {
    use super::*;
    use crate::{
        Result, Tensor,
        backend::{Backend, Plan, Slot},
        cuda::{Cuda, schedule},
    };

    // Both the final 16-query tile and the last group of four keys are partial.
    const B: usize = 64;
    const Q: usize = 129;
    const T: usize = 259;
    const LEN: usize = B * Q * 64;

    fn plan() -> Plan {
        let mut keys = vec![0.; B * T * 64];
        let mut values = vec![0.; B * T * 64];
        for b in 0..B {
            keys[(b + 1) * 64 * T - 1] = 1.;
            for c in 0..64 {
                values[((b + 1) * T - 1) * 64 + c] = (b + c + 1) as f32;
            }
        }
        let constant = |data: Vec<f32>| Slot {
            size: data.len(),
            initial: Some(data),
        };
        let empty = || Slot {
            size: LEN,
            initial: None,
        };
        Plan {
            slots: vec![empty(), constant(keys), constant(values), empty()],
            input: 0,
            input_shape: vec![B, Q, 64],
            outputs: vec![3],
            output_shapes: vec![vec![B, Q, 64]],
            steps: vec![Step {
                op: Op::Attention64 {
                    tokens: T,
                    queries: Q,
                    scale: 0.125,
                },
                src: vec![0, 1, 2],
                dst: 3,
                len: LEN,
            }],
        }
    }

    #[test]
    fn wide_tiles_require_enough_blocks() -> Result<()> {
        let p = plan();
        // 64 batches times 17 regular tiles reaches the four-wave threshold.
        for (processors, entry, tiles) in [(272, "attention64_wide", 9), (273, "attention64", 17)] {
            let (ops, _) = schedule::lower(&p, &[])?;
            let (ops, scratch) = matrix::split(ops, p.slots.len(), processors);
            assert_eq!(
                (ops[0].entry, ops[0].blocks, ops[0].threads),
                (entry, B as u32 * tiles, 256)
            );
            assert_eq!(scratch, 0);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn wide_tiles_include_the_last_key_and_query() -> Result<()> {
        let mut x = vec![0.; LEN];
        for (i, row) in x.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            row[63] = (i % 31) as f32 - 15.;
        }
        let mut out = [Tensor::from_array(([B, Q, 64], vec![f32::NAN; LEN]))?];
        Cuda.compile(&plan())?.run(&x, &mut out)?;
        for (i, row) in out[0].as_slice().as_chunks::<64>().0.iter().enumerate() {
            // Only the last key has a nonzero score and contributes a value.
            let weight = (0.125 * x[i * 64 + 63]).exp();
            let probability = weight / ((T - 1) as f32 + weight);
            for (c, &v) in row.iter().enumerate() {
                let expected = probability * (i / Q + c + 1) as f32;
                assert!(
                    (v - expected).abs() <= 2e-6 * (1. + expected),
                    "row {i}, channel {c}"
                );
            }
        }
        Ok(())
    }
}
