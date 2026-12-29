//! Compare CUDA sequence and audio kernels with CPU execution on independent shapes.
#![cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]

use steelix::{
    Result, Tensor,
    backend::{Backend, Op, Plan, Slot, Step},
    cpu::Cpu,
    cuda::Cuda,
};

fn data(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 43 + seed * 31) % 127) as f32 - 63.) / 256.)
        .collect()
}

fn compare(op: Op, mut input: Vec<f32>, constants: Vec<Vec<f32>>, len: usize) -> Result<()> {
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let mut slots = vec![empty(input.len())];
    slots.extend(constants.into_iter().map(|values| Slot {
        size: values.len(),
        initial: Some(values),
    }));
    let dst = slots.len();
    slots.push(empty(len));
    let plan = Plan {
        slots,
        input: 0,
        input_shape: vec![input.len()],
        outputs: vec![dst],
        output_shapes: vec![vec![len]],
        steps: vec![Step {
            op,
            src: (0..dst).collect(),
            dst,
            len,
        }],
    };
    let mut cpu = Cpu { threads: 1 }.compile(&plan)?;
    let mut cuda = Cuda.compile(&plan)?;
    for _ in 0..2 {
        let mut reference = [Tensor::from_array(([len], vec![f32::NAN; len]))?];
        let mut actual = [Tensor::from_array(([len], vec![f32::NAN; len]))?];
        cpu.run(&input, &mut reference)?;
        cuda.run(&input, &mut actual)?;
        for (i, (&x, &y)) in actual[0]
            .as_slice()
            .iter()
            .zip(reference[0].as_slice())
            .enumerate()
        {
            assert!(
                (x - y).abs() <= 2e-5 * (1. + y.abs()),
                "{:?} output[{i}] CUDA {x}, CPU {y}",
                plan.steps[0].op
            );
        }
        input.reverse();
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn grouped_attention_rescales_across_tiles_and_handles_masked_rows() -> Result<()> {
    for (batch, tokens, heads, kv_heads, width) in [
        (2, 259, 4, 2, 13),
        (2, 11, 3, 1, 256),
        (2, 65, 4, 2, 256),
        (1, 128, 3, 1, 256),
        (1, 111, 8, 2, 256),
        (1, 7, 2, 2, 263),
    ] {
        let op = Op::MultiHeadAttention {
            batch,
            tokens,
            heads,
            kv_heads,
            width,
            scale: 1. / (width as f32).sqrt(),
        };
        let len = batch * tokens * heads * width;
        let kv = batch * tokens * kv_heads * width;
        let mut bias = data(batch * heads * tokens * tokens, 3);
        bias[..tokens].fill(f32::NEG_INFINITY);
        // Check both partial and full final tiles.
        let last = bias.len() - tokens;
        bias[last..].fill(f32::NEG_INFINITY);
        if tokens > 256 {
            // Only the second tile contributes to row 1. Row 2 changes peak
            // in that same tile and must rescale the first tile's sum.
            bias[tokens..tokens + 256].fill(f32::NEG_INFINITY);
            bias[2 * tokens + 256] = 6.;
        }
        compare(op, data(len, 0), vec![data(kv, 1), data(kv, 2), bias], len)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn aligned_normalization_keeps_rows_and_batches_separate() -> Result<()> {
    let epsilon = 1e-5;
    for (batch, rows, width) in [(1, 3, 128), (3, 5, 384), (2, 7, 768), (1, 9, 1024)] {
        let len = batch * rows * width;
        let mut input = data(len, 0);
        input[..width].fill(0.125);
        compare(
            Op::RmsNorm { width, epsilon },
            input.clone(),
            vec![data(width, 1)],
            len,
        )?;
        compare(
            Op::LayerNorm { width, epsilon },
            input,
            vec![data(width, 1), data(width, 2)],
            len,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn rotary_positions_clamp_and_prefix_sums_restart() -> Result<()> {
    let (heads, width, positions) = (3, 34, 7);
    let ids = vec![-4., 5., 0., 1., 6., 23., 2.];
    let len = ids.len() * heads * width;
    let table = positions * width / 2;
    compare(
        Op::RotaryEmbedding {
            heads,
            width,
            positions,
        },
        data(len, 0),
        vec![ids, data(table, 1), data(table, 2)],
        len,
    )?;
    for (width, inner) in [(131, 1), (17, 7)] {
        let len = 41 * width * inner;
        compare(Op::CumSum { width, inner }, data(len, 0), vec![], len)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn padded_frames_and_windowed_spectra_keep_batches_separate() -> Result<()> {
    let (signal, frames, len, hop, left) = (29, 13, 11, 5, 14);
    compare(
        Op::Frames {
            signal,
            frames,
            len,
            hop,
            left,
        },
        data(3 * signal, 0),
        vec![],
        3 * frames * len,
    )?;
    for (signal, frames, len, hop, window) in [
        (2, 1, 2, 0, false),
        (13, 1, 32, 0, true),
        (93, 5, 64, 7, false),
        (1201, 3, 1024, 87, true),
    ] {
        let weights = if window { vec![data(len, 1)] } else { vec![] };
        compare(
            Op::Fourier {
                signal,
                frames,
                len,
                hop,
                window,
            },
            data(2 * signal, 0),
            weights,
            2 * frames * (len + 2),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn max_projection_excludes_padded_rows_from_negative_maxima() -> Result<()> {
    for (rows, k, n) in [(69, 13, 79), (57, 80, 260), (32, 16, 128), (64, 32, 132)] {
        let mut input = data(3 * rows * k, 0);
        for value in &mut input {
            *value = value.abs() + 0.125;
        }
        let mut weights = data(k * n, 1);
        for row in weights.chunks_exact_mut(n) {
            row[n - 1] = -0.5;
        }
        compare(
            Op::MaxProjection { rows, k, n },
            input,
            vec![weights],
            3 * n,
        )?;
    }
    Ok(())
}
