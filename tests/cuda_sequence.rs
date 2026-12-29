//! Exercise CUDA sequence, layout and audio kernels on independent shapes.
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

fn single_step(op: Op, input_len: usize, constants: Vec<Vec<f32>>, len: usize) -> Plan {
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let mut slots = vec![empty(input_len)];
    slots.extend(constants.into_iter().map(|values| Slot {
        size: values.len(),
        initial: Some(values),
    }));
    let dst = slots.len();
    slots.push(empty(len));
    Plan {
        slots,
        input: 0,
        input_shape: vec![input_len],
        outputs: vec![dst],
        output_shapes: vec![vec![len]],
        steps: vec![Step {
            op,
            src: (0..dst).collect(),
            dst,
            len,
        }],
    }
}

fn compare(op: Op, mut input: Vec<f32>, constants: Vec<Vec<f32>>, len: usize) -> Result<()> {
    let plan = single_step(op, input.len(), constants, len);
    let mut cpu = Cpu { threads: 1 }.compile(&plan)?;
    let mut cuda = Cuda.compile(&plan)?;
    for _ in 0..2 {
        let mut reference = [Tensor::from_array(([len], vec![f32::NAN; len]))?];
        let mut actual = [Tensor::from_array(([len], vec![f32::NAN; len]))?];
        cpu.run(&input, &mut reference)?;
        let actual = cuda.run_borrowed(&input, &mut actual)?;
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
fn vector_copies_preserve_bits_and_neighboring_columns() -> Result<()> {
    let (rows, src_pitch, dst_pitch) = (53, 32, 28);
    let len = rows * dst_pitch;
    let copy = |from, to, width| Op::Copy {
        rows,
        width,
        from,
        to,
        src_pitch,
        dst_pitch,
    };
    // Fill each border first. The middle copy crosses a block boundary.
    let mut plan = single_step(copy(24, 0, 4), rows * src_pitch, vec![], len);
    for op in [copy(28, 24, 4), copy(4, 4, 20)] {
        plan.steps.push(Step {
            op,
            src: vec![0],
            dst: 1,
            len,
        });
    }
    let mut cuda = Cuda.compile(&plan)?;
    let mut input = data(rows * src_pitch, 7);
    input[4] = -0.;
    input[rows * src_pitch - 9] = f32::from_bits(0x7fc0_1234);
    let mut out = [Tensor::from_array(([len], vec![0.; len]))?];
    cuda.run(&input, &mut out)?;
    let expected = input
        .chunks_exact(src_pitch)
        .flat_map(|x| x[24..28].iter().chain(&x[4..24]).chain(&x[28..]));
    for (x, y) in out[0].as_slice().iter().zip(expected) {
        assert_eq!(x.to_bits(), y.to_bits());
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
        (2, 68, 8, 2, 256),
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
fn repeated_attention_tiles_check_queries_and_masks_on_every_replay() -> Result<()> {
    let (batch, tokens, heads, width) = (2, 128, 4, 256);
    let op = Op::MultiHeadAttention {
        batch,
        tokens,
        heads,
        kv_heads: 1,
        width,
        scale: 1.,
    };
    let len = batch * tokens * heads * width;
    let mut keys = vec![0.; batch * tokens * width];
    let mut values = vec![0.; keys.len()];
    // Only the final key contributes. Equal scores average its value over
    // 128 tokens. A large last query component selects it with weight one.
    for b in 0..batch {
        let end = (b + 1) * tokens * width;
        keys[end - 1] = 1.;
        values[end - width..end].fill(((b + 1) * tokens) as f32);
    }
    let mut bias = vec![0.; batch * heads * tokens * tokens];
    let row = |b: usize, t: usize, h: usize| (b * tokens + t) * heads + h;
    let (b, t, h) = (1, 87, 2);
    bias[((b * heads + h) * tokens + t) * tokens + tokens - 1] = f32::NEG_INFINITY;
    let plan = single_step(op, len, vec![keys, values, bias], len);
    let mut cuda = Cuda.compile(&plan)?;
    let mut queries = vec![0.; len];
    let mut out = [Tensor::from_array(([len], vec![f32::NAN; len]))?];
    let mut expected = vec![1.; len / width];
    expected[tokens * heads..].fill(2.);
    expected[row(b, t, h)] = 0.;
    for changed in [None, Some(row(0, 127, 3)), Some(row(1, 47, 1)), None] {
        queries.fill(0.);
        let mut answers = expected.clone();
        if let Some(i) = changed {
            queries[(i + 1) * width - 1] = 128.;
            answers[i] *= tokens as f32;
        }
        cuda.run(&queries, &mut out)?;
        for (i, result) in out[0].as_slice().chunks_exact(width).enumerate() {
            assert!(
                result.iter().all(|&x| x == answers[i]),
                "row {i}, changed {changed:?}"
            );
        }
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
fn max_projection_keeps_negative_maxima_separate_across_batches() -> Result<()> {
    for (batch, rows, k, n) in [
        (3, 69, 13, 79),
        (3, 57, 80, 260),
        (3, 32, 16, 128),
        (3, 64, 32, 132),
        (2, 64, 128, 2052),
        (4, 64, 136, 2172),
    ] {
        let mut input = data(batch * rows * k, 0);
        // Distinct ranges catch swapped or shared maxima in both replay orders.
        for (i, value) in input.iter_mut().enumerate() {
            *value = value.abs() + 0.25 * (1 + i / (rows * k)) as f32;
        }
        let mut weights = data(k * n, 1);
        for row in weights.chunks_exact_mut(n) {
            row[n - 1] = -0.5;
        }
        compare(
            Op::MaxProjection { rows, k, n },
            input,
            vec![weights],
            batch * n,
        )?;
    }
    Ok(())
}
