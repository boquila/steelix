//! Stride-two 4×4 depthwise transpose. Each output pixel sees at most
//! four inputs. Pack coefficients by tap to load adjacent channels together.
use super::*;

// Delay an unobserved upsample to the channel join. Only the smaller
// source stays live across intervening steps. Slot reuse runs afterwards.
pub(in crate::cpu) fn fuse(p: &mut Plan, kernels: &mut Vec<Kernel>) {
    if !p
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::DepthTranspose { .. }))
    {
        return;
    }
    let uses = p.uses();
    let producer = p.producers();
    let mut drop = vec![false; p.steps.len()];
    for i in 1..p.steps.len() {
        let (a, b) = (&p.steps[i - 1], &p.steps[i]);
        let Op::Copy {
            rows,
            width: c,
            from: 0,
            to: 0,
            src_pitch,
            dst_pitch,
        } = a.op
        else {
            continue;
        };
        let [skip] = a.src[..] else {
            continue;
        };
        let [up] = b.src[..] else {
            continue;
        };
        if a.dst != b.dst
            || a.len != b.len
            || uses[up] != 1
            || c == 0
            || !c.is_multiple_of(16)
            || src_pitch != c
            || c.checked_mul(2) != Some(dst_pitch)
            || rows.checked_mul(dst_pitch) != Some(b.len)
            || p.slots[skip].size != b.len / 2
            || p.slots[up].size != b.len / 2
            || !matches!(kernels[i - 1], Kernel::Generic)
            || !matches!(kernels[i], Kernel::Generic)
            || !matches!(
                b.op,
                Op::Copy { rows: r, width, from: 0, to, src_pitch: s, dst_pitch: d }
                    if (r, width, to, s, d) == (rows, c, c, c, dst_pitch)
            )
        {
            continue;
        }
        let Some(j) = producer[up] else {
            continue;
        };
        let transpose = &p.steps[j];
        let Op::DepthTranspose {
            input: [batch, h, w, n],
            output,
        } = transpose.op
        else {
            continue;
        };
        let [x, weight] = transpose.src[..] else {
            continue;
        };
        if j >= i - 1
            || !matches!(kernels[j], Kernel::Generic)
            || n != c
            || h.checked_mul(2) != Some(output[1])
            || w.checked_mul(2) != Some(output[2])
            || output[0] != batch
            || output[3] != c
            || batch
                .checked_mul(output[1])
                .and_then(|r| r.checked_mul(output[2]))
                != Some(rows)
            || transpose.len != b.len / 2
            || uses[weight] != 1
            || p.slots[weight]
                .initial
                .as_ref()
                .is_none_or(|v| c.checked_mul(16) != Some(v.len()))
            || producer[x].is_some_and(|k| k >= j)
            || producer[skip].is_some_and(|k| k >= i - 1)
        {
            continue;
        }
        let mut fused = transpose.clone();
        fused.src.push(skip);
        fused.dst = b.dst;
        fused.len = b.len;
        p.steps[i] = fused;
        kernels[i] = Kernel::Joined;
        drop[j] = true;
        drop[i - 1] = true;
    }
    let mut skip = drop.iter();
    p.steps.retain(|_| !*skip.next().unwrap());
    let mut skip = drop.into_iter();
    kernels.retain(|_| !skip.next().unwrap());
}

pub(in crate::cpu) fn pack(weights: &mut Vec<f32>) {
    let channels = weights.len() / 16;
    let mut packed = vec![0.; weights.len()];
    for (j, filter) in weights.as_chunks::<16>().0.iter().enumerate() {
        for (tap, &v) in filter.iter().enumerate() {
            packed[tap * channels + j] = v;
        }
    }
    *weights = packed;
}

vectorized! {
    pub(in crate::cpu) fn run<const JOIN: bool>(
        dims: [usize; 4],
        x: &[f32],
        weights: &[f32],
        skip: &[f32],
        dst: &mut [f32],
    ) {
        let [_, h, w, c] = dims;
        let n = dims
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .unwrap();
        assert!(n > 0 && c.is_multiple_of(16) && x.len() >= n);
        assert_eq!(n.checked_mul(if JOIN { 8 } else { 4 }), Some(dst.len()));
        let pitch = if JOIN { 2 * c } else { c };
        assert!(!JOIN || skip.len() >= dst.len() / 2);
        assert_eq!(c.checked_mul(16), Some(weights.len()));

        dst.par_chunks_exact_mut(2 * w * pitch)
            .enumerate()
            .for_each(|(i, row)| {
                let y = i % (2 * h);
                let image = &x[i / (2 * h) * h * w * c..][..h * w * c];
                for (u, out) in row.chunks_exact_mut(pitch).enumerate() {
                    let mut taps = [(image.as_ptr(), weights.as_ptr()); 4];
                    let mut count = 0;
                    for r in ((y + 1) % 2..4).step_by(2) {
                        let a = (y + 1).wrapping_sub(r) / 2;
                        if a >= h {
                            continue;
                        }
                        for q in ((u + 1) % 2..4).step_by(2) {
                            let b = (u + 1).wrapping_sub(q) / 2;
                            if b < w {
                                taps[count] = (
                                    image[(a * w + b) * c..].as_ptr(),
                                    weights[(4 * r + q) * c..].as_ptr(),
                                );
                                count += 1;
                            }
                        }
                    }
                    // SAFETY: every in-bounds pixel and tap contains c channels.
                    // For JOIN, skip spans every output pixel at half the pitch.
                    // Full vectors fit, and the output row belongs to this worker.
                    unsafe {
                        for j in (0..c).step_by(16) {
                            let mut sum = v::zero();
                            for &(pixel, filter) in &taps[..count] {
                                let a = v::load(pixel.add(j));
                                let b = v::load(filter.add(j));
                                // Keep the scalar path's two rounding steps.
                                sum = v::add(sum, v::mul(a, b));
                            }
                            if JOIN {
                                let s = skip.as_ptr().add((i * 2 * w + u) * c + j);
                                v::store(out.as_mut_ptr().add(j), v::load(s));
                            }
                            v::store(out.as_mut_ptr().add(pitch - c + j), sum);
                        }
                    }
                }
            });
    }
}

#[test]
fn packed_transpose_keeps_edges_and_batches_separate() {
    if !v::enabled() {
        return;
    }
    for input in [[1, 1, 1, 16], [2, 3, 4, 32], [3, 4, 3, 48], [2, 1, 5, 64]] {
        let [b, h, w, c] = input;
        let output = [b, 2 * h, 2 * w, c];
        let values = |n, offset| {
            (0..n)
                .map(|i| ((i * offset) % 137usize) as f32 * 0.031 - 1.)
                .collect::<Vec<_>>()
        };
        let x = values(b * h * w * c, 43);
        let mut weights = values(16 * c, 19);
        let mut expected = vec![f32::NAN; 4 * x.len()];
        execute(
            &Op::DepthTranspose { input, output },
            |i| if i == 0 { &x } else { &weights },
            &mut expected,
        );
        pack(&mut weights);
        let mut actual = vec![f32::NAN; expected.len()];
        // SAFETY: feature detected above.
        unsafe {
            run::<false>(input, &x, &weights, &[], &mut actual);
        }
        for (a, e) in actual.into_iter().zip(expected) {
            assert_eq!(a.to_bits(), e.to_bits());
        }
    }
}

#[test]
fn depth_join_skips_observed_results_and_misaligned_spans() {
    let c = 32;
    let input = [2, 3, 5, c];
    let output = [2, 6, 10, c];
    let rows = 2 * 6 * 10;
    let len = rows * c;
    let slot = |size| Slot {
        size,
        initial: None,
    };
    let copy = |src, to| Step {
        op: Op::Copy {
            rows,
            width: c,
            from: 0,
            to,
            src_pitch: c,
            dst_pitch: 2 * c,
        },
        src: vec![src],
        dst: 5,
        len: 2 * len,
    };
    let p = Plan {
        input: 0,
        input_shape: input.to_vec(),
        slots: vec![
            slot(len / 4),
            Slot {
                size: 16 * c,
                initial: Some(vec![0.; 16 * c]),
            },
            slot(len),
            Slot {
                size: len,
                initial: Some(vec![0.; len]),
            },
            slot(len),
            slot(2 * len),
        ],
        steps: vec![
            Step {
                op: Op::DepthTranspose { input, output },
                src: vec![0, 1],
                dst: 2,
                len,
            },
            Step {
                op: Op::Unary(Activation::Relu),
                src: vec![3],
                dst: 4,
                len,
            },
            copy(4, 0),
            copy(2, c),
        ],
        outputs: vec![5],
        output_shapes: vec![vec![rows, 2 * c]],
    };
    let fuse_plan = |mut p: Plan| {
        let mut kernels = vec![Kernel::Generic; p.steps.len()];
        fuse(&mut p, &mut kernels);
        assert_eq!(p.steps.len(), kernels.len());
        (p, kernels)
    };
    let (mut joined, kernels) = fuse_plan(p.clone());
    assert!(matches!(
        kernels.as_slice(),
        [Kernel::Generic, Kernel::Joined]
    ));
    assert_eq!(joined.steps[1].src, [0, 1, 4]);
    assert_eq!(joined.steps[1].dst, 5);
    joined.reuse();
    assert!(!joined.steps[1].src.contains(&joined.steps[1].dst));
    for id in [1, 2] {
        let mut visible = p.clone();
        visible.outputs.push(id);
        assert_eq!(fuse_plan(visible).0.steps.len(), 4);
    }
    let mut invalid = p.clone();
    if let Op::Copy { to, .. } = &mut invalid.steps[3].op {
        *to -= 1;
    }
    assert_eq!(fuse_plan(invalid).0.steps.len(), 4);
    let mut shared = p.clone();
    shared.steps.push(Step {
        op: Op::Unary(Activation::Relu),
        src: vec![1],
        dst: shared.slots.len(),
        len: 16 * c,
    });
    shared.slots.push(slot(16 * c));
    assert_eq!(fuse_plan(shared).0.steps.len(), 5);
    let mut dynamic = p;
    dynamic.slots[1].initial = None;
    assert_eq!(fuse_plan(dynamic).0.steps.len(), 4);
}

#[test]
fn depth_join_matches_scalar_at_all_edges_and_batches() {
    if !v::enabled() {
        return;
    }
    for input in [
        [1, 1, 1, 16],
        [2, 1, 7, 48],
        [4, 9, 1, 32],
        [8, 3, 5, 32],
        [1, 8, 2, 64],
        [2, 3, 4, 256],
    ] {
        let [b, h, w, c] = input;
        let output = [b, h * 2, w * 2, c];
        let n = b * h * w * c;
        let data = |len, seed: usize| {
            (0..len)
                .map(|i| ((i * seed + i / 17) % 127) as f32 * 0.013 - 0.8)
                .collect::<Vec<_>>()
        };
        let x = data(n, 7);
        let mut weights = data(c * 16, 11);
        let mut skip = data(n * 4, 17);
        skip[n * 4 - 1] = -0.;
        let mut scalar = vec![f32::NAN; n * 4];
        execute(
            &Op::DepthTranspose { input, output },
            |i| if i == 0 { &x } else { &weights },
            &mut scalar,
        );
        pack(&mut weights);
        let mut out = vec![f32::NAN; 8 * n + 2];
        // SAFETY: feature detected above, dimensions and buffers agree.
        unsafe {
            run::<true>(input, &x, &weights, &skip, &mut out[1..=8 * n]);
        }
        assert!(out[0].is_nan() && out[8 * n + 1].is_nan());
        for (i, pixel) in out[1..=8 * n].chunks_exact(2 * c).enumerate() {
            for j in 0..c {
                assert_eq!(pixel[j].to_bits(), skip[i * c + j].to_bits());
                assert_eq!(pixel[c + j].to_bits(), scalar[i * c + j].to_bits());
            }
        }
    }
}
