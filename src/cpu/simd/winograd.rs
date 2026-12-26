//! Winograd F(2×2, 3×3) for dense, unit-stride convolutions. Each 4×4
//! input tile produces four output pixels with 16 products per channel.
//! The transformed filters live with the session. Limit the transformed
//! input to one reusable scratch buffer shared by all eligible layers.
use super::*;
const PACK: usize = 8;
const PASS: usize = 64;
pub(in crate::cpu) fn eligible(c: Conv) -> bool {
    let [b, h, w, ic] = c.input;
    let [_, oh, ow, oc] = c.output;
    b > 0
        && c.output[0] == b
        && b.checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .is_some_and(|n| n <= (1 << 28) / ic.max(oc).max(1))
        && c.kernel == [3, 3]
        && c.stride == [1, 1]
        && c.groups == 1
        && h >= 7
        && w >= 7
        && ic.is_multiple_of(16)
        && oc.is_multiple_of(32)
        && (48..=2048).contains(&ic)
        && (64..=4096).contains(&oc)
        && (oh, ow) == (h, w)
        && c.pad == [1, 1]
}
// With just two output panels, one group per worker is enough to keep
// the transform local. Wider outputs benefit from more weight reuse.
#[inline]
fn local_task(c: Conv, groups: usize, workers: usize) -> Option<usize> {
    let min_groups = 1 + usize::from(c.output[3] > 64);
    (groups >= workers * min_groups && c.input[3] * c.output[3] <= 16384)
        .then(|| (groups.min(PASS) / workers).min(2 * min_groups))
}
pub(in crate::cpu) fn size(c: Conv, threads: usize) -> usize {
    let [b, h, w, ic] = c.input;
    let groups = (b * h.div_ceil(2) * w.div_ceil(2)).div_ceil(PACK);
    let workers = threads.min(PASS);
    let blocks = local_task(c, groups, workers).map_or(groups.min(PASS), |task| task * workers);
    blocks * PACK * 16 * ic
}
// G g Gᵀ, packed in panels of 32 consecutive output channels.
pub(in crate::cpu) fn pack(c: Conv, w: &[f32]) -> Option<Vec<f32>> {
    let ic = c.input[3];
    let oc = c.output[3];
    if !v::enabled() {
        return None;
    }
    assert!(eligible(c));
    assert_eq!(w.len(), 9 * ic * oc);
    let mut result = vec![0.; 16 * ic * oc];
    result
        .par_chunks_exact_mut(ic * 16 * 32)
        .enumerate()
        .try_for_each(|(panel, dst)| {
            // SAFETY: pack checked the required CPU features. The worker
            // owns this 32-channel panel and reads only complete blocks.
            unsafe { transform_panel(ic, oc, panel, w, dst) };
            // Reserve room for products and the inverse transform. Larger
            // coefficients, including infinities and NaNs, use direct convolution.
            (magnitude_bits(dst) <= 2.0f32.powi(30).to_bits()).then_some(())
        })?;
    Some(result)
}

// Transform sixteen filters together at load time. Retain the scalar
// addition order and power-of-two scales in both dimensions.
vectorized! {
    fn transform_panel(ic: usize, oc: usize, panel: usize, w: &[f32], dst: &mut [f32]) {
        let transform = |[a, b, c]: [Block; 3]| {
            let outer = v::add(a, c);
            [
                a,
                v::mul(v::add(outer, b), v::splat(0.5)),
                v::mul(v::sub(outer, b), v::splat(0.5)),
                c,
            ]
        };
        let filters = w.as_chunks::<16>().0;
        let output = dst.as_chunks_mut::<16>().0;
        for i in 0..ic {
            for half in 0..2 {
                let rows: [[_; 4]; 3] = std::array::from_fn(|r| {
                    transform(std::array::from_fn(|s| {
                        let j = ((r * 3 + s) * ic + i) * (oc / 16) + panel * 2 + half;
                        // SAFETY: each indexed block contains exactly 16 floats.
                        unsafe { v::load(filters[j].as_ptr()) }
                    }))
                });
                for x in 0..4 {
                    let col = transform([rows[0][x], rows[1][x], rows[2][x]]);
                    for (y, value) in col.into_iter().enumerate() {
                        let block = &mut output[((y * 4 + x) * ic + i) * 2 + half];
                        // SAFETY: each indexed block contains exactly 16 floats.
                        unsafe { v::store(block.as_mut_ptr(), v::mul(value, v::splat(4.))) };
                    }
                }
            }
        }
    }
}

vectorized! {
    unsafe fn prepare(c: Conv, x: &[f32], first: usize, tiles: usize, dst: &mut [f32], scale: f32) {
        let [_, h, w, ic] = c.input;
        let row = w.div_ceil(2);
        let batch = h.div_ceil(2) * row;
        let z = v::zero();
        for p in 0..PACK {
            let t = (first + p).min(tiles - 1);
            let b = t / batch;
            let y = t % batch / row * 2;
            let a = t % row * 2;
            for i in (0..ic).step_by(16) {
                // SAFETY: this tile starts inside its sample. Out-of-bounds
                // pixels stay zero and every channel group holds 16 values.
                unsafe {
                    // Bᵀ d B, with one SIMD lane per input channel.
                    let mut patch = [[z; 4]; 4];
                    for (v, line) in patch.iter_mut().enumerate() {
                        let r = (y + v).wrapping_sub(1);
                        if r >= h {
                            continue;
                        }
                        for (u, value) in line.iter_mut().enumerate() {
                            let j = (a + u).wrapping_sub(1);
                            if j < w {
                                // A transformed value sums up to four input pixels.
                                // Leave exponent headroom even near f32::MAX.
                                let pixel = v::load(x.as_ptr().add(((b * h + r) * w + j) * ic + i));
                                *value = v::mul(pixel, v::splat(0.25 / scale));
                            }
                        }
                        let [s, t, u, q] = *line;
                        *line = [v::sub(s, u), v::add(t, u), v::sub(u, t), v::sub(t, q)];
                    }
                    for u in 0..4 {
                        let [s, t, v, q] = patch.map(|xs| xs[u]);
                        let col = [v::sub(s, v), v::add(t, v), v::sub(v, t), v::sub(t, q)];
                        for (j, value) in col.into_iter().enumerate() {
                            v::store(
                                dst.as_mut_ptr().add(((j * 4 + u) * PACK + p) * ic + i),
                                value,
                            );
                        }
                    }
                }
            }
        }
    }
}
vectorized! {
    unsafe fn gemm<const GROUPS: usize>(
        c: Conv,
        x: &[f32],
        w: &[f32],
        params: (&[f32], Option<&[f32]>, f32),
        out: *mut f32,
        range: std::ops::Range<usize>,
        j: usize,
    ) {
        let (first, tiles) = (range.start, range.end);
        let [_, h, width, ic] = c.input;
        let oc = c.output[3];
        let row = width.div_ceil(2);
        let batch = h.div_ceil(2) * row;
        let z = v::zero();
        // SAFETY: one input block holds 16 × PACK × ic values. Each panel
        // of weights holds 16 × ic × 32 floats. The final row and column
        // are clipped before accessing the residual or writing the output.
        unsafe {
            let mut blocks = [[[[z; 2]; PACK]; 16]; GROUPS];
            for t in 0..16 {
                let wp = w.as_ptr().add((j * 16 + t * 32) * ic);
                for start in (0..ic).step_by(128) {
                    for (g, m) in blocks.iter_mut().enumerate() {
                        let xp = x.as_ptr().add((g * 16 + t) * PACK * ic);
                        if v::NARROW {
                            // Keep four tiles of sixteen channels in registers at once.
                            let depth = (ic - start).min(128);
                            for first in (0..PACK).step_by(4) {
                                let input =
                                    std::array::from_fn(|r| xp.add((first + r) * ic + start));
                                for half in 0..2 {
                                    let mut sums: [_; 4] =
                                        std::array::from_fn(|r| m[t][first + r][half]);
                                    column(&mut sums, input, depth, |k| {
                                        v::load(wp.add((start + k) * 32 + half * 16))
                                    });
                                    for (r, sum) in sums.into_iter().enumerate() {
                                        m[t][first + r][half] = sum;
                                    }
                                }
                            }
                            continue;
                        }
                        let mut acc = m[t];
                        for k in start..(start + 128).min(ic) {
                            let wa = v::load(wp.add(k * 32));
                            let wb = v::load(wp.add(k * 32 + 16));
                            for (p, part) in acc.iter_mut().enumerate() {
                                let b = v::splat(*xp.add(ic * p + k));
                                part[0] = v::fmadd(b, wa, part[0]);
                                part[1] = v::fmadd(b, wb, part[1]);
                            }
                        }
                        m[t] = acc;
                    }
                }
            }
            for (g, m) in blocks.iter().enumerate() {
                let first = first + g * PACK;
                // Aᵀ m A followed by bias, optional residual, then activation.
                for p in 0..PACK.min(tiles - first) {
                    let t = first + p;
                    let b = t / batch;
                    let y = t % batch / row * 2;
                    let a = t % row * 2;
                    for v in 0..2 {
                        let mut q = [[z; 2]; 4];
                        for k in 0..4 {
                            let a0 = m[4 * k][p][v];
                            let a1 = m[4 * k + 1][p][v];
                            let a2 = m[4 * k + 2][p][v];
                            let a3 = m[4 * k + 3][p][v];
                            q[k] = [v::add(a0, v::add(a1, a2)), v::sub(v::sub(a1, a2), a3)];
                        }
                        let bias = v::load(params.0.as_ptr().add(j + 16 * v));
                        for u in 0..2 {
                            if a + u >= width {
                                continue;
                            }
                            let r = [
                                v::add(q[0][u], v::add(q[1][u], q[2][u])),
                                v::sub(v::sub(q[1][u], q[2][u]), q[3][u]),
                            ];
                            for (d, result) in r.into_iter().enumerate() {
                                if y + d >= h {
                                    continue;
                                }
                                let off = (((b * h + y + d) * width + a + u) * oc) + j + 16 * v;
                                let mut val = v::fmadd(result, v::splat(params.2), bias);
                                if let Some(res) = params.1 {
                                    val = v::add(val, v::load(res.as_ptr().add(off)));
                                }
                                v::store(out.add(off), finish(val, c.activation));
                            }
                        }
                    }
                }
            }
        }
    }
}
pub(in crate::cpu) unsafe fn run(
    c: Conv,
    x: &[f32],
    w: &[f32],
    params: (&[f32], Option<&[f32]>),
    dst: &mut [f32],
    scratch: &mut [f32],
) {
    assert!(eligible(c));
    let [b, h, width, ic] = c.input;
    let oc = c.output[3];
    let tiles = b * width.div_ceil(2) * h.div_ceil(2);
    let out = Output(dst.as_mut_ptr());
    let panels = oc / 32;
    let block = PACK * 16 * ic;
    assert!(
        x.len() >= b * h * width * ic
            && w.len() == 16 * ic * oc
            && params.0.len() >= oc
            && params.1.is_none_or(|v| v.len() >= dst.len())
            && dst.len() == b * h * width * oc
    );
    // At most 2048 channels and nine transformed products contribute to
    // one output. Keep inputs below 2^80 and packed weights at most 2^30,
    // leaving headroom for the sum even when a finite pixel is near MAX.
    // Undo the exact power-of-two scale at the bias addition.
    let scale = if magnitude_bits(&x[..b * h * width * ic]) >= 2.0f32.powi(80).to_bits() {
        // An extreme pixel must not cause another image's small values
        // to underflow. Only the exceptional case needs independent scales.
        if b > 1 {
            let mut image = c;
            image.input[0] = 1;
            image.output[0] = 1;
            let pixels = h * width;
            let inputs = x.chunks_exact(pixels * ic);
            let outputs = dst.chunks_exact_mut(pixels * oc);
            for (i, (input, output)) in inputs.zip(outputs).enumerate() {
                let skip = params.1.map(|s| &s[i * pixels * oc..][..pixels * oc]);
                // SAFETY: disjoint full images use the same packed filter.
                // Each call finishes before the scratch buffer is reused.
                unsafe { run(image, input, w, (params.0, skip), output, scratch) };
            }
            return;
        }
        2.0f32.powi(48)
    } else {
        1.
    };
    let params = (params.0, params.1, scale);
    let groups = tiles.div_ceil(PACK);
    let workers = rayon::current_num_threads().min(PASS);
    if let Some(task) = local_task(c, groups, workers) {
        let chunk = groups.div_ceil(workers);
        // Keep each group's transform and all its output channels on
        // one worker while the transformed input is still in private cache.
        scratch[..workers * task * block]
            .par_chunks_exact_mut(task * block)
            .enumerate()
            .for_each(|(worker, d)| {
                let end = ((worker + 1) * chunk).min(groups);
                for start in (worker * chunk..end).step_by(task) {
                    let count = task.min(end - start);
                    // SAFETY: workers own disjoint contiguous tile ranges.
                    // Tail tiles use the same clipping as the split schedule.
                    unsafe {
                        for i in 0..count {
                            prepare(
                                c,
                                x,
                                (start + i) * PACK,
                                tiles,
                                &mut d[i * block..(i + 1) * block],
                                scale,
                            );
                        }
                        for p in 0..panels {
                            for i in 0..count {
                                gemm::<1>(
                                    c,
                                    &d[i * block..],
                                    w,
                                    params,
                                    out.ptr(),
                                    (start + i) * PACK..tiles,
                                    p * 32,
                                );
                            }
                        }
                    }
                }
            });
        return;
    }
    // A single image may inherit the smaller per-worker scratch allocation
    // of a batched schedule when handling extreme values.
    let pass = PASS.min(scratch.len() / block);
    for base in (0..tiles).step_by(pass * PACK) {
        let groups = (tiles - base).div_ceil(PACK).min(pass);
        let work = &mut scratch[..groups * block];
        // SAFETY: selected only after SIMD detection. Input lengths
        // were checked above, and each transform owns a complete block.
        work.par_chunks_exact_mut(block)
            .enumerate()
            .for_each(|(group, d)| unsafe { prepare(c, x, base + group * PACK, tiles, d, scale) });
        const MANY: usize = 4;
        let span = if ic >= 256
            && groups >= MANY
            && panels * groups.div_ceil(MANY) >= rayon::current_num_threads()
        {
            MANY
        } else {
            1
        };
        let chunks = groups.div_ceil(span);
        (0..chunks * panels).into_par_iter().for_each(|job| {
            let p = job / chunks;
            let g = job % chunks * span;
            unsafe {
                if span == MANY && g + MANY <= groups {
                    gemm::<MANY>(
                        c,
                        &work[g * block..],
                        w,
                        params,
                        out.ptr(),
                        base + g * PACK..tiles,
                        p * 32,
                    );
                } else {
                    for i in g..(g + span).min(groups) {
                        gemm::<1>(
                            c,
                            &work[i * block..],
                            w,
                            params,
                            out.ptr(),
                            base + i * PACK..tiles,
                            p * 32,
                        );
                    }
                }
            }
        });
    }
}

#[test]
fn batched_tail_tiles_use_their_own_input_and_weight_strips() {
    if !v::enabled() {
        return;
    }
    // Two 5x5 tile grids yield seven packs, the last containing two tiles.
    // At 48 channels, cover both the two-pack cap and one pack per worker.
    // At 272 channels a four-pack product is followed by three individual
    // packs, and the last reduction strip contains just 16 channels.
    for (ic, workers, blocks) in [(48, 2, 4), (48, 3, 6), (48, 5, 5), (272, 3, 7)] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let c = Conv {
            input: [2, 9, 9, ic],
            output: [2, 9, 9, 64],
            kernel: [3, 3],
            stride: [1, 1],
            pad: [1, 1],
            groups: 1,
            activation: Activation::Identity,
        };
        let x: Vec<_> = (0..162 * ic).map(|i| (i % 37) as f32 - 18.).collect();
        let mut w = vec![0.; 9 * ic * 64];
        for j in 0..64 {
            // Tap both ends of the reduction and distinguish the two panels.
            w[(4 * ic + j % 32) * 64 + j] = 2.;
            w[(5 * ic - 1) * 64 + j] = if j < 32 { 1. } else { -1. };
        }
        let weights = pack(c, &w).unwrap();
        let mut dst = vec![f32::NAN; 162 * 64];
        let mut scratch = vec![f32::NAN; size(c, pool.current_num_threads())];
        assert_eq!(scratch.len(), blocks * PACK * 16 * ic);
        pool.install(|| {
            // SAFETY: SIMD was detected and all buffers match the convolution.
            unsafe { run(c, &x, &weights, (&[0.; 64], None), &mut dst, &mut scratch) };
        });
        for (row, pixel) in dst.as_chunks::<64>().0.iter().zip(x.chunks_exact(ic)) {
            for (j, &actual) in row.iter().enumerate() {
                let last = pixel[ic - 1];
                assert_eq!(
                    actual,
                    2. * pixel[j % 32] + if j < 32 { last } else { -last }
                );
            }
        }
    }
}

#[test]
fn odd_edges_and_residuals_match_direct_convolution() {
    if !v::enabled() {
        return;
    }
    let c = Conv {
        input: [2, 9, 11, 48],
        output: [2, 9, 11, 64],
        kernel: [3, 3],
        stride: [1, 1],
        pad: [1, 1],
        groups: 1,
        activation: Activation::Identity,
    };
    let values = |n: usize| {
        (0..n)
            .map(|i| (i % 31) as f32 / 64. - 0.25)
            .collect::<Vec<_>>()
    };
    let x = values(c.input.iter().product());
    let w = values(9 * 48 * 64);
    let b = values(64);
    let mut expected = vec![0.; c.output.iter().product()];
    let residual = values(expected.len());
    super::super::conv(c, &x, &w, &b, &mut expected);
    let mut actual = vec![0.; expected.len()];
    let mut scratch = vec![0.; size(c, rayon::current_num_threads())];
    let weights = pack(c, &w).unwrap();
    // SAFETY: the CPU check above enables the SIMD kernels.
    unsafe {
        run(
            Conv {
                activation: Activation::Relu,
                ..c
            },
            &x,
            &weights,
            (&b, Some(&residual)),
            &mut actual,
            &mut scratch,
        );
    }
    for ((a, b), r) in actual.iter().zip(expected).zip(residual) {
        assert_eq!(*a, (b + r).max(0.));
    }
}

#[test]
fn finite_pixels_do_not_overflow_the_input_transform() {
    if !v::enabled() {
        return;
    }
    let c = Conv {
        input: [1, 7, 7, 48],
        output: [1, 7, 7, 64],
        kernel: [3, 3],
        stride: [1, 1],
        pad: [1, 1],
        groups: 1,
        activation: Activation::Identity,
    };
    let w = pack(c, &vec![0.; 9 * 48 * 64]).unwrap();
    let x = vec![f32::MAX; 7 * 7 * 48];
    let mut dst = vec![0.; 7 * 7 * 64];
    let mut scratch = vec![0.; size(c, rayon::current_num_threads())];
    // SAFETY: all buffers have the expected lengths and SIMD is available.
    unsafe {
        run(c, &x, &w, (&[3.; 64], None), &mut dst, &mut scratch);
    }
    assert!(dst.iter().all(|&v| v == 3.));

    // The corner tap is finite even though the transformed product alone
    // would exceed f32::MAX before the inverse transform cancels terms.
    let w = pack(c, &vec![1.; 9 * 48 * 64]).unwrap();
    let mut x = vec![0.; 7 * 7 * 48];
    x[0] = 2e38;
    // SAFETY: the same shape, scratch size and feature checks apply.
    unsafe { run(c, &x, &w, (&[0.; 64], None), &mut dst, &mut scratch) };
    assert!((dst[0] / x[0] - 1.).abs() < 1e-6);
    assert!(pack(c, &vec![1e30; 9 * 48 * 64]).is_none());
}

#[test]
fn extreme_image_preserves_other_images_and_residuals() {
    if !v::enabled() {
        return;
    }
    let c = Conv {
        input: [2, 7, 7, 48],
        output: [2, 7, 7, 64],
        kernel: [3, 3],
        stride: [1, 1],
        pad: [1, 1],
        groups: 1,
        activation: Activation::Identity,
    };
    let w = pack(c, &vec![1.; 9 * 48 * 64]).unwrap();
    let mut x = vec![0.; 2 * 7 * 7 * 48];
    x[0] = 2.0f32.powi(-101);
    x[7 * 7 * 48] = 2.0f32.powi(80);
    let mut dst = vec![0.; 2 * 7 * 7 * 64];
    let mut skip = vec![0.; dst.len()];
    skip[7 * 7 * 64] = x[7 * 7 * 48];
    let mut scratch = vec![0.; size(c, rayon::current_num_threads())];
    // SAFETY: all buffers cover the full batch and SIMD was detected.
    unsafe { run(c, &x, &w, (&[0.; 64], Some(&skip)), &mut dst, &mut scratch) };
    assert_eq!(dst[0], x[0]);
    assert_eq!(dst[7 * 7 * 64], 2. * x[7 * 7 * 48]);
}
#[test]
fn filter_transform_is_bit_exact_across_panels() {
    if !v::enabled() {
        return;
    }
    let c = Conv {
        input: [1, 7, 7, 48],
        output: [1, 7, 7, 96],
        kernel: [3, 3],
        stride: [1, 1],
        pad: [1, 1],
        groups: 1,
        activation: Activation::Identity,
    };
    let w: Vec<_> = (0..9 * 48 * 96)
        .map(|i| (i % 173) as f32 * 0.037 - 2.)
        .collect();
    let packed = pack(c, &w).unwrap();
    let transform = |[a, b, c]: [f32; 3]| [a, ((a + c) + b) * 0.5, ((a + c) - b) * 0.5, c];
    for i in 0..48 {
        for j in 0..96 {
            let rows: [[_; 4]; 3] = std::array::from_fn(|r| {
                transform(std::array::from_fn(|s| w[((r * 3 + s) * 48 + i) * 96 + j]))
            });
            for x in 0..4 {
                let col = transform([rows[0][x], rows[1][x], rows[2][x]]);
                for (y, value) in col.into_iter().enumerate() {
                    let offset = (((j / 32 * 16 + y * 4 + x) * 48 + i) * 32) + j % 32;
                    assert_eq!(packed[offset].to_bits(), (value * 4.).to_bits());
                }
            }
        }
    }
}
