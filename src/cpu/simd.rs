//! SIMD spatial microkernel. Keep eight output pixels and one or two
//! channel vectors live across the whole reduction. Skip im2col.
#[cfg(test)]
mod bfloat_tests;
#[cfg(test)]
mod boundary_tests;
pub(in crate::cpu) mod gather;
pub(super) mod pool;
pub(super) mod projection;
pub(super) mod resize;
pub(super) mod split;
pub(super) mod stem;
#[cfg(test)]
mod stem_tests;
mod strips;
pub(in crate::cpu) mod temporal;
pub(super) mod transpose;
pub(super) mod window;
pub(super) mod winograd;
use super::*;
use v::Block;

vectorized! {
    pub(super) fn range(x: &[f32]) -> (f32, f32) {
        let mut lo = v::zero();
        let mut hi = v::zero();
        for row in x.as_chunks::<16>().0 {
            // SAFETY: The chunk spans one complete vector.
            let a = unsafe { v::load(row.as_ptr()) };
            lo = v::min(lo, a);
            hi = v::max(hi, a);
        }
        (-v::reduce_max(v::sub(v::zero(), lo)), v::reduce_max(hi))
    }
}

vectorized! {
    pub(super) fn quantize(x: &[f32], scale: f32, zero: f32, signed: Option<bool>, dst: &mut [f32]) {
        let (s, z) = (v::splat(scale), v::splat(zero));
        let lower = if signed == Some(true) { -128. } else { 0. };
        let (lo, hi) = (v::splat(lower), v::splat(lower + 255.));
        for (src, out) in x.as_chunks::<16>().0.iter().zip(dst.as_chunks_mut::<16>().0) {
            // SAFETY: Both chunks span a complete vector.
            unsafe {
                let a = v::load(src.as_ptr());
                let y = if signed.is_some() {
                    v::min(hi, v::max(lo, v::add(v::round(v::div(a, s)), z)))
                } else {
                    v::mul(v::sub(a, z), s)
                };
                v::store(out.as_mut_ptr(), y);
            }
        }
    }
}

vectorized! {
    fn finish(x: Block, act: Activation) -> Block {
        let numerator = match act {
            Activation::Identity => return x,
            Activation::Relu => return v::max(x, v::zero()),
            Activation::Silu => x,
            Activation::HardSwish => return hard_swish(x),
            Activation::Sigmoid => v::splat(1.),
        };
        let v = v::sub(v::zero(), x);
        v::div(numerator, v::add(v::splat(1.), exp(v)))
    }
}

vectorized! {
    fn exp(v: Block) -> Block {
        // exp(v) = 2^n exp(r), |r| <= ln(2)/2. Split ln(2) for range reduction.
        let f = v::splat;
        // Keep reduction finite. At -104 even the smallest FP32 subnormal
        // rounds to zero, including for masked attention scores of -infinity.
        let v = v::max(f(-104.), v::min(f(100.), v));
        let n = v::round(v::mul(v, f(std::f32::consts::LOG2_E)));
        let r = v::fnmadd(n, f(0.6933594), v);
        let r = v::fnmadd(n, f(-0.00021219444), r);
        let mut p = f(1. / 5040.);
        for a in [1. / 720., 1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
            p = v::fmadd(r, p, f(a));
        }
        v::scale_exp(p, n)
    }
}

struct Output(*mut f32);
// SAFETY: only disjoint output tiles are sent to workers, and the
// scoped parallel iterator completes before dst is used again.
unsafe impl Sync for Output {}
impl Output {
    fn ptr(&self) -> *mut f32 {
        self.0
    }
}

// Keep one 16-channel column live for four or six rows. Six sums use
// twelve YMM or twenty-four NEON registers, leaving room for the weight
// and broadcast. Accumulate in K order, including across strip boundaries.
vectorized! {
    #[inline]
    unsafe fn column<const ROWS: usize>(
        sums: &mut [Block; ROWS],
        input: [*const f32; ROWS],
        depth: usize,
        weight: impl Fn(usize) -> Block,
    ) {
        for t in 0..depth {
            let w = weight(t);
            for r in 0..ROWS {
                // SAFETY: callers supply depth readable floats for every row.
                let a = v::splat(unsafe { *input[r].add(t) });
                sums[r] = v::fmadd(a, w, sums[r]);
            }
        }
    }
}

// Keep at most 49 kernel taps and one padded input pixel in the fast path.
pub(super) fn wide(c: Conv) -> bool {
    c.groups == 1
        && (c.output[3] == 8 || c.output[3] >= 16)
        && c.input[3] <= 4096
        && matches!(c.kernel[0].checked_mul(c.kernel[1]), Some(1..=49))
}

vectorized! {
    pub(super) fn conv(
        c: Conv,
        x: &[f32],
        weights: &[f32],
        params: (&[f32], Option<&[f32]>),
        dst: &mut [f32],
    ) {
        let (bias, residual) = params;
        assert!(residual.is_none_or(|v| v.len() >= dst.len()));
        let oc = c.output[3];
        let ic = c.input[3];
        // Check bounds before entering the pointer-based loops.
        assert!((c.groups != 1 || oc.is_multiple_of(8) || wide(c)) && oc > 0 && ic > 0);
        assert!(c.groups == 1 || c.groups == ic && ic == oc);
        let len = |s: [usize; 4]| s.into_iter().try_fold(1usize, usize::checked_mul).unwrap();
        assert_eq!(c.input[0], c.output[0]);
        assert!(x.len() >= len(c.input) && dst.len() == len(c.output) && bias.len() >= oc);
        assert!(weights.len() >= len([c.kernel[0], c.kernel[1], ic / c.groups, oc]));

        if wide(c) {
            // SAFETY: eight and sixteen channels use exact, unpadded panels.
            // The checks above cover every row and the host supports the required CPU features.
            match oc {
                8 => return unsafe { panel_rows::<8>(c, x, weights, params, dst) },
                16 => return unsafe { panel_rows::<16>(c, x, weights, params, dst) },
                _ => {}
            }
            let n = oc.checked_next_multiple_of(32).unwrap();
            assert!(weights.len() >= len([c.kernel[0], c.kernel[1], ic, n]));
            let rows = dst.len() / oc;
            // A small map with eight or more panels can distribute whole
            // panels to workers, keeping each panel hot across the entire map.
            let slab = if oc >= 256 && c.kernel == [3, 3] && rows <= 2048 {
                rows
            } else {
                64
            };
            let (block, threshold) = (32, 196608);
            if rows >= 24 && oc > block && weights.len() >= threshold {
                let out = Output(dst.as_mut_ptr());
                let blocks = oc.div_ceil(block);
                (0..blocks * rows.div_ceil(slab))
                    .into_par_iter()
                    .for_each(|i| {
                        let j = i % blocks * block;
                        let start = i / blocks * slab;
                        let end = rows.min(start + slab);
                        for p in (start..end).step_by(8) {
                            // SAFETY: writes stay within this rectangle. Base pointers
                            // are never used to create overlapping mutable references.
                            unsafe {
                                tile_wide::<32>(
                                    c,
                                    x,
                                    weights,
                                    params,
                                    (out.ptr().add(p * oc), (end - p).min(8)),
                                    p,
                                    j..oc.min(j + block),
                                )
                            }
                        }
                    });
                return;
            }
            // SAFETY: the full padded 32-channel weight rows are present.
            unsafe { panel_rows::<32>(c, x, weights, params, dst) };
            return;
        }
        // SAFETY: the checks above cover all depthwise input and output spans.
        if c.groups > 1 && unsafe { strips::run(c, x, weights, bias, dst) } {
            return;
        }
        dst.par_chunks_mut(oc * 8)
            .with_min_len(2)
            .enumerate()
            .for_each(|(i, out)| {
                // SAFETY: all Rayon workers run on the same SIMD-capable host.
                unsafe {
                    if c.groups != 1 {
                        depthwise(c, x, weights, bias, out, i * 8)
                    } else if !oc.is_multiple_of(16) && out.len() == oc * 8 {
                        tile::<8, 1, true>(c, x, weights, bias, out, i * 8)
                    } else if !oc.is_multiple_of(16) {
                        for (j, p) in out.chunks_exact_mut(oc).enumerate() {
                            tile::<1, 1, true>(c, x, weights, bias, p, i * 8 + j)
                        }
                    } else if out.len() == oc * 8 && oc.is_multiple_of(32) {
                        tile::<8, 2, false>(c, x, weights, bias, out, i * 8)
                    } else if out.len() == oc * 8 {
                        tile::<8, 1, false>(c, x, weights, bias, out, i * 8)
                    } else {
                        for (j, p) in out.chunks_exact_mut(oc).enumerate() {
                            if oc.is_multiple_of(32) {
                                tile::<1, 2, false>(c, x, weights, bias, p, i * 8 + j)
                            } else {
                                tile::<1, 1, false>(c, x, weights, bias, p, i * 8 + j)
                            }
                        }
                    }
                }
            });
    }
}

// Caller verifies the required CPU features, tensor lengths and the packed panel width.
unsafe fn panel_rows<const WIDTH: usize>(
    c: Conv,
    x: &[f32],
    weights: &[f32],
    params: (&[f32], Option<&[f32]>),
    dst: &mut [f32],
) {
    let oc = c.output[3];
    dst.par_chunks_mut(oc * 8).enumerate().for_each(|(i, out)| {
        // SAFETY: each tile owns up to eight whole output pixels.
        unsafe {
            tile_wide::<WIDTH>(
                c,
                x,
                weights,
                params,
                (out.as_mut_ptr(), out.len() / oc),
                i * 8,
                0..oc,
            )
        }
    });
}

// Project one subrow at a time. The channel panels and arithmetic inside
// tile_wide are identical to the original pointwise convolution.
vectorized! {
    pub(super) fn subpixel(
        mut c: Conv,
        rows: usize,
        x: &[f32],
        weights: &[f32],
        bias: &[f32],
        dst: &mut [f32],
    ) {
        let [b, h, w, n] = c.output;
        let ic = c.input[3];
        let width = n / rows;
        assert!(wide(c) && c.kernel == [1, 1] && c.input == [b, h, w, ic]);
        assert!(ic > 0 && n.is_multiple_of(rows) && width.is_multiple_of(32));
        let pixels = b.checked_mul(h).and_then(|v| v.checked_mul(w)).unwrap();
        assert!(x.len() >= pixels.checked_mul(ic).unwrap());
        assert!(weights.len() >= ic.checked_mul(n).unwrap() && bias.len() >= n);
        assert_eq!(dst.len(), pixels.checked_mul(n).unwrap());
        c.output[3] = width;
        dst.par_chunks_exact_mut(w * width)
            .enumerate()
            .for_each(|(i, row)| {
                let first = i / rows * w;
                let offset = i % rows * width;
                let panels = &weights[offset * ic..];
                let params = (&bias[offset..], None);
                for (j, out) in row.chunks_mut(8 * width).enumerate() {
                    // SAFETY: each output slice owns at most eight pixels. The
                    // checked input and aligned panel ranges cover this subrow.
                    unsafe {
                        tile_wide::<32>(
                            c,
                            x,
                            panels,
                            params,
                            (out.as_mut_ptr(), out.len() / width),
                            first + j * 8,
                            0..width,
                        );
                    }
                }
            });
    }
}

vectorized! {
    unsafe fn tile_wide<const WIDTH: usize>(
        c: Conv,
        x: &[f32],
        w: &[f32],
        params: (&[f32], Option<&[f32]>),
        out: (*mut f32, usize),
        start: usize,
        columns: std::ops::Range<usize>,
    ) {
        let ic = c.input[3];
        let oc = c.output[3];
        let [kh, kw] = c.kernel;
        let valid = out.1;
        let (bias, residual) = params;

        let [_, h, wid, _] = c.input;
        let [_, oh, ow, _] = c.output;
        // SAFETY: each pointer refers to depth consecutive input values or zeros.
        // Merge adjacent columns only when every complete row lies inside the image.
        static ZERO: [f32; 4096] = [0.; 4096];
        unsafe {
            // A 1x1 filter needs just one row of pointers. Build only the
            // live prefix of the 7x7 workspace, even for padded edge tiles.
            let mut taps = [std::mem::MaybeUninit::uninit(); 49];
            let (depth, count) = if valid == 8
                && c.kernel == [1, 1]
                && c.pad == [0, 0]
                && c.stride == [1, 1]
                && [h, wid] == [oh, ow]
            {
                // Consecutive output pixels select consecutive input pixels,
                // including tiles that straddle rows or batches.
                taps[0].write(std::array::from_fn(|p| x.as_ptr().add((start + p) * ic)));
                (ic, 1)
            } else {
                let mut spatial = [(0, 0, 0); 8];
                let mut merge = kw <= wid && kw * ic <= ZERO.len();
                for (p, coords) in spatial.iter_mut().take(valid).enumerate() {
                    let i = start + p;
                    let y = (i / ow % oh * c.stride[0]).wrapping_sub(c.pad[0]);
                    let u = (i % ow * c.stride[1]).wrapping_sub(c.pad[1]);
                    merge &= u <= wid.saturating_sub(kw);
                    *coords = ((i / ow / oh) * h, y, u);
                }
                let cols = if merge { 1 } else { kw };
                let depth = if merge { kw * ic } else { ic };
                for (r, row) in taps[..kh * cols].chunks_exact_mut(cols).enumerate() {
                    for (s, slot) in row.iter_mut().enumerate() {
                        let ptrs = slot.write([ZERO.as_ptr(); 8]);
                        for p in 0..valid {
                            let (batch, y0, u0) = spatial[p];
                            let y = y0.wrapping_add(r);
                            let u = u0.wrapping_add(s);
                            if y < h && u < wid {
                                ptrs[p] = x.as_ptr().add(((batch + y) * wid + u) * ic);
                            }
                        }
                    }
                }
                (depth, kh * cols)
            };
            let taps = &taps[..count];
            let mask = |count: usize| ((1u32 << count.min(16)) - 1) as u16;
            for j in columns.step_by(WIDTH) {
                let rem = oc - j;
                if v::NARROW && WIDTH >= 16 {
                    for d in (0..WIDTH.min(rem)).step_by(16) {
                        let live = mask(rem - d);
                        let initial = v::maskz_load(live, bias.as_ptr().add(j + d));
                        for first in (0..valid).step_by(4) {
                            let mut sums = [initial; 4];
                            for (tap, ptrs) in taps.iter().enumerate() {
                                let ptrs = ptrs.assume_init_ref();
                                let w = w.as_ptr().add(j * kh * kw * ic + tap * WIDTH * depth + d);
                                column(
                                    &mut sums,
                                    std::array::from_fn(|r| ptrs[first + r]),
                                    depth,
                                    |t| v::load(w.add(t * WIDTH)),
                                );
                            }
                            for (r, &sum) in sums.iter().take(valid - first).enumerate() {
                                let offset = (first + r) * oc + j + d;
                                let z = if let Some(extra) = residual {
                                    v::add(
                                        sum,
                                        v::maskz_load(
                                            live,
                                            extra.as_ptr().add(start * oc + offset),
                                        ),
                                    )
                                } else {
                                    sum
                                };
                                v::mask_store(out.0.add(offset), live, finish(z, c.activation));
                            }
                        }
                    }
                    continue;
                }
                let a = v::maskz_load(mask(rem), bias.as_ptr().add(j));
                let b = if WIDTH > 16 && rem > 16 {
                    v::maskz_load(mask(rem - 16), bias.as_ptr().add(j + 16))
                } else {
                    v::zero()
                };
                let mut acc = [[a, b]; 8];
                for (tap, ptrs) in taps.iter().enumerate() {
                    // Both paths initialized all eight pointers of every live tap.
                    let ptrs = ptrs.assume_init_ref();
                    let wptr = w.as_ptr().add(j * kh * kw * ic + tap * WIDTH * depth);

                    for k in 0..depth {
                        // The last eight-channel weight row ends at the allocation.
                        let w0 = if WIDTH == 8 {
                            v::maskz_load(0xff, wptr.add(k * WIDTH))
                        } else {
                            v::load(wptr.add(k * WIDTH))
                        };
                        let w1 = if WIDTH > 16 {
                            v::load(wptr.add(k * WIDTH + 16))
                        } else {
                            v::zero()
                        };
                        for p in 0..8 {
                            let a = v::splat(*ptrs[p].add(k));
                            acc[p][0] = v::fmadd(a, w0, acc[p][0]);
                            if WIDTH > 16 {
                                acc[p][1] = v::fmadd(a, w1, acc[p][1]);
                            }
                        }
                    }
                }
                // SAFETY: the residual spans the full output. Use the same tail masks as the stores.
                if let Some(extra) = residual {
                    for (p, row) in acc.iter_mut().take(valid).enumerate() {
                        let source = extra.as_ptr().add((start + p) * oc + j);
                        row[0] = v::add(row[0], v::maskz_load(mask(rem), source));
                        if WIDTH > 16 && rem > 16 {
                            row[1] = v::add(row[1], v::maskz_load(mask(rem - 16), source.add(16)));
                        }
                    }
                }
                for (p, row) in acc.iter().take(valid).enumerate() {
                    let ptr = out.0.add(p * oc + j);
                    v::mask_store(ptr, mask(rem), finish(row[0], c.activation));
                    if WIDTH > 16 && rem > 16 {
                        v::mask_store(ptr.add(16), mask(rem - 16), finish(row[1], c.activation));
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn pixel(c: Conv, i: usize, r: usize, s: usize) -> Option<usize> {
    let [_, h, w, ic] = c.input;
    let [_, oh, ow, _] = c.output;
    let y = (i / ow % oh * c.stride[0] + r).wrapping_sub(c.pad[0]);
    let u = (i % ow * c.stride[1] + s).wrapping_sub(c.pad[1]);
    if y < h && u < w {
        Some(((i / (ow * oh) * h + y) * w + u) * ic)
    } else {
        None
    }
}

vectorized! {
    unsafe fn tile<const P: usize, const V: usize, const HALF: bool>(
        c: Conv,
        x: &[f32],
        w: &[f32],
        bias: &[f32],
        out: &mut [f32],
        start: usize,
    ) {
        let ic = c.input[3];
        let oc = c.output[3];
        let [kh, kw] = c.kernel;
        // SAFETY: conv validated storage lengths. Each pixel supplies ic scalars,
        // each weight row and output pixel has oc floats, in V*16 blocks or a masked half vector.
        let mask = if HALF { 0xff } else { 0xffff };
        unsafe {
            let panel = if HALF { 8 } else { V * 16 };
            // Spatial offsets are shared by every output channel.
            let mut taps = [[None; P]; 9];
            let cached = kh * kw <= taps.len() && oc > panel;
            if cached {
                for r in 0..kh {
                    for s in 0..kw {
                        taps[r * kw + s] = std::array::from_fn(|p| pixel(c, start + p, r, s));
                    }
                }
            }
            for j in (0..oc).step_by(panel) {
                let mut acc = [[v::zero(); V]; P];
                for v in 0..V {
                    let b = v::maskz_load(mask, bias.as_ptr().add(j + v * 16));
                    for a in &mut acc {
                        a[v] = b
                    }
                }
                for r in 0..kh {
                    for s in 0..kw {
                        let offsets: [_; P] = if cached {
                            taps[r * kw + s]
                        } else {
                            std::array::from_fn(|p| pixel(c, start + p, r, s))
                        };
                        let full = offsets.iter().all(Option::is_some);
                        let ptrs: [_; P] = offsets.map(|i| x.as_ptr().add(i.unwrap_or(0)));
                        for k in 0..ic {
                            let base = j * kh * kw * ic + ((r * kw + s) * ic + k) * panel;
                            let weights: [_; V] = std::array::from_fn(|v| {
                                v::maskz_load(mask, w.as_ptr().add(base + v * 16))
                            });
                            for p in 0..P {
                                let a = v::splat(if full || offsets[p].is_some() {
                                    *ptrs[p].add(k)
                                } else {
                                    0.
                                });
                                for v in 0..V {
                                    acc[p][v] = v::fmadd(a, weights[v], acc[p][v]);
                                }
                            }
                        }
                    }
                }
                for (p, a) in acc.iter().enumerate() {
                    for (v, &z) in a.iter().enumerate() {
                        v::mask_store(
                            out.as_mut_ptr().add(p * oc + j + v * 16),
                            mask,
                            finish(z, c.activation),
                        )
                    }
                }
            }
        }
    }
}

vectorized! {
    unsafe fn depthwise(
        c: Conv,
        x: &[f32],
        w: &[f32],
        bias: &[f32],
        out: &mut [f32],
        start: usize,
    ) {
        let oc = c.output[3];
        let [kh, kw] = c.kernel;
        // SAFETY: oc == ic, lengths checked in conv, pixel bounds checked per tap.
        unsafe {
            for (i, p) in out.chunks_exact_mut(oc).enumerate() {
                let mut taps = [None; 25];
                let cached = kh * kw <= taps.len();
                if cached {
                    for r in 0..kh {
                        for s in 0..kw {
                            taps[r * kw + s] = pixel(c, start + i, r, s);
                        }
                    }
                }
                for j in (0..oc).step_by(16) {
                    let mask = ((1u32 << (oc - j).min(16)) - 1) as u16;
                    let mut a = v::maskz_load(mask, bias.as_ptr().add(j));
                    for r in 0..kh {
                        for s in 0..kw {
                            if let Some(k) = if cached {
                                taps[r * kw + s]
                            } else {
                                pixel(c, start + i, r, s)
                            } {
                                let v = v::maskz_load(mask, x.as_ptr().add(k + j));
                                let weight =
                                    v::maskz_load(mask, w.as_ptr().add((r * kw + s) * oc + j));
                                a = v::fmadd(v, weight, a);
                            }
                        }
                    }
                    v::mask_store(p.as_mut_ptr().add(j), mask, finish(a, c.activation));
                }
            }
        }
    }
}

// Decode scalar zero points while multiplying, without intermediate tensors.
vectorized! {
    pub(super) fn centered(
        [m, k, n]: [usize; 3],
        x: &[f32],
        y: &[f32],
        [az, bz]: [f32; 2],
        dst: &mut [f32],
    ) {
        dst.par_chunks_exact_mut(4 * n)
            .with_min_len((1024 / (k * n)).max(1))
            .enumerate()
            .for_each(|(tile, out)| {
                let a = &x[tile * 4 * k..][..4 * k];
                let b = &y[tile * 4 / m * k * n..][..k * n];
                // SAFETY: Four complete left rows and full vectors in each right row.
                unsafe {
                    let zero = v::splat(bz);
                    for j in (0..n).step_by(16) {
                        let mut sums = [v::zero(); 4];
                        for p in 0..k {
                            let w = v::sub(v::load(b.as_ptr().add(p * n + j)), zero);
                            for (r, sum) in sums.iter_mut().enumerate() {
                                let lhs = v::splat(*a.as_ptr().add(r * k + p) - az);
                                *sum = v::fmadd(lhs, w, *sum);
                            }
                        }
                        for (r, &sum) in sums.iter().enumerate() {
                            v::store(out.as_mut_ptr().add(r * n + j), sum);
                        }
                    }
                }
            })
    }
}

vectorized! {
    pub(super) fn matmul(m: usize, k: usize, n: usize, x: &[f32], y: &[f32], dst: &mut [f32]) {
        assert!(m > 0 && k > 0 && n > 0);
        let rows = dst.len() / n;
        assert!(
            dst.len().is_multiple_of(n)
                && rows.is_multiple_of(m)
                && rows.checked_mul(k).is_some_and(|len| x.len() >= len)
                && (rows / m)
                    .checked_mul(k)
                    .and_then(|v| v.checked_mul(n))
                    .is_some_and(|len| y.len() >= len)
        );
        if n < 16 {
            let mask = ((1u32 << n) - 1) as u16;
            dst.par_chunks_exact_mut(n)
                .enumerate()
                .for_each(|(i, row)| {
                    let weights = &y[i / m * k * n..];
                    // SAFETY: the checks above cover k inputs and k complete
                    // rows of n weights. The mask selects those n lanes only.
                    unsafe {
                        let mut acc = v::zero();
                        for (j, &v) in x[i * k..][..k].iter().enumerate() {
                            let w = v::maskz_load(mask, weights.as_ptr().add(j * n));
                            // Narrow products previously used separate rounding.
                            acc = v::add(acc, v::mul(v::splat(v), w));
                        }
                        v::mask_store(row.as_mut_ptr(), mask, acc);
                    }
                });
            return;
        }
        let tile = 8;
        dst.par_chunks_mut(n.checked_mul(tile).unwrap())
            .enumerate()
            .for_each(|(i, out)| {
                let row = i * tile;
                let a = &x[row * k..];
                let b = &y[row / m * k * n..];
                // SAFETY: all workers have SIMD. Masks cover the final panel and
                // each tile stays within one batch. Inputs span m*k and k*n.
                unsafe {
                    if out.len() != n * tile || row % m + tile > m {
                        for (i, d) in out.chunks_exact_mut(n).enumerate() {
                            product::<1, 1>(k, n, &a[i * k..], &y[(row + i) / m * k * n..], d);
                        }
                    } else if n.is_multiple_of(32) {
                        product::<8, 2>(k, n, a, b, out)
                    } else {
                        product::<8, 1>(k, n, a, b, out)
                    }
                }
            })
    }
}
vectorized! {
    #[inline]
    unsafe fn product<const ROWS: usize, const V: usize>(
        k: usize,
        n: usize,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        // SAFETY: callers supply ROWS complete rows, and V=2 only for whole pairs of vectors.
        unsafe { product_columns::<ROWS, V>(k, n, 0..n, a, b, out) }
    }
}

vectorized! {
    #[inline]
    unsafe fn product_columns<const ROWS: usize, const V: usize>(
        k: usize,
        n: usize,
        columns: std::ops::Range<usize>,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        // SAFETY: the caller checked all destination rows.
        unsafe { write_columns::<ROWS, V>(k, [n, n], columns, a, b, out.as_mut_ptr()) }
    }
}

// The right operand has pitch n and the destination has pitch dst_pitch. Each
// selected column belongs exclusively to this task. No mutable reference
// covers the spaces between those rows when other heads write there.
vectorized! {
    #[inline]
    unsafe fn write_columns<const ROWS: usize, const V: usize>(
        k: usize,
        [n, dst_pitch]: [usize; 2],
        columns: std::ops::Range<usize>,
        a: &[f32],
        b: &[f32],
        out: *mut f32,
    ) {
        // SAFETY: each multi-vector tile covers V * 16 full columns. Only a
        // single vector may extend past the row, and its tail is masked.
        unsafe {
            if v::NARROW {
                for j in columns.step_by(16) {
                    let mask = ((1u32 << (n - j).min(16)) - 1) as u16;
                    let w = b.as_ptr().add(j);
                    for first in (0..ROWS).step_by(4) {
                        let input =
                            std::array::from_fn(|r| a.as_ptr().add((first + r).min(ROWS - 1) * k));
                        let mut sums = [v::zero(); 4];
                        column(&mut sums, input, k, |t| v::maskz_load(mask, w.add(t * n)));
                        for (r, &sum) in sums.iter().take(ROWS - first).enumerate() {
                            v::mask_store(out.add((first + r) * dst_pitch + j), mask, sum);
                        }
                    }
                }
                return;
            }
            for j in columns.step_by(V * 16) {
                let mask = if V > 1 {
                    u16::MAX
                } else {
                    ((1u32 << (n - j).min(16)) - 1) as u16
                };
                let mut acc = [[v::zero(); V]; ROWS];
                for t in 0..k {
                    let w: [_; V] = std::array::from_fn(|v| {
                        v::maskz_load(mask, b.as_ptr().add(t * n + j + v * 16))
                    });
                    for (i, row) in acc.iter_mut().enumerate() {
                        let x = v::splat(*a.as_ptr().add(i * k + t));
                        for v in 0..V {
                            row[v] = v::fmadd(x, w[v], row[v]);
                        }
                    }
                }
                for (i, row) in acc.iter().enumerate() {
                    for (v, &z) in row.iter().enumerate() {
                        v::mask_store(out.add(i * dst_pitch + j + v * 16), mask, z);
                    }
                }
            }
        }
    }
}

// Share the Rayon scheduler across specializations. Each indirect call
// handles a whole tile, keeping the inner loops statically dispatched.
fn tile_tasks(count: usize, work: &(dyn Fn(usize) + Sync)) {
    (0..count).into_par_iter().for_each(work);
}

// Keep each weight panel hot across rows. Also split narrow projections
// into row blocks to give workers enough independent tiles.
vectorized! {
    pub(super) fn linear<const MAX: bool>(
        panels: Panels,
        dims: [usize; 3],
        x: &[f32],
        weights: &[f32],
        dst: &mut [f32],
    ) {
        project::<MAX, false>(panels, dims, x, weights, dst, |z, _, _| z);
    }
}
// Specialize just the final stores. The bias must follow the completed
// reduction, and the optional scale and residual stay separate FP32 ops.
vectorized! {
    pub(super) fn projected<'a>(
        op: post::Finish,
        panels: Panels,
        dims: [usize; 3],
        src: impl Fn(usize) -> &'a [f32],
        dst: &mut [f32],
    ) {
        let n = dims[2];
        let bias = &src(2)[..n];
        let x = src(0);
        let weights = src(1);
        // SAFETY: project validates that every store covers a complete vector
        // within the bias row. Choose the operand order once per projection.
        let shift = |col| unsafe { v::load(bias.as_ptr().add(col)) };
        match op {
            post::Finish::Bias { first: true } => {
                project::<false, true>(panels, dims, x, weights, dst, |value, col, _| {
                    v::add(shift(col), value)
                });
            }
            post::Finish::Bias { first: false } => {
                project::<false, true>(panels, dims, x, weights, dst, |value, col, _| {
                    v::add(value, shift(col))
                });
            }
            post::Finish::Gelu(kind) => {
                let divide = matches!(kind, Map::ErfGelu);
                project::<false, true>(panels, dims, x, weights, dst, |value, col, _| {
                    gelu(divide, v::add(value, shift(col)))
                });
            }
            post::Finish::Residual(scaled) => {
                let skip = &src(3)[..dst.len()];
                let scale = scaled.then(|| &src(4)[..n]);
                project::<false, true>(panels, dims, x, weights, dst, |value, col, i| {
                    // SAFETY: the three slices cover all complete store vectors.
                    unsafe {
                        let mut y = v::add(value, shift(col));
                        if let Some(s) = scale {
                            y = v::mul(y, v::load(s.as_ptr().add(col)));
                        }
                        v::add(y, v::load(skip.as_ptr().add(i)))
                    }
                });
            }
        }
    }
}

vectorized! {
    fn project<const MAX: bool, const POST: bool>(
        layout: Panels,
        [m, k, n]: [usize; 3],
        x: &[f32],
        weights: &[f32],
        dst: &mut [f32],
        finish: impl Fn(Block, usize, usize) -> Block + Sync,
    ) {
        assert!(!POST || (!MAX && n.is_multiple_of(32)));
        assert!(
            m > 0
                && n > 0
                && k > 0
                && m.checked_mul(k).is_some_and(|len| x.len() >= len)
                && (!MAX || m.is_multiple_of(64))
                && m.checked_mul(n) == dst.len().checked_mul(if MAX { 64 } else { 1 })
        );
        // SAFETY: the checks above cover x and dst. The packed length
        // determines the number of storage words per 32 output channels.
        unsafe {
            if projection::compact(k, n, weights) {
                project_packed::<MAX, POST, 16, false>(layout, [m, k, n], x, weights, dst, finish);
            } else {
                project_packed::<MAX, POST, 32, false>(layout, [m, k, n], x, weights, dst, finish);
            }
        }
    }
}

vectorized! {
    pub(super) fn fp16([m, k, n]: [usize; 3], x: &[f32], weights: &[f32], dst: &mut [f32]) {
        assert!(m * k <= x.len() && m * n == dst.len() && projection::compact(k, n, weights));
        // SAFETY: Complete panels with a potentially masked final store.
        unsafe {
            project_packed::<false, false, 16, true>(
                Panels::Direct, [m, k, n], x, weights, dst, |z, _, _| z,
            );
        }
    }
}

vectorized! {
    unsafe fn project_packed<const MAX: bool, const POST: bool, const WORDS: usize, const FP16: bool>(
        layout: Panels,
        [m, k, n]: [usize; 3],
        x: &[f32],
        weights: &[f32],
        dst: &mut [f32],
        finish: impl Fn(Block, usize, usize) -> Block + Sync,
    ) {
        if v::NARROW && !MAX && !FP16 && n.is_multiple_of(32) {
            // SAFETY: project verified full input, output and packed panels.
            return unsafe { projection::columns::<WORDS>([m, k, n], x, weights, dst, finish) };
        }
        // SAFETY: each tiled route requires complete weight panels and a
        // full-size destination. Only the K strips exclude a final store op.
        unsafe {
            match layout {
                Panels::Direct => {}
                Panels::Whole48 | Panels::Whole64 => {
                    assert!(!MAX && WORDS == 32 && n.is_multiple_of(32));
                    if layout == Panels::Whole48 {
                        return projection::whole::<3>([m, k, n], x, weights, dst, finish);
                    }
                    return projection::whole::<4>([m, k, n], x, weights, dst, finish);
                }
                Panels::Paired(slabs) => {
                    assert!(!MAX && n.is_multiple_of(64));
                    return projection::paired::<WORDS>(slabs, [m, k, n], x, weights, dst, finish);
                }
                Panels::Strip32 => {
                    assert!(!MAX && !POST && n.is_multiple_of(32));
                    return projection::blocked::<1, WORDS>(m, k, n, x, weights, dst);
                }
                Panels::Strip128 => {
                    assert!(!MAX && !POST && n.is_multiple_of(128));
                    return projection::blocked::<4, WORDS>(m, k, n, x, weights, dst);
                }
            }
        }
        let out = Output(dst.as_mut_ptr());
        let slab = if n < 1024 { 64 } else { m };
        let panels = n.div_ceil(32);
        tile_tasks(panels * m.div_ceil(slab), &|tile| {
            let panel = tile % panels;
            let start = tile / panels * slab;
            let end = (start + slab).min(m);
            let b = &weights[panel * k * WORDS..(panel + 1) * k * WORDS];
            let col = panel * 32;
            // SAFETY: each tile owns [col, min(col+32,n)) on rows start..end. The
            // final stores are masked to the actual column count.
            unsafe {
                let mut peak = [v::splat(f32::NEG_INFINITY); 2];
                for i in (start..end).step_by(8) {
                    let mut acc = [[v::zero(); 2]; 8];
                    let rows = (end - i).min(8);
                    for t in 0..k {
                        let ptr = b.as_ptr().add(t * WORDS);
                        let [w0, w1] = if FP16 { v::unpack_fp16(ptr) } else { projection::load::<WORDS>(ptr) };
                        for (j, a) in acc.iter_mut().enumerate() {
                            let v = v::splat(*x.as_ptr().add((i + j.min(rows - 1)) * k + t));
                            a[0] = v::fmadd(v, w0, a[0]);
                            a[1] = v::fmadd(v, w1, a[1]);
                        }
                    }
                    if MAX {
                        for row in acc {
                            for v in 0..2 {
                                peak[v] = v::max(row[v], peak[v]);
                            }
                        }
                        if (i + 8).is_multiple_of(64) {
                            for (v, z) in peak.iter_mut().enumerate() {
                                let p = col + v * 16;
                                if p < n {
                                    let mask = ((1u32 << (n - p).min(16)) - 1) as u16;
                                    v::mask_store(out.ptr().add(i / 64 * n + p), mask, *z);
                                }
                                *z = v::splat(f32::NEG_INFINITY);
                            }
                        }
                        continue;
                    }
                    for (j, a) in acc.iter().take(rows).enumerate() {
                        for (v, &z) in a.iter().enumerate() {
                            let p = col + v * 16;
                            if POST {
                                // All epilogues operate on complete panels.
                                let index = (i + j) * n + p;
                                v::store(out.ptr().add(index), finish(z, p, index));
                            } else if p < n {
                                let mask = ((1u32 << (n - p).min(16)) - 1) as u16;
                                v::mask_store(out.ptr().add((i + j) * n + p), mask, z);
                            }
                        }
                    }
                }
            }
        })
    }
}

vectorized! {
    pub(super) fn sigmoid_strip(x: &[f32], dst: &mut [f32]) {
        for (row, v) in dst
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(x.as_chunks::<16>().0)
        {
            unsafe {
                let a = v::load(v.as_ptr());
                let one = v::splat(1.);
                let den = v::add(one, exp(v::sub(v::zero(), a)));
                v::store(row.as_mut_ptr(), v::div(one, den));
            }
        }
    }
}
vectorized! {
    pub(super) fn sigmoid(act: Activation, x: &[f32], dst: &mut [f32]) {
        assert!(x.len() >= dst.len() && dst.len().is_multiple_of(16));
        dst.par_chunks_exact_mut(16)
            .with_min_len(512)
            .zip(x.par_chunks_exact(16))
            .for_each(|(out, input)| {
                // SAFETY: both slices have exactly 16 elements.
                unsafe {
                    let v = v::load(input.as_ptr());
                    let one = v::splat(1.);
                    let num = if matches!(act, Activation::Silu) {
                        v
                    } else {
                        one
                    };
                    let den = v::add(one, exp(v::sub(v::zero(), v)));
                    v::store(out.as_mut_ptr(), v::div(num, den));
                }
            })
    }
}

vectorized! {
    pub(super) fn map(kind: Map, x: &[f32], dst: &mut [f32]) {
        map_rows::<false>(kind, x, &[], dst)
    }
}

vectorized! {
    pub(super) fn map_rows<const BIASED: bool>(
        kind: Map,
        x: &[f32],
        bias: &[f32],
        dst: &mut [f32],
    ) {
        let width = if BIASED { bias.len() } else { 16 };
        assert!(width > 0 && width.is_multiple_of(16));
        assert!(x.len() >= dst.len() && dst.len().is_multiple_of(width));
        // Give each task complete rows and walk its vectors sequentially.
        let block = width * (8192 / width).max(1);
        dst.par_chunks_mut(block)
            .zip(x.par_chunks(block))
            .for_each(|(out, input)| {
                for (out, row) in out.chunks_exact_mut(width).zip(input.chunks_exact(width)) {
                    let pairs = out
                        .as_chunks_mut::<16>()
                        .0
                        .iter_mut()
                        .zip(row.as_chunks::<16>().0);
                    for (i, (dst, src)) in pairs.enumerate() {
                        // SAFETY: all rows and the optional bias contain full vectors.
                        unsafe {
                            let v = v::load(src.as_ptr());
                            let v = if BIASED {
                                v::add(v, v::load(bias.as_ptr().add(16 * i)))
                            } else {
                                v
                            };
                            v::store(dst.as_mut_ptr(), map_vector(kind, v));
                        }
                    }
                }
            })
    }
}

vectorized! {
    #[inline]
    fn hard_swish(v: Block) -> Block {
        let f = v::splat;
        let gate = v::add(v::mul(v, f(1. / 6.)), f(0.5));
        v::mul(v, v::max(f(0.), v::min(f(1.), gate)))
    }
}

vectorized! {
    #[inline]
    fn map_vector(kind: Map, v: Block) -> Block {
        let f = v::splat;
        match kind {
            Map::Exp => exp(v),
            Map::Tanh => {
                let a = v::abs(v);
                let e = exp(v::mul(f(-2.), a));
                let t = v::div(v::sub(f(1.), e), v::add(f(1.), e));
                // Below 2^-12, tanh(x) rounds to x. Keep those values
                // when subtracting exp(-2|x|) from one would lose them.
                let small = v::min(a, f(1. / 4096.));
                v::copy_sign_if_negative(v::min(a, v::max(small, t)), v)
            }
            Map::HardSwish => hard_swish(v),
            Map::AffineHardSwish([a, b, c, d]) => {
                let u = v::add(v::mul(v, f(a)), f(b));
                v::add(v::mul(hard_swish(u), f(c)), f(d))
            }
            Map::TanhGelu => {
                // (1 + tanh(a))/2 = sigmoid(2a).
                let cubic = v::mul(v::mul(v, v), v);
                let a = v::fmadd(f(0.044715), cubic, v);
                let e = exp(v::mul(f(-2. * 0.7978846), a));
                v::div(v, v::add(f(1.), e))
            }
            Map::Gelu => gelu(false, v),
            Map::ErfGelu => gelu(true, v),
            Map::Erf => erf(v),
            _ => unreachable!("unsupported vector operation"),
        }
    }
}

vectorized! {
    #[inline]
    fn erf(a: Block) -> Block {
        let f = v::splat;
        // Abramowitz and Stegun 7.1.26, also used in the WGPU kernel.
        let t = v::div(f(1.), v::fmadd(f(0.3275911), v::abs(a), f(1.)));
        let mut p = f(1.0614054);
        for c in [-1.4531521, 1.4214138, -0.28449672, 0.2548296] {
            p = v::fmadd(p, t, f(c));
        }
        let u = v::fnmadd(v::mul(p, t), exp(v::fnmadd(a, a, f(0.))), f(1.));
        v::copy_sign_if_negative(u, a)
    }
}

vectorized! {
    #[inline]
    fn gelu(divide: bool, v: Block) -> Block {
        let f = v::splat;
        // Keep the division and multiplication order of the original graph.
        let e = if divide {
            erf(v::div(v, f(std::f32::consts::SQRT_2)))
        } else {
            erf(v::mul(v, f(std::f32::consts::FRAC_1_SQRT_2)))
        };
        if divide {
            v::mul(v::mul(v, v::add(f(1.), e)), f(0.5))
        } else {
            v::mul(v::mul(v, f(0.5)), v::add(f(1.), e))
        }
    }
}

vectorized! {
    pub(super) fn softmax(axis: usize, x: &[f32], dst: &mut [f32]) {
        dst.par_chunks_exact_mut(axis)
            .with_min_len((2048 / axis).max(1))
            .zip(x.par_chunks_exact(axis))
            .for_each(|(out, input)| {
                // SAFETY: the loop pairs full rows on SIMD-capable workers.
                unsafe { softmax_row::<false>(axis, input, out) }
            })
    }
}

vectorized! {
    unsafe fn softmax_row<const MASKED: bool>(axis: usize, input: &[f32], out: &mut [f32]) {
        // SAFETY: every vector access stays in its row. The last vector
        // is masked when the axis is not divisible by 16.
        unsafe {
            let mut max = v::splat(f32::NEG_INFINITY);
            let tail = (axis - 1) / 16 * 16;
            let mask = ((1_u32 << (axis - tail)) - 1) as u16;
            for i in (0..tail).step_by(16) {
                max = v::max(max, v::load(input.as_ptr().add(i)));
            }
            let last = v::mask_load(max, mask, input.as_ptr().add(tail));
            max = v::max(max, last);
            let peak = v::reduce_max(max);
            if MASKED && peak == f32::NEG_INFINITY {
                out.fill(0.);
                return;
            }
            let peak = v::splat(peak);
            let mut sum = v::zero();
            for i in (0..tail).step_by(16) {
                let v = exp(v::sub(v::load(input.as_ptr().add(i)), peak));
                sum = v::add(sum, v);
                v::store(out.as_mut_ptr().add(i), v);
            }
            let v = exp(v::sub(v::maskz_load(mask, input.as_ptr().add(tail)), peak));
            sum = v::add_masked(sum, mask, v);
            v::mask_store(out.as_mut_ptr().add(tail), mask, v);
            let scale = 1. / v::reduce_add(sum);
            for v in out {
                *v *= scale;
            }
        }
    }
}

// A single query attends to a contiguous slice of cached keys and values.
vectorized! {
    pub(super) unsafe fn decode64(
        scale: f32, query: &[f32], keys: &[f32], values: &[f32], dst: &mut [f32],
    ) {
        let tokens = keys.len() / 64;
        let mut raw = [0.; 2048];
        let mut scores = [0.; 2048];
        // SAFETY: caller provides one 64-wide query and output and
        // 1..=2048 complete 64-wide rows of both keys and values.
        unsafe {
            let q = [0, 16, 32, 48].map(|i| v::load(query.as_ptr().add(i)));
            for (s, key) in raw.iter_mut().zip(keys.as_chunks::<64>().0) {
                let mut dot = v::zero();
                for (j, x) in q.iter().enumerate() {
                    dot = v::fmadd(*x, v::load(key.as_ptr().add(j * 16)), dot);
                }
                *s = v::reduce_add(dot) * scale;
            }
            softmax_row::<false>(tokens, &raw, &mut scores[..tokens]);
            product::<1, 4>(tokens, 64, &scores, values, dst);
        }
    }
}

// Eight contiguous queries share a single key/value head. Compute QK
// directly from token-major keys, avoiding a separate transpose or repeat.
vectorized! {
    pub(super) unsafe fn shared_kv(
        [tokens, heads, width]: [usize; 3],
        first: usize,
        scale: f32,
        [q, k, v, bias]: [&[f32]; 4],
        dst: &mut [f32],
    ) {
        let mut raw = [0.; 8 * 128];
        let mut scores = [0.; 8 * 128];
        // SAFETY: attention supplies eight complete queries in the same batch,
        // 1..=128 keys and values of width divisible by 32, and eight output rows.
        unsafe {
            // Reuse each query vector for two keys. With an odd number of
            // tokens the final key is its own partner, with the same result.
            for j in (0..tokens).step_by(2) {
                let columns = [j, (j + 1).min(tokens - 1)];
                let mut sums = [[v::zero(); 2]; 8];
                for d in (0..width).step_by(16) {
                    let keys = columns.map(|col| v::load(k.as_ptr().add(col * width + d)));
                    for (i, pair) in sums.iter_mut().enumerate() {
                        let x = v::load(q.as_ptr().add(i * width + d));
                        for c in 0..2 {
                            pair[c] = v::fmadd(x, keys[c], pair[c]);
                        }
                    }
                }
                for (i, pair) in sums.into_iter().enumerate() {
                    for c in 0..2 {
                        raw[i * tokens + columns[c]] = v::reduce_add(pair[c]);
                    }
                }
            }
            for i in 0..8 {
                let head = (first + i) % heads;
                let token = (first + i) / heads;
                let bias = &bias[(head * tokens + token) * tokens..][..tokens];
                let row = &mut raw[i * tokens..][..tokens];
                for j in 0..tokens {
                    row[j] = row[j] * scale + bias[j];
                }
                softmax_row::<true>(tokens, row, &mut scores[i * tokens..][..tokens]);
            }
            product::<8, 2>(tokens, width, &scores, v, dst);
        }
    }
}

// K is already [64, tokens]. Keep six rows of scores and probabilities
// per worker. The two products and softmax use the same order as separate ops.
vectorized! {
    pub(super) fn attention64<const R: usize>(
        tokens: usize,
        count: usize,
        heads: usize,
        [q, k, v]: [&[f32]; 3],
        scale: f32,
        dst: &mut [f32],
    ) {
        assert!((128..=320).contains(&tokens));
        let stride = tokens * 64;
        assert!((1..=6).contains(&R) && (R..=320).contains(&count));
        let output = count * 64;
        let pitch = heads.checked_mul(64).unwrap();
        assert!(heads > 0 && dst.len().is_multiple_of(pitch.checked_mul(count).unwrap()));
        let total = dst.len() / output;
        let kv = total.checked_mul(stride).unwrap();
        assert!(q.len() >= dst.len() && k.len() >= kv && v.len() >= kv);
        let result = Output(dst.as_mut_ptr());
        (0..total).into_par_iter().for_each(|head| {
            let start = head * stride;
            let keys = &k[start..start + stride];
            // Ordinary head-major V and output are the heads=1 case. For
            // interleaved rows only the V and result pitch changes. Q and K
            // are always contiguous per head, even for selected queries.
            let base = head / heads * heads;
            let col = head % heads * 64;
            let vals = &v[base * stride + col..];
            // SAFETY: this task owns one complete, possibly interleaved,
            // output head. All source and destination spans were checked.
            unsafe {
                let ptr = result.ptr().add(base * output + col);
                attention_head::<R>(
                    tokens,
                    count,
                    [pitch, pitch],
                    [&q[head * output..], keys, vals],
                    scale,
                    ptr,
                );
            }
        });
    }
}

// SAFETY: Q and K are contiguous per head, V and dst cover 64 columns
// at their respective pitches. This task owns all count output rows.
vectorized! {
    #[inline]
    unsafe fn attention_head<const R: usize>(
        tokens: usize,
        count: usize,
        [value_pitch, output_pitch]: [usize; 2],
        [q, keys, vals]: [&[f32]; 3],
        scale: f32,
        dst: *mut f32,
    ) {
        let mut raw = [0.; 6 * 320];
        let mut scores = [0.; 6 * 320];
        for row in (0..count).step_by(R) {
            // Only this worker owns the head. Overlap the last tile
            // with its predecessor to keep every load within the head.
            let row = row.min(count - R);
            let offset = row * 64;
            let queries = &q[offset..][..R * 64];
            let raw = &mut raw[..R * tokens];
            // SAFETY: each tile has R whole rows. Single vectors
            // mask the key tail. Values fill one 64-column tile.
            unsafe {
                let full = tokens / 64 * 64;
                product_columns::<R, 4>(64, tokens, 0..full, queries, keys, raw);
                product_columns::<R, 1>(64, tokens, full..tokens, queries, keys, raw);
                if scale != 1. {
                    for x in raw.iter_mut() {
                        *x *= scale;
                    }
                }
                for (input, output) in raw
                    .chunks_exact(tokens)
                    .zip(scores.chunks_exact_mut(tokens))
                {
                    softmax_row::<false>(tokens, input, output);
                }
                let ptr = dst.add(row * output_pitch);
                write_columns::<R, 4>(
                    tokens,
                    [value_pitch, output_pitch],
                    0..64,
                    &scores,
                    vals,
                    ptr,
                );
            }
        }
    }
}

// Q and V are row-major, K is already transposed. A narrow value matrix
// may be padded to two full vectors, so keep its pitch separate from dst.
vectorized! {
    pub(in crate::cpu) fn attention_rows(
        [k, tokens, n]: [usize; 3],
        scale: f32,
        [q, keys, values]: [&[f32]; 3],
        dst: &mut [f32],
    ) {
        assert!(k > 0 && (16..=1024).contains(&tokens) && (16..=32).contains(&n));
        let rows = dst.len() / n;
        assert!(rows >= 8 && dst.len().is_multiple_of(n));
        assert!(rows.checked_mul(k) == Some(q.len()));
        assert!(tokens.checked_mul(k) == Some(keys.len()) && values.len() == tokens * 32);
        let mut raw = [0.; 8 * 1024];
        let mut probs = [0.; 8 * 1024];
        let mut result = [0.; 8 * 32];
        let raw = &mut raw[..8 * tokens];
        let probs = &mut probs[..8 * tokens];
        for start in (0..rows).step_by(8) {
            // Repeat part of the preceding tile for a short tail. All of
            // these rows belong to this worker and have identical inputs.
            let start = start.min(rows - 8);
            let a = &q[start * k..][..8 * k];
            // SAFETY: all three operands contain complete tiles as checked
            // above. The single-vector product masks a partial key row.
            unsafe {
                if tokens.is_multiple_of(32) {
                    product::<8, 2>(k, tokens, a, keys, raw);
                } else {
                    product::<8, 1>(k, tokens, a, keys, raw);
                }
                for x in raw.iter_mut() {
                    *x *= scale;
                }
                for (row, prob) in raw.chunks_exact(tokens).zip(probs.chunks_exact_mut(tokens)) {
                    softmax_row::<false>(tokens, row, prob);
                }
                product::<8, 2>(tokens, 32, probs, values, &mut result);
            }
            for (row, values) in dst[start*n..].chunks_exact_mut(n).zip(result.as_chunks::<32>().0) {
                row.copy_from_slice(&values[..n]);
            }
        }
    }
}

// Eight query rows fit in L1. Compute one head per task and keep the
// quadratic score matrix out of the arena.
vectorized! {
    pub(super) fn attention(
        tokens: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        scale: f32,
        dst: &mut [f32],
    ) {
        assert!((32..=1024).contains(&tokens) && tokens.is_multiple_of(32));
        let stride = 32 * tokens;
        assert!(dst.len().is_multiple_of(stride) && [q, k, v].iter().all(|x| x.len() >= dst.len()));
        dst.par_chunks_exact_mut(stride)
            .enumerate()
            .for_each(|(head, out)| {
                let start = head * stride;
                let keys = &k[start..start + stride];
                let vals = &v[start..start + stride];
                let mut transposed = [0.; 32 * 1024];
                for i in 0..tokens {
                    for j in 0..32 {
                        transposed[32 * i + j] = vals[j * tokens + i];
                    }
                }
                let mut raw = [0.; 8 * 1024];
                let mut scores = [0.; 8 * 1024];
                let mut result = [0.; 8 * 32];
                for row in (0..tokens).step_by(8) {
                    // SAFETY: tokens and 32 are whole panels. There are exactly
                    // eight rows per block, all inputs cover this entire head.
                    unsafe {
                        product::<8, 2>(32, tokens, &q[start + 32 * row..], keys, &mut raw);
                        for a in &mut raw[..8 * tokens] {
                            *a *= scale;
                        }
                        for (input, output) in raw[..8 * tokens]
                            .chunks_exact(tokens)
                            .zip(scores.chunks_exact_mut(tokens))
                        {
                            softmax_row::<false>(tokens, input, output);
                        }
                        product::<8, 2>(tokens, 32, &scores, &transposed, &mut result);
                    }
                    for j in 0..32 {
                        for i in 0..8 {
                            out[j * tokens + row + i] = result[i * 32 + j];
                        }
                    }
                }
            })
    }
}

// Reduce independent lanes first. Use a second pass over the centered
// values so high means do not swamp small differences in E[x²] - E[x]².
vectorized! {
    pub(super) fn normalize(
        width: usize,
        epsilon: f32,
        x: &[f32],
        scale: &[f32],
        bias: &[f32],
        dst: &mut [f32],
    ) {
        assert!(width > 0 && width.is_multiple_of(16));
        assert!(x.len() >= dst.len() && dst.len().is_multiple_of(width));
        assert!(scale.len() >= width && bias.len() >= width);
        dst.par_chunks_exact_mut(width)
            .zip(x.par_chunks_exact(width))
            .for_each(|(out, row)| {
                // SAFETY: the checks above cover all four slices for each full vector.
                unsafe {
                    let mut sum = v::zero();
                    for i in (0..width).step_by(16) {
                        sum = v::add(sum, v::load(row.as_ptr().add(i)));
                    }
                    let mean = v::splat(v::reduce_add(sum) / width as f32);
                    let centered = |i| v::sub(v::load(row.as_ptr().add(i)), mean);
                    let mut squares = v::zero();
                    for i in (0..width).step_by(16) {
                        let v = centered(i);
                        squares = v::fmadd(v, v, squares);
                    }
                    let var = v::reduce_add(squares) / width as f32;
                    let inv = v::splat((var + epsilon).sqrt().recip());
                    for i in (0..width).step_by(16) {
                        let v = v::mul(centered(i), inv);
                        let scaled = v::mul(v, v::load(scale.as_ptr().add(i)));
                        let shifted = v::add(scaled, v::load(bias.as_ptr().add(i)));
                        v::store(out.as_mut_ptr().add(i), shifted);
                    }
                }
            })
    }
}

// Accumulate the same 8x32 pointwise tile for both output layouts.
vectorized! {
    #[inline]
    unsafe fn pointwise(
        input: &[&[f32]],
        first: usize,
        width: usize,
        weights: *const f32,
        bias: [Block; 2],
    ) -> [[Block; 2]; 8] {
        let mut acc = [bias; 8];
        // SAFETY: the caller supplies eight complete input pixels in each
        // fragment and a full packed 32-column panel for all channels.
        unsafe {
            if v::NARROW {
                // Each half-panel fits four rows in native registers. Keep
                // the 8x32 result layout shared with the transpose below.
                for half in 0..2 {
                    for row in [0, 4] {
                        let mut sums = [bias[half]; 4];
                        for (s, x) in input.iter().enumerate() {
                            let pixels = std::array::from_fn(|r| {
                                x.as_ptr().add((first + row + r) * width)
                            });
                            let w = weights.add(s * width * 32 + half * 16);
                            column(&mut sums, pixels, width, |k| v::load(w.add(k * 32)));
                        }
                        for (r, value) in sums.into_iter().enumerate() {
                            acc[row + r][half] = value;
                        }
                    }
                }
                return acc;
            }
            for (s, x) in input.iter().enumerate() {
                let xp = x.as_ptr().add(first * width);
                let wp = weights.add(s * width * 32);
                for k in 0..width {
                    let lo = v::load(wp.add(k * 32));
                    let hi = v::load(wp.add(k * 32 + 16));
                    for (p, a) in acc.iter_mut().enumerate() {
                        let v = v::splat(*xp.add(p * width + k));
                        a[0] = v::fmadd(v, lo, a[0]);
                        a[1] = v::fmadd(v, hi, a[1]);
                    }
                }
            }
        }
        acc
    }
}

// Keep only sixteen pixels in flight. Two consecutive 8x32 products
// become two 16x16 transposes instead of a full NHWC intermediate.
vectorized! {
    pub(super) fn channels_first(
        c: Conv,
        x: &[f32],
        weights: &[f32],
        bias: &[f32],
        dst: &mut [f32],
    ) {
        const SLAB: usize = 256;
        let [batch, h, w, n] = c.output;
        let depth = c.input[3];
        let pixels = h.checked_mul(w).unwrap();
        let rows = batch.checked_mul(pixels).unwrap();
        assert!(pixels > 0 && pixels.is_multiple_of(16) && n >= 32 && n.is_multiple_of(16));
        assert!(depth > 0 && x.len() >= rows.checked_mul(depth).unwrap() && bias.len() >= n);
        assert_eq!(dst.len(), rows.checked_mul(n).unwrap());
        assert!(
            weights.len()
                >= n.checked_next_multiple_of(32)
                    .unwrap()
                    .checked_mul(depth)
                    .unwrap()
        );
        let slabs = pixels.div_ceil(SLAB);
        let panels = n.div_ceil(32);
        let out = Output(dst.as_mut_ptr());
        (0..batch * panels * slabs)
            .into_par_iter()
            .for_each(|task| {
                let b = task / slabs / panels;
                let j = task / slabs % panels * 32;
                let start = task % slabs * SLAB;
                let end = (start + SLAB).min(pixels);
                let blocks = (n - j).min(32) / 16;
                // SAFETY: tasks partition each sample into disjoint channel panels
                // and whole 16-pixel groups. Only the weights have a padded tail.
                unsafe {
                    let panel = weights.as_ptr().add(j * depth);
                    let mut initial = [v::zero(); 2];
                    for (v, a) in initial.iter_mut().take(blocks).enumerate() {
                        *a = v::load(bias.as_ptr().add(j + v * 16));
                    }
                    for p in (start..end).step_by(16) {
                        let mut tile = [[v::zero(); 16]; 2];
                        for base in [0, 8] {
                            let acc = pointwise(&[x], b * pixels + p + base, depth, panel, initial);
                            for (r, values) in acc.iter().enumerate() {
                                tile[0][base + r] = finish(values[0], c.activation);
                                tile[1][base + r] = finish(values[1], c.activation);
                            }
                        }
                        for (v, group) in tile.iter_mut().take(blocks).enumerate() {
                            heads::transpose16(group);
                            for (r, &values) in group.iter().enumerate() {
                                let offset = (b * n + j + v * 16 + r) * pixels + p;
                                v::store(out.ptr().add(offset), values);
                            }
                        }
                    }
                }
            });
    }
}

// 1x1 matrix product over one or more adjacent channel fragments.
vectorized! {
    pub(super) fn joined(
        c: Conv,
        input: &[&[f32]],
        weights: &[f32],
        bias: &[f32],
        dst: &mut [f32],
    ) {
        let ic = c.input[3];
        let oc = c.output[3];
        let rows = dst.len() / oc;
        let width = ic / input.len();
        assert!(
            input.len() * width == ic
                && input.iter().all(|v| v.len() >= rows * width)
                && oc.is_multiple_of(32)
                && weights.len() >= ic * oc
                && bias.len() >= oc
                && rows.is_multiple_of(8)
                && dst.len() == rows * oc
        );
        dst.par_chunks_exact_mut(8 * oc)
            .with_min_len(2)
            .enumerate()
            .for_each(|(i, out)| {
                // SAFETY: all eight rows have the same number of channels. Each
                // packed weight panel and each output store spans two full vectors.
                unsafe {
                    for j in (0..oc).step_by(32) {
                        let b = bias.as_ptr().add(j);
                        let initial = [v::load(b), v::load(b.add(16))];
                        let acc =
                            pointwise(input, i * 8, width, weights.as_ptr().add(j * ic), initial);
                        for (r, vals) in acc.iter().enumerate() {
                            let ptr = out.as_mut_ptr().add(r * oc + j);
                            v::store(ptr, finish(vals[0], c.activation));
                            v::store(ptr.add(16), finish(vals[1], c.activation));
                        }
                    }
                }
            });
    }
}

#[test]
fn narrow_panels_match_pixel_tiles_at_edges_and_batch_tails() {
    if !v::enabled() {
        return;
    }
    let data = |len: usize, seed: usize| {
        (0..len)
            .map(|i| ((i * seed + i / 11) % 113) as f32 * 0.013 - 0.68)
            .collect::<Vec<_>>()
    };
    for (input, kernel, stride, pad, activation) in [
        ([2, 6, 37, 16], [3, 3], [1, 1], [1, 1], Activation::Silu),
        ([3, 9, 65, 16], [3, 3], [2, 2], [1, 1], Activation::Sigmoid),
        ([2, 7, 67, 3], [3, 3], [1, 2], [0, 0], Activation::Relu),
        ([1, 5, 39, 1], [3, 3], [2, 1], [1, 0], Activation::Identity),
        ([2, 1, 1, 17], [7, 7], [1, 1], [3, 3], Activation::Identity),
        // One direct tile crosses a batch boundary. The last is partial.
        ([3, 1, 7, 11], [1, 1], [1, 1], [0, 0], Activation::Identity),
        ([2, 4, 9, 17], [1, 1], [2, 1], [0, 1], Activation::Relu),
        (
            [1, 1, 1, 4096],
            [1, 1],
            [1, 1],
            [0, 0],
            Activation::Identity,
        ),
        // A merged row would exceed the 4096-element zero buffer.
        (
            [3, 1, 3, 1366],
            [3, 3],
            [1, 1],
            [1, 0],
            Activation::Identity,
        ),
    ] {
        let [b, h, w, ic] = input;
        let [kh, kw] = kernel;
        let oh = (h + 2 * pad[0] - kh) / stride[0] + 1;
        let ow = (w + 2 * pad[1] - kw) / stride[1] + 1;
        for oc in [8, 16] {
            let c = Conv {
                input,
                output: [b, oh, ow, oc],
                groups: 1,
                kernel,
                stride,
                pad,
                activation,
            };
            assert!(wide(c));
            let x = data(b * h * w * ic, 5);
            // No padding at the end of the last filter row, bias or residual.
            let weights = data(kh * kw * ic * oc, 7);
            let bias = data(oc, 11);
            let n = b * oh * ow * oc;
            let skip = data(n, 17);
            let residual = matches!(activation, Activation::Identity).then_some(skip.as_slice());
            let mut expected = vec![0.; n];
            let mut out = vec![f32::NAN; n + 2];
            // SAFETY: feature detected, exact lengths, one panel per pixel.
            unsafe {
                for (p, pixel) in expected.chunks_exact_mut(oc).enumerate() {
                    if oc == 8 {
                        tile::<1, 1, true>(c, &x, &weights, &bias, pixel, p);
                    } else {
                        tile::<1, 1, false>(c, &x, &weights, &bias, pixel, p);
                    }
                }
                conv(c, &x, &weights, (&bias, residual), &mut out[1..=n]);
            }
            if let Some(extra) = residual {
                for (v, s) in expected.iter_mut().zip(extra) {
                    *v += s;
                }
            }
            assert!(out[0].is_nan() && out[n + 1].is_nan());
            for (i, (a, e)) in out[1..=n].iter().zip(expected).enumerate() {
                assert_eq!(a.to_bits(), e.to_bits(), "index {i} of {:?}", c.output);
            }
        }
    }
}

#[test]
fn narrow_products_mask_the_last_column_and_preserve_batch_boundaries() {
    if !v::enabled() {
        return;
    }
    for (m, k, n) in [
        (1, 65, 1),
        (3, 77, 2),
        (4, 95, 13),
        (8, 129, 3),
        (9, 64, 15),
        (16, 72, 8),
    ] {
        let x: Vec<_> = (0..3 * m * k).map(|i| (i % 31) as f32 / 13. - 1.).collect();
        let y: Vec<_> = (0..3 * k * n).map(|i| (i % 23) as f32 / 9. - 1.).collect();
        let len = 3 * m * n;
        let mut out = vec![991.; len + 2];
        // SAFETY: feature detected, three complete batches with a sentinel at each end.
        unsafe { matmul(m, k, n, &x, &y, &mut out[1..=len]) };
        assert_eq!([out[0], out[len + 1]], [991.; 2]);
        for i in 0..3 * m {
            for j in 0..n {
                let v = (0..k).fold(0., |s, t| s + x[i * k + t] * y[(i / m * k + t) * n + j]);
                assert_eq!(out[1 + i * n + j].to_bits(), v.to_bits());
            }
        }
    }
}

#[test]
fn narrow_panels_require_valid_taps_and_complete_weights() {
    let c = Conv {
        input: [1, 1, 1, 1],
        output: [1, 1, 1, 8],
        groups: 1,
        kernel: [1, 1],
        stride: [1, 1],
        pad: [0, 0],
        activation: Activation::Identity,
    };
    assert!(wide(c));
    assert!(!wide(Conv { groups: 2, ..c }));
    assert!(!wide(Conv {
        kernel: [5, 10],
        ..c
    }));
    assert!(!wide(Conv {
        input: [1, 1, 1, 4097],
        ..c
    }));
    assert!(!wide(Conv {
        output: [1, 1, 1, 7],
        ..c
    }));
    if v::enabled() {
        // SAFETY: feature detected. Length validation must precede all raw loads.
        assert!(
            std::panic::catch_unwind(|| unsafe {
                conv(c, &[1.], &[1.; 7], (&[0.; 8], None), &mut [0.; 8]);
            })
            .is_err()
        );
    }
}
