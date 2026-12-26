//! Compute two RGB downsampling layers with a three-row buffer per worker.
//! Skip the NHWC input transpose and the full intermediate feature map.
use super::*;

struct Layer {
    w: Vec<f32>,
    b: Vec<f32>,
    act: Activation,
}

impl Layer {
    fn check<'a>(p: &'a Plan, s: &Step) -> Option<(Conv, &'a [f32], &'a [f32])> {
        let Op::Conv(c) = s.op else { return None };
        let &[x, w, b] = s.src.as_slice() else {
            return None;
        };
        let [batch, h, width, ic] = c.input;
        let oc = c.output[3];
        let w = p.slots.get(w)?.initial.as_deref()?;
        let b = p.slots.get(b)?.initial.as_deref()?;
        let size = |dims: [usize; 4]| dims.into_iter().try_fold(1usize, usize::checked_mul);
        (c.groups == 1
            && matches!((c.kernel, c.pad), ([3, 3], [1, 1]) | ([6, 6], [2, 2]))
            && c.stride == [2, 2]
            && c.output == [batch, h / 2, width / 2, oc]
            && p.slots.get(x)?.size == size(c.input)?
            && s.len == size(c.output)?
            && p.slots.get(s.dst)?.size == s.len
            && w.len() == size([c.kernel[0], c.kernel[1], ic, oc])?
            && b.len() == oc
            && safe_padding(c, &p.slots, &s.src))
        .then_some((c, w, b))
    }

    // Store each output panel in tap, input channel, output lane order.
    fn pack((c, w, b): (Conv, &[f32], &[f32]), lanes: usize) -> Self {
        let mut packed = Vec::with_capacity(w.len());
        if b.len() == lanes {
            packed.extend_from_slice(w);
        } else {
            for col in (0..b.len()).step_by(lanes) {
                for row in w.chunks_exact(b.len()) {
                    packed.extend_from_slice(&row[col..col + lanes]);
                }
            }
        }
        Self {
            w: packed,
            b: b.to_vec(),
            act: c.activation,
        }
    }
}

pub(in crate::cpu) struct Planar {
    shape: [usize; 4],
    kernel: usize,
    first: Layer,
    second: Layer,
}

impl Planar {
    pub(in crate::cpu) fn take(plan: &mut Plan, transform: &Op) -> Option<Self> {
        let Op::Permute { shape, strides } = transform else {
            return None;
        };
        let [a, b, ..] = plan.steps.as_slice() else {
            return None;
        };
        let (one, w1, b1) = Layer::check(plan, a)?;
        let (two, w2, b2) = Layer::check(plan, b)?;
        let [_, h, w, ic] = one.input;
        let middle = one.output[3];
        if a.src[0] != plan.input
            || b.src[0] != a.dst
            || ic != 3
            || one.output != two.input
            || two.kernel != [3, 3]
            || !(16..=4096).contains(&middle)
            || !middle.is_multiple_of(16)
            || two.output[3] == 0
            || !two.output[3].is_multiple_of(32)
            || w < 32
            || !h.is_multiple_of(4)
            || one.input[0] * (h / 4) < 2
            || !w.is_multiple_of(32)
            || (w / 2 + 1).checked_mul(middle)?.checked_mul(3)? > MAX_ELEMENTS
            || shape.as_slice() != one.input
            || strides.as_slice() != [3 * h * w, w, 1, h * w]
        {
            return None;
        }
        let uses = plan.uses();
        if uses[plan.input] != 1 || uses[a.dst] != 1 {
            return None;
        }
        let first = Layer::pack((one, w1, b1), 16);
        let second = Layer::pack((two, w2, b2), 32);
        plan.input = b.dst;
        plan.steps.drain(..2);
        Some(Self {
            shape: one.input,
            kernel: one.kernel[0],
            first,
            second,
        })
    }
    // Bound the sum of all ring buffers by the eliminated feature map.
    // Very short images may have fewer useful stripes than pool threads.
    fn workers(&self, available: usize) -> usize {
        let [b, h, w, _] = self.shape;
        let eliminated = b * (h / 2) * (w / 2) * self.first.b.len();
        available.min(eliminated.min(MAX_ELEMENTS) / self.work())
    }

    pub(in crate::cpu) fn scratch_len(&self, threads: usize) -> usize {
        self.work() * self.workers(threads)
    }

    fn work(&self) -> usize {
        (self.shape[2] / 2 + 1) * self.first.b.len() * 3
    }
    vectorized! {
        fn outer(&self, x: &[f32], y: usize, dst: &mut [f32]) {
            match (self.kernel, self.first.b.len()) {
                (3, 16) => self.outer_panels::<3, 1, true>(x, y, dst, 0),
                (3, _) => self.outer_wide::<3>(x, y, dst),
                (6, _) => self.outer_wide::<6>(x, y, dst),
                _ => unreachable!(),
            }
        }
    }

    vectorized! {
        fn outer_wide<const K: usize>(&self, x: &[f32], y: usize, dst: &mut [f32]) {
            // Pair adjacent 16-channel panels to share RGB broadcasts. One
            // complete panel can remain when the width is not divisible by 32.
            let channels = self.first.b.len();
            let end = channels / 32 * 32;
            for channel in (0..end).step_by(32) {
                self.outer_panels::<K, 2, false>(x, y, dst, channel);
            }
            if end != channels {
                self.outer_panels::<K, 1, false>(x, y, dst, end);
            }
        }
    }

    vectorized! {
        fn outer_panels<const K: usize, const V: usize, const SINGLE: bool>(
            &self,
            x: &[f32],
            y: usize,
            dst: &mut [f32],
            channel: usize,
        ) {
            let [_, h, w, _] = self.shape;
            let plane = h * w;
            let channels = if SINGLE { 16 } else { self.first.b.len() };
            let pad = if K == 3 { 1 } else { 2 };
            // SAFETY: take verified full 16-channel panels, W divisible by
            // 32 and exactly three input planes. Check both ends of a strip
            // because the six-tap window can extend past the right edge.
            unsafe {
                let init: [_; V] =
                    std::array::from_fn(|v| v::load(self.first.b.as_ptr().add(channel + 16 * v)));
                for a in (0..w / 2).step_by(PIXELS) {
                    let mut sums = [init; PIXELS];
                    for r in 0..K {
                        let iy = (2 * y + r).wrapping_sub(pad);
                        for t in 0..K {
                            let ix = (2 * a + t).wrapping_sub(pad);
                            for c in 0..3 {
                                let kernel: [_; V] = std::array::from_fn(|v| {
                                    v::load(self.first.w.as_ptr().add(
                                        (channel + 16 * v) * K * K * 3 + ((r * K + t) * 3 + c) * 16,
                                    ))
                                });
                                if iy >= h || ix >= w - 2 * (PIXELS - 1) {
                                    for (p, s) in sums.iter_mut().enumerate() {
                                        let col = ix.wrapping_add(2 * p);
                                        let value = if iy < h && col < w {
                                            x[c * plane + iy * w + col]
                                        } else {
                                            0.
                                        };
                                        let value = v::splat(value);
                                        for i in 0..V {
                                            s[i] = v::fmadd(value, kernel[i], s[i]);
                                        }
                                    }
                                } else {
                                    let ptr = x.as_ptr().add(c * plane + iy * w + ix);
                                    for (p, s) in sums.iter_mut().enumerate() {
                                        let value = v::splat(*ptr.add(2 * p));
                                        for i in 0..V {
                                            s[i] = v::fmadd(value, kernel[i], s[i]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (p, s) in sums.into_iter().enumerate() {
                        for (i, value) in s.into_iter().enumerate() {
                            v::store(
                                dst.as_mut_ptr()
                                    .add((a + p + 1) * channels + channel + 16 * i),
                                finish(value, self.first.act),
                            );
                        }
                    }
                }
            }
        }
    }

    vectorized! {
        fn inner(&self, window: &[&mut [f32]; 3], dst: &mut [f32]) {
            if self.first.b.len() == 16 && self.second.b.len() == 32 {
                self.inner_panels::<true>(window, dst);
            } else {
                self.inner_panels::<false>(window, dst);
            }
        }
    }

    vectorized! {
        fn inner_panels<const SINGLE: bool>(&self, window: &[&mut [f32]; 3], dst: &mut [f32]) {
            let ic = if SINGLE { 16 } else { self.first.b.len() };
            let oc = if SINGLE { 32 } else { self.second.b.len() };
            let depth = 3 * ic;
            // SAFETY: rows are prefixed with a zero pixel. Width is a multiple of
            // eight, so the final three-pixel tap ends at the end of the last row.
            // Each packed filter panel holds 3 * depth full vectors of 32 values.
            unsafe {
                for col in (0..oc).step_by(32) {
                    let b = self.second.b.as_ptr().add(col);
                    let init = [v::load(b), v::load(b.add(16))];
                    let weights = self.second.w.as_ptr().add(col * 3 * depth);
                    // A 32-channel pixel occupies four YMM or eight NEON registers.
                    const ROWS: usize = if v::NARROW { 2 } else { 8 };
                    for (p, out) in dst.chunks_exact_mut(ROWS * oc).enumerate() {
                        let mut acc = [init; ROWS];
                        for (r, src) in window.iter().enumerate() {
                            let x = src.as_ptr().add(p * ROWS * 2 * ic);
                            for i in 0..depth {
                                let ptr = weights.add((r * depth + i) * 32);
                                let lo = v::load(ptr);
                                let hi = v::load(ptr.add(16));
                                for (j, a) in acc.iter_mut().enumerate() {
                                    let v = v::splat(*x.add(j * 2 * ic + i));
                                    a[0] = v::fmadd(lo, v, a[0]);
                                    a[1] = v::fmadd(hi, v, a[1]);
                                }
                            }
                        }
                        for (sums, chunk) in acc.into_iter().zip(out.chunks_exact_mut(oc)) {
                            let ptr = chunk.as_mut_ptr().add(col);
                            v::store(ptr, finish(sums[0], self.second.act));
                            v::store(ptr.add(16), finish(sums[1], self.second.act));
                        }
                    }
                }
            }
        }
    }

    vectorized! {
        pub(in crate::cpu) fn run(&self, x: &[f32], dst: &mut [f32], scratch: &mut [f32]) {
            let [batch, h, w, _] = self.shape;
            let plane = h * w;
            assert_eq!(x.len(), batch * 3 * plane);
            let line = w / 4 * self.second.b.len();
            let rows = batch * (h / 4);
            let workers = self.workers(rayon::current_num_threads());
            let stripe = rows.div_ceil(workers);
            let dst = &mut dst[..rows * line];
            let span = self.work();
            assert!(scratch.len() >= span * workers);
            dst.par_chunks_mut(stripe * line)
                .zip(scratch.par_chunks_exact_mut(span))
                .enumerate()
                .for_each(|(i, (part, temp))| {
                    temp.fill(0.);
                    let (top, rest) = temp.split_at_mut(span / 3);
                    let (mid, bot) = rest.split_at_mut(span / 3);
                    let mut window = [top, mid, bot];
                    for (j, out) in part.chunks_exact_mut(line).enumerate() {
                        let row = i * stripe + j;
                        let y = row % (h / 4);
                        let sample = row / (h / 4);
                        let input = &x[sample * 3 * plane..];
                        {
                            if y == 0 {
                                window[0].fill(0.);
                            } else if j == 0 {
                                self.outer(input, 2 * y - 1, window[0]);
                            }
                            self.outer(input, 2 * y, window[1]);
                            self.outer(input, 2 * y + 1, window[2]);
                            self.inner(&window, out);
                        }
                        window.swap(0, 2);
                    }
                });
        }
    }
}
const PIXELS: usize = if v::NARROW { 4 } else { 8 };

#[test]
fn stripes_cannot_exceed_tensor_limit_after_batch_expansion() {
    let empty = || Layer {
        w: vec![],
        b: vec![0.; 16],
        act: Activation::Identity,
    };
    let stem = Planar {
        shape: [8, 4, 2_621_440, 3],
        kernel: 3,
        first: empty(),
        second: empty(),
    };
    assert_eq!(stem.workers(8), 4);
    assert!(stem.scratch_len(8) <= MAX_ELEMENTS);
}
