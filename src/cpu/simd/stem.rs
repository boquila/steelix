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
        let &[_, w, b] = s.src.as_slice() else {
            return None;
        };
        let [batch, h, width, ic] = c.input;
        let oc = c.output[3];
        let w = p.slots[w].initial.as_ref()?;
        let b = p.slots[b].initial.as_ref()?;
        (c.groups == 1
            && c.kernel == [3, 3]
            && c.stride == [2, 2]
            && c.pad == [1, 1]
            && c.output == [batch, h / 2, width / 2, oc]
            && s.len == c.output.iter().product::<usize>()
            && w.len() == 9 * ic * oc
            && b.len() == oc)
            .then_some((c, w, b))
    }
}

pub(in crate::cpu) struct Planar {
    shape: [usize; 4],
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
        if a.src[0] != plan.input
            || b.src[0] != a.dst
            || ic != 3
            || one.output != two.input
            || one.output[3] != 16
            || two.output[3] != 32
            || !(w / 2).is_multiple_of(PIXELS)
            || !h.is_multiple_of(4)
            || one.input[0] * (h / 4) < 2
            || !w.is_multiple_of(32)
            || (w / 2 + 1) * 16 * 3 > MAX_ELEMENTS
            || shape.as_slice() != one.input
            || strides.as_slice() != [3 * h * w, w, 1, h * w]
        {
            return None;
        }
        let uses = plan.uses();
        if uses[plan.input] != 1 || uses[a.dst] != 1 {
            return None;
        }
        let first = Layer {
            w: w1.to_vec(),
            b: b1.to_vec(),
            act: one.activation,
        };
        let second = Layer {
            w: w2.to_vec(),
            b: b2.to_vec(),
            act: two.activation,
        };
        plan.input = b.dst;
        plan.steps.drain(..2);
        Some(Self {
            shape: one.input,
            first,
            second,
        })
    }
    // Bound the sum of all ring buffers by the eliminated feature map.
    // Very short images may have fewer useful stripes than pool threads.
    fn workers(&self, available: usize) -> usize {
        let [b, h, w, _] = self.shape;
        let eliminated = b * (h / 2) * (w / 2) * 16;
        available.min(eliminated.min(MAX_ELEMENTS) / self.work())
    }

    pub(in crate::cpu) fn scratch_len(&self, threads: usize) -> usize {
        self.work() * self.workers(threads)
    }

    fn work(&self) -> usize {
        (self.shape[2] / 2 + 1) * 16 * 3
    }
    #[target_feature(enable = "avx512f")]
    fn outer(&self, x: &[f32], y: usize, dst: &mut [f32]) {
        let [_, h, w, _] = self.shape;
        let plane = h * w;
        for a in (0..w / 2).step_by(PIXELS) {
            // SAFETY: take() verified even H, W divisible by 32 and
            // complete vectors of 16 channels at every kernel tap.
            unsafe {
                let mut sums = [_mm512_loadu_ps(self.first.b.as_ptr()); PIXELS];
                for r in 0..3 {
                    let iy = (2 * y + r).wrapping_sub(1);
                    for t in 0..3 {
                        let ix = 2 * a + t;
                        for c in 0..3 {
                            let kernel = _mm512_loadu_ps(
                                self.first.w.as_ptr().add(((r * 3 + t) * 3 + c) * 16),
                            );
                            if iy >= h || ix == 0 {
                                for (p, s) in sums.iter_mut().enumerate() {
                                    let col = (ix + 2 * p).wrapping_sub(1);
                                    let value = if iy < h && col < w {
                                        x[c * plane + iy * w + col]
                                    } else {
                                        0.
                                    };
                                    *s = _mm512_fmadd_ps(_mm512_set1_ps(value), kernel, *s);
                                }
                            } else {
                                let ptr = x.as_ptr().add(c * plane + iy * w + (ix - 1));
                                for (p, s) in sums.iter_mut().enumerate() {
                                    *s = _mm512_fmadd_ps(
                                        _mm512_set1_ps(*ptr.add(2 * p)),
                                        kernel,
                                        *s,
                                    );
                                }
                            }
                        }
                    }
                }
                for (p, s) in sums.into_iter().enumerate() {
                    _mm512_storeu_ps(
                        dst.as_mut_ptr().add((a + p + 1) * 16),
                        finish(s, self.first.act),
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    fn inner(&self, window: &[&mut [f32]; 3], dst: &mut [f32]) {
        // SAFETY: rows are prefixed with a zero pixel. Width is a multiple of
        // eight, so the final three-pixel tap ends at the end of the last row.
        unsafe {
            let b = self.second.b.as_ptr();
            let init = [_mm512_loadu_ps(b), _mm512_loadu_ps(b.add(16))];
            for (p, out) in dst.as_chunks_mut::<{ 8 * 32 }>().0.iter_mut().enumerate() {
                let mut acc = [init; 8];
                for (r, src) in window.iter().enumerate() {
                    let x = src.as_ptr().add(p * 8 * 32);
                    for i in 0..48 {
                        let ptr = self.second.w.as_ptr().add((r * 48 + i) * 32);
                        let lo = _mm512_loadu_ps(ptr);
                        let hi = _mm512_loadu_ps(ptr.add(16));
                        for (j, a) in acc.iter_mut().enumerate() {
                            let v = _mm512_set1_ps(*x.add(j * 32 + i));
                            a[0] = _mm512_fmadd_ps(lo, v, a[0]);
                            a[1] = _mm512_fmadd_ps(hi, v, a[1]);
                        }
                    }
                }
                for (sums, chunk) in acc.into_iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
                    _mm512_storeu_ps(chunk.as_mut_ptr(), finish(sums[0], self.second.act));
                    _mm512_storeu_ps(chunk.as_mut_ptr().add(16), finish(sums[1], self.second.act));
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(in crate::cpu) fn run(&self, x: &[f32], dst: &mut [f32], scratch: &mut [f32]) {
        let [batch, h, w, _] = self.shape;
        let plane = h * w;
        assert_eq!(x.len(), batch * 3 * plane);
        let line = w / 4 * 32;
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
const PIXELS: usize = 8;

#[test]
fn stripes_cannot_exceed_tensor_limit_after_batch_expansion() {
    let empty = || Layer {
        w: vec![],
        b: vec![],
        act: Activation::Identity,
    };
    let stem = Planar {
        shape: [8, 4, 2_621_440, 3],
        first: empty(),
        second: empty(),
    };
    assert_eq!(stem.workers(8), 4);
    assert!(stem.scratch_len(8) <= MAX_ELEMENTS);
}
