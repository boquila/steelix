use crate::{Result, backend::*, value::Tensor};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
mod simd;

pub struct Cpu {
    pub threads: usize,
}
impl Default for Cpu {
    fn default() -> Self {
        Self {
            threads: std::thread::available_parallelism().map_or(1, |n| n.get().min(8)),
        }
    }
}
struct Runner {
    pool: rayon::ThreadPool,
    slots: Vec<Vec<f32>>,
    steps: Vec<Step>,
    input: usize,
    outputs: Vec<usize>,
}
impl Backend for Cpu {
    fn compile(&self, p: &Plan) -> Result<Box<dyn Executable>> {
        Ok(Box::new(Runner {
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(self.threads)
                .build()?,
            slots: p
                .slots
                .iter()
                .map(|s| s.initial.clone().unwrap_or_else(|| vec![0.; s.size]))
                .collect(),
            steps: p.steps.clone(),
            input: p.input,
            outputs: p.outputs.clone(),
        }))
    }
}
impl Executable for Runner {
    fn device_name(&self) -> &str {
        "CPU"
    }
    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        self.pool.install(|| {
            self.slots[self.input][..input.len()].copy_from_slice(input);
            for s in &self.steps {
                let (left, right) = self.slots.split_at_mut(s.dst);
                let (dst, right) = right.split_first_mut().unwrap();
                let src = |i: usize| -> &[f32] {
                    let j = s.src[i];
                    if j < s.dst {
                        &left[j]
                    } else {
                        &right[j - s.dst - 1]
                    }
                };
                execute(&s.op, src, &mut dst[..s.len]);
            }
            for (out, &id) in outputs.iter_mut().zip(&self.outputs) {
                let n = out.data.len();
                out.data.copy_from_slice(&self.slots[id][..n]);
            }
        });
        Ok(())
    }
}

fn activate(a: Activation, v: f32) -> f32 {
    match a {
        Activation::Identity => v,
        Activation::Sigmoid => 1. / (1. + (-v).exp()),
        Activation::Silu => v / (1. + (-v).exp()),
        Activation::Relu => v.max(0.),
    }
}
fn index(mut i: usize, shape: &[usize], strides: &[usize]) -> usize {
    let mut j = 0;
    for (&d, &s) in shape.iter().zip(strides).rev() {
        j += i % d * s;
        i /= d;
    }
    j
}
fn execute<'a>(op: &Op, src: impl Fn(usize) -> &'a [f32], dst: &mut [f32]) {
    let x = src(0);
    match *op {
        Op::Conv(c) => conv(c, x, src(1), src(2), dst),
        Op::Unary(a) => {
            dst.par_iter_mut()
                .with_min_len(16384)
                .zip(x)
                .for_each(|(o, &v)| *o = activate(a, v));
        }
        Op::Binary {
            kind,
            ref shape,
            ref a,
            ref b,
        } => {
            let y = src(1);
            let f = |v: f32, w: f32| match kind {
                Binary::Add => v + w,
                Binary::Sub => v - w,
                Binary::Mul => v * w,
                Binary::Div => v / w,
            };
            let direct = |s: &[usize]| {
                s.iter()
                    .zip(shape)
                    .all(|(&stride, &len)| stride != 0 || len == 1)
            };
            if direct(a) && direct(b) {
                dst.par_iter_mut()
                    .with_min_len(16384)
                    .zip(x)
                    .zip(y)
                    .for_each(|((o, &v), &w)| *o = f(v, w));
            } else if direct(a) && b.iter().all(|&i| i == 0) {
                let w = y[0];
                dst.par_iter_mut()
                    .with_min_len(16384)
                    .zip(x)
                    .for_each(|(o, &v)| *o = f(v, w));
            } else {
                dst.par_iter_mut()
                    .with_min_len(2048)
                    .enumerate()
                    .for_each(|(i, o)| *o = f(x[index(i, shape, a)], y[index(i, shape, b)]));
            }
        }
        Op::Permute {
            ref shape,
            ref strides,
        } => {
            let last = shape.len().saturating_sub(1);
            let width = shape.last().copied().unwrap_or(1);
            let stride = strides.last().copied().unwrap_or(1);
            dst.par_chunks_mut(width)
                .with_min_len((4096 / width).max(1))
                .enumerate()
                .for_each(|(row, out)| {
                    let base = index(row, &shape[..last], &strides[..last]);
                    if stride == 1 {
                        out.copy_from_slice(&x[base..base + width])
                    } else {
                        for (j, v) in out.iter_mut().enumerate() {
                            *v = x[base + j * stride];
                        }
                    }
                });
        }
        Op::Copy {
            rows,
            width,
            from,
            to,
            src_pitch,
            dst_pitch,
        } => {
            if rows == 1 {
                dst[to..to + width]
                    .par_chunks_mut(32768)
                    .zip(x[from..from + width].par_chunks(32768))
                    .for_each(|(o, v)| o.copy_from_slice(v));
            } else {
                dst.par_chunks_mut(dst_pitch)
                    .with_min_len((8192 / dst_pitch).max(1))
                    .enumerate()
                    .for_each(|(i, row)| {
                        let start = i * src_pitch + from;
                        row[to..to + width].copy_from_slice(&x[start..start + width]);
                    });
            }
        }
        Op::Resize {
            input: [_, _, w, c],
            scale: [sy, sx],
        } => {
            dst.par_chunks_mut(w * sx * c)
                .enumerate()
                .for_each(|(i, row)| {
                    let start = i / sy * w * c;
                    for (j, p) in row.chunks_exact_mut(c).enumerate() {
                        let k = start + j / sx * c;
                        p.copy_from_slice(&x[k..k + c]);
                    }
                });
        }
        Op::MaxPool {
            input: [_, h, w, c],
            output: [_, oh, ow, _],
            kernel: [kh, kw],
            stride: [sy, sx],
            pad: [py, px],
        } => {
            dst.par_chunks_mut(ow * c).enumerate().for_each(|(i, row)| {
                for (j, p) in row.chunks_exact_mut(c).enumerate() {
                    p.fill(f32::NEG_INFINITY);
                    for y in (i % oh * sy).saturating_sub(py)
                        ..(i % oh * sy + kh).saturating_sub(py).min(h)
                    {
                        for u in
                            (j * sx).saturating_sub(px)..(j * sx + kw).saturating_sub(px).min(w)
                        {
                            let k = ((i / oh * h + y) * w + u) * c;
                            for (v, &t) in p.iter_mut().zip(&x[k..k + c]) {
                                *v = v.max(t)
                            }
                        }
                    }
                }
            });
        }
        Op::MatMul { m, k, n } => {
            let y = src(1);
            dst.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
                row.fill(0.);
                for l in 0..k {
                    let start = (i / m * k + l) * n;
                    let a = x[i * k + l];
                    for (o, &b) in row.iter_mut().zip(&y[start..start + n]) {
                        *o += a * b
                    }
                }
            });
        }
        Op::GlobalAveragePool { spatial } => {
            dst.par_iter_mut()
                .zip(x.par_chunks_exact(spatial))
                .for_each(|(v, row)| {
                    *v = row.iter().sum::<f32>() / spatial as f32;
                });
        }
        Op::Softmax { axis, inner } => {
            dst.par_chunks_mut(axis * inner)
                .enumerate()
                .for_each(|(i, row)| {
                    let input = &x[i * axis * inner..];
                    for j in 0..inner {
                        let mut max = f32::NEG_INFINITY;
                        for k in 0..axis {
                            max = max.max(input[k * inner + j]);
                        }
                        let mut sum = 0.;
                        for k in 0..axis {
                            let p = k * inner + j;
                            row[p] = (input[p] - max).exp();
                            sum += row[p];
                        }
                        for k in 0..axis {
                            row[k * inner + j] /= sum;
                        }
                    }
                });
        }
    }
}

fn conv(c: Conv, x: &[f32], weights: &[f32], bias: &[f32], dst: &mut [f32]) {
    let [_, h, w, ic] = c.input;
    let [_, oh, ow, oc] = c.output;
    let [kh, kw] = c.kernel;
    let [sy, sx] = c.stride;
    let [py, px] = c.pad;
    if oc == 1 && c.kernel == [1, 1] && c.stride == [1, 1] && c.pad == [0, 0] && (h, w) == (oh, ow)
    {
        dst.par_iter_mut()
            .with_min_len(512)
            .zip(x.par_chunks_exact(ic))
            .for_each(|(v, row)| {
                let sum = row
                    .iter()
                    .zip(weights)
                    .fold(bias[0], |a, (&x, &w)| a + x * w);
                *v = activate(c.activation, sum);
            });
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f")
        && (oc.is_multiple_of(16) && (c.groups == 1 || c.groups == ic && ic == oc)
            || oc == 8 && c.groups == 1)
    {
        // SAFETY: the CPU supports the target feature and the kernel masks 8-channel tails.
        unsafe { simd::conv(c, x, weights, bias, dst) }
        return;
    }
    let cin = ic / c.groups;
    let cout = oc / c.groups;
    dst.par_chunks_mut(ow * oc)
        .enumerate()
        .for_each(|(i, row)| {
            for (j, p) in row.chunks_exact_mut(oc).enumerate() {
                p.copy_from_slice(&bias[..oc]);
                for r in 0..kh {
                    let y = (i % oh * sy + r).wrapping_sub(py);
                    if y >= h {
                        continue;
                    }
                    for s in 0..kw {
                        let u = (j * sx + s).wrapping_sub(px);
                        if u >= w {
                            continue;
                        }
                        let base = ((i / oh * h + y) * w + u) * ic;
                        for g in 0..c.groups {
                            for k in 0..cin {
                                let a = x[base + g * cin + k];
                                let off = ((r * kw + s) * cin + k) * oc + g * cout;
                                for (v, &b) in p[g * cout..(g + 1) * cout]
                                    .iter_mut()
                                    .zip(&weights[off..off + cout])
                                {
                                    *v += a * b
                                }
                            }
                        }
                    }
                }
                for v in p {
                    *v = activate(c.activation, *v);
                }
            }
        });
}
