use crate::{Result, backend::*, value::Tensor};
use rayon::prelude::*;
#[cfg(target_arch = "x86_64")]
pub(crate) mod attention;
mod ops;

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
    specialized: Vec<bool>,
    input: usize,
    outputs: Vec<usize>,
}
impl Backend for Cpu {
    #[cfg(target_arch = "x86_64")]
    fn compile_imported(&self, mut plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        if is_x86_feature_detected!("avx512f") {
            attention::fuse(&mut plan.0);
        }
        self.compile_owned(plan.finish())
    }

    fn compile(&self, p: &Plan) -> Result<Box<dyn Executable>> {
        self.compile_owned(p.clone())
    }
    #[allow(unused_mut)]
    fn compile_owned(&self, mut p: Plan) -> Result<Box<dyn Executable>> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(self.threads)
            .build()?;
        let mut specialized = vec![false; p.steps.len()];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            let mut uses = vec![0; p.slots.len()];
            for &id in p.steps.iter().flat_map(|s| &s.src).chain(&p.outputs) {
                uses[id] += 1;
            }
            let mut shared = std::collections::HashMap::new();
            for (index, s) in p.steps.iter_mut().enumerate() {
                let projection = match s.op {
                    Op::MatMul { m, k, n } => Some((m, k, n)),
                    Op::MaxProjection { rows, k, n }
                        if n > 0 && rows == 64 && s.len.is_multiple_of(n) =>
                    {
                        Some((s.len / n, k, n))
                    }
                    _ => None,
                };
                if let Some((m, k, n)) = projection
                    && n >= 32
                    && (m >= 8 || matches!(s.op, Op::MaxProjection { .. }))
                    && uses[s.src[1]] == 1
                    && let Some(weights) = &p.slots[s.src[1]].initial
                    && k > 0
                    && k.checked_mul(n) == Some(weights.len())
                    && m.checked_mul(n) == Some(s.len)
                    && let Some(capacity) = n
                        .checked_next_multiple_of(32)
                        .and_then(|v| v.checked_mul(k))
                {
                    let mut panels = vec![0.; capacity];
                    pool.install(|| {
                        panels
                            .par_chunks_exact_mut(32 * k)
                            .with_min_len(8)
                            .enumerate()
                            .for_each(|(i, panel)| {
                                let width = (n - i * 32).min(32);
                                for (row, v) in panel.as_chunks_mut::<32>().0.iter_mut().enumerate()
                                {
                                    let start = row * n + i * 32;
                                    v[..width].copy_from_slice(&weights[start..start + width]);
                                }
                            })
                    });
                    p.slots[s.src[1]].initial = Some(panels);
                    specialized[index] = true;
                }
                if let Op::Conv(c) = s.op {
                    if c.groups != 1 {
                        specialized[index] = c.groups == c.input[3] && c.groups == c.output[3];
                        continue;
                    }
                    if !c.output[3].is_multiple_of(8) && !simd::wide(c) {
                        continue;
                    }
                    let id = s.src[1];
                    let Some(weights) = p.slots[id].initial.as_deref() else {
                        // Custom plans may supply weights at runtime. Keep their original layout.
                        continue;
                    };
                    specialized[index] = true;
                    if let Some(&slot) = shared.get(&(id, c.output[3], simd::wide(c))) {
                        s.src[1] = slot;
                        continue;
                    }
                    let n = c.output[3];
                    let width = if simd::wide(c) || n.is_multiple_of(32) {
                        32
                    } else if n.is_multiple_of(16) {
                        16
                    } else {
                        8
                    };
                    let rows = weights.len() / n;
                    let mut panels = vec![0.; rows * n.next_multiple_of(width)];
                    for (j, block) in panels.chunks_exact_mut(width * rows).enumerate() {
                        for (row, v) in block.chunks_exact_mut(width).enumerate() {
                            let start = row * n + j * width;
                            let len = (n - j * width).min(width);
                            v[..len].copy_from_slice(&weights[start..start + len]);
                        }
                    }
                    if uses[id] == 1 {
                        p.slots[id].initial = Some(panels);
                    } else {
                        // Other consumers may require the original layout.
                        s.src[1] = p.slots.len();
                        shared.insert((id, n, simd::wide(c)), s.src[1]);
                        p.slots.push(Slot {
                            size: panels.len(),
                            initial: Some(panels),
                        });
                    }
                }
            }
        }
        let slots = p
            .slots
            .into_iter()
            .map(|s| s.initial.unwrap_or_else(|| vec![0.; s.size]))
            .collect();
        Ok(Box::new(Runner {
            pool,
            slots,
            steps: p.steps,
            specialized,
            input: p.input,
            outputs: p.outputs,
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
            for (s, &_specialized) in self.steps.iter().zip(&self.specialized) {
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
                #[cfg(target_arch = "x86_64")]
                if _specialized {
                    // SAFETY: only AVX-512 hosts select these kernels at load time.
                    unsafe {
                        match s.op {
                            Op::Conv(c) => simd::conv(c, src(0), src(1), src(2), &mut dst[..s.len]),
                            Op::MatMul { m, k, n } => {
                                simd::linear::<false>(m, k, n, src(0), src(1), &mut dst[..s.len])
                            }
                            Op::MaxProjection { rows, k, n } => simd::linear::<true>(
                                s.len / n * rows,
                                k,
                                n,
                                src(0),
                                src(1),
                                &mut dst[..s.len],
                            ),
                            _ => unreachable!(),
                        }
                    }
                    continue;
                }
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
pub(crate) fn execute<'a>(op: &Op, src: impl Fn(usize) -> &'a [f32], dst: &mut [f32]) {
    let x = src(0);
    match *op {
        Op::Reduce { .. }
        | Op::LayerNorm { .. }
        | Op::Gather { .. }
        | Op::GatherElements { .. }
        | Op::TopK { .. }
        | Op::Remap { .. }
        | Op::Upsample { .. }
        | Op::DepthTranspose { .. }
        | Op::Frames { .. }
        | Op::Fourier { .. }
        | Op::Map(_) => ops::execute(op, src, dst),
        Op::Conv(c) => conv(c, x, src(1), src(2), dst),
        Op::Unary(a) => {
            #[cfg(target_arch = "x86_64")]
            if matches!(a, Activation::Silu | Activation::Sigmoid)
                && dst.len().is_multiple_of(16)
                && is_x86_feature_detected!("avx512f")
            {
                // SAFETY: CPU capability checked above, full vectors only.
                unsafe { simd::sigmoid(a, x, dst) };
                return;
            }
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
                Binary::IntDiv => (v / w).trunc(),
                Binary::Max => v.max(w),
                Binary::Pow => {
                    if w == 2. {
                        v * v
                    } else {
                        v.powf(w)
                    }
                }
                Binary::GreaterEqual => (v >= w) as u8 as f32,
                Binary::Equal => (v == w) as u8 as f32,
                Binary::Mod => v - w * (v / w).floor(),
                Binary::Fmod => v % w,
                Binary::Greater => (v > w) as u8 as f32,
                Binary::Less => (v < w) as u8 as f32,
            };
            match kind {
                Binary::Add => broadcast(x, y, dst, shape, a, b, |x, y| x + y),
                Binary::Mul => broadcast(x, y, dst, shape, a, b, |x, y| x * y),
                Binary::Sub => broadcast(x, y, dst, shape, a, b, |x, y| x - y),
                Binary::Div => broadcast(x, y, dst, shape, a, b, |x, y| x / y),
                _ => broadcast(x, y, dst, shape, a, b, f),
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
            average,
            input: [_, h, w, c],
            output: [_, oh, ow, _],
            kernel: [kh, kw],
            stride: [sy, sx],
            pad: [py, px],
        } => {
            dst.par_chunks_mut(ow * c).enumerate().for_each(|(i, row)| {
                for (j, p) in row.chunks_exact_mut(c).enumerate() {
                    p.fill(if average { 0. } else { f32::NEG_INFINITY });
                    for y in (i % oh * sy).saturating_sub(py)
                        ..(i % oh * sy + kh).saturating_sub(py).min(h)
                    {
                        for u in
                            (j * sx).saturating_sub(px)..(j * sx + kw).saturating_sub(px).min(w)
                        {
                            let k = ((i / oh * h + y) * w + u) * c;
                            for (v, &t) in p.iter_mut().zip(&x[k..k + c]) {
                                *v = if average { *v + t } else { v.max(t) }
                            }
                        }
                    }
                    if average {
                        for v in p {
                            *v /= (kh * kw) as f32;
                        }
                    }
                }
            });
        }
        #[cfg(target_arch = "x86_64")]
        Op::Attention32 { tokens } => {
            // SAFETY: only the AVX-512 importer creates this internal step.
            // The kernel checks the buffer lengths before loading vectors.
            unsafe {
                simd::attention(tokens, x, src(1), src(2), src(3)[0], dst);
            }
        }
        Op::MaxProjection { rows, k, n } => {
            let weights = src(1);
            // Keep a small tile on the stack. Each weight load contributes
            // to four rows, even when packing or AVX-512 is unavailable.
            const TILE: usize = 128;
            dst.par_chunks_exact_mut(n)
                .enumerate()
                .for_each(|(batch, output)| {
                    let base = batch * rows * k;
                    output
                        .par_chunks_mut(TILE)
                        .enumerate()
                        .for_each(|(panel, peak)| {
                            let col = panel * TILE;
                            peak.fill(f32::NEG_INFINITY);
                            for block in x[base..base + rows * k].chunks(4 * k) {
                                let mut acc = [[0f32; TILE]; 4];
                                for t in 0..k {
                                    let w = &weights[t * n + col..][..peak.len()];
                                    for (row, sum) in block.chunks_exact(k).zip(&mut acc) {
                                        let a = row[t];
                                        for (v, &b) in sum.iter_mut().zip(w) {
                                            *v += a * b;
                                        }
                                    }
                                }
                                for row in &acc[..block.len() / k] {
                                    for (v, &a) in peak.iter_mut().zip(row) {
                                        *v = v.max(a);
                                    }
                                }
                            }
                        });
                });
        }
        Op::MatMul { m, k, n } => {
            let y = src(1);
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx512f") && n >= 16 {
                // SAFETY: CPU capability checked above. The kernel checks all buffer lengths.
                unsafe { simd::matmul(m, k, n, x, y, dst) };
                return;
            }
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
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx512f") && inner == 1 && axis >= 16 {
                // SAFETY: the CPU supports AVX-512 and the kernel handles tails.
                unsafe { simd::softmax(axis, x, dst) };
                return;
            }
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

fn broadcast(
    x: &[f32],
    y: &[f32],
    dst: &mut [f32],
    shape: &[usize],
    a: &[usize],
    b: &[usize],
    f: impl Fn(f32, f32) -> f32 + Sync,
) {
    // Collapse a contiguous or scalar suffix so ordinary broadcasts
    // only need to calculate offsets once per row.
    let mut end = shape.len();
    let mut width = 1;
    let last = shape.iter().rposition(|&n| n > 1);
    let sa = last.map_or(0, |i| a[i]);
    let sb = last.map_or(0, |i| b[i]);
    while end > 0 && (shape[end - 1] == 1 || a[end - 1] == width * sa && b[end - 1] == width * sb) {
        end -= 1;
        width *= shape[end];
    }
    let chunk = if end == 0 { 16384 } else { width };
    dst.par_chunks_mut(chunk)
        .with_min_len((4096 / chunk).max(1))
        .enumerate()
        .for_each(|(i, out)| {
            let base = |s: &[usize], step| {
                if end == 0 {
                    i * chunk * step
                } else {
                    index(i, &shape[..end], &s[..end])
                }
            };
            let x = &x[base(a, sa)..];
            let y = &y[base(b, sb)..];
            let len = out.len();
            match (sa, sb) {
                (1, 1) => {
                    let x = &x[..len];
                    let y = &y[..len];
                    for j in 0..len {
                        out[j] = f(x[j], y[j]);
                    }
                }
                (1, 0) => {
                    let x = &x[..len];
                    let w = y[0];
                    for j in 0..len {
                        out[j] = f(x[j], w);
                    }
                }
                (0, 1) => {
                    let y = &y[..len];
                    let v = x[0];
                    for j in 0..len {
                        out[j] = f(v, y[j]);
                    }
                }
                _ => out.fill(f(x[0], y[0])),
            }
        });
}
