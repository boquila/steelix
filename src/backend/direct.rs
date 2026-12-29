//! Structural checks for callers building their own physical plans. The
//! ONNX importer checks logical shapes before reuse and bypasses this path.
use super::{Executable, MAX_ELEMENTS, Op, Plan, Result, Step, Tensor};
use anyhow::{Context, ensure};

pub(crate) struct DirectIo {
    input: usize,
    outputs: Vec<(Vec<usize>, usize)>,
}

// Step and logical table width, before physical slots can be reused.
type Lookups = Vec<(usize, usize)>;

impl DirectIo {
    pub(crate) fn wrap(self, inner: Box<dyn Executable>) -> Box<dyn Executable> {
        Box::new(Checked(self, inner))
    }
}

// Only direct calls need this adapter. In particular, reject short inputs
// before dispatching workers or mapping buffers left over from a previous run.
struct Checked(DirectIo, Box<dyn Executable>);
impl Executable for Checked {
    fn device_name(&self) -> &str {
        self.1.device_name()
    }

    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        ensure!(
            input.len() == self.0.input,
            "expected {} input values",
            self.0.input
        );
        ensure!(outputs.len() == self.0.outputs.len(), "wrong output count");
        for (i, (out, (shape, n))) in outputs.iter().zip(&self.0.outputs).enumerate() {
            ensure!(
                out.shape() == shape.as_slice() && out.data.len() == *n,
                "output {i} requires shape {shape:?}"
            );
        }
        self.1.run(input, outputs)
    }
}

fn elements(shape: &[usize]) -> Option<usize> {
    shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&n| n != 0)
}

// Physical plans keep only top/left padding. The final window must fit
// for some legal trailing padding, without leaving room for another one.
// The importer uses the same limits, keeping CPU and WGSL offsets in range.
fn window_grid(
    input: [usize; 4],
    output: [usize; 4],
    kernel: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 2],
) -> Option<bool> {
    const LIMIT: usize = 65_536;
    for d in 0..2 {
        let (k, s, p) = (kernel[d], stride[d], pad[d]);
        if !(1..=LIMIT).contains(&k) || !(1..=LIMIT).contains(&s) || p > LIMIT {
            return Some(false);
        }
        let end = output[d + 1]
            .checked_sub(1)?
            .checked_mul(s)?
            .checked_add(k)?;
        let available = input[d + 1].checked_add(p)?;
        if end > available.checked_add(LIMIT)? || end.checked_add(s)? <= available {
            return Some(false);
        }
    }
    Some(true)
}

impl Plan {
    pub(crate) fn direct_io(&self) -> Result<(DirectIo, Lookups)> {
        let input = elements(&self.input_shape).context("invalid input shape")?;
        ensure!(
            self.slots
                .get(self.input)
                .is_some_and(|s| s.initial.is_none() && input <= s.size),
            "invalid input slot"
        );
        ensure!(
            !self.outputs.is_empty() && self.outputs.len() == self.output_shapes.len(),
            "invalid output list"
        );
        // Track the last logical length, not capacity. Slots can hold
        // successive tensors of different sizes or a multi-part concat.
        let mut live = vec![0; self.slots.len()];
        let mut lookups = Vec::new();
        let mut partial = std::collections::HashMap::new();
        for (i, slot) in self.slots.iter().enumerate() {
            ensure!(
                (1..=MAX_ELEMENTS).contains(&slot.size),
                "invalid size for slot {i}"
            );
            if let Some(data) = &slot.initial {
                ensure!(
                    data.len() == slot.size,
                    "initializer size mismatch for slot {i}"
                );
                live[i] = slot.size;
            }
        }
        live[self.input] = input;
        for (i, s) in self.steps.iter().enumerate() {
            ensure!(
                self.slots
                    .get(s.dst)
                    .is_some_and(|d| d.initial.is_none() && (1..=d.size).contains(&s.len)),
                "invalid destination for step {i}"
            );
            ensure!(
                s.src
                    .iter()
                    .all(|&id| id != s.dst && id < live.len() && live[id] > 0),
                "invalid source for step {i}"
            );
            ensure!(s.fits(&live) == Some(true), "invalid operands for step {i}");
            if let Some(width) = s
                .check_indices(&self.slots, Some(&live))
                .with_context(|| format!("invalid constant index for step {i}"))?
            {
                lookups.push((i, width));
            }
            // A partial copy cannot expose unwritten values from the previous
            // inference. Track filled columns per row, including reverse-order
            // concatenations, without allocating a bitmap per tensor.
            if let Op::Copy {
                to,
                width,
                dst_pitch,
                ..
            } = s.op
                && width < dst_pitch
                && live[s.dst] < s.len
            {
                let (layout, ranges) = partial
                    .entry(s.dst)
                    .or_insert(((s.len, dst_pitch), Vec::new()));
                if *layout != (s.len, dst_pitch) {
                    *layout = (s.len, dst_pitch);
                    ranges.clear();
                }
                ranges.push((to, to + width));
                ranges.sort_unstable();
                let mut end = live[s.dst].saturating_sub(s.len - dst_pitch);
                for &(a, b) in ranges.iter() {
                    if a > end {
                        break;
                    }
                    end = end.max(b);
                }
                if end < dst_pitch {
                    live[s.dst] = live[s.dst].max(end);
                    continue;
                }
            }
            partial.remove(&s.dst);
            live[s.dst] = s.len;
        }
        let mut outputs = Vec::with_capacity(self.outputs.len());
        for (&id, shape) in self.outputs.iter().zip(&self.output_shapes) {
            let n = elements(shape).context("invalid output shape")?;
            ensure!(id < live.len() && n <= live[id], "invalid output slot {id}");
            outputs.push((shape.clone(), n));
        }
        Ok((DirectIo { input, outputs }, lookups))
    }
}

impl Step {
    // Imported remaps are generated internally. Physical plans must also
    // validate them against the live length of a possibly reused slot.
    pub(crate) fn check_indices(
        &self,
        slots: &[super::Slot],
        live: Option<&[usize]>,
    ) -> Result<Option<usize>> {
        let lookup = match self.op {
            Op::Remap { inner } => live.map(|v| (self.len / inner, v[self.src[0]] / inner)),
            Op::Gather { indices, width, .. } => Some((indices, width)),
            Op::GatherRows { width, inner, .. } | Op::PackedGather { width, inner, .. } => {
                Some((self.len / inner, width))
            }
            Op::GatherElements { width, .. } => Some((self.len, width)),
            _ => None,
        };
        if let Some((count, width)) = lookup {
            let Some(map) = slots[self.src[1]].initial.as_deref() else {
                return Ok(Some(width));
            };
            let remap = matches!(self.op, Op::Remap { .. });
            ensure!(
                map.get(..count)
                    .is_some_and(|indices| indices.iter().all(|&id| {
                        let j = f64::from(id);
                        j.fract() == 0. && j < width as f64 && (remap || j >= -(width as f64))
                    })),
                "constant index out of bounds"
            );
        }
        Ok(None)
    }

    // Match arity and minimum source spans together, before weight packing or
    // kernel selection. Runtime indices are checked against logical lengths.
    fn fits(&self, live: &[usize]) -> Option<bool> {
        use Op::*;
        let n = self.len;
        let need = |sizes: &[usize]| {
            self.src.len() == sizes.len()
                && self
                    .src
                    .iter()
                    .zip(sizes)
                    .all(|(&id, &size)| size > 0 && live[id] >= size)
        };
        let rows = |cols: usize| n.checked_div(cols).filter(|_| n.is_multiple_of(cols));
        Some(match self.op {
            Unary(_) | Map(_) => need(&[n]),
            MatMul { m, k, n: cols } => {
                let b = rows(m.checked_mul(cols)?)?;
                need(&[elements(&[b, m, k])?, elements(&[b, k, cols])?])
            }
            QuantizationRange { len } => n == 2 && need(&[len]),
            MatMulNBits {
                k,
                n: cols,
                bits,
                block,
                zero_points,
            } => {
                if !matches!(bits, 2 | 4 | 8) || block < 16 || !block.is_power_of_two() {
                    return None;
                }
                let scales = elements(&[cols, k.div_ceil(block)])?;
                let words = elements(&[scales, block.checked_mul(bits)? / 32])?;
                let sizes = [elements(&[rows(cols)?, k])?, words, scales, scales];
                need(&sizes[..3 + usize::from(zero_points)])
            }
            LinearQuantization { width, inner, .. } => {
                rows(width.checked_mul(inner)?).is_some() && need(&[n, width, width])
            }
            MatMulInteger {
                m,
                k,
                n: cols,
                row_zero,
                column_zero,
            } => {
                let b = rows(m.checked_mul(cols)?)?;
                need(&[
                    elements(&[b, m, k])?,
                    elements(&[b, k, cols])?,
                    if row_zero { m } else { 1 },
                    if column_zero { cols } else { 1 },
                ])
            }
            PackedMatMulInteger { k, n: cols } => {
                k.is_multiple_of(4)
                    && need(&[
                        elements(&[rows(cols)?, k])?,
                        elements(&[k / 4 + 1, cols])?,
                        1,
                    ])
            }
            MaxProjection {
                rows: h,
                k,
                n: cols,
            } => need(&[elements(&[rows(cols)?, h, k])?, elements(&[k, cols])?]),
            Conv(c) => {
                let (ic, oc) = (c.input[3], c.output[3]);
                let weights = elements(&[c.kernel[0], c.kernel[1], ic.checked_div(c.groups)?, oc])?;
                ic.is_multiple_of(c.groups)
                    && oc.is_multiple_of(c.groups)
                    && c.input[0] == c.output[0]
                    && window_grid(c.input, c.output, c.kernel, c.stride, c.pad)?
                    && elements(&c.output)? == n
                    && need(&[elements(&c.input)?, weights, oc])
                    && live[self.src[1]] == weights
            }
            GridSample {
                image: [c, h, w],
                points,
                ..
            } => {
                let batch = rows(c.checked_mul(points)?)?;
                h.max(w) <= 1 << 24
                    && need(&[elements(&[batch, c, h, w])?, elements(&[batch, points, 2])?])
            }
            LayerNorm { width, .. } => rows(width).is_some() && need(&[n, width, width]),
            RmsNorm { width, .. } => rows(width).is_some() && need(&[n, width]),
            Softmax { axis: width, inner } | CumSum { width, inner } => {
                rows(width.checked_mul(inner)?).is_some() && need(&[n])
            }
            GlobalAveragePool { spatial } => need(&[n.checked_mul(spatial)?]),
            Reduce { width, inner, .. } => rows(inner).is_some() && need(&[n.checked_mul(width)?]),
            TopK { width, k } => {
                k <= width && width <= (1 << 24) + 1 && need(&[rows(k)?.checked_mul(width)?])
            }
            Permute {
                ref shape,
                ref strides,
            } => elements(shape)? == n && need(&[span(shape, strides)?]),
            Where {
                ref shape,
                strides: ref s,
            } => {
                elements(shape)? == n
                    && need(&[
                        span(shape, &s[0])?,
                        span(shape, &s[1])?,
                        span(shape, &s[2])?,
                    ])
            }
            Binary {
                ref shape,
                ref a,
                ref b,
                ..
            } => elements(shape)? == n && need(&[span(shape, a)?, span(shape, b)?]),
            Copy {
                rows,
                width,
                from,
                to,
                src_pitch,
                dst_pitch,
            } => {
                width > 0
                    && u32::try_from(src_pitch).is_ok()
                    && rows.checked_mul(dst_pitch)? == n
                    && to.checked_add(width)? <= dst_pitch
                    && need(&[(rows - 1)
                        .checked_mul(src_pitch)?
                        .checked_add(from)?
                        .checked_add(width)?])
            }
            UpsampleArgMax { input, output, .. } => {
                input[0] == output[0]
                    && output[3] == 1
                    && input[1].max(input[2]).max(input[3]) <= (1 << 24) + 1
                    && elements(&output)? == n
                    && need(&[elements(&input)?])
            }
            Upsample { input, output }
            | UpsampleAligned { input, output }
            | MaxPool { input, output, .. }
            | DepthTranspose { input, output } => {
                let x = elements(&input)?;
                input[0] == output[0]
                    && input[3] == output[3]
                    && elements(&output)? == n
                    && match self.op {
                        DepthTranspose { .. } => {
                            input[1].checked_mul(2)? == output[1]
                                && input[2].checked_mul(2)? == output[2]
                                && need(&[x, input[3].checked_mul(16)?])
                        }
                        MaxPool {
                            kernel,
                            stride,
                            pad,
                            ..
                        } => {
                            window_grid(input, output, kernel, stride, pad)?
                                && elements(&kernel).is_some()
                                && need(&[x])
                        }
                        // The upper bilinear sample coordinate is clamped in FP32.
                        _ => input[1].max(input[2]) <= (1 << 24) + 1 && need(&[x]),
                    }
            }
            Resize { input, scale } => {
                need(&[elements(&input)?]) && elements(&input)?.checked_mul(elements(&scale)?)? == n
            }
            ResizeSum { output, ref scales } => {
                (2..=3).contains(&scales.len())
                    && self.src.len() == scales.len()
                    && elements(&output)? == n
                    && self.src.iter().zip(scales).all(|(&id, &[h, w])| {
                        output[1].is_multiple_of(h)
                            && output[2].is_multiple_of(w)
                            && live[id] >= n / h / w
                    })
            }
            PackedGather {
                width,
                inner,
                format,
            } => {
                let words = if matches!(format, super::TableFormat::Half { .. }) {
                    elements(&[width.div_ceil(32), inner, 16])?
                } else {
                    if !inner.is_multiple_of(4) {
                        return None;
                    }
                    elements(&[width, inner])? / 4
                };
                need(&[words, rows(inner)?])
            }
            HalfProjection { k, n: cols, .. } => need(&[
                elements(&[rows(cols)?, k])?,
                elements(&[cols.div_ceil(32), k, 16])?,
            ]),
            Gather {
                width,
                inner,
                indices,
            }
            | GatherRows {
                width,
                inner,
                indices,
            }
            | GatherElements {
                width,
                inner,
                count: indices,
            } => {
                let ix = match self.op {
                    Gather { .. } => indices,
                    GatherRows { .. } => rows(inner)?,
                    _ => n,
                };
                need(&[
                    elements(&[rows(inner.checked_mul(indices)?)?, width, inner])?,
                    ix,
                ])
            }
            Remap { inner } => need(&[inner, rows(inner)?]),
            Frames {
                signal,
                frames,
                len,
                hop,
                left,
            } => {
                let batch = rows(frames.checked_mul(len)?)?;
                let end = (frames - 1).checked_mul(hop)?.checked_add(len)?;
                (batch - 1).checked_mul(signal)?.checked_add(end)?;
                u32::try_from(left.checked_add(signal)?).is_ok()
                    && u32::try_from(end).is_ok()
                    && u32::try_from(hop).is_ok()
                    && need(&[batch.checked_mul(signal)?])
            }
            Fourier {
                signal,
                frames,
                len,
                hop,
                window,
            } => {
                let batch = rows(frames.checked_mul(len.checked_add(2)?)?)?;
                let x = batch.checked_mul(signal)?;
                (2..=1024).contains(&len)
                    && len.is_power_of_two()
                    && u32::try_from(hop).is_ok()
                    && (frames - 1)
                        .checked_mul(hop)?
                        .checked_add(len.min(signal))?
                        <= signal
                    && if window { need(&[x, len]) } else { need(&[x]) }
            }
            RotaryEmbedding {
                heads,
                width,
                positions,
            } => {
                let table = positions.checked_mul(width / 2)?;
                width.is_multiple_of(2)
                    && need(&[n, rows(heads.checked_mul(width)?)?, table, table])
            }
            MultiHeadAttention {
                batch,
                tokens,
                heads,
                kv_heads,
                width,
                ..
            } => {
                let kv = elements(&[batch, tokens, kv_heads, width])?;
                heads.is_multiple_of(kv_heads)
                    && n == elements(&[batch, tokens, heads, width])?
                    && need(&[n, kv, kv, elements(&[batch, heads, tokens, tokens])?])
            }
            CacheAppend(cache) => {
                let batch = rows(elements(&[cache.heads, cache.total, cache.width])?)?;
                let token = elements(&[batch, cache.heads, cache.width])?;
                need(&[
                    token.checked_mul(cache.total.checked_sub(cache.tokens)?)?,
                    token.checked_mul(cache.tokens)?,
                    batch,
                ])
            }
            CausalAttention {
                cache,
                heads,
                window,
                ..
            } => {
                let batch = rows(elements(&[heads, cache.tokens, cache.width])?)?;
                let kv = elements(&[batch, cache.heads, cache.total, cache.width])?;
                heads.is_multiple_of(cache.heads)
                    && cache.tokens <= cache.total
                    && (1..=cache.total).contains(&window)
                    && need(&[n, kv, kv, batch])
            }
            Rotary {
                width,
                period,
                prefix,
            } => {
                width > 0
                    && width.is_multiple_of(2)
                    && period.is_multiple_of(width)
                    && prefix.is_multiple_of(width)
                    && rows(period.checked_add(prefix)?).is_some()
                    && need(&[n, period, period])
            }
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
            Attention64 {
                tokens, queries, ..
            } => {
                let kv = rows(queries.checked_mul(64)?)?
                    .checked_mul(tokens)?
                    .checked_mul(64)?;
                (128..=320).contains(&tokens) && (1..=320).contains(&queries) && need(&[n, kv, kv])
            }
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
            Attention32 { tokens } => {
                (32..=1024).contains(&tokens)
                    && tokens.is_multiple_of(32)
                    && n.is_multiple_of(tokens * 32)
                    && need(&[n, n, n, 1])
            }
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
            BiasGelu { width, .. } => {
                width.is_multiple_of(16) && rows(width).is_some() && need(&[n, width])
            }
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
            BiasResidual { width, scaled } => {
                width.is_multiple_of(16)
                    && rows(width).is_some()
                    && if scaled {
                        need(&[n, width, n, width])
                    } else {
                        need(&[n, width, n])
                    }
            }
        })
    }
}

fn span(shape: &[usize], strides: &[usize]) -> Option<usize> {
    if shape.len() != strides.len() {
        return None;
    }
    shape
        .iter()
        .zip(strides)
        .try_fold(1usize, |n, (&d, &s)| n.checked_add((d - 1).checked_mul(s)?))
}

#[cfg(test)]
mod tests;
