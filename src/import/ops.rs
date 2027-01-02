//! Evaluate shape programs once and lower remaining operations to reusable kernels.
use super::*;

impl Builder {
    fn fixed(&mut self, shape: Dims, values: Vec<f32>) -> Result<Data> {
        ensure!(
            shape.iter().product::<usize>() == values.len(),
            "bad constant shape"
        );
        Ok(Data {
            id: self.buffer(values),
            shape,
            nhwc: false,
        })
    }
    // Both constant evaluation and runtime kernels read FP32 storage.
    // Integer-only views, byte casts and shape parameters can use exact INT64s.
    fn check_fp32_operand(&self, n: &Node, key: &str) -> Result<()> {
        if let Some(values) = self.ints.get(key) {
            ensure!(
                values.iter().all(|&v| v as f32 as i128 == i128::from(v)),
                "{} integer operand exceeds FP32 precision",
                n.op
            );
        }
        Ok(())
    }
    fn scalar(&self, n: &Node, i: usize) -> Result<f32> {
        let key = n.arg(i)?;
        self.check_fp32_operand(n, key)?;
        let d = self.get(key)?;
        self.static_data(d.id)?
            .first()
            .copied()
            .context("missing scalar")
    }
    // Unsqueeze(0) places the sample axis second. Spatial operations
    // may preserve it. Only explicit removal of axis 0, a stack reduction
    // or a per-sample channel concatenation can restore a leading batch.
    fn stacked_input(&mut self, n: &Node, batch: usize) -> Result<()> {
        if n.op == "Concat" {
            ensure!(
                n.int("axis", 0) == 0 && n.input.iter().all(|key| self.stacked.contains(key))
                    || n.int("axis", 0) == 1 && self.get(n.arg(0)?)?.shape.len() == 4,
                "unsupported stacked concat"
            );
            return Ok(());
        }
        ensure!(
            self.stacked.contains(n.arg(0)?)
                && n.input[1..].iter().all(|k| !self.stacked.contains(k)),
            "invalid stacked input"
        );
        match n.op.as_str() {
            "ReduceSum" | "ReduceMean" | "ReduceL2" | "ReduceMax" | "ArgMax" => (),
            "Squeeze" if self.axes(n, 1, &[])? == [0] => (),
            "Pad" | "Resize" => {
                let x = self.get(n.arg(0)?)?;
                ensure!(
                    !x.nhwc && matches!(x.shape.as_slice(), [1,b,_,_] if *b == batch),
                    "expected one plane per sample"
                );
                if n.op == "Pad" {
                    ensure!(
                        n.input.len() <= 3
                            && matches!(self.integers(n.arg(1)?)?, [0, 0, _, _, 0, 0, _, _]),
                        "padding across samples"
                    );
                } else {
                    ensure!(
                        n.string("mode", b"nearest") == b"linear"
                            && matches!(self.integers(n.arg(3)?)?, [1, 1, _, _]),
                        "resizing across samples"
                    );
                }
                self.stacked.insert(n.output[0].clone());
            }
            _ => bail!("unsupported use of stacked samples"),
        }
        Ok(())
    }

    pub(super) fn evaluate(&mut self, n: &Node, fused: Option<&Node>) -> Result<()> {
        if let Some(batch) = self.batch
            && n.input.iter().any(|key| self.stacked.contains(key))
        {
            self.stacked_input(n, batch)?;
        }
        // The kernels store bytes in FP32. Byte arithmetic would need
        // narrowing after each operation, so require a cast before reuse.
        if !self.bytes.is_empty() && n.input.iter().any(|key| self.bytes.contains_key(key)) {
            match n.op.as_str() {
                "Cast" | "QuantizeLinear" | "DequantizeLinear" | "MatMulInteger"
                | "MatMulNBits" => (),
                "Gather" | "GatherElements" | "Transpose" | "Identity" | "Reshape" | "Slice"
                | "Squeeze" | "Unsqueeze" => {
                    let signed = *self.bytes.get(n.arg(0)?).context("expected byte tensor")?;
                    self.bytes.insert(n.output[0].clone(), signed);
                }
                _ => bail!("UINT8 values require an explicit Cast before use"),
            }
        }
        let start = self.plan.steps.len();
        let name = &n.output[0];
        let first = n.input.first().is_some_and(|s| self.integral.contains(s));
        let result = fused.unwrap_or(n);
        let integral = match result.op.as_str() {
            "Shape" | "Size" | "ArgMax" | "Greater" | "Equal" | "GreaterOrEqual" | "Not"
            | "Less" | "And" | "Xor" => true,
            "Cast" => n.int("to", 1) != 1,
            "DequantizeLinear" | "DynamicQuantizeLinear" => false,
            "QuantizeLinear" | "MatMulInteger" => true,
            "ConstantOfShape" => n
                .attr("value")
                .and_then(|v| v.t.as_ref())
                .is_some_and(|t| matches!(t.dtype, 6 | 7 | 9)),
            "Where" => self.integral.contains(n.arg(1)?),
            _ => first,
        };
        match n.op.as_str() {
            "If" => return self.branch(n, self.scalar(n, 0)? != 0.),
            "SplitToSequence" => {
                let mut split = n.clone();
                split.op = "Split".into();
                let count = self.integers(n.arg(1)?)?.len();
                ensure!(count > 1, "expected explicit split sizes");
                split.output = (0..count).map(|i| format!("{name}/{i}")).collect();
                self.evaluate(&split, None)?;
                let parts = split
                    .output
                    .iter()
                    .map(|k| self.get(k))
                    .collect::<Result<_>>()?;
                self.sequences.insert(name.clone(), parts);
            }
            "SequenceAt" => {
                let parts = self.sequences.get(n.arg(0)?).context("unknown sequence")?;
                let i = axis(self.scalar(n, 1)? as i64, parts.len())?;
                self.values.insert(name.clone(), parts[i].clone());
            }
            "Slice"
                if self.opset >= 11
                    && (n.input.len() > 4
                        && !n.input[4].is_empty()
                        && self.integers(n.arg(4)?)? != [1]
                        || self.integers(n.arg(1)?)?.len() != 1) =>
            {
                let x = self.get(n.arg(0)?)?;
                let d = self.strided_slice(n, x)?;
                self.values.insert(name.clone(), d);
            }
            _ => self.lower(n, fused)?,
        }
        let steps = &self.plan.steps[start..];
        for step in steps {
            step.check_indices(&self.plan.slots, None)?;
        }
        if !steps.is_empty() && !self.ints.is_empty() {
            for key in &n.input {
                if let Some(data) = self.values.get(key)
                    && steps.iter().any(|s| s.src.contains(&data.id))
                {
                    self.check_fp32_operand(n, key)?;
                }
            }
        }
        // Keep constants out of the execution plan, including shape arithmetic
        // and generated positional embeddings. Concats may write several spans.
        if steps.iter().all(|s| {
            s.src
                .iter()
                .all(|&id| self.plan.slots[id].initial.is_some())
        }) {
            for s in self.plan.steps.drain(start..) {
                ensure!(
                    s.src.iter().all(|&id| {
                        let slot = &self.plan.slots[id];
                        slot.size == 0 || !slot.initial.as_ref().unwrap().is_empty()
                    }),
                    crate::backend::Repack
                );
                let mut out = self.plan.slots[s.dst]
                    .initial
                    .take()
                    .unwrap_or_else(|| vec![0.; s.len]);
                crate::cpu::execute(
                    &s.op,
                    |i| self.plan.slots[s.src[i]].initial.as_deref().unwrap(),
                    &mut out,
                );
                self.plan.slots[s.dst].initial = Some(out);
            }
        }
        for (i, key) in result.output.iter().enumerate() {
            if integral || n.op == "TopK" && i == 1 {
                self.integral.insert(key.clone());
                if !self.ints.contains_key(key)
                    && let Some(d) = self.values.get(key)
                    && let Some(v) = &self.plan.slots[d.id].initial
                {
                    // A view can change the shape without touching storage.
                    // Keep the original integers even when FP32 rounded them.
                    let values = if let Some(input) = n.input.first()
                        && let Some(src) = self.ints.get(input)
                        && src.len() == v.len()
                        && self.values.get(input).is_some_and(|x| x.id == d.id)
                    {
                        src.clone()
                    } else {
                        v.iter().map(|&x| x as i64).collect()
                    };
                    self.ints.insert(key.clone(), values);
                }
            }
        }
        Ok(())
    }

    fn strided_slice(&mut self, n: &Node, x: Data) -> Result<Data> {
        let arg = |i| self.integers(n.arg(i)?);
        let mut shape = x.shape.clone();
        let mut origin = vec![0; shape.len()];
        let mut steps = vec![1; shape.len()];
        for (i, &v) in arg(1)?.iter().enumerate() {
            let a = if n.input.len() > 3 && !n.input[3].is_empty() {
                axis(*arg(3)?.get(i).context("missing axis")?, shape.len())?
            } else {
                i
            };
            let len = *shape.get(a).context("slice axis")? as i64;
            ensure!(len > 0, "cannot slice an empty axis");
            let step = if n.input.len() > 4 && !n.input[4].is_empty() {
                *arg(4)?.get(i).context("missing step")?
            } else {
                1
            };
            let bound = |k: i64| if k < 0 { k + len } else { k };
            let end = bound(*arg(2)?.get(i).context("missing end")?);
            let (start, end) = if step < 0 {
                (bound(v).clamp(0, len - 1), end.clamp(-1, len - 1))
            } else {
                (bound(v).clamp(0, len), end.clamp(0, len))
            };
            ensure!(
                step != 0 && (end - start).signum() == step.signum(),
                "invalid slice"
            );
            ensure!(
                self.batch.is_none()
                    || a != 0
                    || self.plan.slots[x.id].initial.is_some()
                    || (start, end, step) == (0, len, 1),
                "strided slice across samples"
            );
            origin[a] = start;
            steps[a] = step;
            shape[a] = (end - start).unsigned_abs().div_ceil(step.unsigned_abs()) as usize;
        }
        if shape == x.shape && steps.iter().all(|&s| s == 1) {
            return Ok(x);
        }
        let x = self.standard(x)?;
        let s = strides(&x.shape);
        let map = (0..size(&shape)?)
            .map(|mut i| {
                let mut j = 0;
                for k in (0..shape.len()).rev() {
                    j += (origin[k] + (i % shape[k]) as i64 * steps[k]) as usize * s[k];
                    i /= shape[k];
                }
                j as f32
            })
            .collect();
        self.remap(x, shape, map, 1)
    }
    pub(super) fn remap(
        &mut self,
        x: Data,
        shape: Dims,
        map: Vec<f32>,
        inner: usize,
    ) -> Result<Data> {
        ensure!(
            size(&shape)? == map.len() * inner && size(&x.shape)? / inner <= 1 << 24,
            "index map exceeds exact FP32 range"
        );
        let d = self.alloc(shape, false)?;
        let id = self.buffer(map);
        self.emit(&d, vec![x.id, id], Op::Remap { inner });
        Ok(d)
    }
    fn axes(&self, n: &Node, i: usize, default: &[i64]) -> Result<Vec<i64>> {
        if let Some(k) = n.input.get(i).filter(|k| !k.is_empty()) {
            Ok(self.integers(k)?.to_vec())
        } else {
            Ok(n.list("axes", default))
        }
    }
    pub(super) fn extra(&mut self, n: &Node, x: Data) -> Result<Data> {
        let op = n.op.as_str();
        let map_image = self.live_image(&x) && matches!(op, "Erf" | "Gelu" | "Tanh");
        let mut x = if map_image || matches!(op, "Shape" | "Size" | "Pad" | "Squeeze" | "Unsqueeze")
        {
            x
        } else {
            self.standard(x)?
        };
        let rank = x.shape.len();
        let len = if matches!(op, "Shape" | "Size") && x.shape.contains(&0) {
            0
        } else {
            size(&x.shape)?
        };
        let (shape, kernel, src) = match op {
            "Size" => return self.fixed(vec![], vec![len as f32]),
            "Shape" => {
                let norm = |a: i64| {
                    if a < 0 {
                        (rank as i64 + a).max(0) as usize
                    } else {
                        (a as usize).min(rank)
                    }
                };
                let start = norm(n.int("start", 0));
                let s = &x.shape[start..start.max(norm(n.int("end", rank as i64)))];
                return self.fixed(vec![s.len()], s.iter().map(|&v| v as f32).collect());
            }
            "ConstantOfShape" => {
                let shape = dims(self.integers(n.arg(0)?)?)?;
                let v = if let Some(t) = n.attr("value").and_then(|a| a.t.as_ref()) {
                    let key = format!("{}/fill", n.output[0]);
                    self.constant(&key, t.clone())?;
                    self.check_fp32_operand(n, &key)?;
                    let &[value] = self.static_data(self.get(&key)?.id)? else {
                        bail!("expected a single fill value");
                    };
                    value
                } else {
                    0.
                };
                let len = size_allow_empty(&shape)?;
                return self.fixed(shape, vec![v; len]);
            }
            "GridSample" => {
                let align = n.int("align_corners", 0);
                let mode = n.string("mode", b"linear");
                ensure!(
                    self.opset >= 16
                        && n.input.len() == 2
                        && !n.input.iter().any(|key| self.integral.contains(key))
                        && matches!(align, 0 | 1)
                        && (mode == b"linear" || mode == b"bilinear")
                        && n.string("padding_mode", b"zeros") == b"zeros",
                    "expected FP32 bilinear GridSample with zero padding"
                );
                let grid = self.standard(self.get(n.arg(1)?)?)?;
                let [batch, c, h, w] = four(&x.shape)?;
                let [b, oh, ow, pair] = four(&grid.shape)?;
                ensure!(
                    h.max(w) <= 1 << 24,
                    "GridSample extent exceeds FP32 precision"
                );
                ensure!(
                    batch == b && pair == 2,
                    "expected an [N,H,W,2] sampling grid"
                );
                (
                    vec![batch, c, oh, ow],
                    Op::GridSample {
                        image: [c, h, w],
                        points: size(&[oh, ow])?,
                        align_corners: align == 1,
                    },
                    vec![x.id, grid.id],
                )
            }
            "Range" => {
                let (a, b, step) = (self.scalar(n, 0)?, self.scalar(n, 1)?, self.scalar(n, 2)?);
                let count = ((b - a) / step).ceil() as usize;
                size(&[count])?;
                return self.fixed(
                    vec![count],
                    (0..count).map(|i| a + i as f32 * step).collect(),
                );
            }
            "Squeeze" | "Unsqueeze" => {
                let axes = self.axes(n, 1, &[])?;
                // Inserting or removing a singleton spatial axis keeps the
                // channel-last order shared by signals and images.
                if x.nhwc
                    && !(matches!((op, rank), ("Squeeze", 4) | ("Unsqueeze", 3))
                        && matches!(axes.as_slice(), [2 | 3 | -2 | -1]))
                {
                    x = self.standard(x)?;
                }
                if op == "Unsqueeze" {
                    let mut pos = axes
                        .iter()
                        .map(|&a| axis(a, rank + axes.len()))
                        .collect::<Result<Dims>>()?;
                    pos.sort_unstable();
                    pos.dedup();
                    ensure!(pos.len() == axes.len(), "duplicate axes");
                    if self.batch.is_some()
                        && pos.first() == Some(&0)
                        && self.plan.slots[x.id].initial.is_none()
                    {
                        ensure!(pos.len() == 1, "multiple axes before samples");
                        self.stacked.insert(n.output[0].clone());
                    }
                    for a in pos {
                        x.shape.insert(a, 1);
                    }
                } else if axes.is_empty() {
                    x.shape.retain(|&v| v != 1);
                } else {
                    let mut pos = axes
                        .iter()
                        .map(|&a| axis(a, rank))
                        .collect::<Result<Dims>>()?;
                    pos.sort_unstable();
                    pos.dedup();
                    for a in pos.into_iter().rev() {
                        ensure!(x.shape.remove(a) == 1, "non-unit axis");
                    }
                }
                return Ok(x);
            }
            "Cast" if n.int("to", 0) == 2 => {
                self.bytes.insert(n.output[0].clone(), false);
                // INT64 literals may lose their low bits in the FP32 buffer.
                if let Some(values) = self.ints.get(n.arg(0)?) {
                    let bytes = values.iter().map(|&v| f32::from(v as u8)).collect();
                    return self.fixed(x.shape, bytes);
                }
                // A byte already represents every possible index in this case.
                if let Some(step) = self.plan.steps.last()
                    && step.dst == x.id
                    && matches!(
                        step.op,
                        Op::Reduce {
                            kind: Reduction::ArgMax,
                            width: 1..=256,
                            ..
                        } | Op::UpsampleArgMax {
                            input: [_, _, _, 1..=256],
                            ..
                        }
                    )
                {
                    return Ok(x);
                }
                (x.shape, Op::Map(Map::UInt8), vec![x.id])
            }
            "Cast"
                if n.int("to", 0) == 1
                    || matches!(n.int("to", 0), 6 | 7) && self.integral.contains(n.arg(0)?) =>
            {
                return Ok(x);
            }
            "LayerNormalization" => {
                ensure!(rank > 0, "normalization requires at least one axis");
                let width = x.shape[rank - 1];
                let scale = self.get(n.arg(1)?)?;
                let bias = self.get(n.arg(2)?)?;
                ensure!(
                    axis(n.int("axis", -1), rank)? == rank - 1
                        && scale.shape == [width]
                        && bias.shape == [width],
                    "expected last-axis normalization"
                );
                (
                    x.shape,
                    Op::LayerNorm {
                        width,
                        epsilon: n.attr("epsilon").map_or(1e-5, |a| a.f),
                    },
                    vec![x.id, scale.id, bias.id],
                )
            }
            "Gather" | "GatherElements" => {
                let a = axis(n.int("axis", 0), rank)?;
                let y = self.standard(self.get(n.arg(1)?)?)?;
                let inner = size(&x.shape[a + 1..])?;
                let width = x.shape[a];
                ensure!(
                    self.batch.is_none() || a != 0 || self.plan.slots[x.id].initial.is_some(),
                    "batch-relative gather indices"
                );
                let (shape, kernel) = if op == "Gather" {
                    let mut shape = x.shape;
                    shape.splice(a..=a, y.shape.clone());
                    (
                        shape,
                        Op::Gather {
                            inner,
                            width,
                            indices: size(&y.shape)?,
                        },
                    )
                } else {
                    ensure!(
                        y.shape.len() == rank
                            && (0..rank).all(|i| i == a || x.shape[i] == y.shape[i]),
                        "incompatible gather"
                    );
                    let count = y.shape[a];
                    (
                        y.shape,
                        Op::GatherElements {
                            width,
                            inner,
                            count,
                        },
                    )
                };
                (shape, kernel, vec![x.id, y.id])
            }
            "TopK" => {
                ensure!(
                    axis(n.int("axis", -1), rank)? == rank - 1
                        && n.output.len() == 2
                        && n.int("largest", 1) == 1,
                    "expected last-axis largest TopK"
                );
                let width = x.shape[rank - 1];
                // Indices use FP32 storage and must round-trip exactly into GatherElements.
                ensure!(width <= (1 << 24) + 1, "TopK index exceeds FP32 precision");
                let k = self.scalar(n, 1)? as usize;
                ensure!(k > 0 && k <= width, "invalid K");
                x.shape[rank - 1] = k;
                let id = self.alloc(x.shape.clone(), false)?;
                self.emit(&id, vec![x.id], Op::TopK { width, k });
                self.values.insert(n.output[1].clone(), id.clone());
                (
                    x.shape,
                    Op::GatherElements {
                        width,
                        count: k,
                        inner: 1,
                    },
                    vec![x.id, id.id],
                )
            }
            "ReduceSum" | "ReduceMean" | "ReduceL2" | "ReduceMax" | "ArgMax" => {
                let axes = if op == "ArgMax" {
                    vec![n.int("axis", 0)]
                } else {
                    self.axes(n, 1, &(0..rank as i64).collect::<Vec<_>>())?
                };
                let mut axes = axes
                    .into_iter()
                    .map(|a| axis(a, rank))
                    .collect::<Result<Dims>>()?;
                axes.sort_unstable();
                let a = *axes.first().context("missing reduction axes")?;
                ensure!(
                    self.batch.is_none()
                        || a != 0
                        || self.plan.slots[x.id].initial.is_some()
                        || self.stacked.contains(n.arg(0)?),
                    "reduction across samples"
                );
                if self.stacked.contains(n.arg(0)?) {
                    ensure!(
                        axes == [0] && n.int("keepdims", 1) == 0,
                        "stack reduction must restore leading samples"
                    );
                }
                let end = a + axes.len();
                ensure!(axes.iter().copied().eq(a..end), "expected consecutive axes");
                let width = size(&x.shape[a..end])?;
                let inner = size(&x.shape[end..])?;
                if n.int("keepdims", 1) != 0 {
                    x.shape[a..end].fill(1);
                } else {
                    x.shape.drain(a..end);
                }
                let kind = match op {
                    "ReduceSum" => Reduction::Sum,
                    "ReduceMean" => Reduction::Mean,
                    "ReduceMax" => Reduction::Max,
                    "ReduceL2" => Reduction::L2,
                    _ => {
                        ensure!(
                            n.int("select_last_index", 0) == 0,
                            "last-index ArgMax unsupported"
                        );
                        ensure!(
                            width <= (1 << 24) + 1,
                            "ArgMax index exceeds FP32 precision"
                        );
                        Reduction::ArgMax
                    }
                };
                (x.shape, Op::Reduce { kind, width, inner }, vec![x.id])
            }
            "Tile" | "Expand" | "Pad" => return self.reindex(n, x),
            "Where" => {
                ensure!(n.input.len() == 3, "expected three operands");
                let y = self.standard(self.get(n.arg(1)?)?)?;
                let z = self.standard(self.get(n.arg(2)?)?)?;
                let (shape, strides) = broadcast(self, [&x, &y, &z])?;
                (
                    shape.clone(),
                    Op::Where { shape, strides },
                    vec![x.id, y.id, z.id],
                )
            }
            "ScatterND" => return self.scatter(n, x),
            "DFT" | "STFT" => {
                let framed = op == "STFT";
                let present = |i: usize| n.input.get(i).is_some_and(|key| !key.is_empty());
                let transform_axis = if framed {
                    -2
                } else if self.opset < 20 {
                    n.int("axis", 1)
                } else if present(2) {
                    self.scalar(n, 2)? as i64
                } else {
                    -2
                };
                ensure!(
                    rank >= 2
                        && n.int("inverse", 0) == 0
                        && axis(transform_axis, rank)? == rank - 2,
                    "expected forward transform on penultimate axis"
                );
                let signal = x.shape[rank - 2];
                let window = (framed && present(2))
                    .then(|| self.get(n.arg(2)?))
                    .transpose()?;
                let length_index = if framed { 3 } else { 1 };
                let length = if present(length_index) {
                    self.scalar(n, length_index)? as usize
                } else if let Some(w) = &window {
                    *w.shape.first().context("missing window length")?
                } else {
                    signal
                };
                ensure!(
                    x.shape[rank - 1] == 1
                        && length >= 2
                        && length.is_power_of_two()
                        && length <= 1024
                        && (!framed || length <= signal)
                        && n.int("onesided", i64::from(framed)) == 1,
                    "expected one-sided real transform"
                );
                let mut src = vec![x.id];
                let mut shape = x.shape[..rank - 2].to_vec();
                let hop = if framed {
                    self.scalar(n, 1)? as usize
                } else {
                    length
                };
                ensure!(hop > 0 && hop <= u32::MAX as usize, "invalid frame step");
                let frames = if framed {
                    let count = (signal - length) / hop + 1;
                    shape.push(count);
                    count
                } else {
                    1
                };
                if let Some(w) = &window {
                    ensure!(w.shape == [length], "window size");
                    src.push(w.id);
                }
                shape.extend([length / 2 + 1, 2]);
                (
                    shape,
                    Op::Fourier {
                        len: length,
                        hop,
                        frames,
                        signal,
                        window: window.is_some(),
                    },
                    src,
                )
            }
            _ => {
                let f = match op {
                    "Neg" => Map::Neg,
                    "Cos" => Map::Cos,
                    "Sin" => Map::Sin,
                    "Abs" => Map::Abs,
                    "Exp" => Map::Exp,
                    "Log" => Map::Log,
                    "Sqrt" => Map::Sqrt,
                    "Tanh" => Map::Tanh,
                    "Reciprocal" => Map::Reciprocal,
                    "Floor" => Map::Floor,
                    "Ceil" => Map::Ceil,
                    "Not" => Map::Not,
                    "Cast" if matches!(n.int("to", 0), 6 | 7) => Map::Trunc,
                    "Cast" if n.int("to", 0) == 9 => Map::Bool,
                    "Erf" => Map::Erf,
                    "Gelu" => match n.string("approximate", b"none") {
                        b"none" => Map::Gelu,
                        b"tanh" => Map::TanhGelu,
                        _ => bail!("unsupported GELU approximation"),
                    },
                    "Clip" => Map::Clip(
                        if n.input.len() > 1 && !n.input[1].is_empty() {
                            self.scalar(n, 1)?
                        } else {
                            f32::MIN
                        },
                        if n.input.len() > 2 && !n.input[2].is_empty() {
                            self.scalar(n, 2)?
                        } else {
                            f32::MAX
                        },
                    ),
                    _ => bail!("unsupported operator {op}"),
                };
                (x.shape, Op::Map(f), vec![x.id])
            }
        };
        let d = self.alloc(shape, map_image)?;
        self.emit(&d, src, kernel);
        Ok(d)
    }

    // Sum a stack without constructing the extra dimension. The stack can
    // be many times larger than the inputs if they were first upsampled.
    pub(super) fn stack_sum(
        &mut self,
        concat: &Node,
        sum: &Node,
        producers: &HashMap<&String, &Node>,
    ) -> Result<bool> {
        if sum.op != "ReduceSum"
            || sum.input.first() != concat.output.first()
            || concat.int("axis", -1) != 0
            || concat.input.len() < 2
            || sum.int("keepdims", 1) != 0
            || self.axes(sum, 1, &[])? != [0]
        {
            return Ok(false);
        }
        let mut maps = Vec::new();
        for key in &concat.input {
            let Some(node) = producers.get(key) else {
                return Ok(false);
            };
            if node.op != "Unsqueeze"
                || self.axes(node, 1, &[])? != [0]
                || self.stacked.contains(node.arg(0)?)
            {
                return Ok(false);
            }
            let data = self.get(node.arg(0)?)?;
            if data.shape.len() != 4 || maps.first().is_some_and(|x: &Data| x.shape != data.shape) {
                return Ok(false);
            }
            maps.push(data);
        }
        let shape = maps[0].shape.clone();
        let output = channels_last(&shape)?;
        let mut src = Vec::new();
        let mut scales = Vec::new();
        for (i, map) in maps.into_iter().enumerate() {
            let id = self.nhwc(map)?.id;
            let (id, scale) = match self.plan.steps.iter().rev().find(|step| step.dst == id) {
                Some(Step {
                    op: Op::Resize { input:[batch,h,w,c], scale },
                    src,
                    ..
                // A no-copy reshape may have changed what the same slot means.
                }) if output == [*batch, h * scale[0], w * scale[1], *c] => (src[0], *scale),
                _ => (id, [1, 1]),
            };
            src.push(id);
            scales.push(scale);
            // Limit each step to three inputs, keeping the original sum order.
            let last = i + 1 == concat.input.len();
            if src.len() == 3 || last {
                let d = self.alloc(shape.clone(), true)?;
                self.emit(&d, src, Op::ResizeSum { output, scales });
                if last {
                    if self.integral.contains(&concat.input[0]) {
                        self.integral.insert(sum.output[0].clone());
                    }
                    self.values.insert(sum.output[0].clone(), d);
                    return Ok(true);
                }
                src = vec![d.id];
                scales = vec![[1, 1]];
            }
        }
        unreachable!()
    }

    pub(super) fn padded_conv(&self, pad: &Node, conv: &Node) -> Option<Node> {
        if conv.op != "Conv"
            || conv.string("auto_pad", b"NOTSET") != b"NOTSET"
            || conv.input.first() != pad.output.first()
            || pad.input.len() > 3
            || pad.string("mode", b"constant") != b"constant"
            || pad.input.get(2).is_some_and(|s| !s.is_empty()) && self.scalar(pad, 2).ok()? != 0.
        {
            return None;
        }
        let &[0, 0, t, l, 0, 0, b, r] = self.integers(pad.input.get(1)?).ok()? else {
            return None;
        };
        let mut pads = conv.list("pads", &[0; 4]);
        if pads.len() != 4 {
            return None;
        }
        for (total, extra) in pads.iter_mut().zip([t, l, b, r]) {
            if extra < 0 || *total < 0 {
                return None;
            }
            *total = total.checked_add(extra)?;
            if *total > MAX_PADDING as i64 {
                return None;
            }
        }
        let mut merged = conv.clone();
        merged.input[0] = pad.input.first()?.clone();
        merged.attrs.retain(|a| a.name != "pads");
        merged.attrs.push(Attr {
            name: "pads".into(),
            ints: pads,
            ..Default::default()
        });
        Some(merged)
    }

    fn reindex(&mut self, n: &Node, x: Data) -> Result<Data> {
        let target = self.integers(n.arg(1)?)?;
        let mut input = x.shape.clone();
        let rank = input.len();
        let mut origin = vec![0; rank];
        let shape = match n.op.as_str() {
            "Pad" => {
                ensure!(
                    n.input.get(3).is_none_or(String::is_empty),
                    "unsupported Pad axes"
                );
                ensure!(
                    target.len() == 2 * rank
                        && matches!(n.string("mode", b"constant"), b"constant" | b"reflect")
                        && (n.input.len() < 3 || n.input[2].is_empty() || self.scalar(n, 2)? == 0.),
                    "expected zero or reflect pad"
                );
                origin.copy_from_slice(&target[..rank]);
                dims(
                    &(0..rank)
                        .map(|i| {
                            (input[i] as i64)
                                .checked_add(target[i])
                                .and_then(|v| v.checked_add(target[i + rank]))
                                .context("padded dimension overflow")
                        })
                        .collect::<Result<Vec<_>>>()?,
                )?
            }
            "Tile" => {
                ensure!(target.len() == rank, "tile rank");
                dims(target)?
                    .iter()
                    .zip(&input)
                    .map(|(a, b)| a.checked_mul(*b).context("tile size"))
                    .collect::<Result<_>>()?
            }
            _ => {
                let mut goal = dims(target)?;
                while input.len() < goal.len() {
                    input.insert(0, 1);
                    origin.push(0);
                }
                while goal.len() < input.len() {
                    goal.insert(0, 1);
                }
                for (a, b) in goal.iter_mut().zip(&input) {
                    ensure!(
                        *a == *b || *a == 1 || *b == 1,
                        "expand mismatch {input:?} {target:?}"
                    );
                    if *a == 1 {
                        *a = *b;
                    }
                }
                goal
            }
        };
        if shape == input && origin.iter().all(|&x| x == 0) {
            return Ok(Data { shape, ..x });
        }
        let end = (0..input.len())
            .rfind(|&i| input[i] != shape[i] || origin[i] != 0)
            .unwrap()
            + 1;
        let inner = size(&input[end..])?;
        // A zero pad copies contiguous spans, one pass per padded axis.
        // Keep image channels contiguous and avoid a float index per pixel.
        if n.op == "Pad"
            && n.string("mode", b"constant") == b"constant"
            && target.iter().all(|&v| v >= 0)
            && if x.nhwc {
                input[..2] == shape[..2]
            } else {
                input[..end - 1] == shape[..end - 1]
            }
        {
            let mut out = x;
            for axis in (0..end).rev().filter(|&i| input[i] != shape[i]) {
                let mut next = out.shape.clone();
                next[axis] = shape[axis];
                let d = self.alloc(next, out.nhwc)?;
                let inner = size(&shape[axis + 1..])? * if out.nhwc { shape[1] } else { 1 };
                let len = shape[axis] * inner;
                self.emit(
                    &d,
                    vec![out.id],
                    Op::Frames {
                        signal: input[axis] * inner,
                        frames: 1,
                        len,
                        hop: len,
                        left: origin[axis] as usize * inner,
                    },
                );
                out = d;
            }
            return Ok(out);
        }
        let x = self.standard(x)?;
        let mut map = Vec::with_capacity(size(&shape)? / inner);
        let strides = strides(&input[..end]);
        for mut i in 0..size(&shape[..end])? {
            let mut j = 0;
            let mut valid = true;
            for k in (0..end).rev() {
                let pos = ((i % shape[k]) as i64)
                    .checked_sub(origin[k])
                    .context("pad coordinate overflow")?;
                i /= shape[k];
                let len = input[k] as i64;
                let p = if n.op != "Pad" {
                    pos % len
                } else if (0..len).contains(&pos) {
                    pos
                } else if n.string("mode", b"constant") == b"reflect" {
                    reflect(pos, input[k]) as i64
                } else {
                    valid = false;
                    break;
                };
                j += p as usize * strides[k];
            }
            map.push(if valid { j as f32 } else { -1. });
        }
        self.remap(x, shape, map, inner)
    }
    fn scatter(&mut self, n: &Node, x: Data) -> Result<Data> {
        ensure!(
            n.string("reduction", b"none") == b"none",
            "unsupported ScatterND reduction"
        );
        for key in &n.input {
            self.check_fp32_operand(n, key)?;
        }
        let y = self.get(n.arg(1)?)?;
        let z = self.get(n.arg(2)?)?;
        let a = self.static_data(x.id)?;
        let b = self.static_data(y.id)?;
        let c = self.static_data(z.id)?;
        let width = *y.shape.last().context("missing scatter dimensions")?;
        ensure!(width > 0 && width <= x.shape.len(), "bad scatter rank");
        let inner = size(&x.shape[width..])?;
        let strides = strides(&x.shape);
        let mut values = a.to_vec();
        ensure!(c.len() == b.len() / width * inner, "bad updates");
        for (p, updates) in b.chunks_exact(width).zip(c.chunks_exact(inner)) {
            let mut off = 0;
            for (i, &j) in p.iter().enumerate() {
                off += axis(j as i64, x.shape[i])? * strides[i];
            }
            values[off..off + inner].copy_from_slice(updates);
        }
        self.fixed(x.shape, values)
    }
}
