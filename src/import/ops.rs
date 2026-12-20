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
    fn scalar(&self, n: &Node, i: usize) -> Result<f32> {
        let d = self.get(n.arg(i)?)?;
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

    pub(super) fn evaluate(&mut self, n: &Node, fused: Option<&String>) -> Result<()> {
        if let Some(batch) = self.batch
            && n.input.iter().any(|key| self.stacked.contains(key))
        {
            self.stacked_input(n, batch)?;
        }
        let start = self.plan.steps.len();
        let name = &n.output[0];
        let first = n.input.first().is_some_and(|s| self.integral.contains(s));
        let integral = match n.op.as_str() {
            "Shape" | "Size" | "ArgMax" | "Greater" | "Equal" | "GreaterOrEqual" | "Not"
            | "Less" => true,
            "Cast" => n.int("to", 1) != 1,
            "ConstantOfShape" => n
                .attr("value")
                .and_then(|v| v.t.as_ref())
                .is_some_and(|t| t.dtype == 7),
            "Where" => self.integral.contains(n.arg(1)?),
            _ => first,
        };
        match n.op.as_str() {
            "If" => {
                let branch = if self.scalar(n, 0)? != 0. {
                    "then_branch"
                } else {
                    "else_branch"
                };
                let g = n
                    .attr(branch)
                    .and_then(|a| a.g.as_ref())
                    .context("missing branch")?;
                for sub in &g.nodes {
                    self.evaluate(sub, None)?;
                }
                let key = &g.outputs.first().context("missing branch result")?.name;
                self.values.insert(name.clone(), self.get(key)?);
                if let Some(v) = self.ints.get(key) {
                    self.ints.insert(name.clone(), v.clone());
                }
                return Ok(());
            }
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
                return Ok(());
            }
            "SequenceAt" => {
                let parts = self.sequences.get(n.arg(0)?).context("unknown sequence")?;
                let i = axis(self.scalar(n, 1)? as i64, parts.len())?;
                self.values.insert(name.clone(), parts[i].clone());
                return Ok(());
            }
            "Slice"
                if n.input.len() > 4
                    && !n.input[4].is_empty()
                    && self.integers(n.arg(4)?)? != [1]
                    || self.integers(n.arg(1)?)?.len() != 1 =>
            {
                let x = self.get(n.arg(0)?)?;
                let d = self.strided_slice(n, x)?;
                self.values.insert(name.clone(), d);
            }
            _ => self.lower(n, fused)?,
        }
        // Keep constants out of the execution plan, including shape arithmetic
        // and generated positional embeddings. Concats may write several spans.
        if self.plan.steps[start..].iter().all(|s| {
            s.src
                .iter()
                .all(|&id| self.plan.slots[id].initial.is_some())
        }) {
            for s in self.plan.steps.drain(start..) {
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
        for (i, key) in n.output.iter().enumerate() {
            if integral || n.op == "TopK" && i == 1 {
                self.integral.insert(key.clone());
                if !self.ints.contains_key(key)
                    && let Some(d) = self.values.get(key)
                    && let Some(v) = &self.plan.slots[d.id].initial
                {
                    self.ints
                        .insert(key.clone(), v.iter().map(|&x| x as i64).collect());
                }
            }
        }
        Ok(())
    }

    fn strided_slice(&mut self, n: &Node, x: Data) -> Result<Data> {
        let mut x = self.standard(x)?;
        let arg = |i| self.integers(n.arg(i)?);
        let mut shape = x.shape.clone();
        let mut origin = vec![0; shape.len()];
        let mut steps = vec![1; shape.len()];
        for (i, &v) in arg(1)?.iter().enumerate() {
            let a = if n.input.len() > 3 {
                axis(*arg(3)?.get(i).context("missing axis")?, shape.len())?
            } else {
                i
            };
            ensure!(
                self.batch.is_none() || a != 0 || self.plan.slots[x.id].initial.is_some(),
                "strided slice across samples"
            );
            let len = *shape.get(a).context("slice axis")? as i64;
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
            origin[a] = start;
            steps[a] = step;
            shape[a] = (end - start).unsigned_abs().div_ceil(step.unsigned_abs()) as usize;
        }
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
        x = self.remap(x, shape, map, 1)?;
        Ok(x)
    }
    fn remap(&mut self, x: Data, shape: Dims, map: Vec<f32>, inner: usize) -> Result<Data> {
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
    // Some fixed-batch exports flatten a per-sample TopK index column
    // before gathering from it. A second TopK ranks those rows, possibly
    // across several scores per row. Prove both sample boundaries and the
    // largest possible row index before replacing Gather with GatherElements.
    fn ranked_gather(&self, x: &Data, y: &Data) -> Option<(Dims, Op)> {
        let batch = self.batch?;
        let &[rows, 1] = x.shape.as_slice() else {
            return None;
        };
        let &[samples, count] = y.shape.as_slice() else {
            return None;
        };
        let producer = |id| self.plan.steps.iter().rev().find(|step| step.dst == id);
        let Op::TopK { k: width, .. } = producer(x.id)?.op else {
            return None;
        };
        if samples != batch || rows != batch.checked_mul(width)? {
            return None;
        }
        let mut rank = producer(y.id)?;
        let mut divisor = 1;
        if let Op::Binary {
            kind: Binary::IntDiv,
            shape,
            a,
            b,
        } = &rank.op
        {
            let &[d] = self.plan.slots[rank.src[1]].initial.as_deref()? else {
                return None;
            };
            if shape != &y.shape
                || a.as_slice() != [count, usize::from(count > 1)]
                || b.as_slice() != [0, 0]
                || !(1.0..=16_777_216.0).contains(&d)
                || d.fract() != 0.
            {
                return None;
            }
            divisor = d as usize;
            rank = producer(rank.src[0])?;
        }
        let Op::TopK {
            width: candidates,
            k,
        } = rank.op
        else {
            return None;
        };
        if rank.len != batch * count || k != count || (candidates - 1) / divisor >= width {
            return None;
        }
        Some((
            vec![batch, count, 1],
            Op::GatherElements {
                width,
                count,
                inner: 1,
            },
        ))
    }

    pub(super) fn extra(&mut self, n: &Node, x: Data) -> Result<Data> {
        let mut x = if matches!(n.op.as_str(), "Shape" | "Size") {
            x
        } else {
            self.standard(x)?
        };
        let rank = x.shape.len();
        let len = size(&x.shape)?;
        let op = n.op.as_str();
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
                    self.constant(&key, t)?;
                    self.static_data(self.get(&key)?.id)?[0]
                } else {
                    0.
                };
                let len = if shape.contains(&0) { 0 } else { size(&shape)? };
                return self.fixed(shape, vec![v; len]);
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
                if op == "Gather"
                    && a == 0
                    && let Some((shape, kernel)) = self.ranked_gather(&x, &y)
                {
                    let d = self.alloc(shape, false)?;
                    self.emit(&d, vec![x.id, y.id], kernel);
                    return Ok(d);
                }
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
                    _ => Reduction::ArgMax,
                };
                (x.shape, Op::Reduce { kind, width, inner }, vec![x.id])
            }
            "Tile" | "Expand" | "Pad" => return self.reindex(n, x),
            "Where" | "ScatterND" => return self.static_select(n, x),
            "DFT" | "STFT" => {
                let window = op == "STFT";
                let length = self.scalar(n, if window { 3 } else { 1 })? as usize;
                let transform_axis = if window {
                    -2
                } else if self.opset < 20 {
                    n.int("axis", 1)
                } else if n.input.get(2).is_some_and(|k| !k.is_empty()) {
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
                ensure!(
                    x.shape[rank - 1] == 1
                        && length >= 2
                        && length.is_power_of_two()
                        && length <= 1024
                        && length <= signal
                        && n.int("onesided", if window { 1 } else { 0 }) == 1,
                    "expected one-sided real transform"
                );
                let mut src = vec![x.id];
                let mut shape = x.shape[..rank - 2].to_vec();
                let hop = if window {
                    let w = self.get(n.arg(2)?)?;
                    ensure!(w.shape == [length], "window size");
                    src.push(w.id);
                    self.scalar(n, 1)? as usize
                } else {
                    length
                };
                ensure!(hop > 0, "invalid frame step");
                let frames = if window {
                    (signal - length) / hop + 1
                } else {
                    1
                };
                if window {
                    shape.push(frames);
                }
                shape.extend([length / 2 + 1, 2]);
                (
                    shape,
                    Op::Fourier {
                        len: length,
                        hop,
                        frames,
                        signal,
                        window,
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
                    "Floor" => Map::Floor,
                    "Ceil" => Map::Ceil,
                    "Not" => Map::Not,
                    "Cast" if matches!(n.int("to", 0), 6 | 7) => Map::Trunc,
                    "Cast" if n.int("to", 0) == 9 => Map::Bool,
                    "Erf" => Map::Erf,
                    "Gelu" => Map::Gelu,
                    "Clip" => Map::Clip(
                        if n.input.len() > 1 {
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
        let d = self.alloc(shape, false)?;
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
                    op: Op::Resize { scale, .. },
                    src,
                    ..
                }) => (src[0], *scale),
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
                    target.len() == 2 * rank
                        && matches!(n.string("mode", b"constant"), b"constant" | b"reflect")
                        && (n.input.len() < 3 || n.input[2].is_empty() || self.scalar(n, 2)? == 0.),
                    "expected zero or reflect pad"
                );
                origin.copy_from_slice(&target[..rank]);
                dims(
                    &(0..rank)
                        .map(|i| input[i] as i64 + target[i] + target[i + rank])
                        .collect::<Vec<_>>(),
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
                    *a = (*a).max(*b);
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
        let mut map = Vec::with_capacity(size(&shape)? / inner);
        let strides = strides(&input[..end]);
        for mut i in 0..size(&shape[..end])? {
            let mut j = 0;
            let mut valid = true;
            for k in (0..end).rev() {
                let pos = (i % shape[k]) as i64 - origin[k];
                i /= shape[k];
                let len = input[k] as i64;
                let p = if n.op != "Pad" {
                    pos % len
                } else if (0..len).contains(&pos) {
                    pos
                } else if n.string("mode", b"constant") == b"reflect" && len > 1 {
                    let t = pos.rem_euclid(2 * (len - 1));
                    t.min(2 * (len - 1) - t)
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
    fn static_select(&mut self, n: &Node, x: Data) -> Result<Data> {
        let y = self.get(n.arg(1)?)?;
        let z = self.get(n.arg(2)?)?;
        let a = self.static_data(x.id)?;
        let b = self.static_data(y.id)?;
        let c = self.static_data(z.id)?;
        if n.op == "ScatterND" {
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
        } else {
            let mut shape = vec![1; x.shape.len().max(y.shape.len()).max(z.shape.len())];
            for v in [&x, &y, &z] {
                for (a, &b) in shape.iter_mut().rev().zip(v.shape.iter().rev()) {
                    ensure!(*a == b || *a == 1 || b == 1, "invalid where broadcast");
                    *a = (*a).max(b);
                }
            }
            let at = |mut i: usize, v: &Data| {
                let mut offset = 0;
                let mut s = 1;
                for (&w, &d) in shape.iter().rev().zip(v.shape.iter().rev()) {
                    if d > 1 {
                        offset += i % w * s;
                    }
                    s *= d;
                    i /= w;
                }
                offset
            };
            let values = (0..size(&shape)?)
                .map(|i| {
                    if a[at(i, &x)] != 0. {
                        b[at(i, &y)]
                    } else {
                        c[at(i, &z)]
                    }
                })
                .collect();
            self.fixed(shape, values)
        }
    }
}
