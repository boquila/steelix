use super::*;
use crate::backend::{Op, Slot, Step as Command};

#[derive(Default)]
pub(super) struct Kernel {
    cached: Option<(usize, Box<dyn Executable>)>,
    fixed: bool,
    gather: bool,
    feed_forward: bool,
    attention: Option<f32>,
    #[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
    attention_cache: gpu_attention::Cache,
    pub(super) gelu: bool,
    pub(super) rotary: Option<rotary::Rotation>,
}

pub(super) fn prepare(n: &mut Node, ids: &mut [usize], slots: &mut Slots) -> Result<Kernel> {
    let mut kernel = Kernel::default();
    if matches!(n.op.as_str(), "Gemm" | "MatMul") {
        ensure!(
            ids.len() == 2 || (n.op == "Gemm" && ids.len() == 3),
            "invalid matrix inputs"
        );
        kernel.fixed = slots.constants[ids[1]];
        if n.op == "Gemm" {
            ensure!(
                attr(n, "transA", 0) == 0
                    && n.attrs
                        .iter()
                        .filter(|a| matches!(a.name.as_str(), "alpha" | "beta"))
                        .all(|a| a.f == 1.),
                "unsupported Gemm attributes"
            );
            if attr(n, "transB", 0) != 0 {
                ensure!(kernel.fixed, "expected constant transposed weights");
                let w = &slots.values[ids[1]];
                let [cols, rows] = w.shape[..] else {
                    bail!("expected weight matrix")
                };
                let src = w.floats()?;
                let mut dst = vec![0f32; src.len()];
                for j in 0..cols {
                    for i in 0..rows {
                        dst[i * cols + j] = src[j * rows + i];
                    }
                }
                ids[1] = slots.add(Some(Value::new(vec![rows, cols], dst)));
            }
        }
    }
    Ok(kernel)
}

pub(super) fn column(v: &Value, n: usize) -> bool {
    v.shape == [n] || v.shape == [1, n]
}

// Mapped Vulkan results can go straight into an empty work buffer.
// Portable runners need a full-sized destination before dispatch.
fn read_matrix(
    runner: &mut dyn Executable,
    input: &[f32],
    shape: &[usize],
    len: usize,
    scratch: &mut Scratch,
) -> Result<Vec<f32>> {
    if runner.lends_outputs() {
        let [result] = runner.run_borrowed(input, &mut [])? else {
            bail!("expected a single projection output")
        };
        let values = result.as_slice();
        ensure!(values.len() == len, "invalid projection output size");
        let mut out = scratch.take(len);
        out.extend_from_slice(values);
        Ok(out)
    } else {
        let mut dst = Tensor::from_array((shape.to_vec(), scratch.buffer(len)))?;
        runner.run(input, std::slice::from_mut(&mut dst))?;
        Ok(dst.data)
    }
}

impl Kernel {
    pub(super) fn run(
        &mut self,
        node: &Node,
        x: &[&Value],
        device: Option<&Accelerator>,
        scratch: &mut Scratch,
    ) -> Result<Value> {
        if self.feed_forward {
            return self.project(device.context("missing GPU")?, x, scratch);
        }
        if self.gather {
            if x[0].shape.len() == 2 && x[1].shape.len() == 2 {
                return gather::run(x[0], x[1], x[2], x.get(3).copied());
            }
            // Other ranks retain ordinary Gather and Flatten semantics.
            let spec = Node {
                op: "Gather".into(),
                ..Node::default()
            };
            let mut rows = index::eval(&spec, &x[..2])?.remove(0);
            ensure!(!rows.shape.is_empty(), "expected rows");
            rows.shape = vec![rows.shape[0], size(&rows.shape[1..])?];
            let mut args = vec![&rows];
            args.extend_from_slice(&x[2..]);
            return self.matmul(node, &args, device, scratch);
        }
        if let Some(scale) = self.attention {
            let [q, kt, v] = x else {
                bail!("invalid attention inputs")
            };
            let rank = q.shape.len();
            if rank < 2
                || rank != kt.shape.len()
                || rank != v.shape.len()
                || q.shape.last() == Some(&0)
                || v.shape.last() == Some(&0)
            {
                let mut kernel = Kernel::default();
                let mut scores = kernel.matmul(node, &[q, kt], None, scratch)?;
                let width = *scores.shape.last().context("missing softmax axis")?;
                ensure!(width > 0, "invalid softmax axis");
                let Data::F(data) = &mut scores.data else {
                    unreachable!()
                };
                for x in Arc::make_mut(data) {
                    *x *= scale;
                }
                let mut probs = scratch.buffer(data.len());
                crate::cpu::execute(
                    &Op::Softmax {
                        axis: width,
                        inner: 1,
                    },
                    |_| data,
                    &mut probs,
                );
                let weights = Value::new(scores.shape, probs);
                return kernel.matmul(node, &[&weights, v], None, scratch);
            }
            ensure!(
                q.shape[..rank - 2] == kt.shape[..rank - 2]
                    && kt.shape[..rank - 2] == v.shape[..rank - 2]
                    && q.shape[rank - 1] == kt.shape[rank - 2]
                    && kt.shape[rank - 1] == v.shape[rank - 2],
                "incompatible attention dimensions"
            );
            let groups = size(&q.shape[..rank - 2])?;
            let (m, k, tokens, n) = (
                q.shape[rank - 2],
                q.shape[rank - 1],
                kt.shape[rank - 1],
                v.shape[rank - 1],
            );
            let mut shape = q.shape.clone();
            shape[rank - 1] = n;
            let mut out = scratch.buffer(size(&shape)?);
            #[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
            if let Some(device) = device
                && m == tokens
                && (256..=1024).contains(&m)
                && k == n
                && (16..=32).contains(&n)
                && groups > 0
                && out.len() * 3 < MAX_ELEMENTS
            {
                let mut dst = Tensor::from_array((shape.clone(), out))?;
                gpu_attention::run(
                    device,
                    &mut self.attention_cache,
                    [groups, m, k, tokens, n],
                    scale,
                    [q.floats()?, kt.floats()?, v.floats()?],
                    &mut dst,
                )?;
                return Ok(Value::new(shape, dst.data));
            }
            attention::run(
                [groups, m, k, tokens, n],
                scale,
                q.floats()?,
                kt.floats()?,
                v.floats()?,
                &mut out,
            )?;
            return Ok(Value::new(shape, out));
        }
        self.matmul(node, x, device, scratch)
    }
    fn project(
        &mut self,
        device: &Accelerator,
        x: &[&Value],
        scratch: &mut Scratch,
    ) -> Result<Value> {
        use crate::backend::{Binary, Map};
        let [a, w, b, v, c] = x else {
            bail!("invalid projection")
        };
        let (&[m, k], &[r, h], &[s, n]) =
            (a.shape.as_slice(), w.shape.as_slice(), v.shape.as_slice())
        else {
            bail!("expected matrices")
        };
        ensure!(
            k == r && h == s && column(b, h) && column(c, n) && k > 0 && n > 0 && h > 0,
            "invalid projection weights"
        );
        let shape = vec![m, n];
        let len = size(&shape)?;
        if len == 0 {
            return Ok(Value::new(shape, Vec::<f32>::new()));
        }
        if self.cached.as_ref().is_none_or(|(rows, _)| *rows != m) {
            let hidden = size(&[m, h])?;
            let buffer = |size| Slot {
                size,
                initial: None,
            };
            let weight = |v: &Value| -> Result<_> {
                Ok(Slot {
                    size: v.len(),
                    initial: Some(v.floats()?.to_vec()),
                })
            };
            let runner = (device.compile)(Plan {
                slots: vec![
                    buffer(a.len()),
                    weight(w)?,
                    weight(b)?,
                    weight(v)?,
                    buffer(hidden),
                    buffer(hidden),
                    buffer(hidden),
                    buffer(len),
                ],
                steps: vec![
                    Command {
                        op: Op::MatMul { m, k, n: h },
                        src: vec![0, 1],
                        dst: 4,
                        len: hidden,
                    },
                    Command {
                        op: Op::Binary {
                            kind: Binary::Add,
                            shape: vec![m, h],
                            a: vec![h, 1],
                            b: vec![0, 1],
                        },
                        src: vec![4, 2],
                        dst: 5,
                        len: hidden,
                    },
                    Command {
                        op: Op::Map(Map::ErfGelu),
                        src: vec![5],
                        dst: 6,
                        len: hidden,
                    },
                    Command {
                        op: Op::MatMul { m, k: h, n },
                        src: vec![6, 3],
                        dst: 7,
                        len,
                    },
                ],
                input: 0,
                outputs: vec![7],
                input_shape: a.shape.clone(),
                output_shapes: vec![shape.clone()],
            })?;
            self.cached = Some((m, runner));
        }
        let runner = &mut self.cached.as_mut().unwrap().1;
        let mut result = read_matrix(&mut **runner, a.floats()?, &shape, len, scratch)?;
        let bias = c.floats()?;
        for row in result.chunks_exact_mut(n) {
            for (v, b) in row.iter_mut().zip(bias) {
                *v += b;
            }
        }
        Ok(Value::new(shape, result))
    }
    fn matmul(
        &mut self,
        node: &Node,
        x: &[&Value],
        device: Option<&Accelerator>,
        scratch: &mut Scratch,
    ) -> Result<Value> {
        let (a, b) = (x[0], x[1]);
        let (u, v) = (a.floats()?, b.floats()?);
        ensure!(
            !a.shape.is_empty() && !b.shape.is_empty(),
            "expected matrix operands"
        );
        let (ar, br) = (a.shape.len(), b.shape.len());
        let k = a.shape[ar - 1];
        let n = if br == 1 { 1 } else { b.shape[br - 1] };
        ensure!(
            k == b.shape[br.saturating_sub(2)] && (node.op != "Gemm" || (ar == 2 && br == 2)),
            "incompatible matrix dimensions {:?} {:?}",
            a.shape,
            b.shape
        );
        let mut shape = a.shape[..ar - 1].to_vec();
        if br > 1 {
            shape.push(n);
        }
        let len = size(&shape)?;
        let m = if br > 2 {
            ensure!(
                ar == br && a.shape[..ar - 2] == b.shape[..br - 2],
                "incompatible matrix batch"
            );
            a.shape[ar - 2]
        } else {
            size(&a.shape[..ar - 1])?
        };
        let mut out;
        if len > 0 && k > 0 {
            let op = Op::MatMul { m, k, n };
            if let Some(device) = device
                && self.fixed
                && br == 2
                && k >= 128
                && n >= 128
                && len.saturating_mul(k) >= 64_000_000
            {
                if self.cached.as_ref().is_none_or(|(rows, _)| *rows != m) {
                    let runner = (device.compile)(Plan {
                        slots: vec![
                            Slot {
                                size: u.len(),
                                initial: None,
                            },
                            Slot {
                                size: v.len(),
                                initial: Some(v.to_vec()),
                            },
                            Slot {
                                size: len,
                                initial: None,
                            },
                        ],
                        steps: vec![Command {
                            op,
                            src: vec![0, 1],
                            dst: 2,
                            len,
                        }],
                        input: 0,
                        outputs: vec![2],
                        input_shape: a.shape.clone(),
                        output_shapes: vec![shape.clone()],
                    })?;
                    self.cached = Some((m, runner));
                }
                let runner = &mut self.cached.as_mut().unwrap().1;
                out = read_matrix(&mut **runner, u, &shape, len, scratch)?;
            } else {
                out = scratch.buffer(len);
                crate::cpu::execute(&op, |i| if i == 0 { u } else { v }, &mut out);
            }
        } else {
            out = scratch.buffer(len);
        }
        if let Some(bias) = x.get(2) {
            ensure!(column(bias, n), "expected Gemm column bias");
            let bias = bias.floats()?;
            if n > 0 {
                for row in out.chunks_exact_mut(n) {
                    for (v, b) in row.iter_mut().zip(bias) {
                        *v += b;
                    }
                }
            }
        }
        Ok(Value::new(shape, out))
    }
}

pub(super) fn fuse(steps: &mut Vec<Step>, uses: &HashMap<usize, usize>, slots: &Slots) {
    rotary::fuse(steps, uses, slots);
    let mut i = 0;
    while i + 3 <= steps.len() {
        let [gather, flat, gemm] = &steps[i..i + 3] else {
            unreachable!()
        };
        if gather.node.op == "Gather"
            && attr(&gather.node, "axis", 0) == 0
            && gather.inputs.len() == 2
            && flat.node.op == "Flatten"
            && attr(&flat.node, "axis", 1) == 1
            && gemm.node.op == "Gemm"
            && [gather, flat]
                .iter()
                .all(|s| s.outputs.len() == 1 && uses.get(&s.outputs[0]) == Some(&1))
            && flat.inputs == gather.outputs
            && gemm.inputs[0] == flat.outputs[0]
        {
            let inputs = gather.inputs.clone();
            steps.drain(i..i + 2);
            steps[i].inputs.splice(..1, inputs);
            steps[i].kernel.gather = true;
        }
        i += 1;
    }
    let scalar = |id: usize| {
        let v = &slots.values[id];
        if v.shape.is_empty()
            && let Ok(&[x]) = v.floats()
        {
            Some(x)
        } else {
            None
        }
    };
    let mut i = 0;
    while i + 5 <= steps.len() {
        let [div, erf, add, mul, half] = &steps[i..i + 5] else {
            unreachable!()
        };
        if div.node.op == "Div"
            && erf.node.op == "Erf"
            && add.node.op == "Add"
            && mul.node.op == "Mul"
            && half.node.op == "Mul"
            && [div, erf, add, mul]
                .iter()
                .all(|s| s.outputs.len() == 1 && uses.get(&s.outputs[0]) == Some(&1))
            && div.inputs.len() == 2
            && add.inputs.len() == 2
            && half.inputs.len() == 2
            && scalar(div.inputs[1]) == Some(std::f32::consts::SQRT_2)
            && scalar(add.inputs[1]) == Some(1.)
            && scalar(half.inputs[1]) == Some(0.5)
            && erf.inputs == div.outputs
            && add.inputs[0] == erf.outputs[0]
            && mul.inputs == [div.inputs[0], add.outputs[0]]
            && half.inputs[0] == mul.outputs[0]
        {
            let input = div.inputs[0];
            steps.drain(i..i + 4);
            steps[i].inputs = vec![input];
            steps[i].kernel.gelu = true;
        }
        i += 1;
    }
    let mut i = 0;
    while i + 4 <= steps.len() {
        let [dot, scale, soft, product] = &steps[i..i + 4] else {
            unreachable!()
        };
        if dot.node.op == "MatMul"
            && scale.node.op == "Mul"
            && soft.node.op == "Softmax"
            && product.node.op == "MatMul"
            && attr(&soft.node, "axis", -1) == -1
            && scale.inputs.len() == 2
            && soft.inputs.len() == 1
            && [dot, scale, soft]
                .iter()
                .all(|s| s.outputs.len() == 1 && uses.get(&s.outputs[0]) == Some(&1))
            && scale.inputs[0] == dot.outputs[0]
            && soft.inputs[0] == scale.outputs[0]
            && product.inputs[0] == soft.outputs[0]
            && let scalar = &slots.values[scale.inputs[1]]
            && scalar.shape.is_empty()
            && let Ok(&[factor]) = scalar.floats()
        {
            let inputs = vec![dot.inputs[0], dot.inputs[1], product.inputs[1]];
            steps.drain(i..i + 3);
            steps[i].inputs = inputs;
            steps[i].kernel.attention = Some(factor);
        }
        i += 1;
    }
}

// Keep the expanded hidden layer on the device. Only combine private
// intermediates whose entire live range is inside this sequence.
pub(super) fn group_projections(steps: &mut Vec<Step>, slots: &Slots) {
    let mut i = 0;
    while i + 3 <= steps.len() {
        let [a, gelu, b] = &steps[i..i + 3] else {
            unreachable!()
        };
        if gelu.kernel.gelu
            && [a, b].iter().all(|s| {
                s.node.op == "Gemm"
                    && !s.kernel.gather
                    && s.inputs.len() == 3
                    && s.outputs.len() == 1
                    && s.inputs[1..].iter().all(|&id| slots.constants[id])
                    // A zero-width product still produces its bias. Leave
                    // empty weights to the ordinary Gemm implementation.
                    && slots.values[s.inputs[1]].len() > 0
            })
            && gelu.inputs == a.outputs
            && gelu.outputs == [b.inputs[0]]
            && gelu.release.contains(&a.outputs[0])
            && b.release.contains(&gelu.outputs[0])
        {
            let mut inputs = a.inputs.clone();
            inputs.extend_from_slice(&b.inputs[1..]);
            let release = a.release.clone();
            steps.drain(i..i + 2);
            steps[i].inputs = inputs;
            steps[i].release.extend(release);
            steps[i].kernel.feed_forward = true;
        }
        i += 1;
    }
}
