use super::*;
use crate::backend::Op;

#[derive(Clone, Copy)]
pub(super) enum RowOp {
    Standardize(i64, f32),
    Snake,
}

#[derive(Default)]
pub(super) struct Kernel {
    pub(super) conv: Option<Box<conv::Plan>>,
    pub(super) row: Option<RowOp>,
    gather: bool,
    attention: Option<f32>,
    pub(super) gelu: bool,
    pub(super) rotary: Option<rotary::Rotation>,
}

fn scalar(slots: &Slots, id: usize) -> Option<f32> {
    let v = &slots.values[id];
    if v.shape.is_empty()
        && let Ok(&[x]) = v.floats()
    {
        Some(x)
    } else {
        None
    }
}

// Follow private edges, not instruction order. Other branches can run
// between the mean, the centered samples and the variance.
pub(super) fn fuse_rows(steps: &mut Vec<Step>, uses: &HashMap<usize, usize>, slots: &Slots) {
    let mut producer = vec![usize::MAX; slots.values.len()];
    let mut remove = vec![false; slots.values.len()];
    for i in 0..steps.len() {
        let (earlier, rest) = steps.split_at_mut(i);
        let step = &mut rest[0];
        let &[out] = step.outputs.as_slice() else {
            continue;
        };
        producer[out] = i;
        let source = |id: usize, op: &str, count| {
            earlier
                .get(producer[id])
                .filter(|s| s.node.op == op && uses.get(&id) == Some(&count))
        };
        let mean = |id| {
            let s = source(id, "ReduceMean", 1)?;
            let (x, axis) = match *s.inputs.as_slice() {
                [x, a] => (x, slots.values[a].int().ok()?),
                [x] => {
                    let &[d] = s.node.attr("axes")?.ints.as_slice() else {
                        return None;
                    };
                    (x, d)
                }
                _ => return None,
            };
            (attr(&s.node, "keepdims", 1) == 1 && (-8..8).contains(&axis)).then_some((x, axis))
        };
        if step.node.op == "Div"
            && let &[centered, root] = step.inputs.as_slice()
            && let Some(sub) = source(centered, "Sub", 3)
            && let &[input, avg] = sub.inputs.as_slice()
            && let Some((x, axis)) = mean(avg)
            && x == input
            && let Some(sqrt) = source(root, "Sqrt", 1)
            && let &[sum] = sqrt.inputs.as_slice()
            && let Some(add) = source(sum, "Add", 1)
            && let &[var, eps] = add.inputs.as_slice()
            && let Some(epsilon) = scalar(slots, eps)
            && let Some((square, d)) = mean(var)
            && d == axis
            && let Some(mul) = source(square, "Mul", 1)
            && mul.inputs == [centered, centered]
        {
            step.inputs = vec![x];
            step.kernel.row = Some(RowOp::Standardize(axis, epsilon));
            for id in [avg, centered, square, var, sum, root] {
                remove[id] = true;
            }
        }
        // Snake activation: x + gain * sin(frequency * x)^2.
        if step.node.op == "Add"
            && let &[a, b] = step.inputs.as_slice()
        {
            for (x, residual) in [(a, b), (b, a)] {
                if let Some(scale) = source(residual, "Mul", 1)
                    && let &[p, q] = scale.inputs.as_slice()
                    && let Some((square, gain, pow)) = [(p, q), (q, p)]
                        .into_iter()
                        .find_map(|(id, g)| Some((id, g, source(id, "Pow", 1)?)))
                    && let &[sine, power] = pow.inputs.as_slice()
                    && scalar(slots, power) == Some(2.)
                    && let Some(sin) = source(sine, "Sin", 1)
                    && let &[phase] = sin.inputs.as_slice()
                    && let Some(mul) = source(phase, "Mul", 1)
                    && let &[u, v] = mul.inputs.as_slice()
                    && (u == x || v == x)
                {
                    step.inputs = vec![x, if u == x { v } else { u }, gain];
                    step.kernel.row = Some(RowOp::Snake);
                    for id in [phase, sine, square, residual] {
                        remove[id] = true;
                    }
                    break;
                }
            }
        }
    }
    steps.retain(|s| !remove[s.outputs[0]]);
}

pub(super) fn transposed(w: &Value, rows: usize, cols: usize) -> Result<Vec<f32>> {
    let src = w.floats()?;
    let mut dst = vec![0f32; src.len()];
    let matrix = (rows * cols).max(1);
    for (a, b) in src.chunks_exact(matrix).zip(dst.chunks_exact_mut(matrix)) {
        for j in 0..rows {
            for i in 0..cols {
                b[i * rows + j] = a[j * cols + i];
            }
        }
    }
    Ok(dst)
}

pub(super) fn prepare(n: &Node, ids: &mut [usize], slots: &mut Slots) -> Result<()> {
    if matches!(n.op.as_str(), "Gemm" | "MatMul") {
        ensure!(
            ids.len() == 2 || (n.op == "Gemm" && ids.len() == 3),
            "invalid matrix inputs"
        );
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
                ensure!(
                    slots.constants[ids[1]],
                    "expected constant transposed weights"
                );
                let w = &slots.values[ids[1]];
                let [cols, rows] = w.shape[..] else {
                    bail!("expected weight matrix")
                };
                let dst = transposed(w, cols, rows)?;
                ids[1] = slots.add(Some(Value::new(vec![rows, cols], dst)));
            }
        }
    }
    Ok(())
}

// Gemm broadcasts C to [m, n]. A fused gather may be working on a row tile.
pub(super) fn add_bias(
    bias: Option<&Value>,
    out: &mut [f32],
    [m, n]: [usize; 2],
    first: usize,
) -> Result<()> {
    let Some(b) = bias else { return Ok(()) };
    let (rows, cols) = match *b.shape {
        [] => (1, 1),
        [cols] => (1, cols),
        [rows, cols] => (rows, cols),
        _ => bail!("expected a scalar, vector or matrix bias"),
    };
    ensure!(
        (rows == 1 || rows == m) && (cols == 1 || cols == n),
        "incompatible Gemm bias"
    );
    let data = b.floats()?;
    for (i, row) in out.chunks_exact_mut(n.max(1)).enumerate() {
        let start = if rows == 1 { 0 } else { (first + i) * cols };
        if cols == 1 {
            row.iter_mut().for_each(|v| *v += data[start]);
        } else {
            for (v, &offset) in row.iter_mut().zip(&data[start..]) {
                *v += offset;
            }
        }
    }
    Ok(())
}

impl Kernel {
    pub(super) fn run(&self, node: &Node, x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
        if self.gather {
            if x[0].shape.len() == 2 && x[1].shape.len() == 2 {
                return gather::product(x[0], x[1], x[2], x.get(3).copied(), scratch);
            }
            // Other ranks retain ordinary Gather and Flatten semantics.
            let spec = Node {
                op: "Gather".into(),
                ..Node::default()
            };
            let mut rows = index::eval(&spec, &x[..2])?.remove(0);
            ensure!(!rows.shape.is_empty(), "expected rows");
            rows.shape = smallvec![rows.shape[0], size(&rows.shape[1..])?];
            let mut args = vec![&rows];
            args.extend_from_slice(&x[2..]);
            return Self::matmul(node, &args, scratch);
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
                let mut scores = Self::matmul(node, &[q, kt], scratch)?;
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
                return Self::matmul(node, &[&weights, v], scratch);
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
            let len = size(&shape)?;
            let mut out = scratch.take::<f32>(len);
            out.resize(len, 0.);
            attention::run(
                [groups, m, k, tokens, n],
                scale,
                q.floats()?,
                kt.floats()?,
                v.floats()?,
                &mut out,
                scratch,
            )?;
            return Ok(scratch.value(shape, out));
        }
        Self::matmul(node, x, scratch)
    }
    fn matmul(node: &Node, x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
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
        let mut shape = Shape::from_slice(&a.shape[..ar - 1]);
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
        let mut out = scratch.buffer(len);
        if len > 0 && k > 0 {
            product([m, k, n], u, v, &mut out);
        }
        add_bias(x.get(2).copied(), &mut out, [m, n], 0)?;
        Ok(scratch.value(shape, out))
    }
}

pub(super) fn product([m, k, n]: [usize; 3], x: &[f32], w: &[f32], dst: &mut [f32]) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if m <= 128
        && k >= 64
        && n >= 256
        && n.is_multiple_of(64)
        && dst.len() == m * n
        && crate::cpu::short_matrix([m, k, n], x, w, dst)
    {
        return;
    }
    crate::cpu::execute(&Op::MatMul { m, k, n }, |i| if i == 0 { x } else { w }, dst);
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
            && scalar(slots, div.inputs[1]) == Some(std::f32::consts::SQRT_2)
            && scalar(slots, add.inputs[1]) == Some(1.)
            && scalar(slots, half.inputs[1]) == Some(0.5)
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
