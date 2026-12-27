//! Project the entire sequence with the ordinary MatMul kernels. Only the
//! recurrent product and gate updates depend on the preceding time step.
use super::*;
use crate::backend::Op;

pub(super) fn direction(node: &Node) -> Result<u32> {
    Ok(match node.string("direction", b"forward") {
        b"forward" => 0,
        b"reverse" => 1,
        b"bidirectional" => 2,
        _ => bail!("invalid LSTM direction"),
    })
}

pub(super) fn prepare(node: &Node, ids: &mut Vec<usize>, slots: &mut Slots) -> Result<Step> {
    ensure!(
        (3..=7).contains(&ids.len())
            && node.output.len() <= 3
            && attr(node, "layout", 0) == 0
            && attr(node, "input_forget", 0) == 0
            && !node
                .attrs
                .iter()
                .any(|a| matches!(a.name.as_str(), "clip" | "activations")),
        "expected time-major LSTM with default gates"
    );
    let dirs = if direction(node)? == 2 { 2 } else { 1 };
    let hidden = usize::try_from(attr(node, "hidden_size", 0))?;
    ensure!(
        (1..=MAX_ELEMENTS / 8).contains(&hidden),
        "invalid LSTM hidden size"
    );
    let gates = 4 * hidden;
    let (w, r) = (&slots.values[ids[1]], &slots.values[ids[2]]);
    let &[d, width, input] = w.shape.as_slice() else {
        bail!("expected constant LSTM weights")
    };
    ensure!(
        d == dirs && input > 0 && width == gates && r.shape.as_slice() == [dirs, gates, hidden],
        "invalid LSTM weights"
    );
    let w = math::transposed(w, dirs * gates, input)?;
    let r = math::transposed(r, gates, hidden)?;
    let weights = slots.add(Some(Value::new(vec![input, dirs * gates], w)));
    let out = slots.add(None);
    let dot = Step::new(
        Node {
            op: "MatMul".into(),
            ..Default::default()
        },
        vec![ids[0], weights],
        vec![out],
        None,
    );
    ids.remove(0);
    ids[0] = out;
    ids[1] = slots.add(Some(Value::new(vec![dirs, hidden, gates], r)));
    Ok(dot)
}

pub(super) fn run(node: &Node, x: &[&Value], scratch: &mut Scratch) -> Result<Results> {
    let (&[steps, batch, width], &[dirs, hidden, gates]) =
        (x[0].shape.as_slice(), x[1].shape.as_slice())
    else {
        bail!("invalid LSTM input rank")
    };
    ensure!(batch > 0 && width == dirs * gates, "invalid LSTM input");
    let projection = x[0].floats()?;
    let weights = x[1].floats()?;
    let bias = optional(x, 2)
        .map(|v| {
            ensure!(v.shape.as_slice() == [dirs, 2 * gates], "invalid LSTM bias");
            v.floats()
        })
        .transpose()?;
    let lengths = optional(x, 3)
        .map(|v| {
            let lengths = v.ints()?;
            ensure!(
                v.shape.as_slice() == [batch]
                    && lengths.iter().all(|&l| (0..=steps as i64).contains(&l)),
                "invalid LSTM lengths"
            );
            Ok::<_, crate::Error>(lengths)
        })
        .transpose()?;
    let state: Shape = smallvec![dirs, batch, hidden];
    let len = size(&state)?;
    let mut initial = |i| -> Result<_> {
        if let Some(v) = optional(x, i) {
            ensure!(v.shape == state, "invalid LSTM initial state");
            Ok(scratch.copy(v.floats()?))
        } else {
            Ok(scratch.buffer(len))
        }
    };
    let mut h = initial(4)?;
    let mut c = initial(5)?;
    let shape: Shape = smallvec![steps, dirs, batch, hidden];
    let mut y = scratch.buffer(size(&shape)?);
    let mut recurrent = scratch.buffer(size(&[batch, gates])?);
    let product = Op::MatMul {
        m: batch,
        k: hidden,
        n: gates,
    };
    for d in 0..dirs {
        let reverse = d == 1 || direction(node)? == 1;
        let r = &weights[d * hidden * gates..][..hidden * gates];
        let first = d * batch * hidden;
        for t in 0..steps {
            let prev = &h[first..][..batch * hidden];
            crate::cpu::execute(&product, |i| if i == 0 { prev } else { r }, &mut recurrent);
            for b in 0..batch {
                let length = lengths.map_or(steps, |l| l[b] as usize);
                if t >= length {
                    continue;
                }
                let time = if reverse { length - 1 - t } else { t };
                let base = ((time * batch + b) * dirs + d) * gates;
                let gate = |j| {
                    let mut v = projection[base + j] + recurrent[b * gates + j];
                    if let Some(bias) = bias {
                        let k = d * 2 * gates + j;
                        v += bias[k] + bias[k + gates];
                    }
                    v
                };
                let sigmoid = |v: f32| 1. / (1. + (-v).exp());
                for i in 0..hidden {
                    let j = first + b * hidden + i;
                    // ONNX orders gates as input, output, forget, cell.
                    c[j] = sigmoid(gate(i + 2 * hidden)) * c[j]
                        + sigmoid(gate(i)) * gate(i + 3 * hidden).tanh();
                    h[j] = sigmoid(gate(i + hidden)) * c[j].tanh();
                    y[time * len + j] = h[j];
                }
            }
        }
    }
    scratch.recycle(recurrent);
    let mut outputs: Results = smallvec![scratch.value(shape, y)];
    for data in [h, c] {
        if outputs.len() < node.output.len() {
            outputs.push(scratch.value(state.clone(), data));
        } else {
            scratch.recycle(data);
        }
    }
    Ok(outputs)
}
