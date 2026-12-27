//! Fuse split-half rotation only when its internal results are private.
use super::*;
use rayon::prelude::*;

// Slots 0..5 hold input, cosine, sine, split sizes and axis. The Split
// appends two outputs, then each successive operation appends one.
const CHAIN: [(&str, usize, usize); 12] = [
    ("Split", 0, 3),
    ("Squeeze", 5, 4),
    ("Squeeze", 6, 4),
    ("Mul", 7, 1),
    ("Mul", 8, 2),
    ("Sub", 9, 10),
    ("Mul", 8, 1),
    ("Mul", 7, 2),
    ("Add", 12, 13),
    ("Unsqueeze", 11, 4),
    ("Unsqueeze", 14, 4),
    ("Concat", 15, 16),
];

pub(super) struct Rotation {
    axis: i64,
    original: Vec<Node>,
}

pub(super) fn fuse(steps: &mut Vec<Step>, uses: &HashMap<usize, usize>, slots: &Slots) {
    let mut i = 0;
    while let Some(s) = steps.get(i..i + CHAIN.len()) {
        i += 1;
        if s[0].node.op != "Split" || s.iter().any(|op| op.inputs.len() != 2) {
            continue;
        }
        let a = attr(&s[0].node, "axis", 0);
        let constant = |id: usize, data: &[i64]| {
            slots.constants[id]
                && slots.values[id].shape.as_slice() == [data.len()]
                && slots.values[id].ints().is_ok_and(|v| v == data)
        };
        if attr(&s[11].node, "axis", i64::MIN) != a || !constant(s[0].inputs[1], &[1, 1]) {
            continue;
        }
        let inputs = [s[0].inputs[0], s[3].inputs[1], s[4].inputs[1]];
        let mut ids = vec![inputs[0], inputs[1], inputs[2], s[0].inputs[1], usize::MAX];
        let matches = s
            .iter()
            .zip(CHAIN)
            .enumerate()
            .all(|(j, (op, (name, l, r)))| {
                let readers = if j == 1 || j == 2 { 2 } else { 1 };
                let ok = op.node.op == name
                    && op.outputs.len() == 1 + usize::from(j == 0)
                    && op
                        .node
                        .attrs
                        .iter()
                        .all(|v| matches!(j, 0 | 11) && v.name == "axis")
                    && (j == 11 || op.outputs.iter().all(|id| uses.get(id) == Some(&readers)))
                    && op.inputs[0] == ids[l]
                    && if r == 4 {
                        constant(op.inputs[1], &[a])
                    } else {
                        op.inputs[1] == ids[r]
                    };
                ids.extend(&op.outputs);
                ok
            });
        if matches {
            let original = s.iter().map(|op| op.node.clone()).collect();
            steps.drain(i - 1..i + 10);
            steps[i - 1].inputs = inputs.to_vec();
            steps[i - 1].kernel.rotary = Some(Rotation { axis: a, original });
        }
    }
}

impl Rotation {
    pub(super) fn run(&self, x: &[&Value], scratch: &mut Scratch) -> Result<Value> {
        let [v, c, s] = x else {
            bail!("invalid rotation inputs")
        };
        let a = axis(self.axis, v.shape.len())?;
        ensure!(v.shape[a] == 2, "invalid rotation split");
        let mut half = v.shape.clone();
        half.remove(a);
        // A singleton dimension before the split broadcasts angles across
        // a contiguous group of rows. All other layouts retain ONNX semantics.
        if let (Ok(input), Ok(cos), Ok(sin)) = (v.floats(), c.floats(), s.floats())
            && !input.is_empty()
            && c.shape == s.shape
            && half.len() == c.shape.len()
            && let Some(b) = (0..a).find(|&b| {
                c.shape[b] == 1 && half[..b] == c.shape[..b] && half[b + 1..] == c.shape[b + 1..]
            })
        {
            let width = size(&half[a..])?;
            let span = size(&half[b + 1..])?;
            let block = 2 * span * half[b];
            let mut out = scratch.buffer(input.len());
            out.par_chunks_exact_mut(block)
                .enumerate()
                .with_min_len((4096 / block).max(1))
                .for_each(|(i, dst)| {
                    let pair = (&cos[i * span..][..span], &sin[i * span..][..span]);
                    for (src, dst) in input[i * block..][..block]
                        .chunks_exact(2 * span)
                        .zip(dst.chunks_exact_mut(2 * span))
                    {
                        if width == 3 {
                            rotate(src, dst, pair, 3)
                        } else {
                            rotate(src, dst, pair, width)
                        }
                    }
                });
            return Ok(scratch.value(v.shape.clone(), out));
        }
        let mut values = x.iter().map(|v| (*v).clone()).collect::<Vec<_>>();
        values.push(Value::new(vec![2], vec![1i64, 1]));
        values.push(Value::new(vec![1], vec![self.axis]));
        for (node, (_, a, b)) in self.original.iter().zip(CHAIN) {
            let y = ops::eval(
                node,
                &[&values[a], &values[b]],
                &mut math::Kernel::default(),
                None,
                scratch,
            )?;
            values.extend(y);
        }
        Ok(values.pop().unwrap())
    }
}

#[inline(always)]
fn rotate(src: &[f32], dst: &mut [f32], (c, s): (&[f32], &[f32]), w: usize) {
    for (p, (x, y)) in src
        .chunks_exact(2 * w)
        .zip(dst.chunks_exact_mut(2 * w))
        .enumerate()
    {
        for j in 0..w {
            let i = p * w + j;
            y[j] = x[j] * c[i] - x[w + j] * s[i];
            y[w + j] = x[w + j] * c[i] + x[j] * s[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::Attr;

    fn graph() -> (Vec<Step>, HashMap<usize, usize>, Slots) {
        let mut slots = Slots {
            values: vec![],
            constants: vec![],
        };
        for _ in 0..3 {
            slots.add(None);
        }
        slots.add(Some(Value::new(vec![2], vec![1i64, 1])));
        slots.add(Some(Value::new(vec![1], vec![2i64])));
        let mut uses = HashMap::new();
        let mut step = |op: &str, inputs: [usize; 2]| {
            for id in inputs {
                *uses.entry(id).or_default() += 1;
            }
            let mut node = Node {
                op: op.into(),
                ..Default::default()
            };
            if matches!(op, "Split" | "Concat") {
                node.attrs.push(Attr {
                    name: "axis".into(),
                    i: 2,
                    ..Default::default()
                });
            }
            let mut outputs = vec![slots.add(None)];
            if op == "Split" {
                outputs.push(slots.add(None));
            }
            node.output = outputs.iter().map(|id| id.to_string()).collect();
            Step {
                node,
                inputs: inputs.to_vec(),
                outputs,
                release: vec![],
                body: None,
                kernel: Default::default(),
            }
        };
        let steps = vec![
            step("Split", [0, 3]),
            step("Squeeze", [5, 4]),
            step("Squeeze", [6, 4]),
            step("Mul", [7, 1]),
            step("Mul", [8, 2]),
            step("Sub", [9, 10]),
            step("Mul", [8, 1]),
            step("Mul", [7, 2]),
            step("Add", [12, 13]),
            step("Unsqueeze", [11, 4]),
            step("Unsqueeze", [14, 4]),
            step("Concat", [15, 16]),
        ];
        (steps, uses, slots)
    }

    #[test]
    fn only_private_matching_pairs_fuse() {
        for case in 0..4 {
            let (mut steps, mut uses, mut slots) = graph();
            match case {
                0 => *uses.get_mut(&7).unwrap() += 1,
                1 => steps[5].inputs.reverse(),
                2 => slots.values[4] = Value::new(vec![1], vec![1i64]),
                _ => steps[11].node.attrs[0].i = 1,
            }
            fuse(&mut steps, &uses, &slots);
            assert_eq!(steps.len(), 12);
        }
    }

    #[test]
    fn split_half_rotation_matches_broadcast_arithmetic() -> Result<()> {
        let (mut steps, uses, slots) = graph();
        fuse(&mut steps, &uses, &slots);
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].inputs, [0, 1, 2]);
        let rotation = steps[0].kernel.rotary.as_ref().unwrap();
        for width in [3, 5] {
            let data = (0..4 * 7 * 2 * width)
                .map(|p| p as f32 - 9.)
                .collect::<Vec<_>>();
            let x = Value::new(vec![4, 7, 2, width], data.clone());
            for dims in [vec![4, 1, width], vec![width]] {
                let count = dims.iter().product();
                let c = Value::new(
                    dims.clone(),
                    (0..count).map(|i| i as f32 * 0.25).collect::<Vec<_>>(),
                );
                let s = Value::new(dims, vec![0.5f32; count]);
                let y = rotation.run(&[&x, &c, &s], &mut Scratch::default())?;
                assert_eq!(y.shape, x.shape);
                let out = y.floats()?;
                for r in 0..28 {
                    for d in 0..width {
                        let j = 2 * width * r + d;
                        let cos = ((r / 7 * width + d) % count) as f32 * 0.25;
                        assert_eq!(out[j], data[j] * cos - data[j + width] * 0.5);
                        assert_eq!(out[j + width], data[j + width] * cos + data[j] * 0.5);
                    }
                }
            }
        }
        Ok(())
    }
}
