use super::fuse::{
    farthest, fuse_affine_snake, fuse_squared_distances, inline_releases, reusable_prefix,
};
use super::*;

use crate::{
    dynamic::{Step, encoding::OPS},
    onnx::Node,
};

#[test]
fn squared_distance_releases_only_private_edges() -> Result<()> {
    let step = |op: &str, inputs, out, release| {
        let node = Node {
            op: op.into(),
            ..Default::default()
        };
        let mut s = Step::new(node, inputs, vec![out], None);
        s.release = release;
        s
    };
    let chain = || Program {
        inputs: vec![1, 2],
        outputs: vec![6],
        captures: vec![],
        steps: vec![
            step("Sub", vec![1, 2], 4, vec![2]),
            step("Pow", vec![4, 3], 5, vec![4]),
            step("ReduceSum", vec![5], 6, vec![5]),
        ],
        scratch: Default::default(),
    };
    let mut values = vec![Value::new(vec![], vec![2.0f32]); 7];
    let mut p = chain();
    fuse_squared_distances(&mut p, &values)?;
    assert_eq!(p.steps.len(), 1);
    assert_eq!(p.steps[0].inputs, [1, 0, 2]);
    assert_eq!(p.steps[0].release, [2]);
    for j in 1..=2 {
        let mut p = chain();
        p.steps[j].release.clear();
        fuse_squared_distances(&mut p, &values)?;
        assert_eq!(p.steps.len(), 3);
    }
    let mut p = chain();
    p.steps[2].inputs.extend([1, 2]);
    assert!(fuse_squared_distances(&mut p, &values).is_err());
    values[3] = Value::new(vec![1], vec![2.0f32]);
    let mut p = chain();
    fuse_squared_distances(&mut p, &values)?;
    assert_eq!(p.steps.len(), 3);
    Ok(())
}

#[test]
fn inline_releases_keep_reset_order_and_general_fallback() -> Result<()> {
    assert_eq!(inline_releases(0, &[]), None);
    let mut code = vec![0; 7];
    let mut step = Step::new(
        Node {
            op: "Add".into(),
            ..Default::default()
        },
        vec![1, 2],
        vec![3],
        None,
    );
    for (ids, expected) in [
        (vec![], Some(0x8000_0000)),
        (vec![5], Some(0x8000_0005)),
        (vec![17, 0x7fff], Some(0xbfff_8011)),
        (vec![0], None),
        (vec![0x8000], None),
        (vec![1, 2, 3], None),
    ] {
        step.release = ids;
        let c = encoding::instruction("CUDA", &mut code, &step, 0)?;
        assert_eq!(inline_releases(c.args[0] + 1, &code), expected);
    }
    Ok(())
}

#[test]
fn stage_numbers_follow_each_encoded_operation() -> Result<()> {
    let command = |op: &str, outputs: usize| {
        let node = Node {
            op: op.into(),
            ..Default::default()
        };
        let step = Step::new(node, vec![1, 2], vec![3; outputs], None);
        encoding::instruction("CUDA", &mut vec![], &step, 9)
    };
    let body = Program {
        scratch: Default::default(),
        inputs: vec![4, 5, 6],
        outputs: vec![5, 9],
        captures: vec![],
        steps: (6..9)
            .map(|id| {
                Step::new(
                    Node {
                        op: "Identity".into(),
                        ..Default::default()
                    },
                    vec![id],
                    vec![id + 1],
                    None,
                )
            })
            .collect(),
    };
    let iterate = Step::new(
        Node {
            op: "Loop".into(),
            ..Default::default()
        },
        vec![1, 0, 2],
        vec![3],
        Some(body),
    );
    let cmds = [
        command("Unique", 1)?,
        command("TopK", 2)?,
        command("NonZero", 1)?,
        command("ScatterND", 1)?,
        command("CumSum", 1)?,
        command("MatMul", 1)?,
        command("Softmax", 1)?,
        command("Shape", 1)?,
        command("Add", 1)?,
        encoding::instruction("CUDA", &mut vec![], &iterate, 9)?,
    ];
    verify_signatures(
        &[PTX],
        calls(&cmds, [20, 2, 0, 0]).map(|(name, _)| (name, 5, 9)),
    )?;
    let mut launches = calls(&cmds, [20, 2, 0, 0]);
    for (c, range) in cmds
        .iter()
        .zip([0..17, 0..14, 13..17, 1..4, 0..1, 0..1, 0..1, 0..0, 0..1])
    {
        assert_eq!(launches.next(), Some(("dyn_prepare", c.args)));
        for stage in range {
            let [x, y, _, w] = c.args;
            let entry = match OPS[y as usize] {
                "MatMul" | "Softmax" => "dyn_math",
                "Add" => "dyn_ops",
                _ => "dyn_index",
            };
            let call = (entry, [x, y, stage, w]);
            assert_eq!(launches.next(), Some(call));

            let expected = match entry {
                "dyn_index" if stage == 15 => 1,
                "dyn_index" => 640,
                "dyn_math" => 480,
                _ => 480,
            };
            assert_eq!(grid(call, 160), (expected, 128));
        }
    }
    assert_eq!(launches.next(), Some(("dyn_iterate", [0, 62, 3, 9])));
    assert_eq!(launches.next(), Some(("dyn_publish", [20, 2, 0, 0])));
    assert_eq!(launches.next(), None);
    assert_eq!(grid(("dyn_recur", [0; 4]), 160), (320, 512));
    Ok(())
}

#[test]
fn constant_uploads_preserve_word_offsets_across_flushes() -> Result<()> {
    use crate::dynamic::Data;
    let direct = 1 << 18;
    let values = [
        (8, Data::B(Arc::new(vec![true]))),
        (12, Data::I(Arc::new(vec![i64::MAX]))),
        (20, Data::F(Arc::new(vec![]))),
        (20, Data::F(Arc::new(vec![1.25; direct]))),
        (20 + 4 * direct as u64, Data::B(Arc::new(vec![false, true]))),
    ];
    let mut calls = Vec::new();
    upload_constants(values.into_iter(), 2, direct + 7, |start, data| {
        calls.push((start, data.len()));
        match start {
            2 => assert_eq!(data, [1, u32::MAX, i32::MAX as u32]),
            5 => assert!(data.iter().all(|&x| x == 1.25f32.to_bits())),
            _ => assert_eq!(data, [0, 1]),
        }
        Ok(())
    })?;
    assert_eq!(calls, [(2, 3), (5, direct), (5 + direct, 2)]);
    Ok(())
}

#[test]
fn dense_workspace_hints_are_bounded() {
    assert_eq!(initial_work_words(1, 0, 0), 16 << 10);
    assert_eq!(initial_work_words(48 << 20, 2, 128), 8 << 20);
    assert_eq!(initial_work_words(128, 3000, 3200), 16 << 20);
    assert_eq!(initial_work_words(1, usize::MAX, usize::MAX), 32 << 20);
}

#[test]
fn growth_preserves_permanent_words_and_requires_progress() -> Result<()> {
    assert_eq!(initial_sort_words(0), 1 << 18);
    assert_eq!(initial_sort_words(1 << 18), 1 << 20);
    assert_eq!(initial_sort_words(usize::MAX), 32 << 20);
    let sizes = [1040, 40, 100, 8, 51];
    let check = |status| growth(status, 1024, sizes);
    assert_eq!(check(0x4000_0004)?, (0, 1056));
    assert_eq!(check(0x4000_0020)?, (0, 1072));
    assert_eq!(check(0x2000_0009)?, (3, 16));
    if usize::BITS == 64 {
        assert_eq!(check(0x3fff_ffff)?, (3, 1 << 29));
    }
    assert_eq!(check(0x8000_0041)?, (4, 65));
    assert_eq!(check(0x8000_0034)?, (4, 63));
    let big = [1040, 40, 100, 8, 1 << 20];
    assert_eq!(growth(0x8010_0001, 1024, big)?, (4, (1 << 20) + (16 << 10)));
    for bad in [23, 0x2000_0008, 0x4000_0003, 0x8000_0033, u32::MAX] {
        assert!(check(bad).is_err());
    }
    assert!(growth(0x4000_0004, 16, [LIMIT, 1, 1, 1, 1]).is_err());
    Ok(())
}

#[test]
fn publication_checks_header_and_payload_before_slicing() -> Result<()> {
    use crate::{TensorData, value::ElementType};

    let port = Port {
        name: "result".into(),
        ty: ElementType::Int64,
        dims: vec![None],
    };
    assert_eq!(initial_output_words(std::slice::from_ref(&port)), 51);
    let mut sized = Port {
        name: "fixed".into(),
        ty: ElementType::Int64,
        dims: vec![Some(3), Some(7)],
    };
    assert_eq!(initial_output_words(std::slice::from_ref(&sized)), 54);
    sized.dims[1] = Some(usize::MAX);
    assert_eq!(initial_output_words(&[sized]), 51);
    let mut out = [Tensor::from_array(([1], vec![0.]))?];
    let ports = [port];
    let mut words = [0, 7, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0x8000_0000];
    for n in 0..words.len() {
        assert!(encoding::status("CUDA", &[], &ports, &words[..n], &mut out).is_err());
    }
    assert_eq!(encoding::status("CUDA", &[], &ports, &words, &mut out)?, 0);
    assert_eq!(out[0].data(), TensorData::Int64(&[i64::MIN + 1]));
    words[2] = 9;
    assert!(encoding::status("CUDA", &[], &ports, &words, &mut out).is_err());
    words[0] = 0x8000_0080;
    assert_eq!(
        encoding::status("CUDA", &[], &ports, &words, &mut out)?,
        words[0]
    );
    Ok(())
}

#[test]
fn sampling_requires_the_same_carried_values_and_all_body_operations() {
    use crate::{dynamic::Data, onnx::Attr};

    let mut values = vec![Value::new(vec![], Data::Missing); 31];
    values[3] = Value::new(vec![], vec![-3.5f32]);
    values[4] = Value::new(vec![1], vec![1i64]);
    values[5] = Value::new(vec![1], vec![-1i64]);
    values[6] = Value::new(vec![], vec![false]);
    values[7] = Value::new(vec![], vec![true]);
    let op = |name: &str, inputs: &[usize], out| {
        let mut node = Node {
            op: name.into(),
            ..Default::default()
        };
        if matches!(name, "ArgMax" | "ReduceSum") {
            node.attrs.push(Attr {
                name: "keepdims".into(),
                i: 0,
                ..Default::default()
            });
        }
        Step::new(node, inputs.to_vec(), vec![out], None)
    };
    let sampling = || {
        let body = Program {
            scratch: Default::default(),
            inputs: vec![12, 13, 14, 15, 16],
            outputs: vec![25, 22, 24, 21],
            captures: vec![1, 2],
            // Interleave independent producers. The squared distance has
            // already been normalized to a three-input reduction here.
            steps: vec![
                op("Gather", &[1, 15], 17),
                op("Reshape", &[12, 4], 18),
                op("Reshape", &[15, 4], 19),
                op("ReduceSum", &[1, 5, 17], 20),
                op("Min", &[16, 20], 21),
                op("ScatterElements", &[14, 18, 19], 22),
                op("Where", &[2, 21, 3], 23),
                op("ArgMax", &[23], 24),
                op("Identity", &[13], 25),
            ],
        };
        Step::new(
            Node {
                op: "Loop".into(),
                ..Default::default()
            },
            vec![8, 7, 9, 10, 11],
            vec![26, 27, 28],
            Some(body),
        )
    };
    assert_eq!(
        farthest(&sampling(), &values),
        Some([1, 2, (-3.5f32).to_bits()])
    );
    for (name, arg, replacement) in [
        ("Gather", 1, 12),          // gather by iteration
        ("ScatterElements", 1, 19), // write to the point's index
        ("Where", 1, 16),           // choose from the previous minima
        ("Identity", 0, 6),         // stop after the first iteration
    ] {
        let mut s = sampling();
        let steps = &mut s.body.as_mut().unwrap().steps;
        let target = steps.iter_mut().find(|t| t.node.op == name).unwrap();
        target.inputs[arg] = replacement;
        assert_eq!(farthest(&s, &values), None, "{name}");
    }
    let mut s = sampling();
    s.body.as_mut().unwrap().outputs[3] = 23; // Carrying masked scores changes the loop.
    assert_eq!(farthest(&s, &values), None);
    let mut s = sampling();
    let steps = &mut s.body.as_mut().unwrap().steps;
    let argmax = steps.iter_mut().find(|t| t.node.op == "ArgMax").unwrap();
    argmax.node.attrs.push(Attr {
        name: "select_last_index".into(),
        i: 1,
        ..Default::default()
    });
    assert_eq!(farthest(&s, &values), None);
    let mut s = sampling();
    // Even an unused gather can fail. The fast path must not skip it.
    let body = s.body.as_mut().unwrap();
    values[29] = Value::new(vec![], vec![i64::MAX]);
    body.steps.push(op("Gather", &[1, 29], 30));
    assert_eq!(farthest(&s, &values), None);
}

// Slots 1 and 2 are feeds. Slots 3 to 5 are immutable. Slot zero is
// the ONNX placeholder for a missing optional operand.
fn prefix_op(name: &str, inputs: &[usize], outputs: &[usize], release: &[usize]) -> Step {
    let node = Node {
        op: name.into(),
        ..Default::default()
    };
    let mut step = Step::new(node, inputs.to_vec(), outputs.to_vec(), None);
    step.release = release.to_vec();
    step
}

fn prefix_of(steps: Vec<Step>) -> (usize, Vec<u32>) {
    let mut values = vec![Value::new(vec![], crate::dynamic::Data::Missing); 16];
    for value in &mut values[3..=5] {
        *value = Value::new(vec![1], vec![1i64]);
    }
    let program = Program {
        inputs: vec![1, 2],
        outputs: vec![],
        captures: vec![],
        scratch: Default::default(),
        steps,
    };
    let (n, mut borders) = reusable_prefix(&program, &values);
    (n, borders.pop().map(|(_, ids)| ids).unwrap_or_default())
}

#[test]
fn prefix_follows_shape_values_and_keeps_pending_releases() {
    let steps = vec![
        prefix_op("Shape", &[1], &[6], &[]),
        prefix_op("Gather", &[6, 3], &[7], &[6]),
        prefix_op("Concat", &[7, 4], &[8], &[7]),
        prefix_op("Reshape", &[1, 8], &[9], &[8, 1]),
        prefix_op("Cast", &[9], &[10], &[9]),
        prefix_op("Identity", &[10], &[11], &[10]),
        // The reshaped feed still has changing values. Both references
        // to its cast are live until Expand retires the Identity step.
        prefix_op("Expand", &[2, 11], &[12], &[11, 2]),
    ];
    assert_eq!(prefix_of(steps), (6, vec![10, 11]));

    let steps = vec![
        prefix_op("Split", &[1], &[6, 7], &[1]),
        prefix_op("Identity", &[6], &[8], &[6]),
        prefix_op("MatMul", &[7, 8], &[9], &[7, 8]),
    ];
    assert_eq!(prefix_of(steps), (3, vec![7, 8, 9]));
}

#[test]
fn prefix_distinguishes_preparation_reads_from_execution_reads() {
    for (op, args) in [
        ("Gather", &[3, 1][..]),
        ("Pad", &[1, 3, 2, 0]),
        ("Resize", &[1, 2, 0, 3]),
        ("ReduceSum", &[1, 0, 2]),
        ("Squeeze", &[1]),
        ("Slice", &[1, 3, 4, 0, 5]),
        ("Trilu", &[1, 2]),
        ("ScatterElements", &[1, 2, 3]),
        ("ScatterND", &[1, 2, 3]),
        ("TopK", &[1, 4]),
        ("CumSum", &[1, 4]),
    ] {
        let step = prefix_op(op, args, &[6], &[]);
        assert_eq!(prefix_of(vec![step]), (1, vec![6]), "{op}");
    }
    for (op, args) in [
        ("ReduceSum", &[3, 1, 4][..]),
        ("ConstantOfShape", &[1, 3]),
        ("Slice", &[3, 4, 5, 0, 1]),
        ("Pad", &[3, 4, 0, 1]),
        ("Resize", &[3, 0, 1]),
        ("Resize", &[3, 0, 0, 1]),
        ("Range", &[3, 1, 4]),
        ("TopK", &[3, 1]),
        ("CumSum", &[3, 1]),
        ("STFT", &[3, 1, 4, 5]),
        ("Tile", &[3, 1]),
        ("Split", &[3, 1]),
        ("Squeeze", &[3, 1]),
        ("Unsqueeze", &[3, 1]),
    ] {
        let step = prefix_op(op, args, &[6], &[]);
        assert_eq!(prefix_of(vec![step]), (0, vec![]), "{op}");
    }
    for op in ["Unique", "NonZero", "Loop", "Future"] {
        let step = prefix_op(op, &[3, 4], &[6], &[]);
        assert_eq!(prefix_of(vec![step]), (0, vec![]), "{op}");
    }
}

#[test]
fn affine_snake_requires_private_edges_and_preserves_last_reads() {
    use crate::dynamic::math::RowOp;

    let step = |op: &str, inputs, out, release| {
        let node = Node {
            op: op.into(),
            ..Default::default()
        };
        let mut s = Step::new(node, inputs, vec![out], None);
        s.release = release;
        s
    };
    let chain = || {
        let mut snake = step("Add", vec![8, 4, 5], 10, vec![8, 4, 5]);
        snake.kernel.row = Some(RowOp::Snake);
        Program {
            inputs: vec![1, 2, 3, 4, 5],
            outputs: vec![7, 9, 10],
            captures: vec![],
            steps: vec![
                step("Mul", vec![1, 2], 6, vec![1, 2]),
                step("Neg", vec![4], 7, vec![]),
                step("Add", vec![6, 3], 8, vec![6, 3]),
                step("Neg", vec![5], 9, vec![]),
                snake,
            ],
            scratch: Default::default(),
        }
    };
    let mut p = chain();
    fuse_affine_snake(&mut p, 11);
    assert_eq!(p.steps.len(), 3);
    assert_eq!(p.steps[0].outputs, [7]);
    assert_eq!(p.steps[1].outputs, [9]);
    let fused = &mut p.steps[2];
    assert_eq!(fused.inputs, [1, 2, 3, 4, 5]);
    assert_eq!(fused.outputs, [10]);
    fused.release.sort_unstable();
    assert_eq!(fused.release, [1, 2, 3, 4, 5]);

    // A public output is never released. An earlier second reader leaves
    // the release list unchanged, so last use alone cannot prove privacy.
    for (slot, consumer) in [(6, 2), (8, 4)] {
        let mut p = chain();
        p.outputs.push(slot);
        p.steps[consumer].release.retain(|&id| id != slot);
        fuse_affine_snake(&mut p, 11);
        assert_eq!(p.steps.len(), 5);

        let mut p = chain();
        p.steps[consumer - 1].inputs[0] = slot;
        fuse_affine_snake(&mut p, 11);
        assert_eq!(p.steps.len(), 5);
    }

    // An interleaved reader may originally have retired the multiplier.
    // Its release must move to the fused step.
    let mut p = chain();
    p.steps[0].release = vec![2];
    p.steps[1].inputs = vec![1];
    p.steps[1].release = vec![1];
    fuse_affine_snake(&mut p, 11);
    assert_eq!(p.steps.len(), 3);
    assert!(!p.steps[0].release.contains(&1));
    assert!(p.steps[2].release.contains(&1));

    // A Loop capture is an additional reader absent from its arguments.
    let mut p = chain();
    let body = Program {
        inputs: vec![11, 12, 13],
        outputs: vec![12, 14],
        captures: vec![8],
        steps: vec![step("Add", vec![8, 13], 14, vec![11, 13])],
        scratch: Default::default(),
    };
    p.steps[3] = step("Loop", vec![15, 0, 5], 9, vec![]);
    p.steps[3].body = Some(body);
    fuse_affine_snake(&mut p, 16);
    assert_eq!(p.steps.len(), 5);

    // The loop interpreter only supports the original three-input Snake.
    let mut inner = chain();
    inner.inputs = vec![16, 17, 1, 2, 3];
    inner.outputs.insert(0, 17);
    inner.captures = vec![4, 5];
    let mut outer = Program {
        inputs: vec![11, 12, 13, 14, 4, 5],
        outputs: vec![18, 19, 20],
        steps: vec![Step::new(
            Node {
                op: "Loop".into(),
                ..Default::default()
            },
            vec![11, 0, 12, 13, 14],
            vec![18, 19, 20],
            Some(inner),
        )],
        captures: vec![],
        scratch: Default::default(),
    };
    fuse_affine_snake(&mut outer, 21);
    assert_eq!(outer.steps[0].body.as_ref().unwrap().steps.len(), 5);
}
