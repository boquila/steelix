use super::*;
use crate::onnx::{Dim, Node, Opset, Shape, Tensor, TensorType, Type, Value};

fn value(name: &str, dims: [i64; 2]) -> Value {
    Value {
        name: name.into(),
        ty: Some(Type {
            tensor: Some(TensorType {
                elem: 1,
                shape: Some(Shape {
                    dims: dims.into_iter().map(|n| Dim { value: Some(n) }).collect(),
                }),
            }),
        }),
    }
}

fn model(exact_prefix: bool) -> Vec<u8> {
    let data = (0..512 * 512).flat_map(|i| {
        let x = if i == 0 {
            -0.0f32
        } else if exact_prefix && i < 32 {
            1.
        } else {
            ((i * 43) % 79) as f32 / 101.
        };
        x.to_le_bytes()
    });
    Model {
        opsets: vec![Opset {
            version: 18,
            ..Default::default()
        }],
        graph: Some(Graph {
            nodes: vec![Node {
                op: "MatMul".into(),
                input: vec!["x".into(), "w".into()],
                output: vec!["y".into()],
                ..Default::default()
            }],
            inputs: vec![value("x", [3, 512])],
            outputs: vec![value("y", [3, 512])],
            initializers: vec![
                Tensor {
                    dtype: 1,
                    name: "w".into(),
                    dims: vec![512, 512],
                    raw: data.collect::<Vec<_>>().into(),
                    ..Default::default()
                }
                .into(),
            ],
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec()
}

fn watch(bytes: &[u8]) -> Result<(Model, mpsc::Receiver<Weight>)> {
    let (send, receive) = mpsc::sync_channel(2);
    let mut decoder = StreamModel {
        model: Model::default(),
        send: Some(send),
        worker: None,
    };
    decoder.merge(bytes)?;
    Ok((std::mem::take(&mut decoder.model), receive))
}

fn import(model: Model) -> Result<crate::backend::Plan> {
    Ok(crate::import::load_from(
        model,
        None,
        None,
        None,
        &Default::default(),
        &mut Default::default(),
    )?
    .plan)
}

#[test]
fn only_a_private_inexact_matrix_can_leave_the_host() -> Result<()> {
    let bytes = model(false);
    let (mut parsed, receive) = watch(&bytes)?;
    assert!(compatible(&parsed));
    let (slot, words) = receive.recv()?;
    let normal = import(Model::decode(bytes.as_slice())?)?;
    let expected = normal.slots[normal.steps[0].src[1]]
        .initial
        .as_ref()
        .unwrap();
    assert!(
        words
            .iter()
            .map(|x| x.to_bits())
            .eq(expected.iter().map(|x| x.to_bits()))
    );
    let g = parsed.graph.as_mut().unwrap();
    g.outputs.push(value("w", [512, 512]));
    assert!(!compatible(&parsed));
    parsed.graph.as_mut().unwrap().outputs.pop();
    let mut branch = Node {
        op: "If".into(),
        attrs: vec![crate::onnx::Attr {
            g: Some(Box::new(Graph {
                nodes: vec![Node {
                    op: "Identity".into(),
                    input: vec!["x".into()],
                    ..Default::default()
                }],
                ..Default::default()
            })),
            ..Default::default()
        }],
        ..Default::default()
    };
    parsed.graph.as_mut().unwrap().nodes.push(branch.clone());
    assert!(compatible(&parsed));
    branch.attrs[0].g.as_mut().unwrap().nodes[0].input[0] = "w".into();
    parsed.graph.as_mut().unwrap().nodes.push(branch);
    assert!(!compatible(&parsed));
    parsed.graph.as_mut().unwrap().nodes.truncate(1);
    let p = import(parsed)?;
    let id = p.steps[0].src[1];
    assert_eq!(slot.get(), Some(&id));
    assert_eq!(p.slots[id].size, words.len());
    assert_eq!(p.slots[id].initial.as_deref(), Some(&[][..]));
    let (ordinary, receive) = watch(&model(true))?;
    assert!(receive.recv().is_err());
    assert_eq!(
        import(ordinary)?.slots[id].initial.as_ref().unwrap().len(),
        512 * 512
    );
    assert!(watch(&bytes[..bytes.len() - 3]).is_err());
    Ok(())
}

#[test]
fn disconnected_upload_keeps_the_complete_original_matrix() -> Result<()> {
    let bytes = model(false);
    let (send, receive) = mpsc::sync_channel(1);
    drop(receive);
    let mut decoder = StreamModel {
        model: Model::default(),
        send: Some(send),
        worker: None,
    };
    decoder.merge(bytes.as_slice())?;
    assert_eq!(decoder.encode_to_vec(), bytes);
    Ok(())
}

#[test]
fn late_aliases_captures_or_data_dependent_graphs_force_full_decode() -> Result<()> {
    let (parsed, receive) = watch(&model(false))?;
    assert!(receive.recv().is_ok());
    for case in 0..5 {
        let mut other = parsed.clone();
        let g = other.graph.as_mut().unwrap();
        match case {
            0 => g.inputs.push(value("w", [512, 512])),
            1 => g.initializers.push(g.initializers[0].clone()),
            2 => g.nodes.push(g.nodes[0].clone()),
            3 => g.nodes.push(Node {
                op: "NonZero".into(),
                ..Default::default()
            }),
            _ => g.nodes.push(Node {
                output: vec!["w".into()],
                ..Default::default()
            }),
        }
        assert!(!compatible(&other));
    }
    Ok(())
}

#[test]
fn host_folds_retry_with_the_original_weights() -> Result<()> {
    for one_hot in [false, true] {
        let mut m = Model::decode(model(false).as_slice())?;
        let g = m.graph.as_mut().unwrap();
        g.nodes[0].input[0] = "left".into();
        if one_hot {
            g.inputs[0] = value("x", [3, 1]);
            g.initializers.push(
                Tensor {
                    dtype: 1,
                    name: "labels".into(),
                    dims: vec![512],
                    floats: (0..512).map(|i| i as f32).collect(),
                    ..Default::default()
                }
                .into(),
            );
            g.nodes.insert(
                0,
                Node {
                    op: "Equal".into(),
                    input: vec!["x".into(), "labels".into()],
                    output: vec!["matches".into()],
                    ..Default::default()
                },
            );
            g.nodes.insert(
                1,
                Node {
                    op: "Cast".into(),
                    input: vec!["matches".into()],
                    output: vec!["left".into()],
                    attrs: vec![crate::onnx::Attr {
                        name: "to".into(),
                        i: 1,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            );
        } else {
            g.initializers.push(
                Tensor {
                    dtype: 1,
                    name: "left".into(),
                    dims: vec![3, 512],
                    floats: vec![1.; 3 * 512],
                    ..Default::default()
                }
                .into(),
            );
        }
        let bytes = m.encode_to_vec();
        let (staged, receive) = watch(&bytes)?;
        assert!(compatible(&staged));
        let (token, _) = receive.recv()?;
        let mut first = Some(staged);
        let mut calls = 0;
        let (p, _) = crate::Session::builder().specialize(
            || {
                calls += 1;
                Ok(match first.take() {
                    Some(m) => m,
                    None => Model::decode(bytes.as_slice())?,
                })
            },
            None,
            0,
            None,
            |graph, _| Ok(graph.plan),
            |_| unreachable!(),
        )?;
        assert_eq!(calls, 2);
        assert!(token.get().is_some());
        if one_hot {
            assert!(matches!(
                p.steps.last().unwrap().op,
                crate::backend::Op::Remap { .. }
            ));
        } else {
            assert!(p.steps.is_empty());
            assert_eq!(
                p.slots[p.outputs[0]].initial.as_ref().unwrap().len(),
                3 * 512
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn resident_upload_matches_ordinary_import_on_changed_inputs() -> Result<()> {
    use crate::backend::{Backend, ImportedPlan};
    let bytes = model(false);
    let (parsed, receive) = watch(&bytes)?;
    let mut opening = open(receive)?;
    assert_eq!(opening.pending.get_mut().len(), 1);
    let p = import(parsed)?;
    let mut loaded = opening.compile_imported(ImportedPlan(p.clone()))?;
    // A moved allocation cannot be reused by an identical second plan.
    assert!(opening.pending.get_mut().is_empty());
    let err = opening.compile_imported(ImportedPlan(p)).err().unwrap();
    assert!(format!("{err:#}").contains("missing resident CUDA matrix"));
    let p = import(Model::decode(bytes.as_slice())?)?;
    let mut ordinary = opening.compile_imported(ImportedPlan(p.clone()))?;
    // Discarding an unimported first graph and retrying an ordinary
    // plan with the same slot number must discard the unbound upload.
    let (_, queued) = watch(&bytes)?;
    let mut unused = open(queued)?;
    let _fallback = unused.compile_imported(ImportedPlan(p))?;
    assert!(unused.pending.get_mut().is_empty());
    let mut a = [crate::Tensor::from_array(([3, 512], vec![0.; 3 * 512]))?];
    let mut b = [crate::Tensor::from_array(([3, 512], vec![0.; 3 * 512]))?];
    for seed in [11, 37] {
        let x: Vec<_> = (0..3 * 512)
            .map(|i| ((i * seed % 211) as f32 - 100.) / 389.)
            .collect();
        loaded.run(&x, &mut a)?;
        ordinary.run(&x, &mut b)?;
        assert!(
            a[0].as_slice()
                .iter()
                .map(|x| x.to_bits())
                .eq(b[0].as_slice().iter().map(|x| x.to_bits()))
        );
    }
    Ok(())
}

// Check both branch orders, including an abandoned upload before get().
#[test]
fn only_the_first_import_can_consume_a_staged_weight() -> Result<()> {
    for constant_first in [true, false] {
        let mut m = Model::decode(model(false).as_slice())?;
        let g = m.graph.as_mut().unwrap();
        let mut flag = value("flag", [1, 1]);
        flag.ty.as_mut().unwrap().tensor.as_mut().unwrap().elem = 9;
        g.inputs.push(flag);
        g.initializers.push(
            Tensor {
                dtype: 1,
                name: "fixed".into(),
                dims: vec![3, 512],
                floats: vec![1.; 3 * 512],
                ..Default::default()
            }
            .into(),
        );
        let branch = |name: &str, constant| crate::onnx::Attr {
            name: name.into(),
            g: Some(Box::new(Graph {
                nodes: vec![Node {
                    op: "Identity".into(),
                    input: vec![(if constant { "fixed" } else { "x" }).into()],
                    output: vec!["local".into()],
                    ..Default::default()
                }],
                outputs: vec![value("local", [3, 512])],
                ..Default::default()
            })),
            ..Default::default()
        };
        g.nodes[0].input[0] = "left".into();
        g.nodes.insert(
            0,
            Node {
                op: "If".into(),
                input: vec!["flag".into()],
                output: vec!["left".into()],
                attrs: vec![
                    branch("else_branch", constant_first),
                    branch("then_branch", !constant_first),
                ],
                ..Default::default()
            },
        );
        let bytes = m.encode_to_vec();
        let (staged, receive) = watch(&bytes)?;
        assert!(compatible(&staged));
        let (slot, _) = receive.recv()?;
        let mut first = Some(staged);
        let mut reads = 0;
        let (otherwise, _) = crate::Session::builder().specialize(
            || {
                reads += 1;
                Ok(match first.take() {
                    Some(m) => m,
                    None => Model::decode(bytes.as_slice())?,
                })
            },
            None,
            0,
            None,
            |graph, _| {
                let p = graph.plan;
                if let Some(step) = p
                    .steps
                    .iter()
                    .find(|s| matches!(s.op, crate::backend::Op::MatMul { .. }))
                {
                    let rhs = &p.slots[step.src[1]];
                    assert_eq!(rhs.size, 512 * 512);
                    Ok((false, rhs.initial.as_ref().unwrap().len()))
                } else {
                    assert_eq!(
                        p.slots[p.outputs[0]].initial.as_ref().unwrap().len(),
                        3 * 512
                    );
                    Ok((true, 0))
                }
            },
            |mut branches| {
                let mut feeds = vec![0.; 3 * 512 + 1];
                let otherwise = *branches.select(&feeds)?;
                feeds[3 * 512] = 1.;
                let then = *branches.select(&feeds)?;
                assert_eq!(
                    then,
                    (!constant_first, if constant_first { 512 * 512 } else { 0 })
                );
                Ok(otherwise)
            },
        )?;
        assert_eq!(reads, if constant_first { 3 } else { 2 });
        assert!(slot.get().is_some());
        assert_eq!(otherwise, (constant_first, 0));
    }
    Ok(())
}

#[test]
fn missing_host_weights_are_the_only_reason_to_retry_decode() -> Result<()> {
    let (mut staged, receive) = watch(&model(false))?;
    assert!(receive.recv().is_ok());
    staged.graph.as_mut().unwrap().inputs[0] = value("x", [3, 511]);
    let mut first = Some(staged);
    let result = crate::Session::builder().specialize(
        || Ok(first.take().expect("unrelated import error must not retry")),
        None,
        0,
        None,
        |_, _| Ok(()),
        |_| unreachable!(),
    );
    assert!(result.is_err());
    Ok(())
}

#[test]
fn mixed_external_and_inline_data_keep_the_normal_validation() -> Result<()> {
    let mut m = Model::decode(model(false).as_slice())?;
    let weights = &mut m.graph.as_mut().unwrap().initializers;
    let mut t = weights.pop().unwrap().into_tensor();
    t.location = 1;
    t.raw = std::mem::take(&mut t.floats)
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    weights.push(t.into());
    let bytes = m.encode_to_vec();
    let (parsed, receive) = watch(&bytes)?;
    assert!(receive.recv().is_err());
    let expected = import(Model::decode(bytes.as_slice())?).err().unwrap();
    let actual = import(parsed).err().unwrap();
    assert_eq!(format!("{actual:#}"), format!("{expected:#}"));
    Ok(())
}
