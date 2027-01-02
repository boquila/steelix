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
        retry: false,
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
fn only_a_private_matrix_can_enter_the_queue() -> Result<()> {
    let bytes = model(false);
    let (mut parsed, receive) = watch(&bytes)?;
    assert!(compatible(&parsed));
    let Weight::Matrix(slot, words, _) = receive.recv()? else {
        panic!("expected a complete matrix")
    };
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
    // An exact first chunk is insufficient. Preserve every original bit.
    let bytes = model(true);
    let (_, receive) = watch(&bytes)?;
    let Weight::Matrix(_, mut words, n) = receive.recv()? else {
        panic!("expected a complete matrix")
    };
    assert!(!compact(&mut words, n));
    let full = import(Model::decode(bytes.as_slice())?)?;
    assert!(
        words.iter().map(|x| x.to_bits()).eq(full.slots[id]
            .initial
            .as_ref()
            .unwrap()
            .iter()
            .map(|x| x.to_bits()))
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
        retry: false,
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
        let Weight::Matrix(token, _, _) = receive.recv()? else {
            panic!("expected a complete matrix")
        };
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
fn resize_shares_streamed_matrix() -> Result<()> {
    use crate::backend::{Backend, BatchState, BatchWeights, ImportedPlan};
    use crate::cuda::Cuda;
    let bytes = model(false);
    let (model, receive) = watch(&bytes)?;
    let opening = open(receive)?;
    let first = import(model)?;
    let slot = first.steps[0].src[1];
    let mut state = BatchState::default();
    let old = opening.compile_batch(
        ImportedPlan(first),
        &mut BatchWeights {
            #[cfg(feature = "wgpu")]
            batch: 1,
            slots: &[(0, slot)],
            previous: &BatchState::default(),
            next: &mut state,
        },
    )?;
    assert_eq!(state.reused, [0]);
    drop(opening);
    let mut next_model = Model::decode(bytes.as_slice())?;
    let graph = next_model.graph.as_mut().unwrap();
    graph.inputs = vec![value("x", [7, 512])];
    graph.outputs = vec![value("y", [7, 512])];
    let next = import(next_model.clone())?;
    let mut fresh = Cuda.compile_imported(ImportedPlan(next))?;
    next_model.graph.as_mut().unwrap().initializers[0].release();
    let next = import(next_model)?;
    let slot = next.steps[0].src[1];
    let ready = Cuda.prepare_batch(&state).unwrap();
    let mut resized = ready.compile_batch(
        ImportedPlan(next),
        &mut BatchWeights {
            #[cfg(feature = "wgpu")]
            batch: 7,
            slots: &[(0, slot)],
            previous: &state,
            next: &mut BatchState::default(),
        },
    )?;
    drop(old);
    let input = vec![1.; 7 * 512];
    let output = || crate::Tensor::from_array(([7, 512], vec![0.; input.len()]));
    let (mut a, mut b) = ([output()?], [output()?]);
    resized.run(&input, &mut a)?;
    fresh.run(&input, &mut b)?;
    assert_eq!(a[0].as_slice(), b[0].as_slice());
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
        let Weight::Matrix(slot, _, _) = receive.recv()? else {
            panic!("expected a complete matrix")
        };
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

fn exact_model(rows: i64) -> Result<Vec<u8>> {
    let mut m = Model::decode(model(false).as_slice())?;
    let graph = m.graph.as_mut().unwrap();
    graph.inputs[0] = value("x", [rows, 512]);
    graph.outputs[0] = value("y", [rows, 512]);
    let (words, _) = graph.initializers[0].inline_matrix().unwrap();
    for (i, word) in words.iter_mut().enumerate() {
        *word = if i % 53 == 0 {
            -0.
        } else {
            ((i * 43 % 251) as f32 - 125.) / 128.
        };
    }
    Ok(m.encode_to_vec())
}

#[test]
fn resident_panels_validate_layout_and_only_download_fallback_weights() -> Result<()> {
    use crate::cuda::schedule;
    for (rows, shared, selected) in [
        (43, false, true),
        (43, true, false),
        (29, false, false),
        (3, false, true),
        (3, true, false),
    ] {
        let bytes = exact_model(rows)?;
        let (parsed, receive) = watch(&bytes)?;
        let Weight::Matrix(key, mut data, n) = receive.recv()? else {
            panic!("expected a complete matrix")
        };
        assert!(compact(&mut data, n));
        let words = 512 * 256;
        assert_eq!(data.len(), words + n / 32);
        assert!(data[words..].iter().all(|v| v.to_bits() == 0));
        let mut plan = import(parsed)?;
        let id = *key.get().unwrap();
        if shared {
            plan.outputs.push(id);
            plan.output_shapes.push(vec![512, 512]);
        }
        let (mut ops, _) = schedule::lower(&plan, &[])?;
        let uses = plan.uses();
        assert!(
            matrix::install(&uses, &mut plan, &mut ops, id, n, words, |_| unreachable!()).is_err()
        );
        let mut read = false;
        matrix::install(&uses, &mut plan, &mut ops, id, n, data.len(), |out| {
            assert_eq!(out.len(), words);
            out.copy_from_slice(&data[..words]);
            read = true;
            Ok(())
        })?;
        assert_ne!(selected, read);
        let mut full = import(Model::decode(bytes.as_slice())?)?;
        let actual = &plan.slots[id];
        if selected {
            let (mut late, _) = schedule::lower(&full, &[])?;
            matrix::pack(&full.uses(), &mut full, &mut late);
            matrix::pack_linear(&full.uses(), &mut full, &mut late);
            assert_eq!(
                ops[0].entry,
                if rows <= 8 {
                    "linear_packed"
                } else {
                    "matmul_panels"
                }
            );
            assert_eq!(ops[0].entry, late[0].entry);
            assert_eq!(
                (ops[0].blocks, &ops[0].params),
                (late[0].blocks, &late[0].params)
            );
            assert_eq!(actual.size, data.len());
            assert!(actual.initial.as_ref().unwrap().is_empty());
            assert!(
                data[..words].iter().map(|x| x.to_bits()).eq(full.slots[id]
                    .initial
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits()))
            );
        } else {
            assert_ne!(ops[0].entry, "matmul_panels");
            assert_eq!(actual.size, full.slots[id].size);
            assert!(
                actual
                    .initial
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(full.slots[id]
                        .initial
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(|x| x.to_bits()))
            );
        }
    }
    Ok(())
}

#[test]
fn resident_guard_checks_the_reserved_trailer() -> Result<()> {
    use crate::cuda::{guarded, schedule};
    let mut plan = import(Model::decode(exact_model(129)?.as_slice())?)?;
    let step = &plan.steps[0];
    let (a, id, dst) = (step.src[0], step.src[1], step.dst);
    plan.slots[id].initial = Some(Vec::new());
    for (trailer, eligible) in [(0, false), (31, false), (32, true)] {
        let words = 1024 * 512 + trailer;
        plan.slots[id].size = words;
        let mut ops = vec![schedule::Launch {
            entry: "matmul_panels_wide",
            threads: 128,
            blocks: 9 * 16,
            buffers: vec![a, id, a, a, dst],
            params: vec![129, 1024, 1024, matrix::NO_BIAS],
            layout: None,
        }];
        let scratch = guarded::prepare(&mut plan, &mut ops);
        assert_eq!(scratch, if eligible { 36 } else { 0 });
        assert_eq!(ops.len(), if eligible { 2 } else { 1 });
        assert_eq!(plan.slots[id].size, words);
        assert!(plan.slots[id].initial.as_ref().unwrap().is_empty());
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn resident_and_restored_panels_match_ordinary_import() -> Result<()> {
    use crate::backend::ImportedPlan;
    if crate::cuda::load()?.device.ctx.compute_capability()? < (8, 0) {
        return Ok(());
    }
    for rows in [43, 29, 3] {
        let bytes = exact_model(rows)?;
        let (staged, receive) = watch(&bytes)?;
        let mut opening = open(receive)?;
        assert_eq!(opening.pending.get_mut().len(), 1);
        assert_eq!(opening.pending.get_mut()[0].packed_columns, Some(512));
        let mut streamed = opening.compile_imported(ImportedPlan(import(staged)?))?;
        assert!(opening.pending.get_mut().is_empty());
        let full = import(Model::decode(bytes.as_slice())?)?;
        let mut ordinary = opening.compile_imported(ImportedPlan(full))?;
        let len = rows as usize * 512;
        let outputs = || crate::Tensor::from_array(([rows as usize, 512], vec![f32::NAN; len]));
        let (mut a, mut b) = ([outputs()?], [outputs()?]);
        for seed in [11, 37] {
            let input: Vec<_> = (0..len)
                .map(|i| (i * seed % 121) as f32 / 96. - 0.6)
                .collect();
            streamed.run(&input, &mut a)?;
            ordinary.run(&input, &mut b)?;
            for (&x, &y) in a[0].as_slice().iter().zip(b[0].as_slice()) {
                assert!(y.is_finite());
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }
    Ok(())
}

const BIG_K: usize = 272;
const BIG_N: usize = 15_428;
const BIG_LEN: usize = BIG_K * BIG_N;

// Four full 4 MiB blocks and a 2,112-float tail. Append raw_data directly
// to avoid a second large allocation and allow later protobuf fields.
fn chunked_model(words: usize, suffix: &[u8]) -> Result<(Vec<u8>, usize)> {
    let field = |tag: u8, len: usize| {
        let mut bytes = vec![(tag << 3) | 2];
        prost::encode_length_delimiter(len, &mut bytes).unwrap();
        bytes
    };
    let mut m = Model::decode(model(false).as_slice())?;
    let mut graph = m.graph.take().unwrap();
    graph.initializers.clear();
    graph.inputs = vec![value("x", [3, BIG_K as i64])];
    graph.outputs = vec![value("y", [3, BIG_N as i64])];
    let t = Tensor {
        dtype: 1,
        name: "w".into(),
        dims: vec![BIG_K as i64, BIG_N as i64],
        ..Default::default()
    };
    let raw = field(9, words * 4);
    let len = t.encoded_len() + raw.len() + words * 4 + suffix.len();
    let initializer = field(5, len);
    let mut bytes = m.encode_to_vec();
    bytes.extend(field(7, graph.encoded_len() + initializer.len() + len));
    graph.encode(&mut bytes)?;
    bytes.extend(initializer);
    t.encode(&mut bytes)?;
    bytes.extend(raw);
    let start = bytes.len();
    bytes.resize(start + words * 4, 0);
    for (i, chunk) in bytes[start..].chunks_mut(4 << 20).enumerate() {
        chunk[..4].copy_from_slice(&((i + 1) as f32 / 7.).to_le_bytes());
        chunk[4..8].copy_from_slice(&(-0.0f32).to_le_bytes());
        chunk
            .last_chunk_mut::<4>()
            .unwrap()
            .copy_from_slice(&(-(i as f32) - 0.25).to_le_bytes());
    }
    bytes.extend_from_slice(suffix);
    Ok((bytes, start))
}

#[test]
fn large_matrix_blocks_preserve_bytes_and_retry_incomplete_uploads() -> Result<()> {
    for (words, suffix, disconnect) in [
        (BIG_LEN, &[][..], false),
        (BIG_LEN, &[0x70, 0], false), // location after raw_data
        (BIG_LEN, &[0x4a, 0], false), // a second raw_data replaces the first
        (BIG_LEN - 1, &[], false),
        (BIG_LEN, &[], true),
    ] {
        let (bytes, start) = chunked_model(words, suffix)?;
        let raw = &bytes[start..start + words * 4];
        let (send, receive) = mpsc::sync_channel(1);
        let mut decoder = StreamModel {
            model: Model::default(),
            send: Some(send),
            worker: None,
            retry: false,
        };
        let sizes = std::thread::scope(|scope| -> Result<_> {
            let worker = scope.spawn(move || {
                let mut sizes = Vec::new();
                for weight in receive {
                    let Weight::Blocks {
                        len,
                        chunks,
                        recycle,
                        ..
                    } = weight
                    else {
                        panic!("expected a block upload");
                    };
                    assert_eq!(len, BIG_LEN);
                    let mut pos = 0;
                    for chunk in chunks {
                        sizes.push(chunk.len());
                        if disconnect {
                            return sizes;
                        }
                        let end = pos + 4 * chunk.len();
                        assert!(
                            chunk
                                .iter()
                                .flat_map(|x| x.to_le_bytes())
                                .eq(raw[pos..end].iter().copied())
                        );
                        pos = end;
                        let _ = recycle.try_send(chunk);
                    }
                }
                sizes
            });
            // Split the last float in the first block across two buffers.
            let cut = start + (4 << 20) - 1;
            let result = decoder.merge(bytes[..cut].chain(&bytes[cut..]));
            drop(decoder.send.take());
            let sizes = worker.join().unwrap();
            result?;
            Ok(sizes)
        })?;
        assert_eq!(
            decoder.retry,
            disconnect || words != BIG_LEN || !suffix.is_empty()
        );
        if disconnect {
            assert_eq!(sizes, [1 << 20]);
        } else if !decoder.retry {
            assert_eq!(sizes, [1 << 20, 1 << 20, 1 << 20, 1 << 20, 2112]);
            let plan = import(std::mem::take(&mut decoder.model))?;
            let slot = &plan.slots[plan.steps[0].src[1]];
            assert_eq!(slot.size, BIG_LEN);
            assert_eq!(slot.initial.as_deref(), Some(&[][..]));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn large_matrix_upload_matches_ordinary_import_on_changed_inputs() -> Result<()> {
    use crate::backend::ImportedPlan;
    let (bytes, _) = chunked_model(BIG_LEN, &[])?;
    let (staged, backend) = StreamModel::decode(bytes.as_slice())?.finish().unwrap();
    let plan = import(staged)?;
    assert_eq!(
        plan.slots[plan.steps[0].src[1]].initial.as_deref(),
        Some(&[][..])
    );
    let mut streamed = backend.compile_imported(ImportedPlan(plan))?;
    let ordinary = import(Model::decode(bytes.as_slice())?)?;
    let mut reference = backend.compile_imported(ImportedPlan(ordinary))?;
    let mut a = [crate::Tensor::from_array((
        [3, BIG_N],
        vec![f32::NAN; 3 * BIG_N],
    ))?];
    let mut b = [crate::Tensor::from_array((
        [3, BIG_N],
        vec![f32::NAN; 3 * BIG_N],
    ))?];
    for scale in [1., -3.] {
        let x: Vec<_> = (0..3 * BIG_K).map(|i| (i + 1) as f32 * scale).collect();
        streamed.run(&x, &mut a)?;
        reference.run(&x, &mut b)?;
        for (&got, &expected) in a[0].as_slice().iter().zip(b[0].as_slice()) {
            assert!(got.is_finite());
            assert_eq!(got.to_bits(), expected.to_bits());
        }
    }
    Ok(())
}
