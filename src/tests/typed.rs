use super::*;
use crate::{
    TensorData,
    backend::{Executable, Plan},
    value::ElementType,
};

fn graph(code: i32) -> Vec<u8> {
    let mut argmax = node("ArgMax", &["x"], &["class"]);
    argmax.attrs.push(Attr {
        name: "axis".into(),
        i: 1,
        ..Default::default()
    });
    let mut cast = node("Cast", &["x"], &["indices"]);
    cast.attrs.push(Attr {
        name: "to".into(),
        i: 6,
        ..Default::default()
    });
    let graph = model(
        &[-1, 3],
        vec![
            argmax,
            node("Greater", &["x", "zero"], &["mask"]),
            cast,
            node("Abs", &["x"], &["scores"]),
        ],
        vec![floats("zero", &[1], &[0.])],
        &["class", "mask", "indices", "scores"],
    );
    let mut graph = Model::decode(graph.as_slice()).unwrap();
    for (out, elem) in graph
        .graph
        .as_mut()
        .unwrap()
        .outputs
        .iter_mut()
        .zip([code, 9, 6, 1])
    {
        out.ty = Some(Type {
            tensor: Some(TensorType { elem, shape: None }),
        });
    }
    graph.encode_to_vec()
}

fn typed_outputs(backend: impl Backend + 'static, execution_batch: usize) -> crate::Result<()> {
    let mut session = Session::builder()
        .with_backend(backend)
        .with_batch_size(2)
        .commit_from_memory(&graph(7))?;
    assert_eq!(session.execution_batch_size(), execution_batch);
    assert_eq!(
        session
            .outputs()
            .iter()
            .map(|o| o.element_type())
            .collect::<Vec<_>>(),
        [
            ElementType::Int64,
            ElementType::Bool,
            ElementType::Int32,
            ElementType::Float32
        ]
    );
    let x = [-3.5, 2., 1., 0., -4., 7.5];
    let out = session.run(inputs![TensorRef::from_slice([2, 3], &x)?])?;
    assert!(!out.is_empty());
    assert_eq!(out.len(), 4);
    assert_eq!(out.values().len(), out.len());
    assert!(out.contains_key("class"));
    assert!(!out.contains_key("missing"));
    assert!(out.keys().eq(["class", "mask", "indices", "scores"]));
    let labels = out["class"].try_extract_array::<i64>()?;
    assert_eq!(labels, array![[1], [2]].into_dyn());
    let (shape, mask) = out["mask"].try_extract_tensor::<bool>()?;
    assert_eq!(shape, [2, 3]);
    assert_eq!(mask, [false, true, true, false, false, true]);
    let (_, indices) = out[2].try_extract_tensor::<i32>()?;
    assert_eq!(indices, [-3, 2, 1, 0, -4, 7]);
    assert_eq!(out[3].try_extract_tensor::<f32>()?.1, x.map(f32::abs));
    assert!(out[0].try_extract_tensor::<f32>().is_err());
    assert!(out[1].try_extract_array::<i32>().is_err());
    assert!(out[2].try_extract_tensor::<i64>().is_err());
    assert!(out[3].try_extract_tensor::<bool>().is_err());
    let addresses = (labels.as_ptr(), mask.as_ptr(), indices.as_ptr());
    let y = x.map(|v| -v);
    let out = session.run(inputs!["x"=>TensorRef::from_slice([2,3], &y)?])?;
    let labels = out[0].try_extract_tensor::<i64>()?.1;
    let mask = out[1].try_extract_tensor::<bool>()?.1;
    let indices = out[2].try_extract_tensor::<i32>()?.1;
    assert_eq!(
        addresses,
        (labels.as_ptr(), mask.as_ptr(), indices.as_ptr())
    );
    assert_eq!(labels, [0, 1]);
    assert_eq!(mask, [true, false, false, false, true, false]);
    assert_eq!(indices, [3, -2, -1, 0, 4, -7]);
    let [labels, mask, indices, scores] = session.infer(&x)?.as_array()?;
    assert_eq!(labels.data(), TensorData::Int64(&[1, 2]));
    assert_eq!(mask.data(), TensorData::Bool(&x.map(|v| v > 0.)));
    assert_eq!(indices.data(), TensorData::Int32(&x.map(|v| v as i32)));
    assert_eq!(scores.data(), TensorData::Float32(&x.map(f32::abs)));
    Ok(())
}

#[test]
fn if_locals_do_not_change_division_in_another_scope() -> crate::Result<()> {
    let choose = |name: &str, nodes: Vec<Node>, initializers: Vec<Initializer>| {
        let mut branch = node("If", &["flag"], &[name]);
        for key in ["then_branch", "else_branch"] {
            branch.attrs.push(Attr {
                name: key.into(),
                g: Some(Box::new(Graph {
                    nodes: nodes.clone(),
                    initializers: initializers.clone(),
                    outputs: vec![Value {
                        name: "out".into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                })),
                ..Default::default()
            });
        }
        branch
    };
    for sibling in [false, true] {
        let mut nodes = vec![choose(
            "denom",
            vec![node("Cast", &["v"], &["out"]).with_int("to", 1)],
            vec![integers("v", &[2]).into()],
        )];
        // The parent or a second branch can reuse the integer's local name.
        let division = vec![
            node("Identity", &["@5"], &["v"]),
            node("Div", &["v", "denom"], &["out"]),
        ];
        if sibling {
            nodes.push(choose("out", division, vec![]));
        } else {
            nodes.extend(division);
        }
        let bytes = feeds::graph(&[("@5", 1, &[1]), ("flag", 9, &[])], nodes);
        let mut session = Session::from_memory(&bytes)?;
        for flag in [true, false] {
            let result = session.run(inputs![
                TensorRef::from_slice([1], &[3.])?,
                TensorRef::from_bool_slice([], &[flag])?
            ])?;
            assert_eq!(result[0].as_slice(), [1.5]);
        }
    }
    Ok(())
}

fn integer_powers(backend: impl Backend + 'static) -> crate::Result<()> {
    let bytes = super::feeds::graph(
        &[("x", 7, &[2, 1]), ("y", 1, &[4])],
        vec![node("Pow", &["x", "y"], &["out"])],
    );
    let mut model = Model::decode(&*bytes)?;
    let g = model.graph.as_mut().unwrap();
    g.outputs[0].ty = Some(Type {
        tensor: Some(TensorType {
            elem: 7,
            shape: None,
        }),
    });
    let mut session = Session::builder()
        .with_backend(backend)
        .commit_from_memory(&model.encode_to_vec())?;
    let powers = TensorRef::from_slice([4], &[0., 3., 6., 15.])?;
    let bases = TensorRef::from_i64_slice([2, 1], &[-3, 2])?;
    let output = session.run(inputs![bases, powers])?;
    assert_eq!(
        output[0].data(),
        TensorData::Int64(&[1, -27, 729, -14_348_907, 1, 8, 64, 32_768])
    );
    Ok(())
}

#[test]
fn cpu_preserves_output_types() -> crate::Result<()> {
    integer_powers(Cpu::default())?;
    typed_outputs(Cpu::default(), 2)
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn wgpu_preserves_output_types() -> crate::Result<()> {
    integer_powers(crate::gpu::Wgpu)?;
    typed_outputs(crate::gpu::Wgpu, 2)
}

#[test]
fn sequential_batch_preserves_output_types() -> crate::Result<()> {
    struct Single;
    impl Backend for Single {
        fixed_only!();

        fn compile(&self, plan: &Plan) -> crate::Result<Box<dyn Executable>> {
            anyhow::ensure!(plan.input_shape[0] == 1, "one sample at a time");
            Cpu::default().compile(plan)
        }
    }
    typed_outputs(Single, 1)
}

#[test]
fn prepared_backend_survives_batch_fallback() -> crate::Result<()> {
    struct Pending;
    struct Ready;
    impl Backend for Pending {
        fixed_only!();

        fn prepare(&self) -> Option<Box<dyn Backend>> {
            Some(Box::new(Ready))
        }
        fn compile(&self, _: &Plan) -> crate::Result<Box<dyn Executable>> {
            unreachable!("the session must use the prepared backend")
        }
    }
    impl Backend for Ready {
        fixed_only!();

        fn prepare(&self) -> Option<Box<dyn Backend>> {
            unreachable!("prepare only once per session")
        }
        fn compile(&self, plan: &Plan) -> crate::Result<Box<dyn Executable>> {
            anyhow::ensure!(plan.input_shape[0] == 1, "joint batches unavailable");
            Cpu::default().compile(plan)
        }
    }
    typed_outputs(Pending, 1)
}

#[test]
fn rejects_unsupported_types_and_ambiguous_indices() -> crate::Result<()> {
    assert!(Session::builder().commit_from_memory(&graph(11)).is_err());
    let mut session = Session::builder()
        .with_batch_size(1)
        .commit_from_memory(&graph(7))?;
    for v in [16_777_216., -16_777_216., f32::INFINITY, f32::NAN] {
        assert!(
            session
                .run(inputs![TensorRef::from_slice([1, 3], &[0., 1., v])?])
                .is_err()
        );
    }
    Ok(())
}

fn partial_batches(backend: impl Backend + 'static) -> crate::Result<()> {
    let mut session = Session::builder()
        .with_backend(backend)
        .with_batch_size(4)
        .commit_from_memory(&graph(7))?;
    let x = [-3.5, 2., 1., 0., -4., 7.5, 3.5, 2., 1., -1., 0., -2.];
    let feed = |n: usize| TensorRef::from_slice([n, 3], &x[..n * 3]).unwrap();
    assert!(session.run(inputs![feed(2)]).is_err());
    let mut batches = session.into_padded_batches()?;
    assert_eq!(batches.session().inputs()[0].shape(), [4, 3]);
    let mut storage = None;
    for n in [4, 3, 1, 2, 4, 1] {
        let outputs = batches.run(inputs!["x"=>feed(n)])?;
        let labels = outputs["class"].try_extract_array::<i64>()?;
        let mask = outputs["mask"].try_extract_array::<bool>()?;
        let indices = outputs["indices"].try_extract_array::<i32>()?;
        let scores = outputs["scores"].try_extract_array::<f32>()?;
        assert_eq!(labels.shape(), [n, 1]);
        assert_eq!(labels.as_slice().unwrap(), &[1, 2, 0, 1][..n]);
        assert_eq!(mask.shape(), [n, 3]);
        assert_eq!(mask.as_slice().unwrap(), &x.map(|v| v > 0.)[..3 * n]);
        assert_eq!(indices.as_slice().unwrap(), &x.map(|v| v as i32)[..3 * n]);
        assert_eq!(scores.as_slice().unwrap(), &x.map(f32::abs)[..3 * n]);
        assert_eq!(outputs["class"].as_slice().len(), n);
        let pointers = (
            labels.as_ptr(),
            mask.as_ptr(),
            indices.as_ptr(),
            scores.as_ptr(),
        );
        assert_eq!(*storage.get_or_insert(pointers), pointers);
    }
    assert!(batches.run(inputs!["wrong"=>feed(1)]).is_err());
    assert!(batches.run(inputs![feed(2), feed(2)]).is_err());
    assert!(
        batches
            .run(inputs![TensorRef::from_i64_slice([2, 3], &[0; 6])?])
            .is_err()
    );
    for shape in [[1, 6], [5, 3]] {
        assert!(
            batches
                .run(inputs![TensorRef::from_slice(
                    shape,
                    &vec![0.; shape[0] * shape[1]]
                )?])
                .is_err()
        );
    }
    assert_eq!(batches.run(inputs![feed(3)])?[0].shape(), [3, 1]);
    let mut full = batches.into_session();
    assert_eq!(full.run(inputs![feed(4)])?[0].shape(), [4, 1]);
    Ok(())
}

#[test]
fn short_batches_reuse_storage() -> crate::Result<()> {
    partial_batches(Cpu::default())
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn short_batches_on_wgpu() -> crate::Result<()> {
    partial_batches(crate::gpu::Wgpu)
}

#[test]
fn short_batches_repeat_an_in_domain_sample() -> crate::Result<()> {
    // Zero is outside this graph's valid input domain. A synthetic zero
    // would incorrectly reject the caller's valid integer result.
    let mut cast = node("Cast", &["inverted"], &["value"]);
    cast.attrs.push(Attr {
        name: "to".into(),
        i: 7,
        ..Default::default()
    });
    let bytes = model(
        &[-1, 1],
        vec![node("Div", &["one", "x"], &["inverted"]), cast],
        vec![floats("one", &[1], &[1.])],
        &["value"],
    );
    let mut graph = Model::decode(bytes.as_slice())?;
    graph.graph.as_mut().unwrap().outputs[0].ty = Some(Type {
        tensor: Some(TensorType {
            elem: 7,
            shape: None,
        }),
    });
    let mut session = Session::builder()
        .with_batch_size(4)
        .commit_from_memory(&graph.encode_to_vec())?
        .into_padded_batches()?;
    assert!(
        session
            .run(inputs![TensorRef::from_slice([1, 1], &[0.])?])
            .is_err()
    );
    let outputs = session.run(inputs![TensorRef::from_slice([2, 1], &[1., 0.5])?])?;
    assert_eq!(outputs["value"].try_extract_tensor::<i64>()?.1, [1, 2]);
    Ok(())
}

fn byte_cast(input: &str, output: &str) -> Node {
    let mut cast = node("Cast", &[input], &[output]);
    cast.attrs.push(Attr {
        name: "to".into(),
        i: 2,
        ..Default::default()
    });
    cast
}

fn uint8_outputs(backend: impl Backend + 'static, width: usize) -> crate::Result<()> {
    let mut argmax = node("ArgMax", &["x"], &["index"]);
    argmax.attrs.push(Attr {
        name: "axis".into(),
        i: 1,
        ..Default::default()
    });
    let bytes = model(
        &[-1, width as i64],
        vec![argmax, byte_cast("index", "mask"), byte_cast("x", "bytes")],
        vec![],
        &["mask", "bytes"],
    );
    let mut graph = Model::decode(bytes.as_slice())?;
    for out in &mut graph.graph.as_mut().unwrap().outputs {
        out.ty = Some(Type {
            tensor: Some(TensorType {
                elem: 2,
                shape: None,
            }),
        });
    }
    let bytes = graph.encode_to_vec();
    assert_eq!(
        Session::inspect_from_memory(&bytes)?.outputs[0].element_type,
        ElementType::UInt8
    );
    let mut session = Session::builder()
        .with_backend(backend)
        .with_batch_size(2)
        .commit_from_memory(&bytes)?
        .into_padded_batches()?;
    assert_eq!(
        session.session().outputs()[0].element_type(),
        ElementType::UInt8
    );

    // The highest index fits at width 256 and must wrap at width 257.
    let mut x = vec![0.; 2 * width];
    x[..6].copy_from_slice(&[-257.5, -1.9, -0.5, 255.9, 256., 257.9]);
    x[width - 1] = 258.;
    x[width + 1] = 16_777_215.;
    x[width + 2] = -4_294_967_296.;
    let mut storage = None;
    for n in [2, 1, 2] {
        let out = session.run(inputs![TensorRef::from_slice([n, width], &x[..n * width])?])?;
        let (shape, mask) = out["mask"].try_extract_tensor::<u8>()?;
        assert_eq!(out["mask"].data(), TensorData::UInt8(mask));
        assert_eq!(shape, [n, 1]);
        assert_eq!(mask, &[(width - 1) as u8, 1][..n]);
        let (shape, values) = out["bytes"].try_extract_tensor::<u8>()?;
        assert_eq!(shape, [n, width]);
        assert_eq!(&values[..6], [255, 255, 0, 255, 0, 1]);
        assert_eq!(values[width - 1], 2);
        if n == 2 {
            assert_eq!(&values[width + 1..width + 3], [255, 0]);
        }
        assert!(out["bytes"].try_extract_tensor::<f32>().is_err());
        let pointers = (mask.as_ptr(), values.as_ptr());
        assert_eq!(*storage.get_or_insert(pointers), pointers);
    }
    Ok(())
}

#[test]
fn cpu_uint8_cast() -> crate::Result<()> {
    for width in [256, 257] {
        uint8_outputs(Cpu::default(), width)?;
    }
    Ok(())
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn wgpu_uint8_cast() -> crate::Result<()> {
    for width in [256, 257] {
        uint8_outputs(crate::gpu::Wgpu, width)?;
    }
    Ok(())
}

#[test]
fn uint8_after_transposed_integer_initializer() -> crate::Result<()> {
    for shared in [false, true] {
        let mut literal = integers("k", &[1, 16_777_217, -16_777_217, 4, 5, 6]);
        literal.dims = vec![2, 3];
        let mut nodes = vec![node("Transpose", &["k"], &["t"]), byte_cast("t", "out")];
        let mut outputs = vec!["out"];
        if shared {
            nodes.push(byte_cast("k", "direct"));
            outputs.push("direct");
        }
        let bytes = model(&[1], nodes, vec![literal], &outputs);
        let (plan, _, _) = crate::import::load_batch(bytes.as_slice(), None, None)?;
        let result = |i: usize| plan.slots[plan.outputs[i]].initial.as_deref().unwrap();
        assert_eq!(result(0), [1., 4., 1., 5., 255., 6.]);
        if shared {
            assert_eq!(result(1), [1., 1., 255., 4., 5., 6.]);
        }
    }
    Ok(())
}

#[test]
fn uint8_constant_and_invalid_output() -> crate::Result<()> {
    let literal = integers("k", &[16_777_217, -16_777_217, i64::MAX]);
    let bytes = model(
        &[1],
        vec![
            byte_cast("k", "direct"),
            node("Identity", &["k"], &["alias"]),
            node("Transpose", &["alias"], &["view"]),
            node("Cast", &["view"], &["same"]).with_int("to", 7),
            node("Reshape", &["same", "shape"], &["row"]),
            byte_cast("row", "out"),
        ],
        vec![literal, integers("shape", &[1, 3])],
        &["direct", "out"],
    );
    let (plan, _, _) = crate::import::load_batch(bytes.as_slice(), None, None)?;
    for &id in &plan.outputs {
        assert_eq!(plan.slots[id].initial.as_deref().unwrap(), [1., 255., 255.]);
    }

    // The cast wraps. The typed output boundary must reject invalid backend results.
    let mut t = crate::value::Tensor::from_array(([1], vec![0.]))?;
    t.prepare(ElementType::UInt8);
    for v in [-1., 0.5, 256., f32::NAN, f32::INFINITY] {
        t.as_mut_slice()[0] = v;
        assert!(t.convert().is_err());
    }
    Ok(())
}

#[test]
fn uint8_rejects_unsupported_argmax() {
    for (width, last) in [(2, 1), ((1 << 24) + 2, 0)] {
        let mut argmax = node("ArgMax", &["x"], &["i"]);
        argmax.attrs.push(Attr {
            name: "select_last_index".into(),
            i: last,
            ..Default::default()
        });
        let bytes = model(
            &[width],
            vec![argmax, byte_cast("i", "out")],
            vec![],
            &["out"],
        );
        assert!(crate::import::load(&bytes, None).is_err());
    }
}

fn mask3(name: &str, raw: &[u8], packed: &[i32]) -> Tensor {
    Tensor {
        name: name.into(),
        dtype: 9,
        dims: vec![3],
        raw: raw.to_vec().into(),
        int32_data: packed.to_vec(),
        ..Default::default()
    }
}

fn logical_masks(backend: impl Backend + 'static) -> crate::Result<()> {
    let bytes = model(
        &[-1, 3],
        vec![
            node("Greater", &["x", "zero"], &["positive"]),
            node("And", &["positive", "gate"], &["both"]),
            node("Xor", &["both", "flip"], &["mask"]),
            node("Neg", &["x"], &["neg"]),
            node("Where", &["mask", "x", "neg"], &["signed"]),
            node("Where", &["gate", "rows", "x"], &["broadcast"]),
        ],
        vec![
            mask3("gate", &[1, 0, 1], &[]),
            mask3("flip", &[], &[1, 1, 0]),
            floats("zero", &[], &[0.]),
            floats("rows", &[2, 1], &[10., 20.]),
        ],
        &["mask", "signed", "broadcast"],
    );
    let mut m = Model::decode(bytes.as_slice())?;
    m.graph.as_mut().unwrap().outputs[0].ty = Some(Type {
        tensor: Some(TensorType {
            elem: 9,
            shape: None,
        }),
    });
    let mut session = Session::builder()
        .with_backend(backend)
        .with_batch_size(2)
        .commit_from_memory(&m.encode_to_vec())?;
    let x = [2., 3., -4., -1., -2., 3.];
    let out = session.run(inputs![TensorRef::from_slice([2, 3], &x)?])?;
    assert_eq!(
        out["mask"].try_extract_tensor::<bool>()?.1,
        [false, true, false, true, true, true]
    );
    assert_eq!(out["signed"].as_slice(), [-2., 3., 4., -1., -2., 3.]);
    assert_eq!(out["broadcast"].as_slice(), [10., 3., 10., 20., -2., 20.]);
    Ok(())
}

#[test]
fn cpu_logical_masks() -> crate::Result<()> {
    logical_masks(Cpu::default())
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn wgpu_logical_masks() -> crate::Result<()> {
    logical_masks(crate::gpu::Wgpu)
}

#[test]
fn logical_constants_and_invalid_masks() -> crate::Result<()> {
    let select = |mask, values| {
        model(
            &[1],
            vec![node("Where", &["m", "v", "zero"], &["out"])],
            vec![mask, values, floats("zero", &[], &[0.])],
            &["out"],
        )
    };
    let valid = || mask3("m", &[1, 0, 1], &[]);
    let v = || floats("v", &[3], &[1., 2., 3.]);
    let (plan, _, _) = crate::import::load(&select(valid(), v()), None)?;
    assert!(plan.steps.is_empty());
    assert_eq!(
        plan.slots[plan.outputs[0]].initial.as_deref().unwrap(),
        [1., 0., 3.]
    );
    for bad in [
        mask3("m", &[1, 0], &[]),
        mask3("m", &[1, 2, 0], &[]),
        mask3("m", &[1], &[1, 0]),
        mask3("m", &[], &[1, -1, 0]),
    ] {
        assert!(crate::import::load(&select(bad, v()), None).is_err());
    }
    let incompatible = floats("v", &[2], &[1., 2.]);
    assert!(crate::import::load(&select(valid(), incompatible), None).is_err());
    Ok(())
}

#[test]
fn byte_arithmetic_requires_a_cast_out() -> crate::Result<()> {
    let cast = byte_cast("x", "byte");
    let bytes = model(
        &[1],
        vec![
            cast.clone(),
            node("Add", &["byte", "byte"], &["sum"]),
            node("Cast", &["sum"], &["out"]).with_int("to", 1),
        ],
        vec![],
        &["out"],
    );
    assert!(Session::builder().commit_from_memory(&bytes).is_err());
    let bytes = model(
        &[1],
        vec![
            cast,
            node("Cast", &["byte"], &["wide"]).with_int("to", 1),
            node("Add", &["wide", "wide"], &["out"]),
        ],
        vec![],
        &["out"],
    );
    let mut session = Session::builder().commit_from_memory(&bytes)?;
    let result = session.run(inputs![TensorRef::from_slice([1], &[511.])?])?;
    assert_eq!(result[0].as_slice(), [510.]);
    Ok(())
}

#[test]
fn fixed_batch_masks_keep_their_sample_axis() -> crate::Result<()> {
    // At B=2 the vector of sample means happens to fit the two columns.
    // The exported B=1 graph still applies one mask per sample.
    for (op, expected) in [
        ("Where", [-1., 3., 0., 0.]),
        ("And", [0., 1., 0., 0.]),
        ("Xor", [1., 0., 1., 0.]),
    ] {
        let last = if op == "Where" {
            node(op, &["mask", "x", "zero"], &["out"])
        } else {
            node(op, &["mask", "positive"], &["out"])
        };
        let bytes = |batch| {
            model(
                &[batch, 2],
                vec![
                    node("ReduceMean", &["x", "axis"], &["mean"]).with_int("keepdims", 0),
                    node("Greater", &["mean", "zero"], &["mask"]),
                    node("Greater", &["x", "zero"], &["positive"]),
                    last.clone(),
                ],
                vec![integers("axis", &[1]), floats("zero", &[], &[0.])],
                &["out"],
            )
        };
        let mut session = Session::builder()
            .with_batch_size(2)
            .commit_from_memory(&bytes(1))?;
        assert_eq!(session.execution_batch_size(), 2);
        let y = session.run(inputs![TensorRef::from_slice([2, 2], &[-1., 3., 1., -3.])?])?;
        assert_eq!(y[0].shape(), [2, 2]);
        assert_eq!(y[0].as_slice(), expected, "{op}");
        if op == "Where" {
            // With a real dynamic axis the export requests column broadcasting.
            let mut native = Session::builder()
                .with_batch_size(2)
                .commit_from_memory(&bytes(-1))?;
            let result =
                native.run(inputs![TensorRef::from_slice([2, 2], &[-1., 3., 1., -3.])?])?;
            assert_eq!(result[0].as_slice(), [-1., 0., 1., 0.]);
        }
    }
    Ok(())
}

fn resize_labels(aligned: bool, scale: f32) -> Model {
    let mut layout = node("Transpose", &["x"], &["nchw"]);
    layout.attrs.push(Attr {
        name: "perm".into(),
        ints: vec![0, 3, 1, 2],
        ..Default::default()
    });
    let mut resize = node("Resize", &["nchw", "", "scales"], &["scores"]);
    let mode = if aligned {
        "align_corners"
    } else {
        "half_pixel"
    };
    for (name, value) in [("mode", "linear"), ("coordinate_transformation_mode", mode)] {
        resize.attrs.push(Attr {
            name: name.into(),
            s: value.as_bytes().into(),
            ..Default::default()
        });
    }
    let mut max = node("ArgMax", &["scores"], &["index"]);
    for (name, i) in [
        ("axis", if aligned { -3 } else { 1 }),
        ("keepdims", i64::from(aligned)),
    ] {
        max.attrs.push(Attr {
            name: name.into(),
            i,
            ..Default::default()
        });
    }
    let graph = model(
        &[1, 2, 2, 3],
        vec![layout, resize, max, byte_cast("index", "labels")],
        vec![floats("scales", &[4], &[1., 1., scale, scale])],
        &["labels"],
    );
    let mut m = Model::decode(graph.as_slice()).unwrap();
    m.graph.as_mut().unwrap().outputs[0].ty = Some(Type {
        tensor: Some(TensorType {
            elem: 2,
            shape: None,
        }),
    });
    m
}

fn resize_argmax<B: Backend + 'static>(backend: impl Fn() -> B) -> crate::Result<()> {
    // At 30% of the distance between pixel centers, the winning channel
    // changes. The two coordinate transforms cross this boundary at
    // different pixels. Tied channels must keep the lower index.
    let x = [
        -21., -24., -24., -21., -14., -14., -21., -24., -24., -21., -14., -14., -21., -21., -24.,
        -21., -21., -24., -21., -21., -14., -21., -21., -14.,
    ];
    for aligned in [false, true] {
        let bytes = resize_labels(aligned, 2.).encode_to_vec();
        let (plan, _, _) = crate::import::load_batch(bytes.as_slice(), None, Some(2))?;
        assert_eq!(plan.steps.len(), 1);
        assert!(matches!(
            plan.steps[0].op,
            crate::backend::Op::UpsampleArgMax {
                input: [2, 2, 2, 3],
                output: [2, 4, 4, 1],
                ..
            }
        ));
        let mut session = Session::builder()
            .with_backend(backend())
            .with_batch_size(2)
            .commit_from_memory(&bytes)?;
        assert_eq!(session.execution_batch_size(), 2);
        let out = session.run(inputs![TensorRef::from_slice([2, 2, 2, 3], &x)?])?;
        let (shape, mask) = out[0].try_extract_tensor::<u8>()?;
        let shape_expected: &[usize] = if aligned { &[2, 1, 4, 4] } else { &[2, 4, 4] };
        assert_eq!(shape, shape_expected);
        let first = if aligned { 1 } else { 2 };
        for i in 0..16 {
            assert_eq!(mask[i], u8::from(i % 4 >= first));
            assert_eq!(mask[i + 16], 2 * u8::from(i / 4 >= first));
        }
    }
    Ok(())
}

#[test]
fn cpu_resize_argmax() -> crate::Result<()> {
    resize_argmax(Cpu::default)
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn wgpu_resize_argmax() -> crate::Result<()> {
    resize_argmax(|| crate::gpu::Wgpu)
}

#[test]
fn resize_argmax_observers_and_virtual_extent() -> crate::Result<()> {
    use crate::backend::Op;
    // The full interpolated tensor would exceed MAX_ELEMENTS. Import
    // only the joint plan here, without allocating its output buffer.
    let big = resize_labels(false, 2048.).encode_to_vec();
    let (plan, _, _) = crate::import::load_batch(big.as_slice(), None, Some(8))?;
    assert_eq!(plan.output_shapes[0], [8, 4096, 4096]);
    assert!(plan.slots.iter().all(|s| s.size <= 8 * 4096 * 4096));

    for name in ["scores", "negated", "captured"] {
        let mut m = resize_labels(false, 2.);
        let g = m.graph.as_mut().unwrap();
        if name == "negated" {
            g.nodes.push(node("Neg", &["scores"], &[name]));
        } else if name == "captured" {
            g.initializers.push(
                Tensor {
                    name: "cond".into(),
                    dtype: 9,
                    int32_data: vec![1],
                    ..Default::default()
                }
                .into(),
            );
            let mut branch = node("If", &["cond"], &[name]);
            for attr in ["then_branch", "else_branch"] {
                branch.attrs.push(Attr {
                    name: attr.into(),
                    g: Some(Box::new(Graph {
                        nodes: vec![node("Identity", &["scores"], &["copy"])],
                        outputs: vec![Value {
                            name: "copy".into(),
                            ty: None,
                        }],
                        ..Default::default()
                    })),
                    ..Default::default()
                });
            }
            g.nodes.push(branch);
        }
        g.outputs.push(Value {
            name: name.into(),
            ty: None,
        });
        let (plan, _, _) = crate::import::load(&m.encode_to_vec(), None)?;
        assert!(
            plan.steps
                .iter()
                .any(|s| matches!(s.op, Op::Upsample { .. }))
        );
        assert_eq!(plan.output_shapes[1], [1, 3, 4, 4]);
    }
    Ok(())
}

#[test]
fn integer_data_must_round_trip_through_folded_kernels() -> crate::Result<()> {
    for op in [
        node("Slice", &["k", "zero", "end"], &["part"]),
        node("Split", &["k"], &["part", "other"]),
        node("Concat", &["zero", "k"], &["part"]).with_int("axis", 0),
        node("Gather", &["k", "zero"], &["part"]),
    ] {
        let graph = |v| {
            model(
                &[1],
                vec![op.clone(), byte_cast("part", "out")],
                vec![
                    integers("k", &[v, 2]),
                    integers("zero", &[0]),
                    integers("end", &[i64::MAX]),
                ],
                &["out"],
            )
        };
        // Slice's end sentinel is a shape parameter, never FP32 data.
        crate::import::load(&graph(16_777_215), None)?;
        let error = crate::import::load(&graph(16_777_217), None).err().unwrap();
        assert!(format!("{error:#}").contains("exceeds FP32 precision"));
    }
    Ok(())
}

#[test]
fn integer_data_must_round_trip_through_static_operators() -> crate::Result<()> {
    for (data, update, reduction, message) in [
        (16_777_216, 1, "none", None),
        (16_777_217, 1, "none", Some("exceeds FP32 precision")),
        (1, 16_777_217, "none", Some("exceeds FP32 precision")),
        (1, 1, "add", Some("unsupported ScatterND reduction")),
    ] {
        let mut scatter = node("ScatterND", &["data", "indices", "update"], &["part"]);
        scatter.attrs.push(Attr {
            name: "reduction".into(),
            s: reduction.as_bytes().into(),
            ..Default::default()
        });
        let mut indices = integers("indices", &[1]);
        indices.dims = vec![1, 1];
        let graph = model(
            &[1],
            vec![scatter, byte_cast("part", "out")],
            vec![
                integers("data", &[data, 0]),
                indices,
                integers("update", &[update]),
            ],
            &["out"],
        );
        let result = crate::import::load(&graph, None);
        if let Some(message) = message {
            assert!(format!("{:#}", result.err().unwrap()).contains(message));
        } else {
            result?;
        }
    }

    let mut fill = node("ConstantOfShape", &["shape"], &["part"]);
    fill.attrs.push(Attr {
        name: "value".into(),
        t: Some(integers("", &[16_777_217])),
        ..Default::default()
    });
    let graph = model(
        &[1],
        vec![fill, byte_cast("part", "out")],
        vec![integers("shape", &[1])],
        &["out"],
    );
    let error = crate::import::load(&graph, None).err().unwrap();
    assert!(format!("{error:#}").contains("exceeds FP32 precision"));
    Ok(())
}

#[test]
fn explicit_pad_axes_are_not_silently_ignored() {
    let graph = model(
        &[1, 3],
        vec![node("Pad", &["x", "pads", "", "axes"], &["out"])],
        vec![integers("pads", &[1, 0, 0, 0]), integers("axes", &[1, 0])],
        &["out"],
    );
    let error = crate::import::load(&graph, None).err().unwrap();
    assert!(format!("{error:#}").contains("unsupported Pad axes"));
}

#[test]
fn reject_lossy_integer_kernels() {
    let select = model(
        &[1],
        vec![
            node("Cast", &["x"], &["mask"]).with_int("to", 9),
            node("Where", &["mask", "large", "small"], &["chosen"]),
            byte_cast("chosen", "out"),
        ],
        vec![integers("large", &[16_777_217]), integers("small", &[2])],
        &["out"],
    );
    assert!(crate::import::load(&select, None).is_err());

    let mut resize = node("Resize", &["int", "", "scales"], &["larger"]);
    resize.attrs.push(Attr {
        name: "mode".into(),
        s: b"linear".to_vec(),
        ..Default::default()
    });
    let graph = model(
        &[1, 2, 1, 2],
        vec![
            node("Cast", &["x"], &["int"]).with_int("to", 6),
            resize,
            node("ArgMax", &["larger"], &["out"]).with_int("axis", 1),
        ],
        vec![floats("scales", &[4], &[1., 1., 1., 2.])],
        &["out"],
    );
    assert!(crate::import::load(&graph, None).is_err());
}
