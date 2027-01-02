//! Exercise the public session boundary with small, unrelated ONNX graphs.
use crate::{Result, Session, TensorData, onnx::*};
use prost::Message;

fn value(name: &str, elem: i32, dims: &[i64]) -> Value {
    Value {
        name: name.into(),
        ty: Some(Type {
            tensor: Some(TensorType {
                elem,
                shape: Some(Shape {
                    dims: dims
                        .iter()
                        .map(|&v| Dim {
                            value: (v >= 0).then_some(v),
                        })
                        .collect(),
                }),
            }),
        }),
    }
}
fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> Node {
    Node {
        op: op.into(),
        input: inputs.iter().map(|k| k.to_string()).collect(),
        output: outputs.iter().map(|k| k.to_string()).collect(),
        ..Default::default()
    }
}
fn list(key: &str, values: &[i64]) -> Attr {
    Attr {
        name: key.into(),
        ints: values.to_vec(),
        ..Default::default()
    }
}
fn int(name: &str, n: i64) -> Initializer {
    ints(name, &[], &[n])
}
fn ints(name: &str, dims: &[i64], data: &[i64]) -> Initializer {
    Tensor {
        name: name.into(),
        dtype: 7,
        dims: dims.to_vec(),
        ints: data.to_vec(),
        ..Default::default()
    }
    .into()
}
fn real(name: &str, dims: &[i64], floats: Vec<f32>) -> Initializer {
    Tensor {
        name: name.into(),
        dtype: 1,
        dims: dims.to_vec(),
        floats,
        ..Default::default()
    }
    .into()
}
fn cast_indices() -> Node {
    let mut cast = node("Cast", &["x"], &["indices"]);
    cast.attrs.push(Attr {
        name: "to".into(),
        i: 7,
        ..Default::default()
    });
    cast
}
fn model(graph: Graph) -> Vec<u8> {
    Model {
        graph: Some(graph),
        opsets: vec![Opset {
            version: 18,
            domain: String::new(),
        }],
        ..Default::default()
    }
    .encode_to_vec()
}

#[test]
fn unique_recomputes_extents_and_keeps_adjacent_large_keys() -> Result<()> {
    let base = 1i64 << 54;
    let bytes = model(Graph {
        name: Some("groups".into()),
        inputs: vec![value("x", 1, &[-1])],
        initializers: vec![int("offset", base)],
        nodes: vec![
            cast_indices(),
            node("Add", &["indices", "offset"], &["keys"]),
            node(
                "Unique",
                &["keys"],
                &["values", "first", "inverse", "counts"],
            ),
            node("Gather", &["values", "inverse"], &["restored"]),
            node("Gather", &["x", "first"], &["samples"]),
        ],
        outputs: vec![
            value("values", 7, &[-1]),
            value("counts", 7, &[-1]),
            value("restored", 7, &[-1]),
            value("samples", 1, &[-1]),
        ],
        ..Default::default()
    });
    let mut session = Session::builder()
        .with_input_shape([6])
        .commit_from_memory(&bytes)?;
    assert_eq!(session.metadata()?.name(), Some("groups"));
    assert_eq!(session.metadata()?.version(), None);
    let result = session.infer(&[3., 1., 1., 2., -1., 3.])?;
    assert_eq!(result["values"].shape(), [4]);
    assert_eq!(
        result["values"].data(),
        TensorData::Int64(&[base - 1, base + 1, base + 2, base + 3])
    );
    assert_eq!(result["counts"].data(), TensorData::Int64(&[1, 2, 1, 2]));
    assert_eq!(
        result["restored"].data(),
        TensorData::Int64(&[base + 3, base + 1, base + 1, base + 2, base - 1, base + 3])
    );
    assert_eq!(result["samples"].as_slice(), [-1., 1., 2., 3.]);
    let result = session.infer(&[5.; 6])?;
    assert_eq!(result["values"].shape(), [1]);
    assert_eq!(result["values"].data(), TensorData::Int64(&[base + 5]));
    assert_eq!(result["counts"].data(), TensorData::Int64(&[6]));
    let result = session.infer(&[-1., 2., 3., 4., 5., 6.])?;
    assert_eq!(result["values"].shape(), [6]);
    assert_eq!(result["counts"].data(), TensorData::Int64(&[1; 6]));
    let mut shorter = Session::builder()
        .with_input_shapes([("x", vec![2])])
        .commit_from_memory(&bytes)?;
    assert_eq!(shorter.infer(&[1., 2.])?["samples"].as_slice(), [1., 2.]);
    assert!(
        Session::builder()
            .with_input_shape([2])
            .with_batch_size(2)
            .commit_from_memory(&bytes)
            .is_err()
    );
    Ok(())
}

#[test]
fn dynamic_output_contract_checks_rank_extents_and_type() -> Result<()> {
    let graph = |elem, dims: &[i64]| {
        model(Graph {
            inputs: vec![value("x", 1, &[2])],
            nodes: vec![node("NonZero", &["x"], &["positions"])],
            outputs: vec![value("positions", elem, dims)],
            ..Default::default()
        })
    };
    for unsupported in [2, 6, 9] {
        assert!(Session::from_memory(&graph(unsupported, &[1, -1])).is_err());
    }
    for (elem, dims) in [(7, &[-1][..]), (7, &[2, -1]), (1, &[1, -1])] {
        let mut session = Session::from_memory(&graph(elem, dims))?;
        assert!(session.infer(&[1., 1.]).is_err());
    }
    let mut empty = Session::from_memory(&graph(7, &[1, 0]))?;
    assert!(empty.infer(&[1., 0.]).is_err());
    assert_eq!(empty.infer(&[0., 0.])?[0].shape(), [1, 0]);
    let mut dynamic = Session::from_memory(&graph(7, &[1, -1]))?;
    assert_eq!(dynamic.infer(&[0., 0.])?[0].shape(), [1, 0]);
    assert_eq!(dynamic.infer(&[1., 1.])?[0].shape(), [1, 2]);
    Ok(())
}

#[test]
fn normalization_broadcasts_scale_and_optional_bias_by_shape() -> Result<()> {
    let bytes = model(Graph {
        inputs: vec![value("x", 1, &[2, 2])],
        outputs: vec![
            value("items", 1, &[-1]),
            value("scaled", 1, &[2, 2]),
            value("shifted", 1, &[2, 2]),
        ],
        initializers: vec![
            real("scale", &[2, 1], vec![2., 3.]),
            real("bias", &[2, 1], vec![-1., 1.]),
        ],
        nodes: vec![
            node("Unique", &["x"], &["items"]),
            node("LayerNormalization", &["x", "scale"], &["scaled", "", ""]),
            node("LayerNormalization", &["x", "scale", "bias"], &["shifted"]),
        ],
        ..Default::default()
    });
    let mut session = Session::from_memory(&bytes)?;
    let output = session.infer(&[1., 3., 1., 3.])?;
    for (name, expected) in [
        ("scaled", [-2., 2., -3., 3.]),
        ("shifted", [-3., 1., -2., 4.]),
    ] {
        for (&actual, target) in output[name].as_slice().iter().zip(expected) {
            assert!((actual - target).abs() < 2e-5);
        }
    }
    Ok(())
}

#[test]
fn repeated_outputs_keep_direct_constants_and_reuse_large_temporaries() -> Result<()> {
    let graph = Graph {
        inputs: vec![value("x", 1, &[16384])],
        initializers: vec![real("fixed", &[2], vec![4., 7.])],
        nodes: vec![node("Unique", &["x"], &["items"])],
        outputs: vec![value("items", 1, &[-1]), value("fixed", 1, &[2])],
        ..Default::default()
    };
    let mut duplicate = graph.clone();
    duplicate.outputs.push(value("items", 1, &[-1]));
    assert!(Session::from_memory(&model(duplicate)).is_err());
    let mut session = Session::from_memory(&model(graph))?;
    let mut input: Vec<_> = (0..16384).map(|i| i as f32).collect();
    for expected in [16384, 1, 1] {
        let result = session.infer(&input)?;
        assert_eq!(result["items"].as_slice(), &input[..expected]);
        assert_eq!(result["fixed"].as_slice(), [4., 7.]);
        input.fill(13.);
    }
    Ok(())
}

#[test]
fn repeated_projection_reuses_the_previous_output_buffer() -> Result<()> {
    let graph = Graph {
        inputs: vec![value("x", 1, &[1, 2])],
        initializers: vec![real("w", &[2, 4096], vec![1.; 8192])],
        nodes: vec![
            node("Unique", &["x"], &["items"]),
            node("MatMul", &["x", "w"], &["scores"]),
        ],
        outputs: vec![value("scores", 1, &[1, 4096]), value("items", 1, &[-1])],
        ..Default::default()
    };
    let mut session = Session::from_memory(&model(graph))?;
    let first = session.infer(&[1., 2.])?["scores"].as_slice().as_ptr();
    let next = session.infer(&[3., 3.])?;
    assert_eq!(next["scores"].as_slice().as_ptr(), first);
    assert!(next["scores"].as_slice().iter().all(|&x| x == 6.));
    assert_eq!(next["items"].as_slice(), [3.]);
    Ok(())
}

#[test]
fn omitted_and_empty_trailing_inputs_are_equivalent() -> Result<()> {
    let mut graph = Graph {
        inputs: vec![value("x", 1, &[1, 2])],
        outputs: vec![value("y", 1, &[-1]), value("b", 1, &[2])],
        initializers: vec![real("w", &[2, 2], vec![1., 0., 0., 2.])],
        nodes: vec![
            node("Gemm", &["x", "w"], &["a"]),
            node("Squeeze", &["a"], &["b"]),
            node("Unique", &["b"], &["y"]),
        ],
        ..Default::default()
    };
    let mut omitted = Session::from_memory(&model(graph.clone()))?;
    graph.nodes[0].input.push(String::new());
    graph.nodes[1].input.push(String::new());
    let mut empty = Session::from_memory(&model(graph))?;
    for session in [&mut omitted, &mut empty] {
        assert_eq!(session.infer(&[3., 1.])?[0].as_slice(), [2., 3.]);
    }
    Ok(())
}

#[test]
fn nested_loops_keep_outer_values_and_return_constants_across_calls() -> Result<()> {
    let repeat = |body: Graph, initial: &str, output: &str| {
        let mut n = node("Loop", &["one", "start", initial], &[output]);
        n.attrs.push(Attr {
            name: "body".into(),
            g: Some(Box::new(body)),
            ..Default::default()
        });
        n
    };
    let inner = Graph {
        inputs: vec![
            value("j", 7, &[]),
            value("running", 9, &[]),
            value("prior", 1, &[]),
        ],
        initializers: vec![real("fixed", &[], vec![17.])],
        nodes: vec![
            node("Gather", &["items", "j"], &["first"]),
            node("Greater", &["first", "prior"], &["again"]),
            node("Identity", &["fixed"], &["result"]),
        ],
        outputs: vec![value("again", 9, &[]), value("result", 1, &[])],
        ..Default::default()
    };
    let outer = Graph {
        inputs: vec![
            value("i", 7, &[]),
            value("cond", 9, &[]),
            value("old", 1, &[]),
        ],
        nodes: vec![
            repeat(inner, "old", "next"),
            node("Identity", &["cond"], &["continue"]),
        ],
        outputs: vec![value("continue", 9, &[]), value("next", 1, &[])],
        ..Default::default()
    };
    let graph = Graph {
        inputs: vec![value("x", 1, &[3])],
        initializers: vec![
            int("one", 1),
            real("zero", &[], vec![0.]),
            Tensor {
                name: "start".into(),
                dtype: 9,
                int32_data: vec![1],
                ..Default::default()
            }
            .into(),
        ],
        nodes: vec![
            node("Identity", &["x"], &["items"]),
            repeat(outer, "zero", "answer"),
        ],
        outputs: vec![value("answer", 1, &[])],
        ..Default::default()
    };
    let mut session = Session::from_memory(&model(graph))?;
    for input in [[1., 1., 1.], [3., 4., 5.]] {
        assert_eq!(session.infer(&input)?[0].as_slice(), [17.]);
    }
    Ok(())
}

#[test]
fn packing_replaces_only_private_initializers() -> Result<()> {
    let mut gemm = node("Gemm", &["x", "w"], &["y"]);
    gemm.attrs.push(Attr {
        name: "transB".into(),
        i: 1,
        ..Default::default()
    });
    let mut graph = Graph {
        inputs: vec![value("x", 1, &[1, 3])],
        outputs: vec![value("y", 1, &[1, 2])],
        initializers: vec![real("w", &[2, 3], vec![1., 2., 3., 4., 5., 6.])],
        nodes: vec![gemm],
        ..Default::default()
    };
    for shared in 0..3 {
        if shared == 1 {
            graph.outputs.push(value("w", 1, &[2, 3]));
        }
        if shared == 2 {
            graph.outputs[1].name = "copy".into();
            graph.nodes.push(node("Identity", &["w"], &["copy"]));
        }
        let mut slots = super::Slots::default();
        let program = slots.program(graph.clone(), Default::default(), true)?;
        let source = program.steps[0].inputs[1];
        assert_eq!(slots.values[source].floats()?, [1., 4., 2., 5., 3., 6.]);
        let weights = slots.values.iter().filter(|v| v.floats().is_ok()).count();
        assert_eq!(weights, 1 + usize::from(shared != 0));
        if shared != 0 {
            assert_eq!(slots.values[1].floats()?, [1., 2., 3., 4., 5., 6.]);
        }
    }
    Ok(())
}

fn check_gemm_bias(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    let mut shape = node("Shape", &["nz"], &["count"]);
    for (name, i) in [("start", -1), ("end", i64::MAX)] {
        shape.attrs.push(Attr {
            name: name.into(),
            i,
            ..Default::default()
        });
    }
    let bytes = model(Graph {
        inputs: vec![value("x", 1, &[2, 2])],
        outputs: vec![
            value("rows", 1, &[2, 2]),
            value("cols", 1, &[2, 2]),
            value("count", 7, &[1]),
        ],
        initializers: vec![
            real("x", &[2, 2], vec![0.; 4]),
            real("w", &[2, 2], vec![0.; 4]),
            real("column", &[2, 1], vec![3., 7.]),
            real("row", &[1, 2], vec![3., 7.]),
        ],
        nodes: vec![
            node("Gemm", &["x", "w", "column"], &["rows"]),
            node("Gemm", &["x", "w", "row"], &["cols"]),
            node("NonZero", &["x"], &["nz"]),
            shape,
        ],
        ..Default::default()
    });
    let mut session = open(&bytes)?;
    let y = session.infer(&[1.; 4])?;
    assert_eq!(y["rows"].as_slice(), [3., 3., 7., 7.]);
    assert_eq!(y["cols"].as_slice(), [3., 7., 3., 7.]);
    // Explicit feeds override the initializer of the same name.
    assert_eq!(y["count"].as_slice(), [4.]);
    assert_eq!(session.infer(&[0., 0., 1., 0.])?["count"].as_slice(), [1.]);
    Ok(())
}

#[test]
fn gemm_bias_uses_shape_on_square_outputs() -> Result<()> {
    check_gemm_bias(Session::from_memory)
}

fn check_typed_feeds(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    use crate::{TensorRef, inputs};
    let bytes = model(Graph {
        inputs: vec![value("x", 1, &[3]), value("ids", 7, &[2])],
        nodes: vec![
            node("NonZero", &["x"], &["positions"]),
            node("Gather", &["ids", "positions"], &["result"]),
        ],
        outputs: vec![
            value("result", 7, &[1, -1]),
            value("ids", 7, &[2]),
            value("x", 1, &[3]),
        ],
        ..Default::default()
    });
    let mut session = open(&bytes)?;
    let keys = [i64::MAX, i64::MIN + 1];
    let ids = || TensorRef::from_i64_slice([2], &keys);
    let x = |v| TensorRef::from_slice([3], v);
    let a = session.run(inputs!["ids" => ids()?, "x" => x(&[1., 1., 0.])?])?;
    assert_eq!(a[0].data(), TensorData::Int64(&keys));
    let b = session.run(inputs![x(&[0., 1., 0.])?, ids()?])?;
    assert_eq!(b[0].data(), TensorData::Int64(&keys[1..]));
    assert_eq!(b["ids"].data(), TensorData::Int64(&keys));
    assert_eq!(b["x"].as_slice(), [0., 1., 0.]);
    Ok(())
}

#[test]
fn typed_feeds_preserve_integer_bits() -> Result<()> {
    check_typed_feeds(Session::from_memory)
}

// Keep consecutive keys above 2^53 distinct, then use doubles for a
// calculation whose low bits would disappear in single precision.
fn check_wide_values(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    let cast = |src: &str, dst: &str, to| {
        let mut op = node("Cast", &[src], &[dst]);
        op.attrs.push(Attr {
            name: "to".into(),
            i: to,
            ..Default::default()
        });
        op
    };
    const N: usize = 1031;
    const BASE: i64 = 1 << 54;
    let bytes = model(Graph {
        inputs: vec![value("x", 7, &[N as i64])],
        initializers: vec![int("base", BASE), int("scale", 1 << 30), int("three", 3)],
        nodes: vec![
            node("Unique", &["x"], &["ids"]),
            node("Sub", &["ids", "base"], &["offsets"]),
            node("Mul", &["offsets", "scale"], &["product"]),
            node("Div", &["product", "three"], &["quotient"]),
            cast("offsets", "d", 11),
            cast("scale", "s", 11),
            cast("three", "k", 11),
            node("Add", &["s", "d"], &["sum"]),
            node("Div", &["sum", "k"], &["ratio"]),
            node("Floor", &["ratio"], &["rounded"]),
            node("Mul", &["rounded", "k"], &["multiple"]),
            node("Sub", &["sum", "multiple"], &["delta"]),
            cast("delta", "residue", 7),
        ],
        outputs: vec![
            value("ids", 7, &[-1]),
            value("quotient", 7, &[-1]),
            value("residue", 7, &[-1]),
        ],
        ..Default::default()
    });
    let mut session = open(&bytes)?;
    for size in [1, N, 3] {
        let x: Vec<_> = (0..N)
            .rev()
            .map(|i| BASE + (i % size) as i64 - 17)
            .collect();
        let input = crate::TensorRef::from_i64_slice([N], &x)?;
        let out = session.run(crate::inputs![input])?;
        let ids: Vec<_> = (0..size).map(|i| BASE + i as i64 - 17).collect();
        let quotient: Vec<_> = ids.iter().map(|&x| ((x - BASE) << 30) / 3).collect();
        let residue: Vec<_> = ids.iter().map(|&x| ((1 << 30) + x - BASE) % 3).collect();
        assert_eq!(out["ids"].data(), TensorData::Int64(&ids));
        assert_eq!(out["quotient"].data(), TensorData::Int64(&quotient));
        assert_eq!(out["residue"].data(), TensorData::Int64(&residue));
    }
    Ok(())
}

#[test]
fn wide_values_across_resizes() -> Result<()> {
    check_wide_values(Session::from_memory)
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a GPU for data-dependent shapes"]
fn wide_values_across_resizes_on_wgpu() -> Result<()> {
    check_wide_values(open_gpu)
}

#[cfg(all(feature = "wgpu", target_os = "macos"))]
#[test]
fn metal_dynamic_shapes_when_available() -> Result<()> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::METAL;
    let instance = wgpu::Instance::new(desc);
    match pollster::block_on(instance.request_adapter(&Default::default())) {
        Err(wgpu::RequestAdapterError::NotFound { .. }) => {
            eprintln!("No Metal adapter on this host");
            return Ok(());
        }
        adapter => assert_eq!(adapter?.get_info().backend, wgpu::Backend::Metal),
    }
    check_wide_values(open_gpu)?;
    check_typed_feeds(open_gpu)?;
    check_loop(open_gpu)?;
    check_scatter_rows(open_gpu)?;
    check_bidirectional(open_gpu)
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a GPU for data-dependent shapes"]
fn typed_feeds_on_wgpu() -> Result<()> {
    check_typed_feeds(open_gpu)
}

fn check_scatter_rows(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    let mut pad = node("Pad", &["rows", "pads"], &["padded"]);
    pad.attrs.push(Attr {
        name: "mode".into(),
        s: b"reflect".to_vec(),
        ..Default::default()
    });
    let bytes = model(Graph {
        inputs: vec![value("x", 1, &[2, 3])],
        initializers: vec![
            ints("pads", &[4], &[0, 1, 0, 2]),
            ints("mask", &[2], &[0, 1]),
            real("updates", &[1, 3], vec![7., 8., 9.]),
        ],
        nodes: vec![
            node("Round", &["x"], &["rounded"]),
            node("NonZero", &["mask"], &["indices"]),
            node("ScatterND", &["rounded", "indices", "updates"], &["rows"]),
            pad,
            node("Tanh", &["x"], &["t"]),
            node("Atan", &["t"], &["a"]),
            node("Exp", &["a"], &["e"]),
            node("Sqrt", &["e"], &["y"]),
        ],
        outputs: vec![value("padded", 1, &[2, 6]), value("y", 1, &[2, 3])],
        ..Default::default()
    });
    let mut session = open(&bytes)?;
    let x = [0.5, 1.5, 2.5, -1.5, -2.5, 3.5];
    let y = session.infer(&x)?;
    assert_eq!(
        y[0].as_slice(),
        [2., 0., 2., 2., 2., 0., 8., 7., 8., 9., 8., 7.]
    );
    for (&actual, v) in y[1].as_slice().iter().zip(x) {
        assert!((actual - v.tanh().atan().exp().sqrt()).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn scatter_rows_and_reflect() -> Result<()> {
    check_scatter_rows(Session::from_memory)
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a GPU for data-dependent shapes"]
fn scatter_rows_and_reflect_on_wgpu() -> Result<()> {
    check_scatter_rows(open_gpu)
}

fn check_bidirectional(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    let data = |len| {
        (0..len)
            .map(|i| (i % 11) as f32 * 0.1 - 0.5)
            .collect::<Vec<_>>()
    };
    let mut op = node(
        "LSTM",
        &["x", "w", "r", "b", "lengths", "state", "state"],
        &["y", "h", "c"],
    );
    op.attrs = vec![
        Attr {
            name: "hidden_size".into(),
            i: 2,
            ..Default::default()
        },
        Attr {
            name: "direction".into(),
            s: b"bidirectional".to_vec(),
            ..Default::default()
        },
    ];
    let bytes = model(Graph {
        inputs: vec![value("x", 1, &[3, 2, 1])],
        initializers: vec![
            real("w", &[2, 8, 1], data(16)),
            real("r", &[2, 8, 2], data(32)),
            real("b", &[2, 16], data(32)),
            real("state", &[2, 2, 2], data(8)),
            Tensor {
                name: "lengths".into(),
                dtype: 6,
                dims: vec![2],
                int32_data: vec![3, 2],
                ..Default::default()
            }
            .into(),
        ],
        nodes: vec![op],
        outputs: vec![
            value("y", 1, &[3, 2, 2, 2]),
            value("h", 1, &[2, 2, 2]),
            value("c", 1, &[2, 2, 2]),
        ],
        ..Default::default()
    });
    let mut session = open(&bytes)?;
    let y = session.infer(&data(6))?;
    // ONNX Runtime CPU, with one shorter row in both directions.
    let expected = [
        (16, -0.03965826, -0.07115342),
        (17, 0.0140924, 0.04206868),
        (10, -0.04414305, -0.07817557),
        (11, 0.00883888, 0.02605793),
        (4, -0.06532633, -0.1445466),
        (5, 0.00583537, 0.00907938),
        (6, -0.01348222, -0.02753798),
        (7, 0.10605924, 0.17537366),
    ];
    for (i, (at, hidden, cell)) in expected.into_iter().enumerate() {
        assert!((y[1].as_slice()[i] - hidden).abs() < 1e-6);
        assert!((y[2].as_slice()[i] - cell).abs() < 1e-6);
        assert_eq!(y[0].as_slice()[at], y[1].as_slice()[i]);
    }
    assert_eq!(&y[0].as_slice()[18..20], &[0.; 2]);
    assert_eq!(&y[0].as_slice()[22..24], &[0.; 2]);
    Ok(())
}

#[test]
fn bidirectional_lstm() -> Result<()> {
    check_bidirectional(Session::from_memory)
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a GPU for data-dependent shapes"]
fn bidirectional_lstm_on_wgpu() -> Result<()> {
    check_bidirectional(open_gpu)
}

fn check_signals(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    let mut conv = node("Conv", &["m", "w", "b"], &["p"]);
    conv.attrs = vec![list("dilations", &[2]), list("pads", &[2, 2])];
    let mut up = node("ConvTranspose", &["p", "r"], &["y"]);
    up.attrs = vec![
        Attr {
            name: "group".into(),
            i: 2,
            ..Default::default()
        },
        list("strides", &[2]),
        list("pads", &[1, 0]),
        list("output_padding", &[1]),
    ];
    let mut resize = node("Resize", &["active", "", "scales"], &["linear"]);
    resize.attrs.push(Attr {
        name: "mode".into(),
        s: b"linear".to_vec(),
        ..Default::default()
    });
    let bytes = model(Graph {
        inputs: vec![value("x", 1, &[6])],
        initializers: vec![
            ints("axis", &[1], &[1]),
            real("w", &[2, 1, 3], vec![1., 2., 3., -1., 0., 1.]),
            real("r", &[2, 1, 3], vec![-1., 1., 2., 1., 1., -1.]),
            real("b", &[2], vec![1., -1.]),
            real("scales", &[2], vec![1., 2.]),
            int("hop", 1),
            int("width", 3),
            real("window", &[2], vec![1., 0.5]),
        ],
        nodes: vec![
            node("NonZero", &["x"], &["idx"]),
            node("Gather", &["x", "idx"], &["active"]),
            node("Unsqueeze", &["active", "axis"], &["m"]),
            conv,
            up,
            resize,
            node("STFT", &["active", "hop", "", "width"], &["odd"]),
            node("STFT", &["active", "hop", "window"], &["even"]),
        ],
        outputs: vec![
            value("p", 1, &[1, 2, -1]),
            value("y", 1, &[1, 2, -1]),
            value("linear", 1, &[1, -1]),
            value("odd", 1, &[1, -1, 2, 2]),
            value("even", 1, &[1, -1, 2, 2]),
        ],
        ..Default::default()
    });
    let mut session = open(&bytes)?;
    let y = session.infer(&[1., 0., 2., 3., 4., 0.])?;
    assert_eq!(y[0].as_slice(), [12., 17., 8., 11., 2., 3., -2., -3.]);
    assert_eq!(
        y[1].as_slice(),
        [
            12., 7., 17., 26., 8., 5., 11., 22., 0., 2., 1., 3., -5., -2., -1., -3., 3., 0.
        ]
    );
    assert_eq!(
        y["linear"].as_slice(),
        [1., 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.]
    );
    let odd = [6., 0., -1.5, 0.8660254, 9., 0., -1.5, 0.8660254];
    let even = [2., 0., 0., 0., 3.5, 0., 0.5, 0., 5., 0., 1., 0.];
    for (name, expected) in [("odd", &odd[..]), ("even", &even[..])] {
        assert_eq!(y[name].as_slice().len(), expected.len());
        for (&a, &b) in y[name].as_slice().iter().zip(expected) {
            assert!((a - b).abs() < 1e-5);
        }
    }
    let z = session.infer(&[1., 0., 2., 3., 0., 0.])?;
    assert_eq!(z[1].shape(), [1, 2, 7]);
    assert_eq!(z["odd"].shape(), [1, 1, 2, 2]);
    Ok(())
}

#[test]
fn variable_length_signals() -> Result<()> {
    check_signals(Session::from_memory)
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a GPU for data-dependent shapes"]
fn variable_length_signals_on_wgpu() -> Result<()> {
    check_signals(open_gpu)
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
fn open_gpu(bytes: &[u8]) -> Result<Session> {
    Session::builder()
        .with_backend(crate::gpu::Wgpu)
        .commit_from_memory(bytes)
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a GPU for data-dependent shapes"]
fn empty_transpose_perm_requires_scalar_on_wgpu() -> Result<()> {
    let graph = |explicit_empty| {
        let mut scalar = node("Transpose", &["one"], &["scalar"]);
        scalar.attrs.push(list("perm", &[]));
        let mut identity = node("Transpose", &["nz"], &["same"]);
        identity.attrs.push(list("perm", &[0, 1]));
        let mut reverse = node("Transpose", &["nz"], &["reversed"]);
        if explicit_empty {
            reverse.attrs.push(list("perm", &[]));
        }
        model(Graph {
            inputs: vec![value("x", 1, &[3])],
            initializers: vec![int("one", 1)],
            nodes: vec![node("NonZero", &["x"], &["nz"]), scalar, identity, reverse],
            outputs: vec![
                value("scalar", 7, &[]),
                value("same", 7, &[1, -1]),
                value("reversed", 7, &[-1, 1]),
            ],
            ..Default::default()
        })
    };
    let x = [0., 2., 4.];
    let mut valid = open_gpu(&graph(false))?;
    let y = valid.infer(&x)?;
    assert!(y["scalar"].shape().is_empty());
    assert_eq!(y["scalar"].data(), TensorData::Int64(&[1]));
    assert_eq!(y["same"].shape(), [1, 2]);
    assert_eq!(y["reversed"].shape(), [2, 1]);
    assert_eq!(y["reversed"].data(), TensorData::Int64(&[1, 2]));
    let mut invalid = open_gpu(&graph(true))?;
    assert!(invalid.infer(&x).is_err());
    Ok(())
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a GPU for data-dependent shapes"]
fn gemm_bias_on_wgpu() -> Result<()> {
    check_gemm_bias(open_gpu)
}

#[test]
fn bounded_loop_reads_captured_values_and_honors_early_exit() -> Result<()> {
    check_loop(Session::from_memory)
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a GPU for data-dependent shapes"]
fn bounded_loop_on_wgpu() -> Result<()> {
    check_loop(open_gpu)
}

fn check_loop(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    let body = Graph {
        inputs: vec![
            value("i", 7, &[]),
            value("running", 9, &[]),
            value("previous", 1, &[]),
        ],
        outputs: vec![value("again", 9, &[]), value("next", 1, &[])],
        nodes: vec![
            node("Gather", &["items", "i"], &["item"]),
            node("Add", &["previous", "item"], &["next"]),
            node("Less", &["i", "last"], &["again"]),
        ],
        ..Default::default()
    };
    let mut repeat = node("Loop", &["count", "start", "zero"], &["total"]);
    repeat.attrs.push(Attr {
        name: "body".into(),
        g: Some(Box::new(body)),
        ..Default::default()
    });
    let mut graph = Graph {
        inputs: vec![value("x", 1, &[4])],
        outputs: vec![value("total", 1, &[])],
        initializers: vec![
            int("index", 0),
            int("last", 1),
            real("zero", &[], vec![0.]),
            Tensor {
                name: "start".into(),
                dtype: 9,
                int32_data: vec![1],
                ..Default::default()
            }
            .into(),
        ],
        nodes: vec![
            node("Unique", &["x"], &["items"]),
            node("Shape", &["items"], &["extent"]),
            node("Gather", &["extent", "index"], &["count"]),
            repeat,
        ],
        ..Default::default()
    };
    let mut session = open(&model(graph.clone()))?;
    // The first input stops by condition and the second by trip count.
    assert_eq!(session.infer(&[9., 2., 8., 1.])?["total"].as_slice(), [3.]);
    assert_eq!(session.infer(&[7.; 4])?["total"].as_slice(), [7.]);
    graph.nodes[3].input[1].clear();
    let mut counted = open(&model(graph.clone()))?;
    assert_eq!(counted.infer(&[9., 2., 8., 1.])?["total"].as_slice(), [20.]);

    // Fill the initial 64 KiB of GPU scratch space. Growing it for the
    // loop scalars must preserve the input when the graph runs again.
    graph.inputs = vec![value("x", 1, &[1])];
    graph.initializers.push(int("count", 1));
    graph.initializers.push(
        Tensor {
            name: "shape".into(),
            dtype: 7,
            dims: vec![1],
            ints: vec![16382],
            ..Default::default()
        }
        .into(),
    );
    graph
        .nodes
        .splice(..3, [node("Expand", &["x", "shape"], &["items"])]);
    let mut full = open(&model(graph))?;
    assert_eq!(full.infer(&[7.])?["total"].as_slice(), [7.]);
    Ok(())
}

fn check_standardize(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    let mut g = Graph {
        inputs: vec![value("x", 1, &[2, 2, 3])],
        outputs: vec![value("y", 1, &[2, 2, 3]), value("items", 1, &[-1])],
        initializers: vec![ints("axis", &[1], &[-2]), real("eps", &[], vec![3.])],
        nodes: vec![
            node("ReduceMean", &["x", "axis"], &["mean"]),
            node("Sub", &["x", "mean"], &["center"]),
            node("Mul", &["center", "center"], &["square"]),
            node("Unique", &["x"], &["items"]),
            node("ReduceMean", &["square", "axis"], &["variance"]),
            node("Add", &["variance", "eps"], &["sum"]),
            node("Sqrt", &["sum"], &["root"]),
            node("Div", &["center", "root"], &["y"]),
        ],
        ..Default::default()
    };
    let x = [1., 2., 3., 3., 4., 5., 8., 9., 10., 6., 7., 8.];
    for (visible, expected_steps) in [(false, 2), (true, 8)] {
        if visible {
            g.outputs.push(value("center", 1, &[2, 2, 3]));
        }
        let mut slots = super::Slots::default();
        assert_eq!(
            slots
                .program(g.clone(), Default::default(), true)?
                .steps
                .len(),
            expected_steps
        );
        let mut session = open(&model(g.clone()))?;
        let y = session.infer(&x)?;
        for (&actual, expected) in y["y"]
            .as_slice()
            .iter()
            .zip([-0.5, 0.5, 0.5, -0.5].into_iter().flat_map(|x| [x; 3]))
        {
            assert!((actual - expected).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn standardize_strided_rows() -> Result<()> {
    check_standardize(Session::from_memory)
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a GPU for data-dependent shapes"]
fn standardize_strided_rows_on_wgpu() -> Result<()> {
    check_standardize(open_gpu)
}

fn check_periodic_activation(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    let mut x = (0..606)
        .map(|i| (i - 303) as f32 * 0.03125)
        .collect::<Vec<_>>();
    x[305] = 10000.;
    let f = [0.25, -2., 3.75];
    for (dims, g) in [
        (vec![3, 1], vec![2., 1., -0.5]),
        (vec![101], x[..101].to_vec()),
    ] {
        let bytes = model(Graph {
            inputs: vec![value("x", 1, &[2, 3, 101])],
            outputs: vec![value("y", 1, &[2, 3, 101]), value("items", 1, &[-1])],
            initializers: vec![
                real("f", &[1, 3, 1], f.to_vec()),
                real("g", &dims, g.clone()),
                real("two", &[], vec![2.]),
            ],
            nodes: vec![
                node("Mul", &["x", "f"], &["phase"]),
                node("Sin", &["phase"], &["s"]),
                node("Unique", &["x"], &["items"]),
                node("Pow", &["s", "two"], &["square"]),
                node("Mul", &["square", "g"], &["term"]),
                node("Add", &["term", "x"], &["y"]),
            ],
            ..Default::default()
        });
        let mut session = open(&bytes)?;
        let y = session.infer(&x)?;
        for (i, &v) in y["y"].as_slice().iter().enumerate() {
            let channel = i / 101 % 3;
            let s = (x[i] * f[channel]).sin();
            let gain = g[if g.len() == 3 { channel } else { i % 101 }];
            assert!((v - (x[i] + gain * (s * s))).abs() < 5e-6);
        }
    }
    Ok(())
}

#[test]
fn periodic_activation_broadcasts() -> Result<()> {
    check_periodic_activation(Session::from_memory)
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a GPU for data-dependent shapes"]
fn periodic_activation_broadcasts_on_wgpu() -> Result<()> {
    check_periodic_activation(open_gpu)
}

fn attention_graph(publish_scores: bool) -> Graph {
    let data = |len: usize| {
        (0..len)
            .map(|p| ((p * 17 % 29) as f32 - 14.) / 8.)
            .collect::<Vec<_>>()
    };
    let mut outputs = vec![
        value("attended", 1, &[2, 3, 11, 19]),
        value("distinct", 1, &[-1]),
    ];
    if publish_scores {
        outputs.push(value("probabilities", 1, &[2, 3, 11, 23]));
    }
    Graph {
        inputs: vec![value("x", 1, &[2, 3, 11, 7])],
        initializers: vec![
            real("keys", &[2, 3, 7, 23], data(2 * 3 * 7 * 23)),
            real("scale", &[], vec![0.25]),
            real("values", &[2, 3, 23, 19], data(2 * 3 * 23 * 19)),
        ],
        outputs,
        nodes: vec![
            node("Unique", &["x"], &["distinct"]),
            node("MatMul", &["x", "keys"], &["dot"]),
            node("Mul", &["dot", "scale"], &["scaled"]),
            node("Softmax", &["scaled"], &["probabilities"]),
            node("MatMul", &["probabilities", "values"], &["attended"]),
        ],
        ..Default::default()
    }
}

#[test]
fn attention_chain_preserves_visible_intermediates() -> Result<()> {
    // Both versions must exercise different plans. The chain collapses to
    // one step only if its intermediate probabilities have no other reader.
    for (visible, expected_steps) in [(false, 2), (true, 5)] {
        let mut slots = super::Slots::default();
        let program = slots.program(attention_graph(visible), Default::default(), true)?;
        assert_eq!(program.steps.len(), expected_steps);
    }
    let mut fused = Session::from_memory(&model(attention_graph(false)))?;
    let mut visible = Session::from_memory(&model(attention_graph(true)))?;
    let input: Vec<_> = (0..2 * 3 * 11 * 7).map(|i| (i % 11) as f32 - 5.).collect();
    let a = fused.infer(&input)?;
    let b = visible.infer(&input)?;
    assert_eq!(a["attended"].shape(), [2, 3, 11, 19]);
    assert_eq!(a["distinct"].shape(), [11]);
    assert_eq!(b["probabilities"].shape(), [2, 3, 11, 23]);
    for row in b["probabilities"].as_slice().as_chunks::<23>().0 {
        assert!((row.iter().sum::<f32>() - 1.).abs() < 1e-5);
    }
    for (&x, &y) in a["attended"]
        .as_slice()
        .iter()
        .zip(b["attended"].as_slice())
    {
        assert!((x - y).abs() < 2e-5, "{x} vs {y}");
    }
    Ok(())
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a GPU for data-dependent shapes"]
fn changing_projection_rows_match_cpu_on_wgpu() -> Result<()> {
    check_changing_rows(open_gpu)
}

#[cfg(any(
    all(feature = "wgpu", not(target_family = "wasm")),
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
fn check_changing_rows(open_gpu: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    for (depth, width) in [(256, 256), (259, 260)] {
        let matrix = |name: &str, rows: usize, cols: usize, d: usize| {
            real(
                name,
                &[rows as i64, cols as i64],
                (0..rows * cols)
                    .map(|i| ((i * d % 31) as f32 - 15.) / 32.)
                    .collect(),
            )
        };
        let bytes = model(Graph {
            inputs: vec![value("x", 1, &[1152])],
            outputs: vec![value("keys", 7, &[-1]), value("y", 1, &[-1, width as i64])],
            initializers: vec![
                int("offset", 1 << 54),
                matrix("table", 1152, depth, 3),
                matrix("weights", depth, width, 11),
            ],
            nodes: vec![
                cast_indices(),
                node("Add", &["indices", "offset"], &["shifted"]),
                node("Unique", &["shifted"], &["keys"]),
                node("Sub", &["keys", "offset"], &["rows"]),
                node("Gather", &["table", "rows"], &["selected"]),
                node("MatMul", &["selected", "weights"], &["y"]),
            ],
            ..Default::default()
        });
        let mut cpu = Session::from_memory(&bytes)?;
        let mut gpu = open_gpu(&bytes)?;
        for rows in [1152, 1, 1024, 1152] {
            if rows == 1 {
                // A failed gather must not contaminate the next dispatch.
                assert!(cpu.infer(&[1152.; 1152]).is_err());
                assert!(gpu.infer(&[1152.; 1152]).is_err());
            }
            let input: Vec<_> = (0..1152).map(|i| (i % rows) as f32).collect();
            let a = cpu.infer(&input)?;
            let b = gpu.infer(&input)?;
            assert_eq!(b["keys"].shape(), [rows]);
            assert_eq!(b["keys"].data(), a["keys"].data());
            assert_eq!(a["y"].shape(), [rows, width]);
            assert_eq!(b["y"].shape(), a["y"].shape());
            for (&x, &y) in a["y"].as_slice().iter().zip(b["y"].as_slice()) {
                assert!((x - y).abs() < 1e-5, "{x} vs {y}");
            }
        }
    }
    Ok(())
}

#[test]
fn shared_and_empty_attention_projections_preserve_the_unfused_result() -> Result<()> {
    for empty in [true, false] {
        let graph = |visible| {
            let mut g = attention_graph(visible);
            if empty {
                g.initializers[0] = real("keys", &[2, 3, 7, 23], vec![0.; 2 * 3 * 7 * 23]);
                g.initializers[2] = real("values", &[2, 3, 23, 0], vec![]);
                g.outputs[0] = value("attended", 1, &[2, 3, 11, 0]);
            } else {
                g.initializers[0] = real("keys", &[7, 23], vec![1.; 7 * 23]);
                g.initializers[2] = real("values", &[23, 19], vec![3.; 23 * 19]);
            }
            Session::from_memory(&model(g))
        };
        let mut a = graph(false)?;
        let mut b = graph(true)?;
        let x = vec![0.5; 2 * 3 * 11 * 7];
        let fused = a.infer(&x)?;
        let reference = b.infer(&x)?;
        assert_eq!(fused["attended"].shape(), reference["attended"].shape());
        assert_eq!(
            fused["attended"].as_slice(),
            reference["attended"].as_slice()
        );
    }
    Ok(())
}

fn check_grouped_signals(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    let group = || Attr {
        name: "group".into(),
        i: 2,
        ..Default::default()
    };
    let mut down = node("Conv", &["signal", "w", "bias"], &["down"]);
    down.attrs = vec![
        group(),
        list("strides", &[2]),
        list("dilations", &[2]),
        list("pads", &[3, 1]),
    ];
    let mut up = node("ConvTranspose", &["signal", "v"], &["up"]);
    up.attrs = vec![
        group(),
        list("strides", &[3]),
        list("dilations", &[2]),
        list("pads", &[7, 0]),
        list("output_padding", &[1]),
    ];
    let mut w = vec![0.; 68 * 9];
    for (f, row) in w.as_chunks_mut::<9>().0.iter_mut().enumerate() {
        row[f % 9] = 1.;
    }
    let v: Vec<_> = (0..6 * 11 * 5).map(|i| (i % 13) as f32 - 6.).collect();
    let bytes = model(Graph {
        inputs: vec![value("x", 1, &[1620])],
        initializers: vec![
            ints("shape", &[3], &[2, 6, -1]),
            real("w", &[68, 3, 3], w),
            real("bias", &[68], (0..68).map(|i| i as f32).collect()),
            real("v", &[6, 11, 5], v.clone()),
        ],
        nodes: vec![
            node("NonZero", &["x"], &["indices"]),
            node("Gather", &["x", "indices"], &["active"]),
            node("Reshape", &["active", "shape"], &["signal"]),
            down,
            up,
        ],
        outputs: vec![value("down", 1, &[2, 68, -1]), value("up", 1, &[2, 22, -1])],
        ..Default::default()
    });
    let mut session = open(&bytes)?;
    // Both paths start with 9 inner terms and 34 or 33 phase rows per group.
    // The short replay uses direct evaluation, then we return to full tiles.
    for width in [135usize, 1, 73] {
        let mut x = [0.; 1620];
        for (i, dst) in x[..12 * width].iter_mut().enumerate() {
            *dst = (i % 79 + 1) as f32;
        }
        let y = session.infer(&x)?;
        let n = width.div_ceil(2);
        assert_eq!(y["down"].shape(), [2, 68, n]);
        for (row, values) in y["down"].as_slice().chunks_exact(n).enumerate() {
            let f = row % 68;
            let c = row / 34 * 3 + f / 3 % 3;
            for (j, &out) in values.iter().enumerate() {
                let at = (2 * j + 2 * (f % 3)).wrapping_sub(3);
                let sample = if at < width { x[c * width + at] } else { 0. };
                assert_eq!(out, sample + f as f32);
            }
        }
        assert_eq!(y["up"].shape(), [2, 22, width * 3]);
        // Independent scatter with the original, unpacked ONNX filter.
        let mut expected = vec![0.; 2 * 22 * width * 3];
        for (c, data) in x[..12 * width].chunks_exact(width).enumerate() {
            for f in 0..11 {
                let row = (c / 3 * 11 + f) * width * 3;
                let filter = (c % 6 * 11 + f) * 5;
                for (j, &sample) in data.iter().enumerate() {
                    for tap in 0..5 {
                        let at = (3 * j + 2 * tap).wrapping_sub(7);
                        if at < 3 * width {
                            expected[row + at] += sample * v[filter + tap];
                        }
                    }
                }
            }
        }
        assert_eq!(y["up"].as_slice(), expected);
    }
    Ok(())
}

fn check_last_axis_resize(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    let text = |name: &str, s: &str| Attr {
        name: name.into(),
        s: s.as_bytes().to_vec(),
        ..Default::default()
    };
    let linear = |name: &str, mode: &str, size: &str| {
        let mut n = node("Resize", &["active", "", "", size], &[name]);
        n.attrs = vec![
            text("mode", "linear"),
            text("coordinate_transformation_mode", mode),
        ];
        n
    };
    let mut nearest = node("Resize", &["active", "", "scales"], &["nearest"]);
    nearest.attrs = vec![
        text("nearest_mode", "floor"),
        text("coordinate_transformation_mode", "asymmetric"),
    ];
    let bytes = model(Graph {
        inputs: vec![value("x", 1, &[5])],
        initializers: vec![
            ints("one", &[2], &[1, 1]),
            ints("five", &[2], &[1, 5]),
            real("scales", &[2], vec![1., 1.6]),
        ],
        nodes: vec![
            node("NonZero", &["x"], &["indices"]),
            node("Gather", &["x", "indices"], &["active"]),
            nearest,
            linear("mid", "half_pixel", "one"),
            linear("left", "pytorch_half_pixel", "one"),
            linear("corners", "align_corners", "five"),
        ],
        outputs: ["nearest", "mid", "left", "corners"]
            .into_iter()
            .map(|name| value(name, 1, &[1, -1]))
            .collect(),
        ..Default::default()
    });
    let mut session = open(&bytes)?;
    let y = session.infer(&[2., 4., 0., 8., 0.])?;
    // 1.6 differs from recomputing 4/3 from the truncated output length.
    assert_eq!(y["nearest"].as_slice(), [2., 2., 4., 4.]);
    assert_eq!(y["mid"].as_slice(), [4.]);
    assert_eq!(y["left"].as_slice(), [2.]);
    assert_eq!(y["corners"].as_slice(), [2., 3., 4., 6., 8.]);
    Ok(())
}

#[test]
fn grouped_signals_and_last_axis_resize() -> Result<()> {
    check_grouped_signals(Session::from_memory)?;
    check_last_axis_resize(Session::from_memory)
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
mod cuda;
