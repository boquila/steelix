use crate::{Session, backend::Backend, cpu::Cpu, onnx::*, value::TensorRef};
use ndarray::{Array4, array};
use prost::Message;

mod borrowed;
mod feeds;
mod grid;
mod legacy;
mod sequence;
mod typed;
mod unpack;

fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> Node {
    Node {
        op: op.into(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}
fn floats(name: &str, dims: &[i64], data: &[f32]) -> Tensor {
    Tensor {
        name: name.into(),
        dims: dims.to_vec(),
        dtype: 1,
        floats: data.to_vec(),
        ..Default::default()
    }
}
fn model(shape: &[i64], nodes: Vec<Node>, initializers: Vec<Tensor>, outputs: &[&str]) -> Vec<u8> {
    let dims = shape
        .iter()
        .map(|&v| Dim {
            value: (v > 0).then_some(v),
        })
        .collect();
    let x = Value {
        name: "x".into(),
        ty: Some(Type {
            tensor: Some(TensorType {
                elem: 1,
                shape: Some(Shape { dims }),
            }),
        }),
    };
    let graph = Graph {
        nodes,
        initializers: initializers.into_iter().map(Initializer::from).collect(),
        inputs: vec![x],
        outputs: outputs
            .iter()
            .map(|s| Value {
                name: s.to_string(),
                ty: None,
            })
            .collect(),
    };
    Model {
        properties: Default::default(),
        graph: Some(graph),
        opsets: vec![Opset {
            domain: String::new(),
            version: 19,
        }],
    }
    .encode_to_vec()
}

#[test]
fn custom_properties_match_before_and_after_loading() -> crate::Result<()> {
    let bytes = model(
        &[1, 2],
        vec![node("Relu", &["x"], &["out"])],
        vec![],
        &["out"],
    );
    let mut m = Model::decode(bytes.as_slice())?;
    let graph = m.graph.as_mut().unwrap();
    graph.outputs[0].ty = graph.inputs[0].ty.clone();
    m.properties.insert("classes".into(), "海, rive".into());
    let bytes = m.encode_to_vec();
    let info = Session::inspect_from_memory(&bytes)?;
    assert_eq!(info.metadata.custom("classes").as_deref(), Some("海, rive"));
    assert_eq!(info.metadata.custom_keys()?, ["classes"]);
    assert_eq!(info.metadata.custom("absent"), None);
    let s = Session::builder()
        .with_batch_size(2)
        .commit_from_memory(&bytes)?;
    assert_eq!(&info.metadata, s.metadata()?);
    Ok(())
}

#[test]
fn raw_initializer_lengths_are_checked_before_use() {
    let bytes = [1.5f32, -2.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    for len in [4, 7, 8] {
        let mut weight = floats("bias", &[2], &[]);
        weight.raw = bytes[..len].to_vec().into();
        let graph = model(
            &[1, 2],
            vec![node("Add", &["x", "bias"], &["out"])],
            vec![weight],
            &["out"],
        );
        let result = crate::import::load(&graph, None);
        if len == 8 {
            let (plan, _, _) = result.unwrap();
            assert_eq!(
                plan.slots[plan.steps[0].src[1]].initial.as_deref().unwrap(),
                [1.5, -2.]
            );
        } else {
            assert!(result.is_err());
        }
    }
}

fn run_classifier(backend: impl Backend + 'static) {
    let initializers = vec![
        floats("scale", &[2], &[2., 1.]),
        floats("bias", &[2], &[1., 0.]),
        floats("mean", &[2], &[0., 1.]),
        floats("variance", &[2], &[4., 1.]),
        floats("weights", &[3, 2], &[1., 0., 0., 1., 1., -1.]),
        floats("offset", &[3], &[1., 2., 3.]),
    ];
    let mut norm = node(
        "BatchNormalization",
        &["x", "scale", "bias", "mean", "variance"],
        &["norm"],
    );
    norm.attrs.push(Attr {
        name: "epsilon".into(),
        f: 0.,
        ..Default::default()
    });
    let mut gemm = node("Gemm", &["flat", "weights", "offset"], &["logits"]);
    gemm.attrs.push(Attr {
        name: "transB".into(),
        i: 1,
        ..Default::default()
    });
    let bytes = model(
        &[-1, 2, 1, 2],
        vec![
            norm,
            node("Relu", &["norm"], &["relu"]),
            node("GlobalAveragePool", &["relu"], &["pooled"]),
            node("Flatten", &["pooled"], &["flat"]),
            gemm,
            node("Identity", &["logits"], &["result"]),
        ],
        initializers,
        &["result", "flat"],
    );
    let mut session = Session::builder()
        .with_backend(backend)
        .with_input_shape([2, 2, 1, 2])
        .commit_from_memory(&bytes)
        .unwrap();
    assert_eq!(session.outputs()[0].shape(), [2, 3]);
    let mut input =
        Array4::from_shape_vec((2, 2, 1, 2), vec![-3., 5., 2., 4., 0., 2., -3., -4.]).unwrap();
    let out = session
        .run(inputs!["x"=>TensorRef::from_array_view(input.view()).unwrap()])
        .unwrap();
    assert_eq!(out["result"].as_slice(), [4., 4., 4., 3., 2., 5.]);
    assert_eq!(
        out[1].try_extract_array::<f32>().unwrap(),
        array![[3., 2.], [2., 0.]].into_dyn()
    );
    let ptr = out[0].as_slice().as_ptr();
    input.fill(0.);
    let out = session
        .run(inputs![TensorRef::from_array_view(input.view()).unwrap()])
        .unwrap();
    assert_eq!(out[0].as_slice(), [2., 2., 4., 2., 2., 4.]);
    assert_eq!(out[0].as_slice().as_ptr(), ptr);
}
fn run_slices(backend: impl Backend + 'static) {
    let mut split = node("Split", &["x"], &["a", "b"]);
    split.attrs = vec![
        Attr {
            name: "axis".into(),
            i: -1,
            ..Default::default()
        },
        Attr {
            name: "num_outputs".into(),
            i: 2,
            ..Default::default()
        },
    ];
    let mut concat = node("Concat", &["b", "a"], &["y"]);
    concat.attrs = vec![Attr {
        name: "axis".into(),
        i: 1,
        ..Default::default()
    }];
    let mut constant = node("Constant", &[], &["bias"]);
    constant.attrs = vec![Attr {
        name: "value".into(),
        t: Some(floats("", &[2, 1], &[2., -1.])),
        ..Default::default()
    }];
    let bytes = model(
        &[2, 4],
        vec![split, concat, constant, node("Add", &["y", "bias"], &["z"])],
        vec![],
        &["z", "b"],
    );
    let mut session = Session::builder()
        .with_backend(backend)
        .commit_from_memory(&bytes)
        .unwrap();
    let input = array![[1., 2., 3., 4.], [5., 6., 7., 8.]];
    let out = session
        .run(inputs!["x"=>TensorRef::from_array_view(input.view()).unwrap()])
        .unwrap();
    assert_eq!(out[0].as_slice(), [5., 6., 3., 4., 6., 7., 4., 5.]);
    assert_eq!(out[1].as_slice(), [3., 4., 7., 8.]);
}
#[test]
fn classifier_and_reuse() {
    run_classifier(Cpu::default());
}
#[test]
fn split_concat_and_broadcast() {
    run_slices(Cpu::default());
}
#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn device_execution() {
    run_classifier(crate::gpu::Wgpu);
    run_slices(crate::gpu::Wgpu);
    run_convolution(|| crate::gpu::Wgpu);
}

#[test]
fn rejects_bad_inputs_and_graphs() {
    let pixels = [0., 1., 2., 3.];
    let borrowed = TensorRef::from_slice([2, 2], &pixels).unwrap();
    assert!(
        matches!(&borrowed.data, crate::value::InputData::Float(v) if v.as_ptr() == pixels.as_ptr())
    );
    assert_eq!(borrowed.shape(), [2, 2]);
    assert!(TensorRef::from_slice([3], &pixels).is_err());
    assert!(TensorRef::from_slice([usize::MAX, 2], &pixels).is_err());
    assert!(TensorRef::from_slice([1; 9], &[0.]).is_err());
    let bytes = model(
        &[-1, 2],
        vec![node("Identity", &["x"], &["y"])],
        vec![],
        &["y"],
    );
    assert!(Session::builder().commit_from_memory(&bytes).is_err());
    assert!(
        Session::builder()
            .with_input_shape([2, 1])
            .commit_from_memory(&bytes)
            .is_err()
    );
    let mut s = Session::builder()
        .with_input_shape([1, 2])
        .commit_from_memory(&bytes)
        .unwrap();
    let a = array![[1., 2.]];
    assert!(
        s.run(inputs!["other"=>TensorRef::from_array_view(a.view()).unwrap()])
            .is_err()
    );
    assert!(
        s.run(inputs![TensorRef::from_array_view(a.t()).unwrap()])
            .is_err()
    );
    let b = array![[1., 2.], [3., 4.]];
    assert!(TensorRef::from_array_view(b.t()).is_err());
    let bytes = model(&[2], vec![node("Unknown", &["x"], &["y"])], vec![], &["y"]);
    assert!(Session::builder().commit_from_memory(&bytes).is_err());
    assert!(Session::builder().commit_from_memory(b"bad proto").is_err());
}

#[test]
fn exact_topk_indices_required() {
    let graph = model(
        &[1, (1 << 24) + 2],
        vec![node("TopK", &["x", "k"], &["top", "indices"])],
        vec![integers("k", &[1])],
        &["indices"],
    );
    assert!(crate::import::load(&graph, None).is_err());
}

#[test]
fn custom_conv_activations_and_dynamic_weights() {
    use crate::backend::{Activation, Op};
    let graph = model(
        &[1, 1, 1, 1],
        vec![node("Conv", &["x", "w"], &["out"])],
        vec![floats("w", &[25, 1, 1, 1], &[1.; 25])],
        &["out"],
    );
    for dynamic in [false, true] {
        for (activation, expected) in [
            (Activation::Relu, 0.),
            (Activation::Sigmoid, 1. / (1. + 1f32.exp())),
        ] {
            let (mut plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
            let step = plan
                .steps
                .iter_mut()
                .find(|s| matches!(s.op, Op::Conv(_)))
                .unwrap();
            let Op::Conv(ref mut conv) = step.op else {
                unreachable!()
            };
            conv.activation = activation;
            if dynamic {
                plan.slots[plan.input].initial = Some(vec![-1.]);
                plan.input = step.src[1];
                plan.slots[plan.input].initial = None;
                plan.input_shape = vec![25];
            }
            let mut runner = Cpu::default().compile_owned(plan).unwrap();
            let mut output = [crate::value::Tensor {
                typed: Default::default(),
                shape: vec![1, 25, 1, 1],
                data: vec![0.; 25],
            }];
            runner
                .run(if dynamic { &[1.; 25] } else { &[-1.] }, &mut output)
                .unwrap();
            assert!(
                output[0]
                    .as_slice()
                    .iter()
                    .all(|v| (*v - expected).abs() < 1e-6)
            );
        }
    }
}

#[test]
fn residual_relu_with_shared_input_and_partial_panels() {
    // The shortcut remains observable. Its 35 channels exercise the last
    // partial output vector, and the 10 pixels include a partial tile.
    let bytes = model(
        &[2, 1, 1, 5],
        vec![
            node("Conv", &["x", "a"], &["skip"]),
            node("Conv", &["skip", "b"], &["branch"]),
            node("Add", &["skip", "branch"], &["sum"]),
            node("Relu", &["sum"], &["result"]),
        ],
        vec![
            floats("a", &[35, 1, 1, 1], &[1.; 35]),
            floats("b", &[35, 35, 1, 1], &[-1.; 35 * 35]),
        ],
        &["result", "skip"],
    );
    let mut session = Session::builder().commit_from_memory(&bytes).unwrap();
    let x = [-2., -1., 0., 1., 2., 3., 4., 5., -3., -4.];
    let out = session
        .run(inputs![TensorRef::from_slice([2, 1, 1, 5], &x).unwrap()])
        .unwrap();
    for i in 0..350 {
        let v = x[i / 175 * 5 + i % 5];
        assert_eq!(out[1].as_slice()[i], v);
        assert_eq!(out[0].as_slice()[i], (-34. * v).max(0.));
    }
}

#[test]
fn empty_filter_channels_are_rejected_before_packing() {
    for (op, dims) in [("Conv", [0, 3, 1, 1]), ("ConvTranspose", [3, 0, 1, 1])] {
        let bytes = model(
            &[1, 3, 2, 2],
            vec![node(op, &["x", "w"], &["out"])],
            vec![floats("w", &dims, &[])],
            &["out"],
        );
        assert!(Session::builder().commit_from_memory(&bytes).is_err());
    }
}

#[test]
fn convolution_padding_tail_and_fusion() {
    run_convolution(Cpu::default);
}

fn run_convolution<B: Backend + 'static>(backend: impl Fn() -> B) {
    for channels in [3, 8, 16, 24, 32, 35, 56] {
        let weights: Vec<_> = (0..channels).flat_map(|i| [i as f32 / 10.; 9]).collect();
        let mut conv = node("Conv", &["x", "w"], &["c"]);
        conv.attrs.push(Attr {
            name: "pads".into(),
            ints: vec![1; 4],
            ..Default::default()
        });
        let bytes = model(
            &[2, 1, 3, 3],
            vec![
                conv,
                node("Sigmoid", &["c"], &["s"]),
                node("Mul", &["s", "c"], &["out"]),
            ],
            vec![floats("w", &[channels, 1, 3, 3], &weights)],
            &["out"],
        );
        let mut s = Session::builder()
            .with_backend(backend())
            .commit_from_memory(&bytes)
            .unwrap();
        let input = Array4::from_elem((2, 1, 3, 3), -0.25);
        let y = s
            .run(inputs![TensorRef::from_array_view(input.view()).unwrap()])
            .unwrap();
        for (i, &v) in y[0].as_slice().iter().enumerate() {
            let taps = [4., 6., 4., 6., 9., 6., 4., 6., 4.][i % 9];
            let z = -0.25 * taps * (i / 9 % channels as usize) as f32 / 10.;
            assert!((v - z / (1. + (-z).exp())).abs() < 1e-6);
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn vector_copies_and_arithmetic_on_wgpu() {
    // Both cases have a multiple of four elements, but only the first
    // can vectorize the individual copies and repeated rows.
    for width in [12usize, 11] {
        let x: Vec<_> = (0..4 * width).map(|i| i as f32 - 20.).collect();
        let bias: Vec<_> = (0..width).map(|i| i as f32 * 0.25).collect();
        let graph = model(
            &[4, width as i64],
            vec![
                node("Add", &["bias", "x"], &["offset"]),
                node("Mul", &["offset", "x"], &["product"]),
                node("Div", &["product", "two"], &["half"]),
                node("Concat", &["half", "x"], &["out"]).with_int("axis", 1),
            ],
            vec![
                floats("bias", &[width as i64], &bias),
                floats("two", &[], &[2.]),
            ],
            &["out"],
        );
        let mut session = Session::builder()
            .with_backend(crate::gpu::Wgpu)
            .commit_from_memory(&graph)
            .unwrap();
        let out = session
            .run(inputs![TensorRef::from_slice([4, width], &x).unwrap()])
            .unwrap();
        for (row, values) in out[0].as_slice().chunks_exact(width * 2).enumerate() {
            for col in 0..width {
                let v = x[row * width + col];
                assert_eq!(values[col], (v + bias[col]) * v / 2.);
                assert_eq!(values[col + width], v);
            }
        }
    }
}

#[test]
fn logical_io_survives_slot_reuse() {
    // All three outputs alias one scalar from a recycled input slot. The
    // planner should describe 12 bytes of readback without allocating 288 MiB.
    let bytes = model(
        &[1, 1, 4096, 6144],
        vec![
            node("Relu", &["x"], &["r"]),
            node("GlobalAveragePool", &["r"], &["a"]),
            node("Identity", &["a"], &["b"]),
            node("Identity", &["a"], &["c"]),
        ],
        vec![],
        &["a", "b", "c"],
    );
    let (plan, _, _) = crate::import::load(&bytes, None).unwrap();
    assert_eq!(plan.input_shape, [1, 1, 4096, 6144]);
    assert_eq!(plan.outputs, [plan.input; 3]);
    assert_eq!(plan.output_shapes, vec![vec![1, 1, 1, 1]; 3]);
}

fn run_global_max_pool(backend: impl Backend + 'static) {
    let graph = model(
        &[1, 2, 2, 2],
        vec![
            node("Reshape", &["x", "line"], &["a"]),
            node("GlobalMaxPool", &["a"], &["one"]),
            node("Reshape", &["x", "volume"], &["b"]),
            node("GlobalMaxPool", &["b"], &["three"]),
            node("Conv", &["x", "w"], &["map"]),
            node("GlobalMaxPool", &["map"], &["two"]),
        ],
        vec![
            integers("line", &[0, 2, 4]),
            integers("volume", &[0, 2, 2, 1, 2]),
            floats("w", &[3, 2, 1, 1], &[1., 0., 0., 1., 2., 0.]),
        ],
        &["one", "three", "two"],
    );
    let mut session = Session::builder()
        .with_backend(backend)
        .with_batch_size(2)
        .commit_from_memory(&graph)
        .unwrap();
    assert_eq!(session.execution_batch_size(), 2);
    // Negative peaks in different positions in each channel and sample.
    let x = [
        -11., -8., -7., -13., -5., -9., -6., -12., -16., -10., -15., -1., -22., -8., -5., -4.,
    ];
    let out = session
        .run(inputs![TensorRef::from_slice([2, 2, 2, 2], &x).unwrap()])
        .unwrap();
    assert_eq!(out[0].shape(), [2, 2, 1]);
    assert_eq!(out[1].shape(), [2, 2, 1, 1, 1]);
    assert_eq!(out[2].shape(), [2, 3, 1, 1]);
    assert_eq!(out[0].as_slice(), [-7., -5., -1., -4.]);
    assert_eq!(out[1].as_slice(), out[0].as_slice());
    assert_eq!(out[2].as_slice(), [-7., -5., -14., -1., -4., -2.]);
}

#[test]
fn global_max_pool_on_cpu() {
    run_global_max_pool(Cpu::default());
    let graph = model(
        &[1, 2],
        vec![node("GlobalMaxPool", &["x"], &["out"])],
        vec![],
        &["out"],
    );
    assert!(crate::import::load(&graph, None).is_err());
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn global_max_pool_on_wgpu() {
    run_global_max_pool(crate::gpu::Wgpu);
}

#[test]
fn omitted_pool_indices_and_uneven_split() {
    let mut pool = node("MaxPool", &["x"], &["y", ""]);
    pool.attrs.push(Attr {
        name: "kernel_shape".into(),
        ints: vec![1, 1],
        ..Default::default()
    });
    let mut split = node("Split", &["y"], &["a", "b"]);
    split.attrs = vec![
        Attr {
            name: "axis".into(),
            i: 3,
            ..Default::default()
        },
        Attr {
            name: "num_outputs".into(),
            i: 2,
            ..Default::default()
        },
    ];
    let bytes = model(&[1, 1, 1, 5], vec![pool, split], vec![], &["a", "b"]);
    let mut session = Session::builder().commit_from_memory(&bytes).unwrap();
    let input = Array4::from_shape_vec((1, 1, 1, 5), vec![1., 2., 3., 4., 5.]).unwrap();
    let out = session
        .run(inputs![TensorRef::from_array_view(input.view()).unwrap()])
        .unwrap();
    assert_eq!(out[0].as_slice(), [1., 2., 3.]);
    assert_eq!(out[1].as_slice(), [4., 5.]);
}

#[test]
fn silu_saturates_for_large_finite_values() {
    let bytes = model(
        &[1, 1, 1, 2],
        vec![
            node("Conv", &["x", "w"], &["c"]),
            node("Sigmoid", &["c"], &["s"]),
            node("Mul", &["c", "s"], &["out"]),
        ],
        vec![floats("w", &[16, 1, 1, 1], &[1.; 16])],
        &["out"],
    );
    let mut session = Session::builder().commit_from_memory(&bytes).unwrap();
    let input = Array4::from_shape_vec((1, 1, 1, 2), vec![f32::MAX, -f32::MAX]).unwrap();
    let out = session
        .run(inputs![TensorRef::from_array_view(input.view()).unwrap()])
        .unwrap();
    assert_eq!(out[0].as_slice(), [f32::MAX, 0.].repeat(16));
}

fn integers(name: &str, values: &[i64]) -> Tensor {
    Tensor {
        name: name.into(),
        dims: vec![values.len() as i64],
        dtype: 7,
        ints: values.into(),
        ..Default::default()
    }
}

#[test]
fn spatial_zero_padding_combines_with_existing_conv_padding() {
    use crate::backend::Op;
    for expose in [false, true] {
        let mut conv = node("Conv", &["padded", "kernel"], &["out"]);
        conv.attrs.push(Attr {
            name: "pads".into(),
            ints: vec![0, 1, 1, 0],
            ..Default::default()
        });
        let mut outputs = vec!["out"];
        if expose {
            outputs.push("padded");
        }
        let graph = model(
            &[1, 1, 2, 2],
            vec![node("Pad", &["x", "pads"], &["padded"]), conv],
            vec![
                integers("pads", &[0, 0, 1, 0, 0, 0, 0, 1]),
                floats("kernel", &[1, 1, 2, 2], &[1.; 4]),
            ],
            &outputs,
        );
        let (plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
        assert_eq!(
            plan.steps.iter().any(|s| matches!(s.op, Op::Remap { .. })),
            expose
        );
        let mut session = Session::builder().commit_from_memory(&graph).unwrap();
        for v in [1., 2.] {
            let input = [v, 2. * v, 3. * v, 4. * v];
            let out = session
                .run(inputs![
                    TensorRef::from_slice([1, 1, 2, 2], &input).unwrap()
                ])
                .unwrap();
            assert_eq!(out[0].shape(), [1, 1, 3, 3]);
            assert_eq!(
                out[0].as_slice(),
                [1., 3., 2., 4., 10., 6., 3., 7., 4.].map(|x| x * v)
            );
            if expose {
                assert_eq!(
                    out[1].as_slice(),
                    [0., 0., 0., 1., 2., 0., 3., 4., 0.].map(|x| x * v)
                );
            }
        }
    }
}

#[test]
fn ceil_pool_keeps_a_partial_first_window() -> crate::Result<()> {
    let mut pool = node("MaxPool", &["x"], &["out"]).with_int("ceil_mode", 1);
    for name in ["strides", "kernel_shape"] {
        pool.attrs.push(Attr {
            name: name.into(),
            ints: vec![2, 2],
            ..Default::default()
        });
    }
    let bytes = model(&[1, 1, 1, 1], vec![pool], vec![], &["out"]);
    let mut session = Session::builder().commit_from_memory(&bytes)?;
    let out = session.run(inputs![TensorRef::from_slice([1, 1, 1, 1], &[-3.])?])?;
    assert_eq!(out[0].shape(), [1, 1, 1, 1]);
    assert_eq!(out[0].as_slice(), [-3.]);
    Ok(())
}

#[test]
fn explicit_pad_precedes_automatic_convolution_padding() -> crate::Result<()> {
    for (mode, shape, expected) in [
        ("VALID", [2, 2], vec![3., 2., 10., 6.]),
        (
            "SAME_UPPER",
            [3, 3],
            vec![3., 2., 0., 10., 6., 0., 7., 4., 0.],
        ),
        (
            "SAME_LOWER",
            [3, 3],
            vec![0., 0., 0., 1., 3., 2., 4., 10., 6.],
        ),
    ] {
        let mut conv = node("Conv", &["padded", "w"], &["out"]);
        conv.attrs.push(Attr {
            name: "auto_pad".into(),
            s: mode.as_bytes().to_vec(),
            ..Default::default()
        });
        let graph = model(
            &[1, 1, 2, 2],
            vec![node("Pad", &["x", "pads"], &["padded"]), conv],
            vec![
                integers("pads", &[0, 0, 1, 0, 0, 0, 0, 1]),
                floats("w", &[1, 1, 2, 2], &[1.; 4]),
            ],
            &["out"],
        );
        let mut session = Session::builder().commit_from_memory(&graph)?;
        let out = session.run(inputs![TensorRef::from_slice(
            [1, 1, 2, 2],
            &[1., 2., 3., 4.]
        )?])?;
        assert_eq!(&out[0].shape()[2..], shape);
        assert_eq!(out[0].as_slice(), expected);
    }
    Ok(())
}

#[test]
fn padded_channels_keep_each_images_rows() {
    use crate::backend::Op;
    let graph = model(
        &[1, 1, 2, 2],
        vec![
            node("Conv", &["x", "kernel"], &["image"]),
            node("Pad", &["image", "pads"], &["out"]),
        ],
        vec![
            integers("pads", &[0, 0, 1, 0, 0, 0, 0, 1]),
            floats("kernel", &[2, 1, 1, 1], &[1., 2.]),
        ],
        &["out"],
    );
    let (plan, _, _) = crate::import::load_batch(graph.as_slice(), None, Some(2)).unwrap();
    assert_eq!(
        plan.steps
            .iter()
            .filter(|s| matches!(s.op, Op::Frames { .. }))
            .count(),
        2
    );
    assert!(!plan.steps.iter().any(|s| matches!(s.op, Op::Remap { .. })));
    let mut s = Session::builder()
        .with_batch_size(2)
        .commit_from_memory(&graph)
        .unwrap();
    let result = s
        .run(inputs![
            TensorRef::from_slice([2, 1, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]).unwrap()
        ])
        .unwrap();
    assert_eq!(result[0].shape(), [2, 2, 3, 3]);
    for (i, &p) in result[0].as_slice().as_chunks::<9>().0.iter().enumerate() {
        let v = (1 + i / 2 * 4) as f32;
        assert_eq!(
            p,
            [0., 0., 0., v, v + 1., 0., v + 2., v + 3., 0.].map(|x| x * (1 + i % 2) as f32)
        );
    }
}

#[test]
fn oversized_combined_padding_stays_separate() {
    let mut conv = node("Conv", &["padded", "w"], &["out"]);
    conv.attrs.push(Attr {
        name: "pads".into(),
        ints: vec![1, 0, 0, 0],
        ..Default::default()
    });
    let graph = model(
        &[1, 1, 1, 1],
        vec![node("Pad", &["x", "pads"], &["padded"]), conv],
        vec![
            integers("pads", &[0, 0, 65536, 0, 0, 0, 0, 0]),
            floats("w", &[1, 1, 1, 1], &[1.]),
        ],
        &["out"],
    );
    let (plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
    assert!(plan.steps.iter().any(|s| matches!(
        s.op,
        crate::backend::Op::Frames {
            frames: 1,
            left: 65536,
            len: 65537,
            ..
        }
    )));
}

#[test]
fn overflowing_filter_transform_uses_direct_convolution() {
    let mut conv = node("Conv", &["x", "w"], &["out"]);
    conv.attrs.push(Attr {
        name: "pads".into(),
        ints: vec![1; 4],
        ..Default::default()
    });
    let mut weights = vec![0.; 64 * 48 * 9];
    weights[0] = f32::MAX;
    weights[2] = f32::MAX;
    let graph = model(
        &[1, 48, 7, 7],
        vec![conv],
        vec![floats("w", &[64, 48, 3, 3], &weights)],
        &["out"],
    );
    let mut session = Session::builder().commit_from_memory(&graph).unwrap();
    let x = vec![0.; 48 * 7 * 7];
    let out = session
        .run(inputs![TensorRef::from_slice([1, 48, 7, 7], &x).unwrap()])
        .unwrap();
    assert!(out[0].as_slice().iter().all(|&v| v == 0.));
}

#[test]
fn returned_buffers_preserve_aliases_and_constants_across_calls() {
    let graph = model(
        &[2, 3, 2, 2],
        vec![
            node("Relu", &["x"], &["a"]),
            node("Identity", &["a"], &["out"]),
        ],
        vec![floats("constant", &[2], &[1., 2.])],
        &["x", "out", "a", "constant"],
    );
    let mut session = Session::builder().commit_from_memory(&graph).unwrap();
    for x in [-1., 5., -3.] {
        let input = [x; 24];
        let out = session
            .run(inputs![
                TensorRef::from_slice([2, 3, 2, 2], &input).unwrap()
            ])
            .unwrap();
        assert_eq!(out[0].as_slice(), input);
        assert_eq!(out[1].as_slice(), [x.max(0.); 24]);
        assert_eq!(out[2].as_slice(), out[1].as_slice());
        assert_eq!(out[3].as_slice(), [1., 2.]);
    }
}

#[test]
fn truncated_graph_and_fixed_batch() {
    let graph = model(
        &[1, 2, 2],
        vec![node("Reshape", &["x", "s"], &["out"])],
        vec![integers("s", &[1, -1])],
        &["out"],
    );
    for n in [0, 7, 10, 12, 15, graph.len() - 1] {
        assert!(Session::builder().commit_from_memory(&graph[..n]).is_err());
    }
    for batch in [1, 2, 4] {
        let mut session = Session::builder()
            .with_batch_size(batch)
            .commit_from_memory(&graph)
            .unwrap();
        assert_eq!(session.execution_batch_size(), batch);
        let x =
            ndarray::Array3::from_shape_fn((batch, 2, 2), |(b, i, j)| (100 * b + 2 * i + j) as f32);
        let result = session
            .run(inputs![TensorRef::from_array_view(x.view()).unwrap()])
            .unwrap();
        assert_eq!(result[0].shape(), [batch, 4]);
        assert_eq!(result[0].as_slice(), x.as_slice().unwrap());
    }
}

fn ranked_gather_graph(divisor: i64) -> Vec<u8> {
    model(
        &[1, 5, 3],
        vec![
            node("ReduceMax", &["x", "last"], &["max"]).with_int("keepdims", 0),
            node("TopK", &["max", "three"], &["best", "rows"]),
            node("Unsqueeze", &["rows", "last"], &["column"]),
            node("Flatten", &["column"], &["flat"]).with_int("axis", 2),
            node("Tile", &["column", "repeat"], &["positions"]),
            node("GatherElements", &["x", "positions"], &["values"]).with_int("axis", 1),
            node("Flatten", &["values"], &["scores"]).with_int("axis", 1),
            node("TopK", &["scores", "four"], &["top", "ranks"]),
            node("Div", &["ranks", "divisor"], &["indices"]),
            node("Gather", &["flat", "indices"], &["selected"]).with_int("axis", 0),
            node("Tile", &["selected", "repeat"], &["expanded"]),
            node("GatherElements", &["x", "expanded"], &["out"]).with_int("axis", 1),
        ],
        vec![
            integers("last", &[-1]),
            integers("three", &[3]),
            integers("four", &[4]),
            integers("divisor", &[divisor]),
            integers("repeat", &[1, 1, 3]),
        ],
        &["selected", "out"],
    )
}

fn batched_rows(backend: impl Backend + 'static) {
    // Each image has its own two winning rows. Use them to read both
    // feature vectors local to that image and a shared lookup table.
    let graph = model(
        &[1, 4, 2],
        vec![
            node("ReduceMax", &["x", "last"], &["max"]).with_int("keepdims", 0),
            node("TopK", &["max", "two"], &["values", "rows"]),
            node("Reshape", &["x", "dims"], &["features"]),
            node("Gather", &["features", "rows"], &["out"]),
            node("Gather", &["table", "rows"], &["labels"]),
        ],
        vec![
            integers("last", &[-1]),
            integers("two", &[2]),
            integers("dims", &[4, 2]),
            floats("table", &[4, 2], &[10., 11., 20., 21., 30., 31., 40., 41.]),
        ],
        &["out", "labels"],
    );
    let mut session = Session::builder()
        .with_backend(backend)
        .with_batch_size(2)
        .commit_from_memory(&graph)
        .unwrap();
    assert_eq!(session.execution_batch_size(), 2);
    let data = [
        1., 9., 2., 3., 5., 8., 1., 0., 1., 2., 3., 6., 0., 5., 7., 3.,
    ];
    let outputs = session
        .run(inputs![TensorRef::from_slice([2, 4, 2], &data).unwrap()])
        .unwrap();
    assert_eq!(outputs["out"].shape(), [2, 2, 2]);
    assert_eq!(outputs["out"].as_slice(), [1., 9., 5., 8., 7., 3., 3., 6.]);
    assert_eq!(
        outputs["labels"].as_slice(),
        [10., 11., 30., 31., 40., 41., 20., 21.]
    );
}

fn run_ranked_gather(backend: impl Backend + 'static) {
    let graph = ranked_gather_graph(3);
    let mut s = Session::builder()
        .with_backend(backend)
        .with_batch_size(2)
        .commit_from_memory(&graph)
        .unwrap();
    assert_eq!(s.execution_batch_size(), 2);
    let x = [
        1., 4., 0., 10., 7., 9., 3., 15., 14., 11., 2., 12., 8., 5., 6., 18., 6., 9., 5., 11., 17.,
        16., 8., 7., 1., 2., 3., 15., 10., 14.,
    ];
    let y = s
        .run(inputs![TensorRef::from_slice([2, 5, 3], &x).unwrap()])
        .unwrap();
    assert_eq!(y[0].shape(), [2, 4, 1]);
    assert_eq!(y[0].as_slice(), [2., 2., 3., 3., 0., 1., 2., 1.]);
    assert_eq!(y[1].shape(), [2, 4, 3]);
    for (i, &row) in y[0].as_slice().iter().enumerate() {
        let start = 15 * (i / 4) + 3 * row as usize;
        assert_eq!(&y[1].as_slice()[3 * i..3 * i + 3], &x[start..start + 3]);
    }
}

#[test]
fn ranked_gather_keeps_samples_independent() {
    batched_rows(Cpu::default());
    run_ranked_gather(Cpu::default());
    // Nine candidate scores divided by two can address rows three and
    // four, outside a sample's three-row lookup table.
    for divisor in [0, 2] {
        let graph = ranked_gather_graph(divisor);
        assert!(crate::import::load_batch(graph.as_slice(), None, Some(2)).is_err());
    }
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn ranked_gather_on_wgpu() {
    batched_rows(crate::gpu::Wgpu);
    run_ranked_gather(crate::gpu::Wgpu);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn pointwise_tiles_and_strided_mean_on_wgpu() {
    // Both output dimensions end in partial tiles. The reduction also
    // has a tail and each image starts at a different row in its tile.
    let (b, k, n, area) = (2usize, 512usize, 76usize, 135usize);
    let mut weights = vec![0.; n * k];
    let input: Vec<_> = (0..b * k * area).map(|i| (i % 29) as f32 - 15.).collect();
    let channel = |c: usize| (c * 7 + 1) % k;
    for c in 0..n {
        weights[c * k + channel(c)] = (1 + c % 5) as f32;
    }
    let graph = model(
        &[b as i64, k as i64, 9, 15],
        vec![
            node("Conv", &["x", "w"], &["map"]),
            node("GlobalAveragePool", &["map"], &["mean"]),
        ],
        vec![floats("w", &[n as i64, k as i64, 1, 1], &weights)],
        &["map", "mean"],
    );
    let mut session = Session::builder()
        .with_backend(crate::gpu::Wgpu)
        .commit_from_memory(&graph)
        .unwrap();
    let out = session
        .run(inputs![
            TensorRef::from_slice([b, k, 9, 15], &input).unwrap()
        ])
        .unwrap();
    for i in 0..b * n {
        let c = i % n;
        let mut sum = 0.;
        let start = (i / n * k + channel(c)) * area;
        for j in 0..area {
            let expected = input[start + j] * (1 + c % 5) as f32;
            assert_eq!(out[0].as_slice()[i * area + j], expected);
            sum += expected;
        }
        assert!((out[1].as_slice()[i] - sum / area as f32).abs() < 1e-5);
    }
}

#[test]
fn independent_samples_reuse_singleton_export() {
    let graph = model(
        &[1, 2],
        vec![
            node("Squeeze", &["x", "zero"], &["s"]),
            node("Unsqueeze", &["s", "zero"], &["out"]),
        ],
        vec![integers("zero", &[0])],
        &["out"],
    );
    let mut session = Session::builder()
        .with_batch_size(3)
        .commit_from_memory(&graph)
        .unwrap();
    assert_eq!(session.execution_batch_size(), 1);
    for scale in [1., 2.] {
        let x = array![[1., 2.], [3., 4.], [5., 6.]] * scale;
        let result = session
            .run(inputs![TensorRef::from_array_view(x.view()).unwrap()])
            .unwrap();
        assert_eq!(result[0].shape(), [3, 2]);
        assert_eq!(result[0].as_slice(), x.as_slice().unwrap());
    }
}

#[test]
fn batched_spatial_planes_and_shared_channels_match_single_samples() {
    let mut resize = node("Resize", &["planes", "", "", "sizes"], &["resized"]);
    resize.attrs.push(Attr {
        name: "mode".into(),
        s: b"linear".to_vec(),
        ..Default::default()
    });
    let mut pool = node("MaxPool", &["joined"], &["pooled"]);
    pool.attrs.push(Attr {
        name: "kernel_shape".into(),
        ints: vec![1, 1],
        ..Default::default()
    });
    let coords: Vec<_> = (0..18).map(|i| i as f32 - 7.).collect();
    let graph = model(
        &[1, 2, 3],
        vec![
            node("Unsqueeze", &["x", "zero"], &["planes"]),
            resize,
            node("Squeeze", &["resized", "zero"], &["images"]),
            node("Unsqueeze", &["images", "zero"], &["expanded"]),
            node("Pad", &["expanded", "pads"], &["padded"]),
            node("Concat", &["padded", "coords"], &["joined"]).with_int("axis", 1),
            pool,
            node("Concat", &["coords", "pooled"], &["out"]).with_int("axis", 1),
        ],
        vec![
            integers("zero", &[0]),
            integers("sizes", &[1, 1, 3, 4]),
            integers("pads", &[0, 0, 0, 1, 0, 0, 0, 1]),
            floats("coords", &[1, 1, 3, 6], &coords),
        ],
        &["out", "images"],
    );
    let mut single = Session::builder().commit_from_memory(&graph).unwrap();
    for batch in [2, 4, 8] {
        let mut joint = Session::builder()
            .with_batch_size(batch)
            .commit_from_memory(&graph)
            .unwrap();
        assert_eq!(joint.execution_batch_size(), batch);
        let input: Vec<_> = (0..batch * 6).map(|i| i as f32 - 8.25).collect();
        let result = joint
            .run(inputs![
                TensorRef::from_slice([batch, 2, 3], &input).unwrap()
            ])
            .unwrap();
        assert_eq!(result[0].shape(), [batch, 3, 3, 6]);
        assert_eq!(result[1].shape(), [batch, 3, 4]);
        for (i, sample) in input.as_chunks::<6>().0.iter().enumerate() {
            let expected = single
                .run(inputs![TensorRef::from_slice([1, 2, 3], sample).unwrap()])
                .unwrap();
            for j in 0..2 {
                let row = expected[j].as_slice();
                assert_eq!(&result[j].as_slice()[i * row.len()..][..row.len()], row);
            }
        }
    }
}

#[test]
fn stacked_spatial_ops_reject_changes_to_sample_axes() {
    let mut resize = node("Resize", &["planes", "", "", "sizes"], &["out"]);
    resize.attrs.push(Attr {
        name: "mode".into(),
        s: b"linear".to_vec(),
        ..Default::default()
    });
    for op in [
        resize,
        node("Pad", &["planes", "pads"], &["out"]),
        node("Squeeze", &["planes", "two"], &["out"]),
        node("ReduceMean", &["planes", "one"], &["out"]).with_int("keepdims", 0),
    ] {
        let graph = model(
            &[1, 1, 3],
            vec![node("Unsqueeze", &["x", "zero"], &["planes"]), op],
            vec![
                integers("zero", &[0]),
                integers("one", &[1]),
                integers("two", &[2]),
                integers("sizes", &[1, 2, 1, 3]),
                integers("pads", &[0, 1, 0, 0, 0, 0, 0, 0]),
            ],
            &["out"],
        );
        assert!(crate::import::load_batch(graph.as_slice(), None, Some(2)).is_err());
    }
}

#[test]
fn preserve_small_conv_coefficients() {
    for (op, x, weight, bias, term, scale) in [
        ("Add", 1e8, 1., -1e8, 1., 1.),
        ("Mul", 1e20, 1e-20, 0., 1e-30, 1e30),
    ] {
        let graph = model(
            &[1, 1, 1, 1],
            vec![
                node("Conv", &["x", "w", "b"], &["conv"]),
                node(op, &["conv", "term"], &["mid"]),
                node("Mul", &["mid", "scale"], &["out"]),
            ],
            vec![
                floats("w", &[1, 1, 1, 1], &[weight]),
                floats("b", &[1], &[bias]),
                floats("term", &[1, 1, 1, 1], &[term]),
                floats("scale", &[1, 1, 1, 1], &[scale]),
            ],
            &["out"],
        );
        let mut session = Session::builder().commit_from_memory(&graph).unwrap();
        let value = session
            .run(inputs![TensorRef::from_slice([1, 1, 1, 1], &[x]).unwrap()])
            .unwrap();
        assert!((value[0].as_slice()[0] - 1.).abs() < 1e-6);
    }
}

#[test]
fn unpacked_projection_tail() {
    let (rows, k, n) = (7, 3, 133);
    let x: Vec<_> = (0..rows * k * 2).map(|i| i as f32 - 24.).collect();
    let w: Vec<_> = (0..n * k).map(|i| (i % 7) as f32 - 3.).collect();
    let mut out = vec![0.; n * 2];
    crate::cpu::execute(
        &crate::backend::Op::MaxProjection { rows, k, n },
        |i| if i == 0 { &x } else { &w },
        &mut out,
    );
    for (i, &v) in out.iter().enumerate() {
        let start = i / n * rows * k;
        let expected = x[start..start + rows * k]
            .chunks_exact(k)
            .map(|r| (0..k).map(|j| r[j] * w[j * n + i % n]).sum::<f32>())
            .fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(v, expected);
    }
}

#[cfg(any(target_arch = "x86_64", feature = "wgpu"))]
fn run_rotary<B: Backend + 'static>(backend: impl Fn() -> B) {
    use crate::backend::Op;
    // The final case has unequal halves and must keep the original graph.
    for (batch, heads, tokens, width, prefix, visible, expected_prefix) in [
        (2, 1, 3, 4, 1, None, Some(4)),
        (2, 1, 3, 4, 1, Some("body"), Some(0)),
        (2, 1, 3, 4, 1, Some("lo"), None),
        (1, 2, 4, 6, 1, None, Some(6)),
        (2, 3, 201, 64, 5, None, Some(320)),
        (2, 1, 4, 5, 1, None, None),
    ] {
        let half = width / 2;
        let high = width - half;
        let shape = [batch, heads, tokens, width];
        let x: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|i| (i % 37) as f32 - 5.)
            .collect();
        let period = (tokens - prefix) * width;
        let cos: Vec<_> = (0..period).map(|i| (i % 11) as f32 - 5.).collect();
        let sin: Vec<_> = (0..period).map(|i| ((i * 3) % 13) as f32 - 6.).collect();
        let mut outputs = vec!["out"];
        outputs.extend(visible);
        let table = [(tokens - prefix) as i64, width as i64];
        let graph = model(
            &shape.map(|v| v as i64),
            vec![
                node("Split", &["x", "sizes"], &["prefix", "body"]).with_int("axis", 2),
                node("Split", &["body", "halves"], &["lo", "hi"]).with_int("axis", 3),
                node("Neg", &["hi"], &["neg"]),
                node("Concat", &["neg", "lo"], &["rotated"]).with_int("axis", 3),
                node("Mul", &["body", "cos"], &["direct"]),
                node("Mul", &["rotated", "sin"], &["scaled"]),
                node("Add", &["direct", "scaled"], &["sum"]),
                node("Concat", &["prefix", "sum"], &["out"]).with_int("axis", 2),
            ],
            vec![
                integers("sizes", &[prefix as i64, (tokens - prefix) as i64]),
                integers("halves", &[half as i64, high as i64]),
                floats("cos", &table, &cos),
                floats("sin", &table, &sin),
            ],
            &outputs,
        );
        let (mut plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
        crate::backend::rotary::fuse(&mut plan);
        assert_eq!(
            plan.steps.iter().find_map(|s| match s.op {
                Op::Rotary { prefix, .. } => Some(prefix),
                _ => None,
            }),
            expected_prefix
        );
        let mut session = Session::builder()
            .with_backend(backend())
            .commit_from_memory(&graph)
            .unwrap();
        let out = session
            .run(inputs![TensorRef::from_slice(shape, &x).unwrap()])
            .unwrap();
        assert_eq!(out[0].shape(), shape);
        for (i, &v) in out[0].as_slice().iter().enumerate() {
            let pos = i % (tokens * width);
            let rotated = if i % width < high {
                -x[i + half]
            } else {
                x[i - high]
            };
            let skip = prefix * width;
            assert_eq!(
                v,
                if pos < skip {
                    x[i]
                } else {
                    x[i] * cos[pos - skip] + rotated * sin[pos - skip]
                }
            );
        }
        if let Some(name) = visible {
            let keep = if name == "lo" { half } else { width };
            let expected: Vec<_> = x
                .chunks_exact(width)
                .enumerate()
                .filter(|(i, _)| i % tokens >= prefix)
                .flat_map(|(_, row)| row[..keep].iter().copied())
                .collect();
            assert_eq!(out[1].as_slice(), expected);
        }
    }
}

#[cfg(any(target_arch = "x86_64", feature = "wgpu"))]
#[test]
fn rotary_preserves_prefix_and_observed_slices() {
    run_rotary(Cpu::default);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn rotary_on_wgpu() {
    run_rotary(|| crate::gpu::Wgpu);
}

#[cfg(any(target_arch = "x86_64", feature = "wgpu"))]
fn head_graph(t: usize, post: bool, outputs: &[&str]) -> Vec<u8> {
    let mut transpose = node("Transpose", &["k"], &["kt"]);
    transpose.attrs.push(Attr {
        name: "perm".into(),
        ints: vec![0, 1, 3, 2],
        ..Default::default()
    });
    let mut nodes = vec![
        node("Split", &["x", "sizes"], &["q", "k", "v"]).with_int("axis", 1),
        transpose,
    ];
    if post {
        nodes.push(node("MatMul", &["q", "kt"], &["dots"]));
        nodes.push(node("Mul", &["dots", "factor"], &["scores"]));
    } else {
        nodes.push(node("Mul", &["q", "factor"], &["qs"]));
        nodes.push(node("Mul", &["kt", "factor"], &["ks"]));
        nodes.push(node("MatMul", &["qs", "ks"], &["scores"]));
    }
    nodes.push(node("Softmax", &["scores"], &["prob"]).with_int("axis", -1));
    nodes.push(node("MatMul", &["prob", "v"], &["out"]));
    model(
        &[2, 3, t as i64, 64],
        nodes,
        vec![
            integers("sizes", &[1, 1, 1]),
            floats("factor", &[], &[if post { 0.125 } else { 0.35355338 }]),
        ],
        outputs,
    )
}

#[cfg(any(target_arch = "x86_64", feature = "wgpu"))]
#[test]
fn attention64_respects_scales_and_observed_scores() {
    use crate::backend::Op;
    for (t, post, visible, expected) in [
        (127, true, None, None),
        (128, false, None, Some(1.)),
        (201, true, None, Some(0.125)),
        (257, false, None, Some(1.)),
        (320, true, None, Some(0.125)),
        (321, true, None, None),
        (201, true, Some("dots"), None),
        (201, true, Some("scores"), None),
        (257, false, Some("prob"), None),
    ] {
        let mut outputs = vec!["out"];
        outputs.extend(visible);
        let graph = head_graph(t, post, &outputs);
        let (mut plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
        crate::backend::attention::fuse(&mut plan);
        let found = plan.steps.iter().find_map(|s| match s.op {
            Op::Attention64 {
                tokens,
                queries,
                scale,
            } if tokens == t && queries == t => Some(scale),
            _ => None,
        });
        assert_eq!(found, expected);
    }
}

#[cfg(any(target_arch = "x86_64", feature = "wgpu"))]
fn run_attention64<B: Backend + 'static>(backend: impl Fn() -> B, exact: bool) {
    for (t, post) in [(128, false), (201, true), (257, false), (320, true)] {
        let data: Vec<_> = (0..2 * 3 * t * 64)
            .map(|i| ((i * 43 + i / 79) % 113) as f32 / 47. - 1.)
            .collect();
        let run = |outputs: &[&str]| {
            let graph = head_graph(t, post, outputs);
            let mut session = Session::builder()
                .with_backend(backend())
                .commit_from_memory(&graph)
                .unwrap();
            let out = session
                .run(inputs![
                    TensorRef::from_slice([2, 3, t, 64], &data).unwrap()
                ])
                .unwrap();
            out[0].as_slice().to_vec()
        };
        // Exposing the probabilities forces the original kernels.
        let expected = run(&["out", "prob"]);
        let actual = run(&["out"]);
        assert_eq!(actual.len(), 2 * t * 64);
        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                if exact {
                    a.to_bits() == b.to_bits()
                } else {
                    (a - b).abs() < 1e-5
                },
                "length {t}, index {i}: {a} versus {b}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn cpu_attention64_matches_unfused_heads_bitwise() {
    if is_x86_feature_detected!("avx512f") {
        run_attention64(Cpu::default, true);
    }
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn gpu_attention_matches_unfused_heads() {
    run_attention64(|| crate::gpu::Wgpu, false);
}

#[test]
fn scalar_math_on_folded_filters_keeps_onnx_order() {
    let mut pool = node("MaxPool", &["w"], &["a"]);
    pool.attrs.push(Attr {
        name: "kernel_shape".into(),
        ints: vec![1, 1],
        ..Default::default()
    });
    let bytes = model(
        &[1, 2, 1, 2],
        vec![
            pool,
            node("Add", &["a", "zero"], &["b"]),
            node("Conv", &["x", "b"], &["out"]),
        ],
        vec![
            floats("w", &[1, 2, 1, 2], &[1., 2., 3., 4.]),
            floats("zero", &[], &[0.]),
        ],
        &["out"],
    );
    let mut session = Session::builder().commit_from_memory(&bytes).unwrap();
    let x = TensorRef::from_slice([1, 2, 1, 2], &[0., 1., 0., 0.]).unwrap();
    assert_eq!(session.run(inputs![x]).unwrap()[0].as_slice(), [2.]);
}

fn run_scaled_swish(backend: impl Backend + 'static) {
    use crate::backend::{Activation, Map, Op};
    let graph = |outputs: &[&str]| {
        let mut conv = node("Conv", &["x", "weights"], &["linear"]);
        conv.attrs.push(Attr {
            name: "group".into(),
            i: 8,
            ..Default::default()
        });
        let mut sigmoid = node("HardSigmoid", &["shifted"], &["h"]);
        sigmoid.attrs.push(Attr {
            name: "alpha".into(),
            f: 1. / 6.,
            ..Default::default()
        });
        model(
            &[2, 8, 2, 7],
            vec![
                conv,
                node("HardSwish", &["linear"], &["first"]),
                node("Mul", &["a", "first"], &["scaled"]),
                node("Add", &["scaled", "b"], &["shifted"]),
                sigmoid,
                node("Mul", &["h", "shifted"], &["gate"]),
                node("Mul", &["gate", "c"], &["gain"]),
                node("Add", &["d", "gain"], &["out"]),
            ],
            vec![
                floats("weights", &[8, 1, 1, 1], &[1.; 8]),
                floats("a", &[], &[-1.3]),
                floats("b", &[1], &[0.25]),
                floats("c", &[1, 1, 1, 1], &[-0.4]),
                floats("d", &[], &[0.13]),
            ],
            outputs,
        )
    };
    for extra in [
        None,
        Some("scaled"),
        Some("shifted"),
        Some("h"),
        Some("gate"),
        Some("gain"),
    ] {
        let mut outputs = vec!["out"];
        outputs.extend(extra);
        let bytes = graph(&outputs);
        let (mut plan, _, _) = crate::import::load_batch(bytes.as_slice(), None, None).unwrap();
        crate::cpu::fuse_scales(&mut plan);
        assert!(
            plan.steps.iter().any(
                |s| matches!(s.op,Op::Conv(c) if matches!(c.activation, Activation::HardSwish))
            )
        );
        assert_eq!(
            plan.steps
                .iter()
                .any(|s| matches!(s.op, Op::Map(Map::AffineHardSwish(_)))),
            extra.is_none()
        );
    }
    let mut session = Session::builder()
        .with_backend(backend)
        .commit_from_memory(&graph(&["out"]))
        .unwrap();
    let swish = |v: f32| v * (v * (1. / 6.) + 0.5).clamp(0., 1.);
    for sign in [1., -1.] {
        let input = std::array::from_fn::<_, 224, _>(|i| sign * (i as f32 / 17. - 6.));
        let out = session
            .run(inputs![
                TensorRef::from_slice([2, 8, 2, 7], &input).unwrap()
            ])
            .unwrap();
        for (&y, x) in out[0].as_slice().iter().zip(input) {
            let expected = swish(swish(x) * -1.3 + 0.25) * -0.4 + 0.13;
            assert!((y - expected).abs() < 2e-6, "{y} != {expected}");
        }
    }
}

// Rounding 4097 * 4097 before adding -16785408 gives zero. Contracting
// across these two ONNX operations would produce one instead.
fn run_swish_cancellation(backend: impl Backend + 'static) {
    use crate::backend::{Activation, Op};
    let mut conv = node("Conv", &["x", "weights"], &["v"]);
    conv.attrs.extend([
        Attr {
            name: "group".into(),
            i: 16,
            ..Default::default()
        },
        Attr {
            name: "pads".into(),
            ints: vec![1; 4],
            ..Default::default()
        },
    ]);
    let mut sigmoid = node("HardSigmoid", &["v"], &["h"]);
    sigmoid.attrs.push(Attr {
        name: "alpha".into(),
        f: 1. / 6.,
        ..Default::default()
    });
    let bytes = model(
        &[1, 16, 64, 129],
        vec![
            conv,
            sigmoid,
            node("Mul", &["v", "h"], &["first"]),
            node("Mul", &["first", "a"], &["scaled"]),
            node("Add", &["scaled", "b"], &["shifted"]),
            node("HardSwish", &["shifted"], &["gate"]),
            node("Mul", &["gate", "c"], &["gain"]),
            node("Add", &["gain", "d"], &["out"]),
        ],
        vec![
            floats(
                "weights",
                &[16, 1, 3, 3],
                &[0., 0., 0., 0., 1., 0., 0., 0., 0.].repeat(16),
            ),
            floats("a", &[], &[4097.]),
            floats("b", &[], &[-16785408.]),
            floats("c", &[], &[1.]),
            floats("d", &[], &[0.]),
        ],
        &["first", "out"],
    );
    let (plan, _, _) = crate::import::load_batch(bytes.as_slice(), None, None).unwrap();
    assert!(
        plan.steps
            .iter()
            .any(|s| matches!(s.op, Op::Conv(c) if matches!(c.activation, Activation::HardSwish)))
    );
    let mut session = Session::builder()
        .with_backend(backend)
        .commit_from_memory(&bytes)
        .unwrap();
    let x = vec![4097.; 16 * 64 * 129];
    let outputs = session
        .run(inputs![
            TensorRef::from_slice([1, 16, 64, 129], &x).unwrap()
        ])
        .unwrap();
    assert!(outputs[0].as_slice().iter().all(|&v| v == 4097.));
    assert!(outputs[1].as_slice().iter().all(|&v| v == 0.));
}

fn run_image_activations(backend: impl Backend + 'static) {
    use crate::backend::{Map, Op};
    let mut sigmoid = node("HardSigmoid", &["v"], &["h"]);
    sigmoid.attrs.push(Attr {
        name: "alpha".into(),
        f: 1. / 6.,
        ..Default::default()
    });
    let graph = model(
        &[2, 2, 3, 8],
        vec![
            node("Conv", &["x", "w"], &["a"]),
            node("Sub", &["one", "a"], &["s"]),
            node("Div", &["s", "root"], &["d"]),
            node("Erf", &["d"], &["e"]),
            node("Add", &["e", "one"], &["sum"]),
            node("Mul", &["s", "sum"], &["z"]),
            node("Mul", &["z", "half"], &["v"]),
            sigmoid,
            node("Mul", &["h", "v"], &["gated"]),
            node("Conv", &["gated", "w"], &["out"]),
        ],
        vec![
            floats("w", &[2, 2, 1, 1], &[0., 1., 1., 0.]),
            floats("one", &[1], &[1.]),
            floats("half", &[], &[0.5]),
            floats("root", &[1, 1, 1, 1], &[std::f32::consts::SQRT_2]),
        ],
        &["out"],
    );
    let (plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
    assert_eq!(
        plan.steps
            .iter()
            .filter(|s| matches!(s.op, Op::Permute { .. }))
            .count(),
        2
    );
    assert!(
        plan.steps
            .iter()
            .any(|s| matches!(s.op, Op::Map(Map::ErfGelu)))
    );
    assert!(
        plan.steps
            .iter()
            .any(|s| matches!(s.op, Op::Map(Map::HardSwish)))
    );
    let mut session = Session::builder()
        .with_backend(backend)
        .commit_from_memory(&graph)
        .unwrap();
    let x = std::array::from_fn::<_, 96, _>(|i| i as f32 * 0.125 - 5.);
    let outputs = session
        .run(inputs![TensorRef::from_slice([2, 2, 3, 8], &x).unwrap()])
        .unwrap();
    for (&y, v) in outputs[0].as_slice().iter().zip(x) {
        let s = 1. - v;
        let z = s * (1. + libm::erff(s / std::f32::consts::SQRT_2)) * 0.5;
        let expected = z * (z / 6. + 0.5).clamp(0., 1.);
        assert!((y - expected).abs() < 1e-5, "{y} != {expected}");
    }
}

#[test]
fn image_activations_on_cpu() {
    run_image_activations(Cpu::default());
    run_scaled_swish(Cpu::default());
    run_swish_cancellation(Cpu::default());
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn image_activations_on_wgpu() {
    run_image_activations(crate::gpu::Wgpu);
    run_scaled_swish(crate::gpu::Wgpu);
    run_swish_cancellation(crate::gpu::Wgpu);
}

#[test]
fn hard_swish_requires_exact_parameters_and_private_gate() {
    for (alpha, beta, visible) in [
        (0.2, 0.5, false),
        (1. / 6., 0.4, false),
        (1. / 6., 0.5, true),
    ] {
        let mut gate = node("HardSigmoid", &["x"], &["h"]);
        for (name, f) in [("alpha", alpha), ("beta", beta)] {
            gate.attrs.push(Attr {
                name: name.into(),
                f,
                ..Default::default()
            });
        }
        let bytes = model(
            &[1, 35],
            vec![gate, node("Mul", &["x", "h"], &["y"])],
            vec![],
            if visible { &["y", "h"] } else { &["y"] },
        );
        let (plan, _, _) = crate::import::load_batch(bytes.as_slice(), None, None).unwrap();
        assert_eq!(plan.steps.len(), 2);
    }
}

#[test]
fn explicit_gelu_keeps_division_and_rounding_order() {
    let run = |show: bool, scale: f32| {
        let mut outputs = vec!["out"];
        if show {
            outputs.push("e");
        }
        let graph = model(
            &[2, 64],
            vec![
                node("Div", &["x", "root"], &["d"]),
                node("Erf", &["d"], &["e"]),
                node("Add", &["e", "one"], &["sum"]),
                node("Mul", &["x", "sum"], &["product"]),
                node("Mul", &["product", "scale"], &["out"]),
            ],
            vec![
                floats("root", &[], &[std::f32::consts::SQRT_2]),
                floats("one", &[], &[1.]),
                floats("scale", &[], &[scale]),
            ],
            &outputs,
        );
        let (plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
        assert_eq!(
            plan.steps
                .iter()
                .any(|s| matches!(s.op, crate::backend::Op::Map(crate::backend::Map::ErfGelu))),
            !show && scale == 0.5
        );
        let mut session = Session::builder().commit_from_memory(&graph).unwrap();
        let x: Vec<_> = (0..128).map(|i| (i as f32 - 64.) / 13.).collect();
        let out = session
            .run(inputs![TensorRef::from_slice([2, 64], &x).unwrap()])
            .unwrap();
        out[0].as_slice().to_vec()
    };
    assert_eq!(run(true, 0.5), run(false, 0.5));
    assert_ne!(run(false, 0.25), run(false, 0.5));
}

#[cfg(any(target_arch = "x86_64", feature = "wgpu"))]
#[test]
fn projection_post_ops_preserve_rounding_and_visible_outputs() {
    use crate::backend::{Op, post};
    let data: Vec<_> = (0..256).map(|i| (i as f32 - 125.) / 67.).collect();
    let weights: Vec<_> = (0..1024).map(|i| (i % 7) as f32 / 11. - 0.3).collect();
    let run = |tail: &[Node], bias_first: bool, observe: Option<&str>| {
        let inputs = if bias_first { ["b", "p"] } else { ["p", "b"] };
        let mut nodes = vec![
            node("MatMul", &["x", "w"], &["p"]),
            node("Add", &inputs, &["v"]),
        ];
        nodes.extend_from_slice(tail);
        let mut outputs = vec!["out"];
        outputs.extend(observe);
        let graph = model(
            &[1, 8, 32],
            nodes,
            vec![
                floats("w", &[32, 32], &weights),
                floats("b", &[32], &data[90..122]),
                floats("scale", &[32], &data[148..180]),
                floats("root", &[], &[std::f32::consts::SQRT_2]),
                floats("one", &[], &[1.]),
                floats("half", &[], &[0.5]),
            ],
            &outputs,
        );
        let (mut plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
        let mut wrong = plan.clone();
        if let Op::Binary { a, b, .. } = &mut wrong.steps[1].op {
            let strides = if bias_first { a } else { b };
            *strides.last_mut().unwrap() = 0;
        }
        post::fuse(&mut wrong);
        assert_eq!(wrong.steps.len(), plan.steps.len());
        post::fuse(&mut plan);
        assert_eq!(
            matches!(
                plan.steps[1].op,
                Op::BiasResidual { .. } | Op::BiasGelu { .. }
            ),
            observe.is_none()
        );
        let mut session = Session::builder().commit_from_memory(&graph).unwrap();
        let out = session
            .run(inputs![TensorRef::from_slice([1, 8, 32], &data).unwrap()])
            .unwrap();
        out[0]
            .as_slice()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    let scaled = [
        node("Mul", &["v", "scale"], &["s"]),
        node("Add", &["s", "x"], &["out"]),
    ];
    assert_eq!(run(&scaled, true, None), run(&scaled, true, Some("s")));
    for tail in [
        vec![node("Add", &["x", "v"], &["out"])],
        vec![node("Gelu", &["v"], &["out"])],
        vec![
            node("Div", &["v", "root"], &["d"]),
            node("Erf", &["d"], &["e"]),
            node("Add", &["e", "one"], &["sum"]),
            node("Mul", &["v", "sum"], &["product"]),
            node("Mul", &["product", "half"], &["out"]),
        ],
    ] {
        assert_eq!(run(&tail, false, None), run(&tail, false, Some("v")));
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn attention_preserves_head_order_and_visible_probabilities() {
    use crate::backend::Op;
    let transpose = |input: &str, output: &str| {
        let mut n = node("Transpose", &[input], &[output]);
        n.attrs.push(Attr {
            name: "perm".into(),
            ints: vec![0, 2, 1],
            ..Default::default()
        });
        n
    };
    let run = |show: bool| {
        let mut names = vec!["out"];
        if show {
            names.push("scores");
        }
        let graph = model(
            &[4, 32, 64],
            vec![
                transpose("x", "queries"),
                node("MatMul", &["queries", "x"], &["dots"]),
                node("Mul", &["dots", "factor"], &["scaled"]),
                node("Softmax", &["scaled"], &["scores"]).with_int("axis", -1),
                transpose("scores", "weights"),
                node("MatMul", &["x", "weights"], &["out"]),
            ],
            vec![floats("factor", &[], &[0.125])],
            &names,
        );
        let (mut plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
        // A transpose moving heads must not be interpreted as a matrix transpose.
        let mut reordered = plan.clone();
        let perm = reordered
            .steps
            .iter_mut()
            .rev()
            .find(|s| matches!(s.op, Op::Permute { .. }))
            .unwrap();
        if let Op::Permute { shape, strides } = &mut perm.op {
            *shape = vec![2, 2, 64, 64];
            *strides = vec![4096, 8192, 1, 64];
        }
        crate::backend::attention::fuse_transposed(&mut reordered);
        assert!(
            reordered
                .steps
                .iter()
                .all(|s| !matches!(s.op, Op::Attention32 { .. }))
        );
        crate::backend::attention::fuse_transposed(&mut plan);
        assert_eq!(
            plan.steps
                .iter()
                .any(|s| matches!(s.op, Op::Attention32 { .. })),
            !show
        );
        let mut session = Session::builder().commit_from_memory(&graph).unwrap();
        let data: Vec<_> = (0..4 * 32 * 64)
            .map(|i| (i % 37) as f32 * 0.125 - 2.)
            .collect();
        let out = session
            .run(inputs![TensorRef::from_slice([4, 32, 64], &data).unwrap()])
            .unwrap();
        out[0].as_slice().to_vec()
    };
    assert_eq!(run(false), run(true));
}

fn run_model_ops<B: Backend + 'static>(backend: impl Fn() -> B) {
    let mut custom = node("HardSigmoid", &["x"], &["custom"]);
    for (name, f) in [("alpha", -0.25), ("beta", 0.25)] {
        custom.attrs.push(Attr {
            name: name.into(),
            f,
            ..Default::default()
        });
    }
    let graph = model(
        &[1, 7],
        vec![
            node("HardSigmoid", &["x"], &["default"]),
            custom,
            node("HardSwish", &["x"], &["swish"]),
        ],
        vec![],
        &["default", "custom", "swish"],
    );
    let mut session = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let x = [-6., -3., -1.5, 0., 1.5, 3., 6.];
    let actual = session
        .run(inputs![TensorRef::from_slice([1, 7], &x).unwrap()])
        .unwrap();
    for (i, expected) in [
        [0., 0., 0.2, 0.5, 0.8, 1., 1.],
        [1., 1., 0.625, 0.25, 0., 0., 0.],
        [0., 0., -0.375, 0., 1.125, 3., 6.],
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(actual[i].shape(), [1, 7]);
        for (&a, e) in actual[i].as_slice().iter().zip(expected) {
            assert!((a - e).abs() < 1e-6);
        }
    }

    let linear = |args: &[&str], out: &str, transform: &str| {
        let mut op = node("Resize", args, &[out]);
        for (name, value) in [
            ("mode", "linear"),
            ("coordinate_transformation_mode", transform),
        ] {
            op.attrs.push(Attr {
                name: name.into(),
                s: value.as_bytes().to_vec(),
                ..Default::default()
            });
        }
        op
    };
    let graph = model(
        &[2, 2, 2, 2],
        vec![
            linear(&["x", "", "scales"], "half", "half_pixel"),
            linear(&["x", "", "", "sizes"], "corners", "align_corners"),
            linear(&["x", "", "", "one"], "point", "align_corners"),
        ],
        vec![
            floats("scales", &[4], &[1., 1., 2., 2.]),
            integers("sizes", &[2, 2, 3, 3]),
            integers("one", &[2, 2, 1, 1]),
        ],
        &["half", "corners", "point"],
    );
    let mut session = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    // Different offsets for every batch and channel. The single-pixel
    // case must select the first corner without dividing by zero.
    let x = std::array::from_fn::<_, 16, _>(|i| (4 * i) as f32);
    let result = session
        .run(inputs![TensorRef::from_slice([2, 2, 2, 2], &x).unwrap()])
        .unwrap();
    for (name, coords) in [
        ("half", &[0., 1., 3., 4.][..]),
        ("corners", &[0., 2., 4.]),
        ("point", &[0.]),
    ] {
        let w = coords.len();
        assert_eq!(result[name].shape(), [2, 2, w, w]);
        for (i, &value) in result[name].as_slice().iter().enumerate() {
            let base = (i / (w * w) * 16) as f32;
            assert_eq!(value, base + 2. * coords[i / w % w] + coords[i % w]);
        }
    }

    // At these widths a round trip through i * width / width can
    // shift a pixel even when the transform only scales the height.
    for (width, mode) in [(4098, "half_pixel"), (4100, "align_corners")] {
        let graph = model(
            &[1, 1, 1, width],
            vec![linear(&["x", "", "scales"], "out", mode)],
            vec![floats("scales", &[4], &[1., 1., 2., 1.])],
            &["out"],
        );
        let mut session = Session::builder()
            .with_backend(backend())
            .commit_from_memory(&graph)
            .unwrap();
        let data: Vec<f32> = (0..width).map(|i| (i % 2) as f32).collect();
        let result = session
            .run(inputs![
                TensorRef::from_slice([1, 1, 1, width as usize], &data).unwrap()
            ])
            .unwrap();
        assert_eq!(result[0].as_slice(), data.repeat(2));
    }

    let graph = model(
        &[1, 1, 1, 1],
        vec![
            linear(&["constant", "", "", "sizes"], "bias", "half_pixel"),
            node("Add", &["x", "bias"], &["out"]),
        ],
        vec![
            floats("constant", &[2, 1, 1, 1], &[2., 3.]),
            integers("sizes", &[1, 1, 1, 1]),
        ],
        &["out"],
    );
    assert!(crate::import::load_batch(graph.as_slice(), None, Some(2)).is_err());

    let mut norm = node(
        "BatchNormalization",
        &["x", "scale", "bias", "mean", "var"],
        &["out"],
    );
    norm.attrs.push(Attr {
        name: "epsilon".into(),
        f: 0.,
        ..Default::default()
    });
    let graph = model(
        &[2, 2],
        vec![norm],
        vec![
            floats("scale", &[2], &[2., 3.]),
            floats("bias", &[2], &[0., 1.]),
            floats("mean", &[2], &[1., -1.]),
            floats("var", &[2], &[4., 9.]),
        ],
        &["out"],
    );
    let mut s = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let result = s
        .run(inputs![
            TensorRef::from_slice([2, 2], &[2., 3., 6., 7.]).unwrap()
        ])
        .unwrap();
    assert_eq!(result[0].shape(), [2, 2]);
    assert_eq!(result[0].as_slice(), [1., 5., 5., 9.]);

    // The odd trailing row and column distinguish SAME_UPPER from
    // SAME_LOWER. Zero fill must never win a maximum over negative data.
    let window = |name: &str, op: &str, mode: &str| {
        let mut n = if op == "Conv" {
            node(op, &["x", "w"], &[name])
        } else {
            node(op, &["x"], &[name])
        };
        for attr in ["strides", "kernel_shape"] {
            n.attrs.push(Attr {
                name: attr.into(),
                ints: vec![2, 2],
                ..Default::default()
            });
        }
        if mode.is_empty() {
            return n.with_int("ceil_mode", 1);
        }
        n.attrs.push(Attr {
            name: "auto_pad".into(),
            s: mode.as_bytes().to_vec(),
            ..Default::default()
        });
        n
    };
    let graph = model(
        &[1, 1, 3, 3],
        vec![
            window("tail", "MaxPool", ""),
            window("upper", "MaxPool", "SAME_UPPER"),
            window("lower", "MaxPool", "SAME_LOWER"),
            window("conv", "Conv", "SAME_LOWER"),
        ],
        vec![floats("w", &[1, 1, 2, 2], &[1.; 4])],
        &["tail", "upper", "lower", "conv"],
    );
    let mut s = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let x = [-1., -2., -3., -4., -5., -6., -7., -8., -9.];
    let result = s
        .run(inputs![TensorRef::from_slice([1, 1, 3, 3], &x).unwrap()])
        .unwrap();
    for (name, expected) in [
        ("tail", [-1., -3., -7., -9.]),
        ("upper", [-1., -3., -7., -9.]),
        ("lower", [-1., -2., -4., -5.]),
        ("conv", [-1., -5., -11., -28.]),
    ] {
        assert_eq!(result[name].shape(), [1, 1, 2, 2]);
        assert_eq!(result[name].as_slice(), expected);
    }

    // Each signal has its own zero tail. The implicit and explicit forms
    // must agree after folding. The STFTs exercise both optional arguments.
    let graph = model(
        &[2, 3, 1],
        vec![
            node("DFT", &["x", "four"], &["implicit"]).with_int("onesided", 1),
            node("Pad", &["x", "pad"], &["padded"]),
            node("DFT", &["padded"], &["explicit"]).with_int("onesided", 1),
            node("STFT", &["x", "one", "", "two"], &["rect"]),
            node("STFT", &["x", "one", "window"], &["weighted"]),
        ],
        vec![
            integers("four", &[4]),
            integers("pad", &[0, 0, 0, 0, 1, 0]),
            integers("two", &[2]),
            integers("one", &[1]),
            floats("window", &[2], &[1., 0.5]),
        ],
        &["implicit", "explicit", "rect", "weighted"],
    );
    let (plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
    assert_eq!(plan.steps.len(), 4);
    let mut session = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let x = [1., 2., 3., 4., 5., 6.];
    let actual = session
        .run(inputs![TensorRef::from_slice([2, 3, 1], &x).unwrap()])
        .unwrap();
    let expected = [6., 0., -2., -2., 2., 0., 15., 0., -2., -5., 5., 0.];
    for i in [0, 1] {
        assert_eq!(actual[i].shape(), [2, 3, 2]);
        for (&a, e) in actual[i].as_slice().iter().zip(expected) {
            assert!((a - e).abs() < 2e-6);
        }
    }
    assert_eq!(actual[2].shape(), [2, 2, 2, 2]);
    assert_eq!(
        actual[2].as_slice(),
        [
            3., 0., -1., 0., 5., 0., -1., 0., 9., 0., -1., 0., 11., 0., -1., 0.
        ]
    );
    assert_eq!(
        actual[3].as_slice(),
        [
            2., 0., 0., 0., 3.5, 0., 0.5, 0., 6.5, 0., 1.5, 0., 8., 0., 2., 0.
        ]
    );

    // Audio classification. Each group has a different peak, and
    // the last weight panel contains only four valid output columns.
    let weights: Vec<_> = (0..128 * 68).map(|i| (i % 5) as f32 - 2.).collect();
    let graph = model(
        &[2, 64, 128],
        vec![
            node("MatMul", &["x", "w"], &["all"]),
            node("ReduceMax", &["all", "axis"], &["out"]).with_int("keepdims", 0),
        ],
        vec![floats("w", &[128, 68], &weights), integers("axis", &[1])],
        &["out"],
    );
    let (plan, _, _) = crate::import::load(&graph, None).unwrap();
    assert!(matches!(
        plan.steps[0].op,
        crate::backend::Op::MaxProjection { .. }
    ));
    let mut session = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let mut values = vec![0.; 2 * 64 * 128];
    for (i, row) in values.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        row[0] = i as f32 - 75.;
    }
    let out = session
        .run(inputs![
            TensorRef::from_slice([2, 64, 128], &values).unwrap()
        ])
        .unwrap();
    for (i, &v) in out[0].as_slice().iter().enumerate() {
        let low = (i / 68 * 64) as f32 - 75.;
        let w = weights[i % 68];
        assert_eq!(v, (low * w).max((low + 63.) * w));
    }

    // A non-power-of-two width and equal scores across the cutoff exercise
    // parallel rank selection. Each batch has a different winning order.
    let graph = model(
        &[2, 173],
        vec![node("TopK", &["x", "k"], &["scores", "indices"])],
        vec![integers("k", &[37])],
        &["scores", "indices"],
    );
    let mut session = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let scores =
        ndarray::Array2::from_shape_fn((2, 173), |(b, j)| ((j * 7 + b * 3) % 11) as f32 - 6.);
    let outputs = session
        .run(inputs![TensorRef::from_array_view(scores.view()).unwrap()])
        .unwrap();
    for (b, row) in scores.outer_iter().enumerate() {
        let mut order: Vec<_> = (0..row.len()).collect();
        order.sort_by(|&i, &j| row[j].total_cmp(&row[i]));
        for (r, &idx) in order[..37].iter().enumerate() {
            assert_eq!(outputs[0].as_slice()[37 * b + r], row[idx]);
            assert_eq!(outputs[1].as_slice()[37 * b + r], idx as f32);
        }
    }

    // Each lane has exactly 64 or 65 candidates, with ties across
    // lanes and a winning run concentrated in the same lane.
    let width = 16_385;
    let graph = model(
        &[2, width],
        vec![node("TopK", &["x", "k"], &["top", "indices"])],
        vec![integers("k", &[64])],
        &["indices"],
    );
    let mut session = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let mut values = vec![0.; width as usize * 2];
    for i in 1..=64 {
        values[i * 256] = i as f32;
    }
    let out = session
        .run(inputs![
            TensorRef::from_slice([2, width as usize], &values).unwrap()
        ])
        .unwrap();
    for i in 0..64 {
        assert_eq!(out[0].as_slice()[i], ((64 - i) * 256) as f32);
        assert_eq!(out[0].as_slice()[i + 64], i as f32);
    }

    for width in [6, 64] {
        let graph = model(
            &[1, width],
            vec![node("TopK", &["x", "k"], &["top", "indices"])],
            vec![integers("k", &[width / 2])],
            &["indices"],
        );
        let mut session = Session::builder()
            .with_backend(backend())
            .commit_from_memory(&graph)
            .unwrap();
        let mut values = vec![f32::NEG_INFINITY; width as usize];
        values[0] = f32::NAN;
        values[1] = 0.;
        values[width as usize - 1] = f32::NAN;
        let result = session
            .run(inputs![
                TensorRef::from_slice([1, width as usize], &values).unwrap()
            ])
            .unwrap();
        assert_eq!(&result[0].as_slice()[..3], &[1., 0., 2.]);
    }

    let graph = model(
        &[-1, 4],
        vec![
            node("Shape", &["x"], &["dims"]),
            node("Gather", &["dims", "zero"], &["batch"]),
            node("Concat", &["batch", "cols"], &["s"]),
            node("Reshape", &["x", "s"], &["r"]),
            node("TopK", &["r", "k"], &["top", "indices"]),
            node("GatherElements", &["r", "indices"], &["selected"]).with_int("axis", 1),
        ],
        vec![
            integers("zero", &[0]),
            integers("cols", &[4]),
            integers("k", &[2]),
        ],
        &["top", "indices", "selected"],
    );
    let mut s = Session::builder()
        .with_backend(backend())
        .with_batch_size(2)
        .commit_from_memory(&graph)
        .unwrap();
    let x = array![[1., 5., 4., 5.], [-1., 0., 3., 1.]];
    let out = s
        .run(inputs![TensorRef::from_array_view(x.view()).unwrap()])
        .unwrap();
    assert_eq!(out[0].as_slice(), [5., 5., 3., 1.]);
    assert_eq!(out[1].as_slice(), [1., 3., 2., 3.]);
    assert_eq!(out[2].as_slice(), out[0].as_slice());

    let graph = model(
        &[2, 8, 1],
        vec![node("DFT", &["x", "n"], &["out"]).with_int("onesided", 1)],
        vec![integers("n", &[8])],
        &["out"],
    );
    let mut s = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let x = ndarray::Array3::from_shape_fn(
        (2, 8, 1),
        |(b, i, _)| if b == 0 || i == 0 { 1. } else { 0. },
    );
    let out = s
        .run(inputs![TensorRef::from_array_view(x.view()).unwrap()])
        .unwrap();
    assert_eq!(out[0].shape(), [2, 5, 2]);
    for (i, &v) in out[0].as_slice().iter().enumerate() {
        let expected = if i == 0 {
            8.
        } else if i >= 10 && i % 2 == 0 {
            1.
        } else {
            0.
        };
        assert!((v - expected).abs() < 1e-5);
    }

    let graph = model(
        &[2, 201],
        vec![
            node("LayerNormalization", &["x", "w", "b"], &["centered"]),
            node("Softmax", &["centered"], &["p"]),
        ],
        vec![
            floats("w", &[201], &[1.; 201]),
            floats("b", &[201], &[0.; 201]),
        ],
        &["p"],
    );
    let mut s = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let x = ndarray::Array2::from_shape_fn((2, 201), |(i, j)| if i == 0 { 1. } else { j as f32 });
    let out = s
        .run(inputs![TensorRef::from_array_view(x.view()).unwrap()])
        .unwrap();
    let values = out[0].as_slice();
    assert!(values[..201].iter().all(|v| (*v - 1. / 201.).abs() < 1e-6));
    assert!(values[201..].windows(2).all(|p| p[1] > p[0]));
    assert!((values[201..].iter().sum::<f32>() - 1.).abs() < 1e-5);

    // Padded identity filter bank and decomposed SiLU.
    let mut conv = node("Conv", &["x", "eye"], &["framed"]);
    conv.attrs.push(Attr {
        name: "pads".into(),
        ints: vec![1, 0, 1, 0],
        ..Default::default()
    });
    let mut trans = node("Transpose", &["framed"], &["v"]);
    trans.attrs.push(Attr {
        name: "perm".into(),
        ints: vec![0, 2, 3, 1],
        ..Default::default()
    });
    let graph = model(
        &[2, 1, 4, 1],
        vec![
            conv,
            trans,
            node("Neg", &["v"], &["neg"]),
            node("Exp", &["neg"], &["e"]),
            node("Add", &["one", "e"], &["den"]),
            node("Div", &["one", "den"], &["gate"]),
            node("Mul", &["v", "gate"], &["out"]),
        ],
        vec![
            floats("eye", &[3, 1, 3, 1], &[1., 0., 0., 0., 1., 0., 0., 0., 1.]),
            floats("one", &[], &[1.]),
        ],
        &["out"],
    );
    let mut s = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let samples = [-1., 2., 3., -4., 5., -6., 7., 8.];
    let y = s
        .run(inputs![
            TensorRef::from_slice([2, 1, 4, 1], &samples).unwrap()
        ])
        .unwrap();
    assert_eq!(y[0].shape(), [2, 4, 1, 3]);
    for (i, &v) in y[0].as_slice().iter().enumerate() {
        let j = i / 3 % 4 + i % 3;
        let x = if (1..=4).contains(&j) {
            samples[i / 12 * 4 + j - 1]
        } else {
            0.
        };
        assert!((v - x / (1. + (-x).exp())).abs() < 1e-5);
    }

    for (m, k, n, shared) in [
        (5, 3, 35, true),
        (5, 3, 64, true),
        (33, 64, 35, false),
        (35, 39, 37, false),
        (35, 33, 64, false),
        (193, 384, 384, true),
        (37, 128, 64, true),
        (32, 128, 4100, true),
        (201, 144, 128, true),
        (129, 128, 128, false),
    ] {
        let mut shape = vec![k as i64, n as i64];
        if !shared {
            shape.insert(0, 2);
        }
        let w: Vec<_> = (0..shape.iter().product::<i64>())
            .map(|i| (i % 7) as f32 / 8.)
            .collect();
        let graph = model(
            &[2, m as i64, k as i64],
            vec![node("MatMul", &["x", "w"], &["out"])],
            vec![floats("w", &shape, &w)],
            &["out"],
        );
        let mut s = Session::builder()
            .with_backend(backend())
            .commit_from_memory(&graph)
            .unwrap();
        let x = ndarray::Array3::from_shape_fn((2, m, k), |(b, i, j)| {
            ((b * m * k + i * k + j) % 17) as f32
        });
        let out = s
            .run(inputs![TensorRef::from_array_view(x.view()).unwrap()])
            .unwrap();
        for (i, &v) in out[0].as_slice().iter().enumerate() {
            let base = if shared { 0 } else { i / (m * n) * k * n };
            let expected = (0..k)
                .map(|j| ((i / n * k + j) % 17) as f32 * w[base + j * n + i % n])
                .sum::<f32>();
            assert_eq!(v, expected);
        }
    }

    let graph = model(
        &[2, 32, 96, 115],
        vec![node("Conv", &["x", "w"], &["out"])],
        vec![floats("w", &[24, 32, 1, 1], &[0.5; 24 * 32])],
        &["out"],
    );
    let mut s = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let x = Array4::from_shape_fn((2, 32, 96, 115), |(b, _, r, c)| {
        (1 + b * 96 * 115 + r * 115 + c) as f32
    });
    let out = s
        .run(inputs![TensorRef::from_array_view(x.view()).unwrap()])
        .unwrap();
    for (i, &v) in out[0].as_slice().iter().enumerate() {
        assert_eq!(
            v,
            16. * (1 + i / (24 * 96 * 115) * 96 * 115 + i % (96 * 115)) as f32
        );
    }
}
impl Node {
    fn with_int(mut self, key: &str, i: i64) -> Self {
        self.attrs.push(Attr {
            name: key.into(),
            i,
            ..Default::default()
        });
        self
    }
}
#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn pooled_channel_projection_on_wgpu() {
    // Uneven output tiles, different samples, with and without fused SiLU.
    let (b, k, n) = (3usize, 288usize, 44usize);
    let weights: Vec<_> = (0..n * k)
        .map(|i| ((i * 3 + i / 17) % 19) as f32 / 64. - 0.125)
        .collect();
    let bias: Vec<_> = (0..n).map(|i| (i % 7) as f32 / 16. - 0.25).collect();
    let input: Vec<_> = (0..b * k)
        .map(|i| ((i * 7 + i / 5) % 23) as f32 / 32. - 0.25)
        .collect();
    let graph = model(
        &[b as i64, k as i64, 1, 1],
        vec![
            node("Conv", &["x", "w", "b"], &["linear"]),
            node("Conv", &["x", "w", "b"], &["h"]),
            node("Sigmoid", &["h"], &["gate"]),
            node("Mul", &["h", "gate"], &["silu"]),
        ],
        vec![
            floats("w", &[n as i64, k as i64, 1, 1], &weights),
            floats("b", &[n as i64], &bias),
        ],
        &["linear", "silu"],
    );
    let mut session = Session::builder()
        .with_backend(crate::gpu::Wgpu)
        .commit_from_memory(&graph)
        .unwrap();
    let out = session
        .run(inputs![
            TensorRef::from_slice([b, k, 1, 1], &input).unwrap()
        ])
        .unwrap();
    for i in 0..b * n {
        let c = i % n;
        let expected = (0..k).fold(bias[c], |acc, j| {
            input[i / n * k + j].mul_add(weights[c * k + j], acc)
        });
        assert_eq!(out[0].as_slice()[i], expected);
        let activated = expected / (1. + (-expected).exp());
        assert!((out[1].as_slice()[i] - activated).abs() < 1e-5);
    }
}

#[test]
fn model_ops_on_cpu() {
    run_model_ops(Cpu::default);
}
#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn model_ops_on_wgpu() {
    run_model_ops(|| crate::gpu::Wgpu);
}
#[test]
fn independent_windows_keep_channels_and_indices_local() {
    let transpose = |input, output, axes: &[i64]| {
        let mut n = node("Transpose", &[input], &[output]);
        n.attrs.push(Attr {
            name: "perm".into(),
            ints: axes.to_vec(),
            ..Default::default()
        });
        n
    };
    // The exported inverse window partition fixes N=1 and infers C. For
    // N>1 the last Add is invalid. The single-sample model is unambiguous.
    let bytes = model(
        &[-1, 4, 4, 2],
        vec![
            node("Reshape", &["x", "windows"], &["w"]),
            node("MatMul", &["w", "weights"], &["projected"]),
            node("Add", &["bias", "projected"], &["q"]),
            transpose("q", "t", &[3, 0, 1, 2]),
            node("Gather", &["t", "zero"], &["a"]),
            node("Gather", &["t", "one"], &["b"]),
            node("Concat", &["a", "b"], &["parts"]).with_int("axis", 0),
            transpose("parts", "back", &[1, 2, 3, 0]),
            node("MatMul", &["back", "w"], &["product"]),
            node("Reshape", &["product", "blocks"], &["grid"]),
            transpose("grid", "pixels", &[0, 1, 3, 2, 4, 5]),
            node("Reshape", &["pixels", "image"], &["restored"]),
            node("Add", &["restored", "x"], &["out"]),
        ],
        vec![
            integers("windows", &[-1, 2, 2, 2]),
            integers("blocks", &[1, 2, 2, 2, 2, -1]),
            integers("image", &[1, 4, 4, -1]),
            integers("zero", &[0]),
            integers("one", &[1]),
            floats("weights", &[2, 2], &[1., -2., 3., 1.]),
            floats("bias", &[2], &[3., -1.]),
        ],
        &["out"],
    );
    assert!(
        Session::builder()
            .with_input_shape([2, 4, 4, 2])
            .commit_from_memory(&bytes)
            .is_err()
    );
    let mut single = Session::builder()
        .with_batch_size(1)
        .commit_from_memory(&bytes)
        .unwrap();
    for batch in [2, 3] {
        let mut joint = Session::builder()
            .with_batch_size(batch)
            .commit_from_memory(&bytes)
            .unwrap();
        assert_eq!(joint.execution_batch_size(), batch);
        let mut data = (0..batch * 32).map(|i| i as f32 - 40.).collect::<Vec<_>>();
        for _ in 0..2 {
            let result = joint
                .run(inputs![
                    TensorRef::from_slice([batch, 4, 4, 2], &data).unwrap()
                ])
                .unwrap();
            assert_eq!(result[0].shape(), [batch, 4, 4, 2]);
            for (sample, out) in data
                .as_chunks::<32>()
                .0
                .iter()
                .zip(result[0].as_slice().as_chunks::<32>().0)
            {
                let expected = single
                    .run(inputs![
                        TensorRef::from_slice([1, 4, 4, 2], sample).unwrap()
                    ])
                    .unwrap();
                assert_eq!(out, expected[0].as_slice());
            }
            data.reverse();
        }
    }
}

#[test]
fn independent_batch_pads_each_flattened_sample() {
    let bytes = model(
        &[-1, 3],
        vec![
            node("Reshape", &["x", "flat"], &["r"]),
            node("Pad", &["r", "pads"], &["out"]),
        ],
        vec![integers("flat", &[1, -1]), integers("pads", &[0, 1, 0, 1])],
        &["out"],
    );
    let ordinary = Session::builder()
        .with_input_shape([2, 3])
        .commit_from_memory(&bytes)
        .unwrap();
    assert_eq!(ordinary.outputs()[0].shape(), [1, 8]);
    let mut session = Session::builder()
        .with_batch_size(2)
        .commit_from_memory(&bytes)
        .unwrap();
    assert_eq!(session.execution_batch_size(), 2);
    let data = [1., 2., 3., 4., 5., 6.];
    let output = session
        .run(inputs![TensorRef::from_slice([2, 3], &data).unwrap()])
        .unwrap();
    assert_eq!(output[0].shape(), [2, 5]);
    assert_eq!(
        output[0].as_slice(),
        [0., 1., 2., 3., 0., 0., 4., 5., 6., 0.]
    );
}

#[test]
fn inverse_transposes_across_a_reshape_keep_visible_intermediates() {
    let transpose = |src: &str, dst: &str, axes: &[i64]| {
        let mut op = node("Transpose", &[src], &[dst]);
        op.attrs.push(Attr {
            name: "perm".into(),
            ints: axes.to_vec(),
            ..Default::default()
        });
        op
    };
    let x = Array4::from_shape_fn((2, 3, 2, 5), |(b, h, w, c)| {
        (b * 30 + h * 10 + w * 5 + c) as f32
    });
    let flat: Vec<_> = x
        .view()
        .permuted_axes([0, 3, 1, 2])
        .iter()
        .copied()
        .collect();
    for (shape, cancels) in [([2, 5, 6], true), ([2, 6, 5], false)] {
        for visible in [false, true] {
            let outputs = if visible {
                &["out", "flat"][..]
            } else {
                &["out"][..]
            };
            let graph = model(
                &[2, 3, 2, 5],
                vec![
                    transpose("x", "planes", &[0, 3, 1, 2]),
                    node("Reshape", &["planes", "shape"], &["flat"]),
                    transpose("flat", "out", &[0, 2, 1]),
                ],
                vec![integers("shape", &shape)],
                outputs,
            );
            // Compare logical slots before the arena reuses the input buffer.
            let (plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
            assert_eq!(plan.outputs[0] == plan.input, cancels);
            assert_eq!(
                plan.steps.len(),
                if cancels { usize::from(visible) } else { 2 }
            );
            let mut session = Session::builder().commit_from_memory(&graph).unwrap();
            let out = session
                .run(inputs!["x"=>TensorRef::from_array_view(x.view()).unwrap()])
                .unwrap();
            let [b, a, c] = shape.map(|n| n as usize);
            let expected: Vec<_> = ndarray::ArrayView3::from_shape((b, a, c), &flat)
                .unwrap()
                .permuted_axes([0, 2, 1])
                .iter()
                .copied()
                .collect();
            assert_eq!(out[0].as_slice(), expected);
            if visible {
                assert_eq!(out[1].as_slice(), flat);
            }
        }
    }
}

#[test]
fn specialization_keeps_samples_independent() {
    let mut transpose = node("Transpose", &["x"], &["t"]);
    transpose.attrs.push(Attr {
        name: "perm".into(),
        ints: vec![1, 0],
        ..Default::default()
    });
    let x = array![[1., 2.], [3., 4.]];
    for (nodes, expected) in [
        (
            vec![transpose, node("Reshape", &["t", "s"], &["out"])],
            [1., 2., 3., 4.],
        ),
        (
            vec![
                node("Gather", &["x", "zero"], &["g"]),
                node("Add", &["x", "g"], &["out"]),
            ],
            [2., 4., 6., 8.],
        ),
        (
            vec![node(
                "Slice",
                &["x", "negative", "end", "zero", "negative"],
                &["out"],
            )],
            [1., 2., 3., 4.],
        ),
        (
            vec![
                node("Unsqueeze", &["x", "zero"], &["stack"]),
                node("Softmax", &["stack"], &["prob"]).with_int("axis", 1),
                node("Squeeze", &["prob", "zero"], &["out"]),
            ],
            [1.; 4],
        ),
        (
            vec![
                node("Flatten", &["x"], &["flat"]).with_int("axis", 0),
                node("Softmax", &["flat"], &["p"]).with_int("axis", 1),
                node("Reshape", &["p", "s"], &["out"]),
            ],
            [0.26894143, 0.7310586, 0.26894143, 0.7310586],
        ),
        (
            vec![
                node("Unsqueeze", &["x", "zero"], &["stack"]),
                node("Neg", &["stack"], &["neg"]),
                node("Exp", &["neg"], &["e"]),
                node("Add", &["one", "e"], &["den"]),
                node("Div", &["one", "den"], &["sig"]),
                node("Softmax", &["sig"], &["prob"]).with_int("axis", 1),
                node("Squeeze", &["prob", "zero"], &["out"]),
            ],
            [1.; 4],
        ),
        (
            vec![node("Softmax", &["x"], &["out"]).with_int("axis", 0)],
            [1.; 4],
        ),
    ] {
        let graph = model(
            &[1, 2],
            nodes,
            vec![
                integers("s", &[1, 2]),
                integers("zero", &[0]),
                integers("negative", &[-1]),
                integers("end", &[-9999]),
                floats("one", &[], &[1.]),
            ],
            &["out"],
        );
        let mut s = Session::builder()
            .with_batch_size(2)
            .commit_from_memory(&graph)
            .unwrap();
        let out = s
            .run(inputs![TensorRef::from_array_view(x.view()).unwrap()])
            .unwrap();
        for (&value, reference) in out[0].as_slice().iter().zip(expected) {
            assert!((value - reference).abs() < 1e-6);
        }
    }
}

#[test]
fn transposed_weights_keep_logical_order() {
    let mut perm = node("Transpose", &["ohwi"], &["w"]);
    perm.attrs.push(Attr {
        name: "perm".into(),
        ints: vec![0, 3, 1, 2],
        ..Default::default()
    });
    let graph = model(
        &[1, 2, 1, 2],
        vec![perm, node("Conv", &["x", "w"], &["out"])],
        vec![floats("ohwi", &[1, 1, 2, 2], &[1., 2., 3., 4.])],
        &["out"],
    );
    let mut s = Session::builder().commit_from_memory(&graph).unwrap();
    let x = [1., 10., 100., 1000.];
    let out = s
        .run(inputs![TensorRef::from_slice([1, 2, 1, 2], &x).unwrap()])
        .unwrap();
    assert_eq!(out[0].as_slice(), [4231.]);
}

#[test]
fn shared_convolution_weights_are_packed_once() {
    use crate::backend::Op;
    let weights: Vec<_> = (0..128).map(|i| i as f32).collect();
    let graph = model(
        &[1, 2, 1, 1],
        vec![
            node("Conv", &["x", "w"], &["a"]),
            node("Conv", &["x", "w"], &["b"]),
        ],
        vec![floats("w", &[64, 2, 1, 1], &weights)],
        &["a", "b"],
    );
    let (mut plan, _, _) = crate::import::load(&graph, None).unwrap();
    let mut steps = plan
        .steps
        .iter_mut()
        .filter(|s| matches!(s.op, Op::Conv(_)));
    let shared = steps.next().unwrap().src[1];
    steps.next().unwrap().src[1] = shared;
    let mut runner = Cpu::default().compile_owned(plan).unwrap();
    let mut results = std::array::from_fn::<_, 2, _>(|_| crate::value::Tensor {
        typed: Default::default(),
        shape: vec![1, 64, 1, 1],
        data: vec![0.; 64],
    });
    runner.run(&[1., 2.], &mut results).unwrap();
    for output in results {
        for (i, &v) in output.as_slice().iter().enumerate() {
            assert_eq!(v, (6 * i + 2) as f32);
        }
    }
}

fn check_resized_sum<B: Backend + 'static>(backend: impl Fn() -> B) {
    for channels in [3, 4] {
        let mut resize = node("Resize", &["x", "", "scales"], &["big"]);
        for (name, value) in [
            ("coordinate_transformation_mode", "asymmetric"),
            ("nearest_mode", "floor"),
        ] {
            resize.attrs.push(Attr {
                name: name.into(),
                s: value.as_bytes().into(),
                ..Default::default()
            });
        }
        let graph = model(
            &[1, channels, 2, 3],
            vec![
                resize,
                node("Unsqueeze", &["big", "axis"], &["first"]),
                node("Neg", &["big"], &["negative"]),
                node("Unsqueeze", &["negative", "axis"], &["second"]),
                node("Concat", &["first", "first", "second", "first"], &["stack"])
                    .with_int("axis", 0),
                node("ReduceSum", &["stack", "axis"], &["out"]).with_int("keepdims", 0),
            ],
            vec![
                integers("axis", &[0]),
                floats("scales", &[4], &[1., 1., 2., 3.]),
            ],
            &["out", "negative"],
        );
        let (plan, _, _) = crate::import::load_batch(graph.as_slice(), None, Some(2)).unwrap();
        assert_eq!(
            plan.steps
                .iter()
                .filter(|s| matches!(s.op, crate::backend::Op::ResizeSum { .. }))
                .count(),
            2
        );
        let mut session = Session::builder()
            .with_backend(backend())
            .with_batch_size(2)
            .commit_from_memory(&graph)
            .unwrap();
        let c = channels as usize;
        let x: Vec<f32> = (0..12 * c).map(|i| i as f32 - 5.).collect();
        let y = session
            .run(inputs![TensorRef::from_slice([2, c, 2, 3], &x).unwrap()])
            .unwrap();
        assert_eq!(y[0].shape(), [2, c, 4, 9]);
        for (i, &value) in y[0].as_slice().iter().enumerate() {
            let v = x[(i / 18) * 3 + (i % 9) / 3];
            assert_eq!(value, 2. * v);
            assert_eq!(y[1].as_slice()[i], -v);
        }
    }
}

#[test]
fn resized_sum_on_cpu() {
    check_resized_sum(Cpu::default);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn resized_sum_on_wgpu() {
    check_resized_sum(|| crate::gpu::Wgpu);
}

#[test]
fn normalization_across_full_and_partial_vectors() {
    for width in [31i64, 32, 33, 48, 63, 64, 384, 1024] {
        let graph = model(
            &[3, width],
            vec![node(
                "LayerNormalization",
                &["x", "scale", "bias"],
                &["out"],
            )],
            vec![
                floats("scale", &[width], &vec![2.; width as usize]),
                floats("bias", &[width], &vec![-1.; width as usize]),
            ],
            &["out"],
        );
        let width = width as usize;
        let x: Vec<_> = (0..width * 3)
            .map(|i| if i < width { 0.5 } else { (i % 13) as f32 / 4. })
            .collect();
        let mut session = Session::builder().commit_from_memory(&graph).unwrap();
        let y = session
            .run(inputs![TensorRef::from_slice([3, width], &x).unwrap()])
            .unwrap();
        for (row, out) in x
            .chunks_exact(width)
            .zip(y[0].as_slice().chunks_exact(width))
        {
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / width as f64;
            let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / width as f64;
            for (&val, &actual) in row.iter().zip(out) {
                let expected = (val as f64 - mean) / (var + 1e-5).sqrt() * 2. - 1.;
                assert!((actual as f64 - expected).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn stacking_a_reshaped_resize_keeps_the_new_layout() {
    let mut resize = node("Resize", &["x", "", "scales"], &["big"]);
    for (name, value) in [
        ("coordinate_transformation_mode", "asymmetric"),
        ("nearest_mode", "floor"),
    ] {
        resize.attrs.push(Attr {
            name: name.into(),
            s: value.as_bytes().into(),
            ..Default::default()
        });
    }
    let g = model(
        &[1, 1, 1, 3],
        vec![
            resize,
            node("Reshape", &["big", "new"], &["row"]),
            node("Unsqueeze", &["row", "axis"], &["a"]),
            node("Concat", &["a", "a"], &["stack"]).with_int("axis", 0),
            node("ReduceSum", &["stack", "axis"], &["out"]).with_int("keepdims", 0),
        ],
        vec![
            integers("axis", &[0]),
            integers("new", &[1, 1, 1, 6]),
            floats("scales", &[4], &[1., 1., 2., 1.]),
        ],
        &["out"],
    );
    let mut s = Session::builder().commit_from_memory(&g).unwrap();
    let result = s
        .run(inputs![
            TensorRef::from_slice([1, 1, 1, 3], &[1., 2., 3.]).unwrap()
        ])
        .unwrap();
    assert_eq!(result[0].as_slice(), [2., 4., 6., 2., 4., 6.]);
}

#[test]
fn shared_index_columns_are_not_per_sample_tables() {
    // The constant has as many rows as the requested batch by coincidence.
    let g = model(
        &[1, 1],
        vec![
            node("TopK", &["x", "one"], &["scores", "indices"]),
            node("TopK", &["shared", "one"], &["peaks", "column"]),
            node("Gather", &["column", "indices"], &["out"]).with_int("axis", 0),
        ],
        vec![
            integers("one", &[1]),
            floats("shared", &[2, 2], &[2., 1., 1., 2.]),
        ],
        &["out"],
    );
    let mut session = Session::builder()
        .with_batch_size(2)
        .commit_from_memory(&g)
        .unwrap();
    let result = session
        .run(inputs![TensorRef::from_slice([2, 1], &[1., 2.]).unwrap()])
        .unwrap();
    assert_eq!(result[0].as_slice(), [0., 0.]);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn patch_convolution_on_wgpu() {
    // RGB rows of 42 and 48 floats. The former crosses row boundaries
    // within a vector and leaves 12 values in the final depth tile.
    for d in [14usize, 16] {
        let (batch, oh, ow, n) = (2usize, 5usize, 7usize, 68usize);
        let (h, w, k) = (oh * d, ow * d, 3 * d * d);
        let mut conv = node("Conv", &["x", "w", "b"], &["out"]);
        conv.attrs.push(Attr {
            name: "strides".into(),
            ints: vec![d as i64; 2],
            ..Default::default()
        });
        let x: Vec<_> = (0..batch * 3 * h * w)
            .map(|i| ((i * 13 + i / 17) % 17) as f32 - 8.)
            .collect();
        let weights: Vec<_> = (0..n * k)
            .map(|i| ((i * 7 + i / 11) % 9) as f32 - 4.)
            .collect();
        let bias: Vec<_> = (0..n).map(|i| i as f32 - 8.).collect();
        let graph = model(
            &[batch as i64, 3, h as i64, w as i64],
            vec![conv],
            vec![
                floats("w", &[n as i64, 3, d as i64, d as i64], &weights),
                floats("b", &[n as i64], &bias),
            ],
            &["out"],
        );
        let mut session = Session::builder()
            .with_backend(crate::gpu::Wgpu)
            .commit_from_memory(&graph)
            .unwrap();
        let out = session
            .run(inputs![
                TensorRef::from_slice([batch, 3, h, w], &x).unwrap()
            ])
            .unwrap();
        for (i, &v) in out[0].as_slice().iter().enumerate() {
            let b = i / ow / oh / n;
            let col = i % ow;
            let row = i / ow % oh;
            let ch = i / ow / oh % n;
            let mut expected = bias[ch];
            for j in 0..k {
                let plane = b * 3 + j / d / d;
                let y = row * d + j / d % d;
                let p = (plane * h + y) * w + col * d + j % d;
                expected += x[p] * weights[ch * k + j];
            }
            assert_eq!(v, expected, "patch {d} output {i}");
        }
    }
}

#[cfg(any(target_arch = "x86_64", feature = "wgpu"))]
#[test]
fn fused_attention_can_batch_without_a_score_buffer() {
    // At eight samples, the logical attention matrix would need 1.5 GiB.
    // The backend must keep the original limit on every actual buffer.
    use crate::backend::{ImportedPlan, MAX_ELEMENTS};
    let transpose = |input: &str, output: &str| {
        let mut n = node("Transpose", &[input], &[output]);
        n.attrs.push(Attr {
            name: "perm".into(),
            ints: vec![0, 1, 3, 2],
            ..Default::default()
        });
        n
    };
    let graph = model(
        &[1, 48, 32, 1024],
        vec![
            transpose("x", "queries"),
            node("MatMul", &["queries", "x"], &["dots"]),
            node("Mul", &["dots", "factor"], &["scaled"]),
            node("Softmax", &["scaled"], &["scores"]).with_int("axis", -1),
            transpose("scores", "weights"),
            node("MatMul", &["x", "weights"], &["out"]),
        ],
        vec![floats("factor", &[], &[0.125])],
        &["out"],
    );
    let (mut plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
    crate::session::batch::independent(&mut plan, 8).unwrap();
    assert!(plan.slots.iter().any(|s| s.size > MAX_ELEMENTS));
    assert!(ImportedPlan(plan.clone()).finish().is_err());
    crate::backend::attention::fuse_transposed(&mut plan);
    let compact = ImportedPlan(plan).finish().unwrap();
    assert!(compact.slots.iter().all(|s| s.size <= MAX_ELEMENTS));
    assert_eq!(compact.output_shapes, [vec![8, 48, 32, 1024]]);
}

#[test]
fn one_padded_axis_preserves_blocks_and_fills_every_margin() {
    let graph = model(
        &[2, 2, 2],
        vec![node("Pad", &["x", "pads"], &["out"])],
        vec![integers("pads", &[0, 1, 0, 0, 2, 0])],
        &["out"],
    );
    let (plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
    assert!(matches!(
        plan.steps[0].op,
        crate::backend::Op::Frames {
            signal: 4,
            frames: 1,
            len: 10,
            left: 2,
            ..
        }
    ));
    assert_eq!(plan.steps[0].src.len(), 1);
    let mut session = Session::builder().commit_from_memory(&graph).unwrap();
    for offset in [0., 100.] {
        let data = [1., 2., 3., 4., 5., 6., 7., 8.].map(|v| v + offset);
        let y = session
            .run(inputs![TensorRef::from_slice([2, 2, 2], &data).unwrap()])
            .unwrap();
        assert_eq!(y[0].shape(), [2, 5, 2]);
        for (row, src) in y[0]
            .as_slice()
            .as_chunks::<10>()
            .0
            .iter()
            .zip(data.as_chunks::<4>().0)
        {
            assert_eq!(row[..2], [0.; 2]);
            assert_eq!(&row[2..6], src);
            assert_eq!(row[6..], [0.; 4]);
        }
    }
}

#[test]
fn independent_batch_declines_absolute_index_maps() {
    let bytes = model(
        &[-1, 3],
        vec![
            node("Reshape", &["x", "flat"], &["r"]),
            node("Pad", &["r", "pads"], &["out"]),
        ],
        vec![integers("flat", &[1, -1]), integers("pads", &[0, -1, 0, 1])],
        &["out"],
    );
    let mut session = Session::builder()
        .with_batch_size(2)
        .commit_from_memory(&bytes)
        .unwrap();
    assert_eq!(session.execution_batch_size(), 1);
    let data = [1., 2., 3., 4., 5., 6.];
    let output = session
        .run(inputs![TensorRef::from_slice([2, 3], &data).unwrap()])
        .unwrap();
    assert_eq!(output[0].shape(), [2, 3]);
    assert_eq!(output[0].as_slice(), [2., 3., 0., 5., 6., 0.]);
}

#[test]
fn magnitude_fusion_preserves_exposed_complex_values() {
    let run = |visible, n: usize| {
        let bins = n / 2 + 1;
        let outputs = if visible {
            vec!["norm", "bins"]
        } else {
            vec!["norm"]
        };
        let graph = model(
            &[5, 3, 1],
            vec![
                node("DFT", &["x", "n"], &["bins"]).with_int("onesided", 1),
                node("ReduceL2", &["bins", "axis"], &["norm"]).with_int("keepdims", 0),
            ],
            vec![integers("n", &[n as i64]), integers("axis", &[-1])],
            &outputs,
        );
        let mut session = Session::builder().commit_from_memory(&graph).unwrap();
        let x = [1., 2., 3., 5., 4., 3., 0., 1., 0., -2., 1., 2., 0., 0., 0.];
        let y = session
            .run(inputs![TensorRef::from_slice([5, 3, 1], &x).unwrap()])
            .unwrap();
        assert_eq!(y[0].shape(), [5, bins]);
        if visible {
            assert_eq!(y[1].shape(), [5, bins, 2]);
            for (&v, &[a, b]) in y[0]
                .as_slice()
                .iter()
                .zip(y[1].as_slice().as_chunks::<2>().0)
            {
                assert_eq!(v, (a * a + b * b).sqrt());
            }
        }
        y[0].as_slice().to_vec()
    };
    for n in [8, 256] {
        assert_eq!(run(false, n), run(true, n));
    }
}

#[test]
fn import_releases_only_replaced_private_layouts() {
    let source = [1., 2., 3., 4., 5., 6.];
    let packed = [1., 3., 5., 2., 4., 6.];
    let layouts = |shape: &[i64], weights: &[i64], nodes: Vec<Node>, outputs: &[&str]| {
        let wire = model(shape, nodes, vec![floats("w", weights, &source)], outputs);
        // Inspect before any backend or slot reuse can discard old layouts.
        let (p, _, _) = crate::import::load_batch(&wire[..], None, None).unwrap();
        p.slots
            .into_iter()
            .filter_map(|s| s.initial)
            .filter(|v| v.len() == source.len())
            .collect::<Vec<_>>()
    };
    let conv = node("Conv", &["x", "w"], &["y"]);
    let run = |nodes, outputs: &[&str]| layouts(&[1, 2, 1, 1], &[3, 2, 1, 1], nodes, outputs);
    assert_eq!(run(vec![conv.clone()], &["y"]), [packed]);
    assert_eq!(run(vec![conv.clone()], &["y", "w"]), [source, packed]);
    let mut swap = node("Transpose", &["w"], &["alias"]);
    swap.attrs.push(Attr {
        name: "perm".into(),
        ints: vec![0, 1, 3, 2],
        ..Default::default()
    });
    let from_alias = node("Conv", &["x", "alias"], &["y"]);
    assert_eq!(
        run(vec![swap, from_alias], &["y", "alias"]),
        [source, packed]
    );
    let alias = node("Identity", &["w"], &["alias"]);
    assert_eq!(run(vec![conv, alias], &["y", "alias"]), [source, packed]);
    let gemm = node("Gemm", &["x", "w"], &["y"]).with_int("transB", 1);
    assert_eq!(layouts(&[1, 2], &[3, 2], vec![gemm], &["y"]), [packed]);
    let transpose = node("Transpose", &["w"], &["y"]);
    for (dims, expected) in [([3, 2], packed), ([1, 6], source)] {
        assert_eq!(
            layouts(&[1], &dims, vec![transpose.clone()], &["y"]),
            [expected]
        );
    }
}

#[test]
fn import_preserves_weights_captured_by_a_branch() {
    let mut branch = node("If", &["condition"], &["saved"]);
    for name in ["then_branch", "else_branch"] {
        branch.attrs.push(Attr {
            name: name.into(),
            g: Some(Graph {
                nodes: vec![node("Identity", &["w"], &["result"])],
                outputs: vec![Value {
                    name: "result".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        });
    }
    let wire = model(
        &[1, 2, 1, 1],
        vec![
            node("Conv", &["x", "w"], &["y"]),
            node("Equal", &["flag", "flag"], &["condition"]),
            branch,
        ],
        vec![
            floats("w", &[2, 2, 1, 1], &[1., 2., 3., 4.]),
            floats("flag", &[], &[1.]),
        ],
        &["y", "saved"],
    );
    let (p, _, _) = crate::import::load_batch(&wire[..], None, None).unwrap();
    assert_eq!(
        p.slots[p.outputs[1]].initial.as_deref().unwrap(),
        [1., 2., 3., 4.]
    );
}
