use crate::{Session, backend::Backend, cpu::Cpu, onnx::*, value::TensorRef};
use ndarray::{Array4, array};
use prost::Message;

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
        initializers,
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
        graph: Some(graph),
        opsets: vec![Opset {
            domain: String::new(),
            version: 19,
        }],
    }
    .encode_to_vec()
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
fn convolution_padding_tail_and_fusion() {
    run_convolution(Cpu::default);
}

fn run_convolution<B: Backend + 'static>(backend: impl Fn() -> B) {
    for channels in [3, 8, 16, 32] {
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
