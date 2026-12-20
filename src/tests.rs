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
    let pixels = [0., 1., 2., 3.];
    let borrowed = TensorRef::from_slice([2, 2], &pixels).unwrap();
    assert_eq!(borrowed.data.as_ptr(), pixels.as_ptr());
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
                name: "out".into(),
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
fn hub_container_and_fixed_batch() {
    let graph = model(
        &[1, 2, 2],
        vec![node("Reshape", &["x", "s"], &["out"])],
        vec![integers("s", &[1, -1])],
        &["out"],
    );
    let mut bq = b"BQMODEL\x01\x02\0\0\0{}".to_vec();
    bq.extend((graph.len() as u32).to_le_bytes());
    bq.extend(graph);
    for n in [0, 7, 10, 12, 15, bq.len() - 1] {
        assert!(Session::builder().commit_from_memory(&bq[..n]).is_err());
    }
    for batch in [1, 2, 4] {
        let mut session = Session::builder()
            .with_batch_size(batch)
            .commit_from_memory(&bq)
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
        crate::cpu::attention::fuse(&mut reordered);
        assert!(
            reordered
                .steps
                .iter()
                .all(|s| !matches!(s.op, Op::Attention32 { .. }))
        );
        crate::cpu::attention::fuse(&mut plan);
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

fn run_hub_ops<B: Backend + 'static>(backend: impl Fn() -> B) {
    // Perch-style classification. Each group has a different peak, and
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

    // Perch-style padded identity filter bank and decomposed SiLU.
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
#[test]
fn hub_ops_on_cpu() {
    run_hub_ops(Cpu::default);
}
#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn hub_ops_on_wgpu() {
    run_hub_ops(|| crate::gpu::Wgpu);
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
    let mut results = ["a", "b"].map(|name| crate::value::Tensor {
        name: name.into(),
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
