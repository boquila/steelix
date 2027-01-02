use super::*;
use crate::backend::{Executable, ImportedPlan, Plan};

fn with_ints(mut node: Node, name: &str, values: &[i64]) -> Node {
    node.attrs.push(Attr {
        name: name.into(),
        ints: values.to_vec(),
        ..Default::default()
    });
    node
}

#[test]
fn folded_filters_keep_onnx_order() {
    let bytes = model(
        &[1, 2, 1, 2],
        vec![
            with_ints(node("MaxPool", &["w"], &["a"]), "kernel_shape", &[1, 1]),
            node("Add", &["a", "zero"], &["b"]),
            node("Conv", &["x", "b"], &["out"]),
            node("Conv", &["x", "a"], &["direct"]),
        ],
        vec![
            floats("w", &[1, 2, 1, 2], &[1., 2., 3., 4.]),
            floats("zero", &[], &[0.]),
        ],
        &["out", "direct"],
    );
    let mut session = Session::builder().commit_from_memory(&bytes).unwrap();
    let x = TensorRef::from_slice([1, 2, 1, 2], &[0., 1., 0., 0.]).unwrap();
    let output = session.run(inputs![x]).unwrap();
    assert_eq!(output[0].as_slice(), [2.]);
    assert_eq!(output[1].as_slice(), [2.]);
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
        (f32::from_bits(0x3e2a_aaad), 0.5, false),
        (1. / 6., 0.5f32.next_up(), false),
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
fn overlapping_strides_preserve_channels_and_batches() -> crate::Result<()> {
    let weights: Vec<f32> = (0..35 * 2 * 60).map(|i| (i % 7) as f32 - 3.).collect();
    let graph = model(
        &[2, 2, 120],
        vec![with_ints(
            node("Conv", &["x", "w"], &["y"]),
            "strides",
            &[20],
        )],
        vec![floats("w", &[35, 2, 60], &weights)],
        &["y"],
    );
    let x: Vec<_> = (0..480).map(|i| (i % 19) as f32).collect();
    let mut session = Session::builder().commit_from_memory(&graph)?;
    let y = session.run(inputs![TensorRef::from_slice([2, 2, 120], &x)?])?;
    assert_eq!(y[0].shape(), [2, 35, 4]);
    for (i, &v) in y[0].as_slice().iter().enumerate() {
        let start = i / 140 * 240 + i % 4 * 20;
        let w = &weights[i / 4 % 35 * 120..];
        let expected = (0..120)
            .map(|j| x[start + j / 60 * 120 + j % 60] * w[j])
            .sum::<f32>();
        assert_eq!(v, expected);
    }
    Ok(())
}

struct Limited<B>(B, usize, u64);
impl<B: Backend> Backend for Limited<B> {
    fn dynamic_device(&self) -> crate::Result<crate::backend::DynamicDevice> {
        self.0.dynamic_device()
    }

    fn image_workspace(&self) -> u64 {
        self.2
    }
    fn image_input_limit(&self) -> usize {
        self.1
    }
    fn compile(&self, plan: &Plan) -> crate::Result<Box<dyn Executable>> {
        self.0.compile(plan)
    }
    fn compile_imported(&self, plan: ImportedPlan) -> crate::Result<Box<dyn Executable>> {
        self.0.compile_imported(plan)
    }
}

fn declare_single_channel_output(bytes: &[u8]) -> crate::Result<Vec<u8>> {
    let mut m = Model::decode(bytes)?;
    let graph = m.graph.as_mut().unwrap();
    let mut ty = graph.inputs[0].ty.clone().unwrap();
    let shape = ty.tensor.as_mut().unwrap().shape.as_mut().unwrap();
    shape.dims.remove(1);
    graph.outputs[0].ty = Some(ty);
    Ok(m.encode_to_vec())
}

fn check_image_tiles<B: Backend + 'static>(
    backend: impl Fn() -> B,
    cases: &[(usize, usize, usize)],
) -> crate::Result<()> {
    // Two results exceed the minimum pinned readback size.
    let bytes = model(
        &[1, 1, 128, 259],
        vec![
            node("Conv", &["x", "w"], &["z"]),
            node("Reshape", &["z", "shape"], &["y"]),
        ],
        vec![
            floats("w", &[1, 1, 1, 1], &[2.]),
            integers("shape", &[1, 128, 259]),
        ],
        &["y"],
    );
    let bytes = declare_single_channel_output(&bytes)?;
    let open = |batch: usize, declared: usize, cap: usize| {
        Session::builder()
            .with_backend(Limited(backend(), 4 * 128 * 259 * cap, 0))
            .with_batch_size(batch)
            .with_input_shape([declared, 1, 128, 259])
            .commit_from_memory(&bytes)
    };
    for &(batch, cap, tile) in cases {
        let mut s = open(batch, batch, cap)?;
        assert_eq!(s.execution_batch_size(), tile);
        for offset in [0., -3.] {
            let x: Vec<_> = (0..batch * 128 * 259).map(|i| i as f32 + offset).collect();
            let y = s.infer(&x)?;
            assert_eq!(y[0].shape(), [batch, 128, 259]);
            assert!(y[0].as_slice().iter().zip(x).all(|(&y, x)| y == 2. * x));
        }
    }
    assert!(open(8, 2, 3).is_err());
    Ok(())
}

#[test]
fn fixed_tiles_keep_single_sample_extents_and_reductions() -> crate::Result<()> {
    let attr = |name: &str, i| Attr {
        name: name.into(),
        i,
        ..Default::default()
    };
    for kind in ["Size", "Shape", "Reshape"] {
        let mut nodes = vec![node("Conv", &["x", "w"], &["z"])];
        if kind == "Reshape" {
            // Inferring the width from two images would mix their softmax rows.
            nodes.push(node("Reshape", &["z", "matrix"], &["rows"]));
            let mut norm = node("Softmax", &["rows"], &["shifted"]);
            norm.attrs.push(attr("axis", 1));
            nodes.push(norm);
        } else {
            // Both the element count and the leading dimension are observable.
            let mut extent = node(kind, &["z"], &["extent"]);
            if kind == "Shape" {
                extent.attrs.push(attr("end", 1));
            }
            let mut cast = node("Cast", &["extent"], &["offset"]);
            cast.attrs.push(attr("to", 1));
            nodes.extend([extent, cast, node("Add", &["z", "offset"], &["shifted"])]);
        }
        nodes.push(node("Reshape", &["shifted", "output"], &["y"]));
        let bytes = model(
            &[1, 1, 2, 3],
            nodes,
            vec![
                floats("w", &[1, 1, 1, 1], &[2.]),
                integers("matrix", &[2, -1]),
                integers("output", &[1, 2, 3]),
            ],
            &["y"],
        );
        let bytes = declare_single_channel_output(&bytes)?;
        let mut single = Session::from_memory(&bytes)?;
        let mut tiled = Session::builder()
            .with_backend(Limited(Cpu::default(), 3 * 6 * size_of::<f32>(), 0))
            .with_batch_size(8)
            .with_input_shape([8, 1, 2, 3])
            .commit_from_memory(&bytes)?;
        assert_eq!(tiled.execution_batch_size(), 2, "{kind}");
        let x: Vec<_> = (0..48).map(|i| (i % 13) as f32 * 0.125).collect();
        let out = tiled.infer(&x)?;
        assert_eq!(out[0].shape(), [8, 2, 3]);
        for (src, dst) in x
            .as_chunks::<6>()
            .0
            .iter()
            .zip(out[0].as_slice().as_chunks::<6>().0)
        {
            assert_eq!(dst, single.infer(src)?[0].as_slice(), "{kind}");
        }
    }
    Ok(())
}

#[test]
fn fixed_tiles_bound_the_combined_table_and_image() -> crate::Result<()> {
    // The two outputs together fit a two-channel input exactly. With one
    // channel the same results exceed the limit and keep the original batch.
    // Four one-channel feature maps occupy 240 bytes. At the workspace
    // boundary, the full batch avoids an extra copy of the image result.
    for (channels, workspace, expected) in [(2, 239, 4), (2, 240, 8), (1, 239, 8)] {
        let bytes = model(
            &[1, channels, 3, 5],
            vec![
                node("Conv", &["x", "w"], &["z"]),
                node("Reshape", &["z", "shape"], &["table"]),
                node("Relu", &["z"], &["image"]),
            ],
            vec![
                floats("w", &[1, channels, 1, 1], &[1., -1.][..channels as usize]),
                integers("shape", &[1, 3, 5]),
            ],
            &["table", "image"],
        );
        let mut m = Model::decode(declare_single_channel_output(&bytes)?.as_slice())?;
        let g = m.graph.as_mut().unwrap();
        let mut ty = g.inputs[0].ty.clone().unwrap();
        ty.tensor.as_mut().unwrap().shape.as_mut().unwrap().dims[1].value = Some(1);
        g.outputs[1].ty = Some(ty);
        let words = channels as usize * 15;
        for _ in 0..2 {
            let bytes = m.encode_to_vec();
            let mut plain = Session::from_memory(&bytes)?;
            let mut tiled = Session::builder()
                .with_backend(Limited(
                    Cpu::default(),
                    4 * words * size_of::<f32>(),
                    workspace,
                ))
                .with_batch_size(8)
                .commit_from_memory(&bytes)?;
            assert_eq!(tiled.execution_batch_size(), expected);
            let x: Vec<_> = (0..8 * words).map(|i| (i % 23) as f32 - 11.).collect();
            let y = tiled.infer(&x)?;
            for (i, src) in x.chunks_exact(words).enumerate() {
                let reference = plain.infer(src)?;
                for j in 0..2 {
                    assert_eq!(y[j].shape()[0], 8);
                    assert_eq!(
                        &y[j].as_slice()[15 * i..15 * (i + 1)],
                        reference[j].as_slice()
                    );
                }
            }
            m.graph.as_mut().unwrap().outputs.reverse();
        }
    }
    Ok(())
}

#[test]
fn fixed_image_tiles_preserve_input_shape_checks_and_order() -> crate::Result<()> {
    check_image_tiles(
        Cpu::default,
        &[(1, 2, 1), (8, 0, 8), (8, 3, 2), (8, 5, 4), (5, 2, 5)],
    )
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn fixed_image_tiles_replay_changing_inputs_on_cuda() -> crate::Result<()> {
    check_image_tiles(|| crate::cuda::Cuda, &[(8, 3, 2), (8, 5, 4)])
}

fn dense_image_batch(
    backend: impl Backend + 'static,
    channels: i64,
    batch: usize,
    tile: usize,
) -> crate::Result<()> {
    let graph = model(
        &[1, 1, 128, 128],
        vec![
            node("Conv", &["x", "a"], &["f"]),
            node("Conv", &["f", "b"], &["y"]),
        ],
        vec![
            floats("a", &[channels, 1, 1, 1], &vec![1.; channels as usize]),
            floats("b", &[1, channels, 1, 1], &vec![1.; channels as usize]),
        ],
        &["y"],
    );
    let mut session = Session::builder()
        .with_backend(backend)
        .with_batch_size(batch)
        .commit_from_memory(&graph)?;
    assert_eq!(session.execution_batch_size(), tile);
    let x: Vec<_> = (0..batch * 128 * 128).map(|i| (i % 7) as f32).collect();
    let y = session.run(inputs![TensorRef::from_slice([batch, 1, 128, 128], &x)?])?;
    assert_eq!(y[0].shape(), [batch, 1, 128, 128]);
    assert!(
        y[0].as_slice()
            .iter()
            .zip(x)
            .all(|(&y, x)| y == x * channels as f32)
    );
    Ok(())
}

#[test]
fn dense_image_batches_keep_sample_order() -> crate::Result<()> {
    dense_image_batch(Cpu::default(), 16, 3, 3)?;
    dense_image_batch(Cpu::default(), 64, 3, 1)
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn dense_image_batches_keep_sample_order_on_cuda() -> crate::Result<()> {
    dense_image_batch(crate::cuda::Cuda, 64, 4, 4)?;
    dense_image_batch(crate::cuda::Cuda, 64, 8, 4)
}

#[test]
fn image_operators_on_cpu() {
    check_images(Cpu::default);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn image_operators_on_wgpu() {
    check_images(|| crate::gpu::Wgpu);
    dense_image_batch(crate::gpu::Wgpu, 64, 8, 4).unwrap();
}

fn check_images<B: Backend + 'static>(backend: impl Fn() -> B) {
    let conv = node("Conv", &["x", "w"], &["y"]).with_int("group", 2);
    let conv = with_ints(with_ints(conv, "pads", &[1, 0]), "strides", &[2]);
    let mut spread = with_ints(conv.clone(), "dilations", &[2]);
    spread.output[0] = "dilated".into();
    let graph = model(
        &[1, 2, 5],
        vec![
            conv,
            spread,
            node("Conv", &["x", "mix"], &["mono"]),
            node("Unsqueeze", &["y", "last"], &["image"]),
            node("Slice", &["image", "starts", "ends"], &["view"]),
            node("Squeeze", &["view", "last"], &["signal"]),
            node("PRelu", &["signal", "s"], &["p"]),
            node("Split", &["p"], &["a", "b"]).with_int("axis", 1),
            node("Concat", &["b", "a"], &["out"]).with_int("axis", 1),
        ],
        vec![
            floats("w", &[2, 1, 2], &[-1., -2., -1., 3.]),
            floats("mix", &[1, 2, 3], &[1., 2., -1., 0.5, -1., 3.]),
            floats("s", &[2, 1], &[-1., 0.5]),
            integers("last", &[-1]),
            integers("starts", &[0; 4]),
            integers("ends", &[i32::MAX as i64; 4]),
        ],
        &["out", "dilated", "mono"],
    );
    let (plan, _, _) = crate::import::load_batch(graph.as_slice(), None, None).unwrap();
    assert!(
        !plan
            .steps
            .iter()
            .any(|s| matches!(s.op, crate::backend::Op::Remap { .. }) && s.len == 6)
    );
    let mut session = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let x = std::array::from_fn::<_, 10, _>(|i| (i + 1) as f32);
    let output = session
        .run(inputs![TensorRef::from_slice([1, 2, 5], &x).unwrap()])
        .unwrap();
    assert_eq!(output[0].shape(), [1, 2, 3]);
    assert_eq!(output[0].as_slice(), [18., 17., 21., 2., 8., 14.]);
    assert_eq!(output[1].shape(), [1, 2, 2]);
    assert_eq!(output[1].as_slice(), [-4., -10., 21., 20.]);
    assert_eq!(output["mono"].as_slice(), [22., 26.5, 31.]);

    let pool = with_ints(node("MaxPool", &["x"], &["a"]), "kernel_shape", &[1, 1]);
    let dcr = node("DepthToSpace", &["p"], &["dcr"]).with_int("blocksize", 2);
    let mut crd = dcr.clone();
    crd.output[0] = "crd".into();
    crd.attrs.push(Attr {
        name: "mode".into(),
        s: b"CRD".to_vec(),
        ..Default::default()
    });
    let slopes = [-1., 0., 0.5, 1., 1.5, 2., 2.5, 3.];
    let graph = model(
        &[2, 8, 1, 2],
        vec![pool, node("PRelu", &["a", "s"], &["p"]), dcr, crd],
        vec![floats("s", &[8, 1, 1], &slopes)],
        &["dcr", "crd"],
    );
    let mut session = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&graph)
        .unwrap();
    let x = std::array::from_fn::<_, 32, _>(|i| i as f32 - 16.);
    let output = session
        .run(inputs![TensorRef::from_slice([2, 8, 1, 2], &x).unwrap()])
        .unwrap();
    for (name, crd) in [("dcr", false), ("crd", true)] {
        assert_eq!(output[name].shape(), [2, 2, 2, 4]);
        for (i, &v) in output[name].as_slice().iter().enumerate() {
            let tile = i / 4 % 2 * 2 + i % 2;
            let channel = i / 8 % 2;
            let c = if crd {
                channel * 4 + tile
            } else {
                tile * 2 + channel
            };
            let a = x[i / 16 * 16 + c * 2 + i / 2 % 2];
            assert_eq!(v, if a < 0. { a * slopes[c] } else { a });
        }
    }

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
            op.attrs.push(attribute(name, value.as_bytes()));
        }
        op
    };
    let graph = model(
        &[2, 2, 2, 2],
        vec![
            linear(&["x", "", "scales"], "half", "half_pixel"),
            linear(&["x", "", "", "sizes"], "corners", "align_corners"),
            linear(&["x", "", "", "one"], "point", "align_corners"),
            linear(&["x", "", "", "row"], "first", "pytorch_half_pixel"),
        ],
        vec![
            floats("scales", &[4], &[1., 1., 2., 2.]),
            integers("sizes", &[2, 2, 3, 3]),
            integers("one", &[2, 2, 1, 1]),
            integers("row", &[2, 2, 1, 4]),
        ],
        &["half", "corners", "point", "first"],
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
    assert_eq!(result["first"].shape(), [2, 2, 1, 4]);
    for (i, &v) in result["first"].as_slice().iter().enumerate() {
        assert_eq!(v, (i / 4 * 16) as f32 + [0., 1., 3., 4.][i % 4]);
    }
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
}
