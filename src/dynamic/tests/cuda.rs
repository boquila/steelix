//! Device tests use the same public ONNX graphs and reference answers as CPU and WGPU.
use super::*;
mod math;
mod ops;
mod replay;
mod sampling;
mod signal;

fn open_cuda(bytes: &[u8]) -> Result<Session> {
    Session::builder()
        .with_backend(crate::cuda::Cuda)
        .commit_from_memory(bytes)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn typed_feeds() -> Result<()> {
    check_typed_feeds(open_cuda)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn scatter_rows() -> Result<()> {
    check_scatter_rows(open_cuda)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn bidirectional() -> Result<()> {
    check_bidirectional(open_cuda)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn signals() -> Result<()> {
    check_signals(open_cuda)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn gemm_bias() -> Result<()> {
    check_gemm_bias(open_cuda)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn bounded_loop() -> Result<()> {
    check_loop(open_cuda)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn standardize() -> Result<()> {
    check_standardize(open_cuda)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn periodic_activation() -> Result<()> {
    check_periodic_activation(open_cuda)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn changing_rows() -> Result<()> {
    check_changing_rows(open_cuda)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn grouped_signals() -> Result<()> {
    check_grouped_signals(open_cuda)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn last_axis_resize() -> Result<()> {
    check_last_axis_resize(open_cuda)
}

fn open(graph: Graph) -> Result<Session> {
    open_cuda(&model(graph))
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn float_range_preserves_precision_and_replays_after_invalid_steps() -> Result<()> {
    let double = |src: &str, dst: &str| {
        let mut cast = node("Cast", &[src], &[dst]);
        cast.attrs.push(Attr {
            name: "to".into(),
            i: 11,
            ..Default::default()
        });
        cast
    };
    let mut session = open(Graph {
        inputs: vec![value("step", 1, &[])],
        initializers: vec![real("zero", &[], vec![0.]), real("one", &[], vec![1.])],
        nodes: vec![
            node("Range", &["zero", "one", "step"], &["y"]),
            double("zero", "a"),
            double("one", "b"),
            double("step", "s"),
            node("Range", &["a", "b", "s"], &["d"]),
            node("NonZero", &["d"], &["ids"]),
        ],
        outputs: vec![value("y", 1, &[-1]), value("ids", 7, &[1, -1])],
        ..Default::default()
    })?;
    for step in [0., f32::NAN, f32::INFINITY, 1e-10] {
        assert!(session.infer(&[step]).is_err());
    }
    assert!(session.infer(&[-1.])?["y"].as_slice().is_empty());
    let result = session.infer(&[0.01])?;
    assert_eq!(result["y"].shape(), [100]);
    assert_eq!(result["y"].as_slice()[99], 99. * 0.01);
    // The FP64 branch generates 101 values. Only the first is zero.
    assert_eq!(result["ids"].shape(), [1, 100]);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn loop_keeps_captures_and_duplicate_local_results_live() -> Result<()> {
    // The condition and first result borrow outer temporaries. The other
    // two results share a local allocation and have different last uses.
    let body = Graph {
        inputs: vec![
            value("i", 7, &[]),
            value("running", 9, &[]),
            value("a", 1, &[]),
            value("b", 1, &[]),
            value("c", 1, &[]),
        ],
        nodes: vec![node("Add", &["b", "one"], &["local"])],
        outputs: vec![
            value("again", 9, &[]),
            value("outer", 1, &[]),
            value("local", 1, &[]),
            value("local", 1, &[]),
        ],
        ..Default::default()
    };
    let mut repeat = node("Loop", &["two", "", "x", "x", "x"], &["u", "v", "w"]);
    repeat.attrs.push(Attr {
        name: "body".into(),
        g: Some(Box::new(body)),
        ..Default::default()
    });
    let mut session = open(Graph {
        inputs: vec![value("x", 1, &[])],
        initializers: vec![int("two", 2), real("one", &[], vec![1.])],
        nodes: vec![
            node("Add", &["x", "x"], &["outer"]),
            node("Less", &["x", "one"], &["again"]),
            repeat,
            node("Add", &["x", "one"], &["next"]),
            node("Add", &["u", "next"], &["sum"]),
            node("Add", &["v", "one"], &["first"]),
            node("Add", &["first", "one"], &["second"]),
            node("Add", &["w", "second"], &["pair"]),
        ],
        outputs: vec![value("sum", 1, &[]), value("pair", 1, &[])],
        ..Default::default()
    })?;
    for x in [4., -3., 0.] {
        let result = session.infer(&[x])?;
        assert_eq!(result["sum"].as_slice(), [3. * x + 1.]);
        assert_eq!(result["pair"].as_slice(), [2. * x + 6.]);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn empty_shape_checks_all_strides_and_recovers_on_replay() -> Result<()> {
    let mut session = open(Graph {
        inputs: vec![value("x", 1, &[3])],
        nodes: vec![
            cast_indices(),
            node("ConstantOfShape", &["indices"], &["empty"]),
            node("NonZero", &["x"], &["positions"]),
        ],
        outputs: vec![
            value("empty", 1, &[-1, -1, -1]),
            value("positions", 7, &[1, -1]),
        ],
        ..Default::default()
    })?;
    let limit = (1 << 28) as f32;
    let error = session.infer(&[0., limit, limit]).err().unwrap();
    assert!(error.to_string().contains("CUDA ConstantOfShape"));
    let result = session.infer(&[0., limit, 1.])?;
    assert_eq!(result["empty"].shape(), [0, 1 << 28, 1]);
    assert!(result["empty"].as_slice().is_empty());
    assert_eq!(result["positions"].data(), TensorData::Int64(&[1, 2]));
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn affine_snake_matches_exposed_intermediate_bit_for_bit() -> Result<()> {
    let up = f32::from_bits(1f32.to_bits() + 1);
    for mixed in [false, true] {
        let (dims, width, scale, bias, gain) = if mixed {
            // Scale expands the batch, bias expands channels and gain varies by column.
            (
                [1, 1, 29],
                29,
                real("a", &[2, 1, 1], vec![up, -0.83]),
                real("offset", &[3, 1], vec![1., -0.3, 0.06]),
                real(
                    "strength",
                    &[29],
                    (0..29).map(|i| (i - 11) as f32 / 13.).collect(),
                ),
            )
        } else {
            (
                [2, 3, 33],
                33,
                real("a", &[1, 3, 1], vec![up, -0.83, 2.4]),
                real("offset", &[1, 3, 1], vec![1., -0.3, 0.06]),
                real("strength", &[1, 3, 1], vec![-0.38, 0.52, -1.6]),
            )
        };
        let mut graph = Graph {
            inputs: vec![value("x", 1, &dims)],
            initializers: vec![
                scale,
                bias,
                gain,
                real("f", &[1, 3, 1], vec![1.27, -2.13, 0.44]),
                real("two", &[], vec![2.]),
            ],
            nodes: vec![
                node("NonZero", &["x"], &["coords"]),
                node("Mul", &["a", "x"], &["product"]),
                node("Neg", &["offset"], &["b"]),
                node("Add", &["product", "b"], &["y"]),
                node("Neg", &["strength"], &["gain"]),
                node("Mul", &["f", "y"], &["phase"]),
                node("Sin", &["phase"], &["sine"]),
                node("Pow", &["sine", "two"], &["square"]),
                node("Mul", &["gain", "square"], &["term"]),
                node("Add", &["y", "term"], &["z"]),
            ],
            outputs: vec![value("z", 1, &[2, 3, width]), value("coords", 7, &[3, -1])],
            ..Default::default()
        };
        let mut fused = open(graph.clone())?;
        graph.outputs.push(value("y", 1, &[2, 3, width]));
        let mut separate = open(graph)?;
        for seed in [3, 17, 7] {
            let mut input: Vec<_> = (0..dims.iter().product::<i64>())
                .map(|i| ((i * seed % 71) - 35) as f32 / 11.)
                .collect();
            // Round the multiplication first. A contracted multiply-add
            // would leave a small nonzero residue after subtracting one.
            input[0] = f32::from_bits(1f32.to_bits() - 1);
            let actual = fused.infer(&input)?;
            let reference = separate.infer(&input)?;
            assert_eq!(reference["y"].as_slice()[0], 0.);
            assert_eq!(actual["z"].shape(), [2, 3, width as usize]);
            assert_eq!(
                bytemuck::cast_slice::<f32, u32>(actual["z"].as_slice()),
                bytemuck::cast_slice::<f32, u32>(reference["z"].as_slice()),
                "mixed={mixed}, seed={seed}"
            );
        }
    }
    Ok(())
}

fn check_empty_operands(open: impl Fn(&[u8]) -> Result<Session>) -> Result<()> {
    for op in ["Div", "Mod"] {
        let mut session = open(&model(Graph {
            inputs: vec![value("x", 1, &[2, 1])],
            initializers: vec![real("zero", &[1, 1], vec![0.])],
            nodes: vec![
                cast_indices(),
                node("NonZero", &["zero"], &["empty"]),
                node(op, &["empty", "indices"], &["y"]),
            ],
            outputs: vec![value("y", 7, &[2, 0])],
            ..Default::default()
        }))?;
        assert_eq!(session.infer(&[1., 2.])?["y"].shape(), [2, 0]);
        assert!(session.infer(&[1., 0.]).is_err());
        assert_eq!(session.infer(&[1., -2.])?["y"].shape(), [2, 0]);
    }
    let transpose = |input: &str, shape: &[i64], explicit: bool| {
        let mut t = node("Transpose", &[input], &["y"]);
        if explicit {
            t.attrs.push(list("perm", &[]));
        }
        open(&model(Graph {
            inputs: vec![value("x", 1, &[2])],
            initializers: vec![int("one", 1)],
            nodes: vec![node("NonZero", &["x"], &["nz"]), t],
            outputs: vec![value("nz", 7, &[1, -1]), value("y", 7, shape)],
            ..Default::default()
        }))
    };
    let x = [1., 2.];
    let mut reversed = transpose("nz", &[2, 1], false)?;
    assert_eq!(reversed.infer(&x)?["y"].shape(), [2, 1]);
    let mut scalar = transpose("one", &[], true)?;
    assert!(scalar.infer(&x)?["y"].shape().is_empty());
    let mut invalid = transpose("nz", &[2, 1], true)?;
    assert!(invalid.infer(&x).is_err());
    Ok(())
}

#[test]
fn empty_operands_cpu_reference() -> Result<()> {
    check_empty_operands(Session::from_memory)
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn empty_operands_match_cpu() -> Result<()> {
    check_empty_operands(open_cuda)
}
