use super::*;

fn extension(op: &str, inputs: &[&str], out: &str) -> Node {
    let mut n = node(op, inputs, &[out]);
    n.domain = "com.microsoft".into();
    n
}

fn int(name: &str, value: i64) -> Attr {
    Attr {
        name: name.into(),
        i: value,
        ..Default::default()
    }
}

fn encode(feeds: &[(&str, i32, &[i64])], nodes: Vec<Node>, weights: Vec<Tensor>) -> Model {
    let mut m = Model::decode(&*feeds::graph(feeds, nodes)).unwrap();
    m.opsets.push(Opset {
        domain: "com.microsoft".into(),
        version: 1,
    });
    m.graph.as_mut().unwrap().initializers = weights.into_iter().map(Initializer::from).collect();
    m
}

#[test]
fn cumulative_positions_and_rotary_embeddings() {
    let mut axis = integers("axis", &[1]);
    axis.dims.clear();
    let mut m = encode(
        &[("x", 1, &[1, 2, 4]), ("mask", 7, &[1, 2])],
        vec![
            node("CumSum", &["mask", "axis"], &["pos"]),
            extension("RotaryEmbedding", &["x", "pos", "cos", "sin"], "out"),
        ],
        vec![
            axis,
            floats("cos", &[2, 1], &[1., 0.]),
            floats("sin", &[2, 1], &[0., 1.]),
        ],
    );
    let mut session = Session::builder()
        .commit_from_memory(&m.encode_to_vec())
        .unwrap();
    let x = TensorRef::from_slice([1, 2, 4], &[1., 2., 3., 4., 5., 6., 7., 8.]).unwrap();
    let mask = TensorRef::from_i64_slice([1, 2], &[0, 1]).unwrap();
    let out = session.run(inputs![x, mask]).unwrap();
    assert_eq!(out[0].as_slice(), [1., 2., 3., 4., -6., 5., -8., 7.]);
    m.graph.as_mut().unwrap().nodes[1]
        .attrs
        .push(int("interleaved", 1));
    assert!(
        Session::builder()
            .commit_from_memory(&m.encode_to_vec())
            .is_err()
    );
    m.graph.as_mut().unwrap().nodes[1].attrs.clear();
    m.opsets.pop();
    assert!(
        Session::builder()
            .commit_from_memory(&m.encode_to_vec())
            .is_err()
    );
}

#[test]
fn additive_attention_masks_apply_per_head() {
    let mut op = extension(
        "MultiHeadAttention",
        &["q", "k", "v", "", "", "mask", "", ""],
        "out",
    );
    op.attrs.push(int("num_heads", 2));
    let mut m = encode(
        &[("q", 1, &[1, 2, 4])],
        vec![op],
        vec![
            floats("k", &[1, 2, 4], &[0.; 8]),
            floats("v", &[1, 2, 4], &[1., 2., 3., 4., 5., 6., 7., 8.]),
            floats(
                "mask",
                &[1, 2, 2, 2],
                &[0., -1000., 0., 0., -1000., 0., 0., -1000.],
            ),
        ],
    );
    let mut session = Session::builder()
        .commit_from_memory(&m.encode_to_vec())
        .unwrap();
    let x = TensorRef::from_slice([1, 2, 4], &[0.; 8]).unwrap();
    let out = session.run(inputs![x]).unwrap();
    assert_eq!(out[0].as_slice(), [1., 2., 7., 8., 3., 4., 3., 4.]);
    m.graph.as_mut().unwrap().nodes[0].input[3] = "k".into();
    assert!(
        Session::builder()
            .commit_from_memory(&m.encode_to_vec())
            .is_err()
    );
}

fn cache_model(extra_input: (&str, i32, &[i64])) -> Model {
    let mut op = extension(
        "GroupQueryAttention",
        &["q", "k", "v", "past_k", "past_v", "lens", "total"],
        "out",
    );
    op.output.extend(["keys".into(), "values".into()]);
    op.attrs = vec![int("num_heads", 4), int("kv_num_heads", 2)];
    let mut m = encode(
        &[("q", 1, &[2, 1, 4]), ("lens", 6, &[2]), extra_input],
        vec![op],
        vec![
            floats("k", &[2, 1, 2], &[3., 6., 13., 16.]),
            floats("v", &[2, 1, 2], &[6., 9., 15., 20.]),
            floats(
                "past_k",
                &[2, 2, 2, 1],
                &[1., 2., 4., 5., 11., 12., 14., 15.],
            ),
            floats(
                "past_v",
                &[2, 2, 2, 1],
                &[0., 3., 3., 6., 11., 12., 14., 15.],
            ),
        ],
    );
    m.graph
        .as_mut()
        .unwrap()
        .outputs
        .extend(["keys", "values"].map(|name| Value {
            name: name.into(),
            ty: None,
        }));
    m
}

#[test]
fn cache_length_from_shape_is_checked_at_import() {
    for width in [2, 3] {
        let mut m = cache_model(("mask", 7, &[2, width]));
        let g = m.graph.as_mut().unwrap();
        g.initializers.push(integers("axis", &[1]).into());
        g.nodes.splice(
            0..0,
            [
                node("Shape", &["mask"], &["shape"]),
                node("Gather", &["shape", "axis"], &["width"]),
                node("Cast", &["width"], &["total"]).with_int("to", 6),
            ],
        );
        assert_eq!(Session::from_memory(&m.encode_to_vec()).is_ok(), width == 3);
    }
}

fn cache(backend: impl Backend + 'static) {
    let m = cache_model(("total", 6, &[]));
    let mut session = Session::builder()
        .with_backend(backend)
        .commit_from_memory(&m.encode_to_vec())
        .unwrap();
    let q = TensorRef::from_slice([2, 1, 4], &[0.; 8]).unwrap();
    let lens = TensorRef::from_i32_slice([2], &[2, 1]).unwrap();
    let mut feeds = inputs![q, lens, TensorRef::from_i32_slice([], &[2]).unwrap()];
    assert!(session.run(&feeds[..]).is_err());
    feeds[2].1 = TensorRef::from_i32_slice([], &[3]).unwrap();
    let out = session.run(feeds).unwrap();
    assert_eq!(out[0].as_slice(), [3., 3., 6., 6., 13., 13., 17., 17.]);
    assert_eq!(
        out[1].as_slice(),
        [1., 2., 3., 4., 5., 6., 11., 13., 0., 14., 16., 0.]
    );
    assert_eq!(
        out[2].as_slice(),
        [0., 3., 6., 3., 6., 9., 11., 15., 0., 14., 20., 0.]
    );
}

#[test]
fn cache_appends_at_each_sequence_length() {
    cache(Cpu::default());
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn cuda_cache_appends_at_each_sequence_length() {
    cache(crate::cuda::Cuda);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn gpu_cache_appends_at_each_sequence_length() {
    cache(crate::gpu::Wgpu);
}

#[test]
fn residual_normalization_exposes_sum_and_accepts_bias() -> crate::Result<()> {
    for with_bias in [false, true] {
        let mut op = extension(
            "SkipSimplifiedLayerNormalization",
            &["x", "skip", "scale"],
            "out",
        );
        if with_bias {
            op.input.push("bias".into());
        }
        op.output.extend(["".into(), "".into(), "sum".into()]);
        let mut model = encode(
            &[("x", 1, &[2, 2])],
            vec![op],
            vec![
                floats("skip", &[2, 2], &[-1., 1., 1., -1.]),
                floats("scale", &[2], &[0.5, 2.]),
                floats("bias", &[2], &[2., -2.]),
            ],
        );
        model.graph.as_mut().unwrap().outputs.push(Value {
            name: "sum".into(),
            ..Default::default()
        });
        let mut s = Session::from_memory(&model.encode_to_vec())?;
        let results = s.infer(&[2., 2., 3., 3.])?;
        let expected = if with_bias {
            [3., 1., 6., 0.]
        } else {
            [1., 3., 4., 2.]
        };
        assert_eq!(results["sum"].as_slice(), expected);
        for (x, y) in expected
            .as_chunks::<2>()
            .0
            .iter()
            .zip(results["out"].as_slice().as_chunks::<2>().0)
        {
            let rms = ((x[0] * x[0] + x[1] * x[1]) / 2.0_f32 + 1e-5).sqrt();
            assert!((y[0] - x[0] * 0.5 / rms).abs() < 1e-5);
            assert!((y[1] - x[1] * 2. / rms).abs() < 1e-5);
        }
    }
    Ok(())
}

#[test]
fn simplified_normalization_and_tanh_gelu() {
    let mut gelu = node("Gelu", &["norm"], &["out"]);
    gelu.attrs.push(Attr {
        name: "approximate".into(),
        s: b"tanh".to_vec(),
        ..Default::default()
    });
    let mut m = encode(
        &[("input", 1, &[1, 2])],
        vec![
            node(
                "SimplifiedLayerNormalization",
                &["input", "scale"],
                &["norm"],
            ),
            gelu,
        ],
        vec![floats("scale", &[2], &[2., -3.])],
    );
    let mut session = Session::builder()
        .commit_from_memory(&m.encode_to_vec())
        .unwrap();
    let x = TensorRef::from_slice([1, 2], &[3., 4.]).unwrap();
    let out = session.run(inputs![x]).unwrap();
    for (&actual, value) in out[0].as_slice().iter().zip([6., -12.]) {
        let z = value / 12.50001f32.sqrt();
        let expected = 0.5 * z * (1. + (0.7978846 * (z + 0.044715 * z * z * z)).tanh());
        assert!((actual - expected).abs() < 2e-6);
    }
    m.graph.as_mut().unwrap().nodes[1].attrs[0].s = b"unknown".to_vec();
    assert!(
        Session::builder()
            .commit_from_memory(&m.encode_to_vec())
            .is_err()
    );
}

#[test]
fn repeated_head_uses_the_original_key_and_value_rows() {
    // Two batches, two heads, two positions. A true broadcast can share
    // K/V storage without mixing different batches or positions.
    let mut transpose = node("Transpose", &["heads"], &["order"]);
    transpose.attrs.push(Attr {
        name: "perm".into(),
        ints: vec![0, 2, 1, 3],
        ..Default::default()
    });
    let mut op = extension(
        "MultiHeadAttention",
        &["q", "kv", "kv", "", "", "mask"],
        "out",
    );
    op.attrs.push(int("num_heads", 2));
    let m = encode(
        &[("q", 1, &[2, 2, 4]), ("x", 1, &[2, 1, 1, 2, 2])],
        vec![
            node("Expand", &["x", "expanded"], &["rows"]),
            node("Reshape", &["rows", "head_shape"], &["heads"]),
            transpose,
            node("Reshape", &["order", "kv_shape"], &["kv"]),
            op,
        ],
        vec![
            integers("expanded", &[2, 1, 2, 2, 2]),
            integers("head_shape", &[2, 2, 2, 2]),
            integers("kv_shape", &[2, 2, 4]),
            floats("mask", &[2, 2, 2, 2], &[0.; 16]),
        ],
    )
    .encode_to_vec();
    let (plan, _, _) = crate::import::load(&m, None).unwrap();
    assert!(matches!(
        plan.steps.last().unwrap().op,
        crate::backend::Op::MultiHeadAttention {
            heads: 2,
            kv_heads: 1,
            ..
        }
    ));
    assert!(!plan.steps.iter().any(|s| matches!(
        s.op,
        crate::backend::Op::Remap { .. } | crate::backend::Op::Permute { .. }
    )));
    let mut session = Session::builder().commit_from_memory(&m).unwrap();
    let q = TensorRef::from_slice([2, 2, 4], &[0.; 16]).unwrap();
    let x = TensorRef::from_slice([2, 1, 1, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]).unwrap();
    let out = session.run(inputs![q, x]).unwrap();
    assert_eq!(
        out[0].as_slice(),
        [
            2., 3., 2., 3., 2., 3., 2., 3., 6., 7., 6., 7., 6., 7., 6., 7.
        ]
    );
}

#[test]
fn rejects_empty_rotation_tables_at_load_time() {
    for shape in [[1, 0], [0, 1]] {
        let m = encode(
            &[("x", 1, &[1, 1, 2]), ("index", 7, &[1, 1])],
            vec![extension(
                "RotaryEmbedding",
                &["x", "index", "cos", "sin"],
                "out",
            )],
            vec![floats("cos", &shape, &[]), floats("sin", &shape, &[])],
        );
        assert!(
            Session::builder()
                .commit_from_memory(&m.encode_to_vec())
                .is_err()
        );
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn cuda_attention_prefill_without_past_uses_the_last_channel() -> crate::Result<()> {
    let mut op = extension(
        "GroupQueryAttention",
        &["q", "k", "v", "", "", "lens", "total"],
        "out",
    );
    op.attrs = vec![int("num_heads", 4), int("kv_num_heads", 2)];
    let m = encode(
        &[
            ("q", 1, &[1, 2, 1024]),
            ("k", 1, &[1, 2, 512]),
            ("v", 1, &[1, 2, 512]),
            ("lens", 6, &[1]),
            ("total", 6, &[]),
        ],
        vec![op],
        vec![],
    );
    let mut session = Session::builder()
        .with_backend(crate::cuda::Cuda)
        .commit_from_memory(&m.encode_to_vec())?;
    // At width 256 only the last lane contributes, scaled by 1/16.
    let mut q = [0.; 2048];
    for (head, row) in q.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        row[255] = if head.is_multiple_of(2) { 16. } else { -16. };
    }
    let mut k = [0.; 1024];
    k[767] = 1.;
    k[1023] = -1.;
    let v: Vec<_> = (0..1024).map(|i| (1 + i / 256) as f32).collect();
    let out = session.run(inputs![
        TensorRef::from_slice([1, 2, 1024], &q)?,
        TensorRef::from_slice([1, 2, 512], &k)?,
        TensorRef::from_slice([1, 2, 512], &v)?,
        TensorRef::from_i32_slice([1], &[1])?,
        TensorRef::from_i32_slice([], &[2])?,
    ])?;
    assert_eq!(out[0].shape(), [1, 2, 1024]);
    for (i, row) in out[0].as_slice().as_chunks::<256>().0.iter().enumerate() {
        let first = (1 + i % 4 / 2) as f32;
        let score: f32 = if matches!(i % 4, 0 | 3) { 1. } else { -1. };
        let expected = if i < 4 {
            first
        } else {
            first + 2. / (1. + (-score).exp())
        };
        assert!(row.iter().all(|x| (x - expected).abs() < 1e-5), "row {i}");
    }
    Ok(())
}
