use super::*;

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn dynamic_product_stripes_and_panels() -> Result<()> {
    // Narrow batch, shared weights, broadcast left, partial wide panels,
    // tiny reduction, and two biased rank-two products.
    for (a, b, m, k, n, gemm) in [
        (3usize, 3usize, 37usize, 29usize, 19usize, false),
        (4, 1, 1, 67, 140, false),
        (2, 1, 19, 128, 65, false),
        (1, 3, 37, 17, 18, false),
        (2, 2, 35, 33, 67, false),
        (2, 2, 19, 7, 12, false),
        (1, 1, 1, 128, 130, true),
        (1, 1, 33, 3888, 71, true),
        (1, 1, 39, 89, 68, true),
    ] {
        let dims = |batch, rows, cols| {
            let mut v = vec![rows as i64, cols as i64];
            if !gemm {
                v.insert(0, batch as i64);
            }
            v
        };
        let data = |len, seed: usize| {
            (0..len)
                .map(|i| ((i * 13 + seed) % 31) as f32 / 37. - 0.4)
                .collect::<Vec<_>>()
        };
        let w = data(b * k * n, 5);
        let bias = data(n, 2);
        let mut initializers = vec![real("w", &dims(b, k, n), w.clone())];
        let op = if gemm {
            initializers.push(real("bias", &[n as i64], bias.clone()));
            node("Gemm", &["x", "w", "bias"], &["y"])
        } else {
            node("MatMul", &["x", "w"], &["y"])
        };
        let shape = dims(a, m, k);
        let mut session = open(Graph {
            inputs: vec![value("x", 1, &shape)],
            initializers,
            nodes: vec![op, node("NonZero", &["x"], &["nz"])],
            outputs: vec![
                value("y", 1, &dims(a.max(b), m, n)),
                value("nz", 7, &[shape.len() as i64, -1]),
            ],
            ..Default::default()
        })?;
        for seed in [3, 7] {
            let x = data(a * m * k, seed);
            let result = session.infer(&x)?;
            let out = result["y"].as_slice();
            assert_eq!(out.len(), a.max(b) * m * n);
            for (i, &got) in out.iter().enumerate() {
                let row = i / n % (a * m);
                let weight = i / (m * n) % b * k * n + i % n;
                let mut sum = 0.0f32;
                for d in 0..k {
                    sum = x[row * k + d].mul_add(w[weight + d * n], sum);
                }
                if m >= 8 && n >= 8 && k >= 8 {
                    for _ in k..k.next_multiple_of(8) {
                        sum = 0.0f32.mul_add(0.0, sum);
                    }
                }
                if gemm {
                    sum += bias[i % n];
                }
                assert_eq!(got.to_bits(), sum.to_bits(), "{a}/{b} {m}x{k}x{n} at {i}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn attention_rechecks_dynamic_head_sizes_and_respects_visible_scores() -> Result<()> {
    fn graph(expose: bool) -> Graph {
        let weights = |name, shape: &[i64], seed| {
            let len = shape.iter().product::<i64>();
            real(
                name,
                shape,
                (0..len)
                    .map(|i| ((i * seed % 59) as f32 - 29.) / 32.)
                    .collect(),
            )
        };
        let gather = |name, axis, dst| {
            let mut op = node("Gather", &[name, "ids"], &[dst]);
            op.attrs.push(Attr {
                name: "axis".into(),
                i: axis,
                ..Default::default()
            });
            op
        };
        let mut outputs = vec![value("y", 1, &[3, 7, 19]), value("context", 1, &[3, 7, 19])];
        if expose {
            outputs.push(value("probs", 1, &[3, 7, -1]));
        }
        Graph {
            inputs: vec![value("mask", 1, &[1025])],
            initializers: vec![
                weights("q", &[3, 7, 13], 3),
                weights("keys", &[3, 13, 1025], 13),
                weights("values", &[3, 1025, 19], 19),
                ints("flat", &[1], &[-1]),
                real("scale", &[], vec![0.31]),
            ],
            nodes: vec![
                node("NonZero", &["mask"], &["coords"]),
                node("Reshape", &["coords", "flat"], &["ids"]),
                gather("keys", 2, "k"),
                gather("values", 1, "v"),
                node("MatMul", &["q", "k"], &["scores"]),
                node("Mul", &["scores", "scale"], &["scaled"]),
                node("Softmax", &["scaled"], &["probs"]),
                node("MatMul", &["probs", "v"], &["context"]),
                node("Add", &["context", "scale"], &["y"]),
            ],
            outputs,
            ..Default::default()
        }
    }

    let mut fused = open(graph(false))?;
    let mut separate = open(graph(true))?;
    let mut cpu = Session::from_memory(&model(graph(true)))?;
    // Each run changes the actual number of keys. Alternate between the
    // short, tiled and oversized paths in a single captured CUDA graph.
    for n in [19, 129, 1025, 1024, 17, 128, 501] {
        if n == 1025 {
            assert!(fused.infer(&[0.; 1025]).is_err());
        }
        let x: Vec<_> = (0..1025)
            .map(|i| f32::from((i * 13 % 1025 < n) as u8))
            .collect();
        let a = fused.infer(&x)?;
        let b = separate.infer(&x)?;
        let reference = cpu.infer(&x)?;
        assert_eq!(b["probs"].shape(), [3, 7, n]);
        assert_eq!(a["y"].shape(), [3, 7, 19]);
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(a["context"].as_slice()),
            bytemuck::cast_slice::<f32, u32>(b["context"].as_slice()),
            "keys={n}"
        );
        for (&v, &expected) in a["y"].as_slice().iter().zip(reference["y"].as_slice()) {
            assert!((v - expected).abs() < 3e-5, "keys={n}, {v} vs {expected}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn attention_pairs_match_separate_cuda_across_widths_and_partial_tiles() -> Result<()> {
    fn graph(expose_probs: bool) -> Graph {
        let weights = |name, shape: &[i64], seed| {
            let len = shape.iter().product::<i64>();
            let data = (0..len)
                .map(|i| ((i * seed % 71) as f32 - 35.) / 53.)
                .collect();
            real(name, shape, data)
        };
        let select = |name, axis, dst| {
            let mut op = node("Gather", &[name, "ids"], &[dst]);
            op.attrs.push(Attr {
                name: "axis".into(),
                i: axis,
                ..Default::default()
            });
            op
        };
        let mut outputs = vec![value("y", 1, &[3, 1003, -1])];
        if expose_probs {
            outputs.push(value("probs", 1, &[3, 1003, 153]));
        }
        Graph {
            inputs: vec![value("mask", 1, &[65])],
            initializers: vec![
                weights("queries", &[3, 1003, 65], 17),
                weights("keys", &[3, 65, 153], 9),
                weights("values", &[3, 153, 65], 23),
                ints("flat", &[1], &[-1]),
                real("scale", &[], vec![-0.17]),
            ],
            nodes: vec![
                node("NonZero", &["mask"], &["coords"]),
                node("Reshape", &["coords", "flat"], &["ids"]),
                select("queries", 2, "q"),
                select("keys", 1, "k"),
                select("values", 2, "v"),
                node("MatMul", &["q", "k"], &["scores"]),
                node("Mul", &["scores", "scale"], &["scaled"]),
                node("Softmax", &["scaled"], &["probs"]),
                node("MatMul", &["probs", "v"], &["y"]),
            ],
            outputs,
            ..Default::default()
        }
    }

    // Three heads and 1003 rows force block reuse on a two-block-per-SM grid.
    // The last tile contains only three live rows. Publishing the probabilities
    // disables the fusion in the control graph.
    let mut fused = open(graph(false))?;
    let mut separate = open(graph(true))?;
    for width in [65, 17, 33, 64, 32, 7, 45, 65, 18] {
        let mask: Vec<_> = (0..65)
            .map(|i| f32::from((i * 19 % 65 < width) as u8))
            .collect();
        let a = fused.infer(&mask)?;
        let b = separate.infer(&mask)?;
        assert_eq!(a["y"].shape(), [3, 1003, width]);
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(a["y"].as_slice()),
            bytemuck::cast_slice::<f32, u32>(b["y"].as_slice()),
            "width {width}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn layer_norm_warp_matches_ordinary_fold_across_widths() -> Result<()> {
    let weights = |name, shape: &[i64], seed| {
        let n = shape.iter().product::<i64>();
        let data = (0..n)
            .map(|i| ((i * seed % 733) as f32 - 365.) / 127.)
            .collect();
        real(name, shape, data)
    };
    let mut gather = node("Gather", &["source", "ids"], &["x"]);
    gather.attrs.push(Attr {
        name: "axis".into(),
        i: 1,
        ..Default::default()
    });
    let mut session = open(Graph {
        inputs: vec![value("mask", 1, &[513])],
        initializers: vec![
            weights("source", &[1027, 513], 73),
            weights("gains", &[513], 13),
            weights("shifts", &[513], 11),
            ints("flat", &[1], &[-1]),
            ints("row", &[2], &[1, -1]),
        ],
        nodes: vec![
            node("NonZero", &["mask"], &["coords"]),
            node("Reshape", &["coords", "flat"], &["ids"]),
            gather,
            node("Gather", &["gains", "ids"], &["scale"]),
            node("Gather", &["shifts", "ids"], &["bias"]),
            // Identical values, but the rank-two bias requires the generic fold.
            node("Reshape", &["bias", "row"], &["b"]),
            node("LayerNormalization", &["x", "scale", "bias"], &["y"]),
            node("LayerNormalization", &["x", "scale", "b"], &["check"]),
        ],
        outputs: vec![value("y", 1, &[1027, -1]), value("check", 1, &[1027, -1])],
        ..Default::default()
    })?;

    for width in [
        513, 1, 31, 32, 33, 72, 127, 128, 129, 255, 256, 257, 511, 512, 513, 173,
    ] {
        let mask: Vec<_> = (0..513)
            .map(|i| f32::from((i * 17 % 513 < width) as u8))
            .collect();
        let result = session.infer(&mask)?;
        assert_eq!(result["y"].shape(), [1027, width]);
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(result["y"].as_slice()),
            bytemuck::cast_slice::<f32, u32>(result["check"].as_slice()),
            "width {width}"
        );
    }
    Ok(())
}
