use super::*;

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn loop_squared_distance_broadcast_and_noncontiguous_axes() -> Result<()> {
    for (axes, dims) in [(vec![-1], vec![2, 3]), (vec![0, 2], vec![3])] {
        let mut sum = node("ReduceSum", &["square", "axes"], &["distance"]);
        sum.attrs.push(Attr {
            name: "keepdims".into(),
            i: 0,
            ..Default::default()
        });
        let body = Graph {
            inputs: vec![
                value("i", 7, &[]),
                value("condition", 9, &[]),
                value("prior", 1, &dims),
            ],
            nodes: vec![
                node("Gather", &["centers", "i"], &["center"]),
                node("Sub", &["x", "center"], &["delta"]),
                node("Pow", &["delta", "two"], &["square"]),
                sum,
                node("Add", &["prior", "distance"], &["next"]),
            ],
            outputs: vec![value("condition", 9, &[]), value("next", 1, &dims)],
            ..Default::default()
        };
        let mut repeat = node("Loop", &["steps", "", "initial"], &["y"]);
        repeat.attrs.push(Attr {
            name: "body".into(),
            g: Some(Box::new(body)),
            ..Default::default()
        });
        let bytes = model(Graph {
            inputs: vec![value("x", 1, &[2, 3, 7])],
            initializers: vec![
                int("steps", 3),
                real("two", &[], vec![2.]),
                ints("axes", &[axes.len() as i64], &axes),
                real(
                    "initial",
                    &dims,
                    vec![0.; dims.iter().product::<i64>() as usize],
                ),
                real("centers", &[3, 7], (0..21).map(|i| i as f32 - 8.).collect()),
            ],
            nodes: vec![repeat],
            outputs: vec![value("y", 1, &dims)],
            ..Default::default()
        });
        let mut cpu = Session::from_memory(&bytes)?;
        let mut gpu = open_cuda(&bytes)?;
        for shift in [-3., 12.] {
            let x = std::array::from_fn::<_, 42, _>(|i| i as f32 + shift);
            let reference = cpu.infer(&x)?;
            let got = gpu.infer(&x)?;
            assert_eq!(got["y"].shape(), reference["y"].shape());
            assert_eq!(got["y"].as_slice(), reference["y"].as_slice());
        }
    }
    Ok(())
}

fn sampling_graph(rows: usize, masked: bool, last: bool, count: i64) -> Graph {
    let n = rows as i64;
    let mut reduce = node("ReduceSum", &["square", "columns"], &["dist"]);
    reduce.attrs.push(Attr {
        name: "keepdims".into(),
        i: 0,
        ..Default::default()
    });
    let mut body = Graph {
        inputs: vec![
            value("iteration", 7, &[]),
            value("running", 9, &[]),
            value("selected", 7, &[7]),
            value("center", 7, &[]),
            value("prior", 1, &[n]),
        ],
        outputs: vec![
            value("again", 9, &[]),
            value("list", 7, &[7]),
            value("next", 7, &[]),
            value("nearest", 1, &[n]),
        ],
        nodes: vec![
            node("Reshape", &["iteration", "single"], &["position"]),
            node("Reshape", &["center", "single"], &["item"]),
            node(
                "ScatterElements",
                &["selected", "position", "item"],
                &["list"],
            ),
            node("Gather", &["points", "center"], &["point"]),
            node("Sub", &["points", "point"], &["delta"]),
            node("Pow", &["delta", "two"], &["square"]),
            reduce,
            node("Min", &["prior", "dist"], &["nearest"]),
        ],
        ..Default::default()
    };
    let scores = if masked {
        body.nodes.push(node(
            "Where",
            &["enabled", "nearest", "missing"],
            &["filtered"],
        ));
        "filtered"
    } else {
        "nearest"
    };
    let mut argmax = node("ArgMax", &[scores], &["next"]);
    argmax.attrs.push(Attr {
        name: "keepdims".into(),
        i: 0,
        ..Default::default()
    });
    argmax.attrs.push(Attr {
        name: "select_last_index".into(),
        i: i64::from(last),
        ..Default::default()
    });
    body.nodes.push(argmax);
    body.nodes.push(node("Identity", &["running"], &["again"]));
    let mut sample = node(
        "Loop",
        &["count", "start", "empty", "zero", "initial"],
        &["indices", "index", "results"],
    );
    sample.attrs.push(Attr {
        name: "body".into(),
        g: Some(Box::new(body)),
        ..Default::default()
    });
    Graph {
        inputs: vec![value("points", 1, &[n, 3])],
        initializers: vec![
            int("count", count),
            int("zero", 0),
            ints("single", &[1], &[1]),
            ints("columns", &[1], &[-1]),
            ints("empty", &[7], &[-1; 7]),
            real("two", &[], vec![2.]),
            real("initial", &[n], vec![1000.; rows]),
            real("missing", &[], vec![-1.]),
            Tensor {
                name: "start".into(),
                dtype: 9,
                int32_data: vec![1],
                ..Default::default()
            }
            .into(),
            Tensor {
                name: "enabled".into(),
                dtype: 9,
                dims: vec![n],
                int32_data: (0..rows).map(|i| i32::from(i % 3 != 1)).collect(),
                ..Default::default()
            }
            .into(),
        ],
        nodes: vec![sample],
        outputs: vec![
            value("indices", 7, &[7]),
            value("index", 7, &[]),
            value("results", 1, &[n]),
        ],
        ..Default::default()
    }
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn farthest_point_sampling_preserves_ties_masks_and_the_unwritten_tail() -> Result<()> {
    for (n, mask, last, count) in [
        (31, false, false, 5),
        (271, true, false, 6),
        (15, true, true, 3),
        (2049, false, false, 3),
        (13, true, false, 0),
    ] {
        let bytes = model(sampling_graph(n, mask, last, count));
        let mut cuda = open_cuda(&bytes)?;
        let mut cpu = Session::from_memory(&bytes)?;
        for seed in [11usize, 0, 3] {
            let input: Vec<_> = (0..n * 3)
                .map(|i| ((i * seed % 71) as f32 - 24.) / 8.)
                .collect();
            let a = cuda.infer(&input)?;
            let b = cpu.infer(&input)?;
            for name in ["indices", "index"] {
                let (TensorData::Int64(x), TensorData::Int64(y)) = (a[name].data(), b[name].data())
                else {
                    panic!("expected INT64");
                };
                assert_eq!(x, y, "{name} size {n}");
            }
            assert_eq!(a["results"].as_slice(), b["results"].as_slice());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn sampling_matches_the_cuda_loop_when_half_ulps_break_a_tie() -> Result<()> {
    let graph = || sampling_graph(161, false, false, 1);
    let mut ordinary = graph();
    // Break the consecutive Sub/Pow/ReduceSum chain. The control must run
    // the original operators, including both the square and its reduction.
    let body = ordinary.nodes[0].attrs[0].g.as_deref_mut().unwrap();
    let at = body.nodes.iter().position(|n| n.op == "ReduceSum").unwrap();
    body.nodes[at].input[0] = "terms".into();
    body.nodes
        .insert(at, node("Identity", &["square"], &["terms"]));
    let mut general = open(ordinary)?;
    let mut sampled = open(graph())?;

    // Two terms of 2^-24 individually round away when added to 1 in FP32.
    // CUDA sums the rounded squares in FP64, preserving their combined bit.
    // The competing rows belong to different warps and different passes.
    let mut points = [0.0f32; 161 * 3];
    points[3] = 1.;
    points[160 * 3] = 1.;
    let tiny = 1.0 / 4096.;
    for (delta, winner) in [(tiny, 160i64), (0., 1), (tiny, 160)] {
        points[160 * 3 + 1..].fill(delta);
        let expected = general.infer(&points)?;
        let actual = sampled.infer(&points)?;
        for key in ["indices", "index"] {
            let (TensorData::Int64(a), TensorData::Int64(b)) =
                (actual[key].data(), expected[key].data())
            else {
                panic!("expected INT64")
            };
            assert_eq!(a, b);
            assert_eq!(a[0], if key == "index" { winner } else { 0 });
        }
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let distances = actual["results"].as_slice();
        assert_eq!(bits(distances), bits(expected["results"].as_slice()));
        assert_eq!(
            distances[160].to_bits(),
            1f32.to_bits() + u32::from(delta != 0.)
        );
    }
    Ok(())
}
