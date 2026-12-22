use super::{declaration::*, model::*, plot, summary};

#[test]
fn summaries_handle_custom_ops_symbols_external_and_sparse_weights() {
    let mut model = Model {
        description: "A model\nwith \"notes\"".into(),
        ..Default::default()
    };
    model.metadata.insert("classes".into(), "α".repeat(150));
    let input = Value {
        name: "data".into(),
        ty: Some(Type {
            tensor: Some(Tensor {
                elem: 10,
                shape: Some(Shape {
                    dims: vec![
                        Dim {
                            symbol: Some("batch".into()),
                            ..Default::default()
                        },
                        Dim::default(),
                    ],
                }),
            }),
        }),
    };
    let mut graph = Graph {
        description: "α → β".into(),
        ..Default::default()
    };
    graph.inputs.extend([
        input,
        Value {
            name: "w".into(),
            ..Default::default()
        },
    ]);
    graph.weights.push(Weight {
        name: "w".into(),
        elem: 1,
        dims: vec![2, 3],
        location: 1,
    });
    graph.sparse.push(Sparse {
        values: Weight {
            name: "s".into(),
            elem: 10,
            dims: vec![2],
            ..Default::default()
        },
        indices: Weight {
            elem: 7,
            dims: vec![2],
            location: 1,
            ..Default::default()
        },
        dims: vec![100],
    });
    for domain in ["example", "ai.onnx", ""] {
        graph.nodes.push(Node {
            domain: domain.into(),
            op: "Add".into(),
            ..Default::default()
        });
    }
    let mut bytes = vec![];
    assert_eq!(graph.weight_count(), Some(8));
    summary::write(&mut bytes, &model, &graph, 1024, false).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    for field in [
        "Inputs (1)",
        "float16 [batch, ?]",
        "Stored values     8",
        "Initializer data  44 bytes",
        "External tensors  2",
        "2 distinct",
        "example::Add",
        "… (--full)",
    ] {
        assert!(text.contains(field), "{text}");
    }
    assert_eq!(element(999), "unknown(999)");
    let mut bytes = vec![];
    summary::write(&mut bytes, &model, &graph, 1024, true).unwrap();
    assert!(String::from_utf8(bytes).unwrap().contains(&"α".repeat(150)));

    let report = summary::report(&model, &graph, 1024, true);
    assert_eq!(report["model_description"], model.description);
    assert_eq!(report["graph_description"], graph.description);
    assert_eq!(report["metadata"]["classes"], "α".repeat(150));
    assert_eq!(
        report["inputs"][0]["shape"],
        serde_json::json!(["batch", null])
    );
    assert_eq!(report["operators"][0]["count"], 2);
    assert_eq!(report["operators"][0]["domain"], "");
    assert_eq!(report["operators"][1]["domain"], "example");
    assert_eq!(report["nodes"][1]["domain"], "ai.onnx");
    assert_eq!(report["initializer_bytes"], 44);
    assert_eq!(report["external_tensors"], 2);
    let sparse = &report["largest_initializers"][1];
    assert_eq!(sparse["bytes"], 20);
    assert_eq!(sparse["shape"], serde_json::json!([100]));
    assert_eq!(sparse["stored_values"], 2);
    assert_eq!(sparse["external"], true);
    assert_eq!(sparse["sparse"], true);
}

#[test]
fn json_preserves_unknowns_and_ranks_only_known_sizes() {
    let output = |name: &str, shape| Value {
        name: name.into(),
        ty: Some(Type {
            tensor: Some(Tensor { elem: 999, shape }),
        }),
    };
    let mut graph = Graph::default();
    graph.outputs.extend([
        output("rank?", None),
        output("scalar", Some(Shape::default())),
    ]);
    for (name, elem) in [
        ("s", 8),
        ("e", 1),
        ("d", 1),
        ("c", 1),
        ("b", 1),
        ("a", 1),
        ("x", 2),
    ] {
        graph.weights.push(Weight {
            name: name.into(),
            elem,
            ..Default::default()
        });
    }
    let result = summary::report(&Model::default(), &graph, 0, true);
    assert!(result["outputs"][0]["shape"].is_null());
    assert_eq!(result["outputs"][0]["element_type_id"], 999);
    assert_eq!(result["outputs"][1]["shape"], serde_json::json!([]));
    assert!(result["initializer_bytes"].is_null());
    let largest = result["largest_initializers"].as_array().unwrap();
    assert_eq!(largest.len(), 5);
    assert_eq!(largest[0]["name"], "a");
    assert_eq!(largest[4]["name"], "e");
}

#[test]
fn focus_follows_one_tensor_across_fanout_or_selects_a_unique_node() {
    let mut graph = Graph::default();
    for (name, input, output) in [
        ("first", "x", "mid"),
        ("dup", "mid", "a"),
        ("dup", "mid", "b"),
        ("last", "a", "y"),
    ] {
        graph.nodes.push(Node {
            name: name.into(),
            op: "Abs".into(),
            inputs: vec![input.into()],
            outputs: vec![output.into()],
            ..Default::default()
        });
    }
    let render = |name| {
        let selection = plot::focus(&graph, name).unwrap();
        let mut bytes = vec![];
        plot::write(&mut bytes, &graph, Some(&selection)).unwrap();
        String::from_utf8(bytes).unwrap()
    };
    let mid = render("mid");
    assert!(mid.contains("first"));
    assert_eq!(mid.matches("dup").count(), 2);
    assert!(!mid.contains("last"));
    assert!(mid.contains("penwidth=3"));
    assert_eq!(render("last").matches("Abs").count(), 1);
    assert!(plot::focus(&graph, "dup").is_err());
}

#[test]
fn weight_count_treats_scalars_as_one_and_rejects_bad_totals() {
    let count = |dims: Vec<Vec<i64>>| {
        Graph {
            weights: dims
                .into_iter()
                .map(|dims| Weight {
                    dims,
                    ..Weight::default()
                })
                .collect(),
            ..Graph::default()
        }
        .weight_count()
    };
    assert_eq!(count(vec![vec![], vec![2, 3], vec![0]]), Some(7));
    assert_eq!(count(vec![vec![-1]]), None);
    assert_eq!(count(vec![vec![i64::MAX, 3]]), None);
    assert_eq!(count(vec![vec![i64::MAX, 2], vec![2]]), None);
}

#[test]
fn initializer_size_respects_packing_and_unknowns() {
    let size = |elem, dims| {
        Weight {
            elem,
            dims,
            ..Weight::default()
        }
        .bytes()
    };
    assert_eq!(size(1, vec![]), Some(4));
    assert_eq!(size(21, vec![3]), Some(2));
    assert_eq!(size(26, vec![5]), Some(2));
    assert_eq!(size(27, vec![5]), Some(4));
    assert_eq!(size(8, vec![4]), None);
    assert_eq!(size(999, vec![4]), None);
    assert_eq!(size(1, vec![-1]), None);
    assert_eq!(size(1, vec![i64::MAX]), None);
}

#[test]
fn dot_escapes_labels_and_skips_empty_optional_inputs() {
    let node = Node {
        name: "a\"b\\c\nline 2".into(),
        op: "Test".into(),
        inputs: vec!["x".into(), String::new(), "x".into()],
        outputs: vec!["y".into()],
        ..Default::default()
    };
    let mut bytes = vec![];
    plot::write(
        &mut bytes,
        &Graph {
            nodes: vec![node],
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.contains(r#"Test\na\"b\\c\nline 2"#), "{text}");
    assert_eq!(text.matches("v0 -> n0").count(), 2);
    assert_eq!(text.matches("->").count(), 3);
}
