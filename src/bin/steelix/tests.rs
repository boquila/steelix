use super::{declaration::*, model::*, plot, summary};
use prost::{
    Message,
    encoding::{bytes, float, int32, int64, string},
};

fn summary_text(model: &Model, graph: &Graph, full: bool) -> String {
    let mut bytes = vec![];
    summary::write(&mut bytes, model, graph, 1024, full).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn focused_dot(graph: &Graph, name: &str) -> String {
    let selection = plot::focus(graph, name).unwrap();
    let mut bytes = vec![];
    plot::write(&mut bytes, graph, Some(&selection)).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn external_files_are_deduplicated_and_include_sparse_indices() {
    let external = |file: &str| {
        let mut wire = vec![];
        int32::encode(14, &1, &mut wire);
        for (key, value) in [("location", file), ("private", "secret")] {
            // Protobuf fields can be in either order. The value comes first here.
            let mut field = vec![];
            string::encode(2, &value.to_owned(), &mut field);
            string::encode(1, &key.to_owned(), &mut field);
            bytes::encode(13, &field, &mut wire);
        }
        Weight::decode(wire.as_slice()).unwrap()
    };
    for other in ["a", "b", "", &"x".repeat(65_537)] {
        let mut duplicate = external("a");
        duplicate.external.extend(external(other).external);
        assert!(duplicate.external_file().is_none());
    }
    let mut graph = Graph::default();
    graph
        .weights
        .extend(["f", "b", "c", "a", "d", ""].map(external));
    graph.sparse.push(Sparse {
        values: external("a"),
        indices: external("e"),
        dims: vec![100],
    });
    let compact = summary_text(&Model::default(), &graph, false);
    assert!(compact.contains("Declared files    6\n  a\n  b\n  c\n  d\n  e\n  … 1 more (--full)"));
    assert!(compact.contains("Unknown locations  1"));
    let full = summary_text(&Model::default(), &graph, true);
    assert!(full.contains("  e\n  f\n"));
    assert!(!full.contains("secret"));
}

#[test]
fn focused_plots_show_short_settings_and_skip_large_payloads() {
    let mut wire = vec![];
    let mut add = |name: &str, kind, value: &[u8]| {
        let mut field = vec![];
        string::encode(1, &name.into(), &mut field);
        int32::encode(20, &kind, &mut field);
        field.extend_from_slice(value);
        bytes::encode(5, &field, &mut wire);
    };
    add("axis", 2, b"\x18\x00");
    add("alpha", 1, b"\x15\0\0\0\0");
    add("mode", 3, b"\x22\x07nearest");
    add("axes", 7, b"\x40\x01\x42\x02\x00\x02"); // Mixed unpacked and packed values.
    let mut data = vec![];
    float::encode_packed(
        7,
        &[0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        &mut data,
    );
    add("scales", 6, &data);
    data.clear();
    int64::encode_packed(8, &[1; 1000], &mut data);
    add("long", 7, &data);
    data.clear();
    bytes::encode(4, &vec![b'a'; 257], &mut data);
    add("long_text", 3, &data);
    add("tensor", 4, b"\x2a\x01\xff"); // A deliberately opaque TensorProto.
    // Focus both nodes so each has room for three settings.
    let mut first = Node::decode(wire.as_slice()).unwrap();
    first.outputs.push("mid".into());
    let second = Node {
        inputs: vec!["mid".into()],
        attributes: first.attributes.split_off(3),
        ..Default::default()
    };
    let graph = Graph {
        nodes: vec![first, second],
        ..Default::default()
    };
    let dot = focused_dot(&graph, "mid");
    for setting in [
        "axis=0",
        "alpha=0.0",
        r#"mode=\"nearest\""#,
        "axes=[1, 0, 2]",
        "scales=[0.5, NaN, inf, -inf]",
    ] {
        assert!(dot.contains(setting), "{dot}");
    }
    for omitted in ["long=", "long_text=", "tensor="] {
        assert!(!dot.contains(omitted), "{dot}");
    }
}

#[test]
fn summary_counts_nested_graphs_once_without_adding_their_weights() {
    let wrap = |op: &str, tag, body: Graph| {
        let mut attr = vec![];
        prost::encoding::message::encode(tag, &body, &mut attr);
        let mut wire = vec![];
        string::encode(4, &op.to_owned(), &mut wire);
        bytes::encode(5, &attr, &mut wire);
        Graph {
            nodes: vec![Node::decode(wire.as_slice()).unwrap()],
            ..Default::default()
        }
    };
    let body = Graph {
        nodes: vec![Node {
            op: "Min".into(),
            ..Default::default()
        }],
        weights: vec![Weight {
            dims: vec![4],
            ..Default::default()
        }],
        ..Default::default()
    };
    // AttributeProto.g (6) and AttributeProto.graphs (11).
    let graph = wrap("Branches", 11, wrap("Loop", 6, body));
    let text = summary_text(&Model::default(), &graph, false);
    assert!(text.contains("Operators (3 total, 3 distinct)"));
    assert!(text.contains("Subgraph nodes    2"));
    assert!(text.contains("1  Min"));
    assert!(text.contains("Stored values     0"));
}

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
        ..Default::default()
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
    assert_eq!(graph.weight_count(), Some(8));
    let text = summary_text(&model, &graph, false);
    for field in [
        r#"A model\nwith "notes""#,
        "α → β",
        "Inputs (1)",
        "float16 [batch, ?]",
        "Stored values     8",
        "Initializer data  44 bytes",
        "External tensors  2",
        "20 bytes  s  float16 [100]",
        "2 distinct",
        "2  Add",
        "example::Add",
        "… (--full)",
    ] {
        assert!(text.contains(field), "{text}");
    }
    assert!(summary_text(&model, &graph, true).contains(&"α".repeat(150)));
}

#[test]
fn summary_preserves_unknowns_and_ranks_only_known_sizes() {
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
    let text = summary_text(&Model::default(), &graph, false);
    assert!(text.contains("rank?  unknown(999) ?"));
    assert!(text.contains("scalar  unknown(999) []"));
    assert!(text.contains("Initializer data  ?"));
    let largest: Vec<_> = text
        .lines()
        .filter_map(|row| row.split_once(" bytes  ").map(|(_, label)| label))
        .collect();
    assert_eq!(
        largest,
        ["a", "b", "c", "d", "e"].map(|name| format!("{name}  float32 []"))
    );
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
    let mid = focused_dot(&graph, "mid");
    assert!(mid.contains("first"));
    assert_eq!(mid.matches("dup").count(), 2);
    assert!(!mid.contains("last"));
    assert!(mid.contains("penwidth=3"));
    assert_eq!(focused_dot(&graph, "last").matches("Abs").count(), 1);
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
