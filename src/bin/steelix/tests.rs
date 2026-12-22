use super::{declaration::*, model::*, plot, summary};

#[test]
fn summaries_handle_custom_ops_symbols_external_and_sparse_weights() {
    let mut model = Model::default();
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
    let mut graph = Graph::default();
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
    graph.nodes.push(Node {
        domain: "example".into(),
        op: "Add".into(),
        ..Default::default()
    });
    graph.nodes.push(Node {
        op: "Add".into(),
        ..Default::default()
    });
    let mut bytes = vec![];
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
    )
    .unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.contains(r#"Test\na\"b\\c\nline 2"#), "{text}");
    assert_eq!(text.matches("v0 -> n0").count(), 2);
    assert_eq!(text.matches("->").count(), 3);
}
