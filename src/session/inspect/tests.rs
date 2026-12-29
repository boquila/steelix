use super::*;
use Dimension::{Known, Symbol, Unknown};

fn value(name: &str, elem: i32, dims: Option<Vec<Dim>>) -> Value {
    Value {
        name: name.into(),
        ty: Some(Type {
            tensor: Some(Tensor {
                elem,
                shape: dims.map(|dims| Shape { dims }),
            }),
        }),
    }
}

fn read(graph: Graph) -> Result<ModelInfo> {
    Session::inspect_from_memory(
        &Header {
            graphs: vec![graph],
            ..Default::default()
        }
        .encode_to_vec(),
    )
}

#[test]
fn declarations_preserve_type_rank_order_and_symbols() {
    let dims = vec![
        Dim {
            value: None,
            symbol: Some("N".into()),
        },
        Dim {
            value: Some(0),
            symbol: None,
        },
        Dim::default(),
    ];
    let info = read(Graph {
        weights: vec![Weight { name: "w".into() }],
        sparse: vec![Sparse {
            values: Weight { name: "s".into() },
        }],
        inputs: vec![
            value("x", 1, Some(dims)),
            value("w", 1, None),
            value("s", 1, None),
            value("ids", 7, None),
        ],
        outputs: vec![value("ok", 9, Some(vec![])), value("n", 6, None)],
        ..Default::default()
    })
    .unwrap();
    assert_eq!(info.inputs.len(), 2);
    assert_eq!(info.inputs[0].name, "x");
    assert_eq!(info.inputs[0].element_type, ElementType::Float32);
    assert_eq!(
        info.inputs[0].shape,
        Some(vec![Symbol("N".into()), Known(0), Unknown])
    );
    assert_eq!(info.inputs[1].name, "ids");
    assert_eq!(info.inputs[1].element_type, ElementType::Int64);
    assert_eq!(info.inputs[1].shape, None);
    assert_eq!(info.outputs[0].element_type, ElementType::Bool);
    assert_eq!(info.outputs[0].shape, Some(vec![]));
    assert_eq!(info.outputs[1].element_type, ElementType::Int32);
}

#[test]
fn skips_node_and_weight_contents() {
    // Opaque node body, weight "w" with malformed packed floats, then
    // ValueInfoProto for a scalar FP32 output named "w".
    let graph = b"\x0a\x01\xff\x2a\x06\x42\x01w\x22\x01\xff\
                  \x62\x0b\x0a\x01w\x12\x06\x0a\x04\x08\x01\x12\x00";
    let mut model = vec![0x3a, graph.len() as u8];
    model.extend_from_slice(graph);
    let info = Session::inspect_from_memory(&model).unwrap();
    assert!(info.inputs.is_empty());
    assert_eq!(info.outputs[0].name, "w");
    assert_eq!(info.outputs[0].shape, Some(vec![]));
    model.pop();
    assert!(Session::inspect_from_memory(&model).is_err());
}

#[test]
fn rejects_ambiguous_names_and_types() {
    let x = || value("x", 1, None);
    for inputs in [
        vec![x(), x()],
        vec![value("", 1, None)],
        vec![value("x", 0, None)],
        vec![value("x", 999, None)],
        vec![Value {
            name: "x".into(),
            ty: None,
        }],
    ] {
        assert!(
            read(Graph {
                inputs,
                ..Default::default()
            })
            .is_err()
        );
    }
    for (n, symbol) in [(-1, None), (1, Some("N".into()))] {
        let dim = Dim {
            value: Some(n),
            symbol,
        };
        assert!(
            read(Graph {
                outputs: vec![value("y", 1, Some(vec![dim]))],
                ..Default::default()
            })
            .is_err()
        );
    }
    assert!(
        read(Graph {
            weights: vec![Weight { name: "w".into() }, Weight { name: "w".into() }],
            ..Default::default()
        })
        .is_err()
    );
    assert!(Session::inspect_from_memory(&[0x3a, 0, 0x3a, 0]).is_err());
}
