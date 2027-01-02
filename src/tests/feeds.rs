use super::*;
use std::{fs, path::PathBuf};

pub(super) fn graph(feeds: &[(&str, i32, &[i64])], nodes: Vec<Node>) -> Vec<u8> {
    let inputs = feeds
        .iter()
        .map(|&(name, elem, shape)| Value {
            name: name.into(),
            ty: Some(Type {
                tensor: Some(TensorType {
                    elem,
                    shape: Some(Shape {
                        dims: shape
                            .iter()
                            .map(|&n| Dim {
                                value: (n > 0).then_some(n),
                            })
                            .collect(),
                    }),
                }),
            }),
        })
        .collect();
    Model {
        graph: Some(Graph {
            nodes,
            inputs,
            outputs: vec![Value {
                name: "out".into(),
                ..Default::default()
            }],
            ..Default::default()
        }),
        opsets: vec![Opset {
            version: 19,
            ..Default::default()
        }],
        ..Default::default()
    }
    .encode_to_vec()
}

fn cast(input: &str, output: &str) -> Node {
    let mut op = node("Cast", &[input], &[output]);
    op.attrs.push(Attr {
        name: "to".into(),
        i: 1,
        ..Default::default()
    });
    op
}

fn difference() -> Vec<u8> {
    graph(
        &[("left", 7, &[-1, 2]), ("right", 7, &[-1, 2])],
        vec![
            node("Sub", &["left", "right"], &["delta"]),
            cast("delta", "out"),
        ],
    )
}

#[test]
fn empty_feeds_need_a_concrete_shape_and_take_no_space() -> crate::Result<()> {
    let mut concat = node("Concat", &["past", "new"], &["out"]);
    concat.attrs.push(Attr {
        name: "axis".into(),
        i: 1,
        ..Default::default()
    });
    let bytes = graph(
        &[("past", 1, &[2, -1, 3]), ("new", 1, &[2, 1, 3])],
        vec![concat],
    );
    assert!(Session::from_memory(&bytes).is_err());
    let mut session = Session::builder()
        .with_input_shapes([("past", [2, 0, 3])])
        .commit_from_memory(&bytes)?;
    let empty = TensorRef::from_slice([2, 0, 3], &[])?;
    let data = [1., 2., 3., 4., 5., 6.];
    let new = TensorRef::from_slice([2, 1, 3], &data)?;
    let result = session.run(inputs![empty, new])?;
    assert_eq!(result[0].as_slice(), data);
    assert_eq!(result[0].shape(), [2, 1, 3]);
    Ok(())
}

#[test]
fn matmul_over_an_empty_axis_leaves_only_the_bias() -> crate::Result<()> {
    let bytes = graph(
        &[("a", 1, &[2, -1]), ("b", 1, &[-1, 16]), ("bias", 1, &[16])],
        vec![
            node("MatMul", &["a", "b"], &["product"]),
            node("Add", &["product", "bias"], &["out"]),
        ],
    );
    let mut session = Session::builder()
        .with_input_shapes([("a", [2, 0]), ("b", [0, 16])])
        .commit_from_memory(&bytes)?;
    let result = session.run(inputs![
        TensorRef::from_slice([2, 0], &[])?,
        TensorRef::from_slice([0, 16], &[])?,
        TensorRef::from_slice([16], &[3.; 16])?
    ])?;
    assert_eq!(result[0].shape(), [2, 16]);
    assert_eq!(result[0].as_slice(), [3.; 32]);
    Ok(())
}

fn conditional_outputs(backend: impl Backend + 'static) -> crate::Result<()> {
    let output = |name: &str| Value {
        name: name.into(),
        ty: None,
    };
    let mut branch = node("If", &["flag"], &["out", "state"]);
    for (name, op, bias, width) in [
        ("then_branch", "Tanh", -1i8, 2),
        ("else_branch", "Reciprocal", 1i8, 1),
    ] {
        // The same index must look up a different row in each arm.
        let table = Tensor {
            name: "table".into(),
            dtype: 3,
            dims: vec![3, width],
            raw: vec![bias as u8; 3 * width as usize].into(),
            ..Default::default()
        };
        branch.attrs.push(Attr {
            name: name.into(),
            g: Some(Box::new(Graph {
                nodes: vec![
                    node("Gather", &["table", "idx"], &["row"]),
                    cast("row", "bias"),
                    node("Add", &["values", "bias"], &["sum"]),
                    node(op, &["sum"], &["a"]),
                    node("Neg", &["sum"], &["b"]),
                ],
                initializers: vec![table.into()],
                outputs: vec![output("a"), output("b")],
                ..Default::default()
            })),
            ..Default::default()
        });
    }
    let bytes = graph(
        &[("values", 1, &[1]), ("flag", 9, &[]), ("idx", 7, &[])],
        vec![branch],
    );
    let mut model = Model::decode(&*bytes)?;
    model.graph.as_mut().unwrap().outputs.push(output("state"));
    let mut session = Session::builder()
        .with_backend(backend)
        .commit_from_memory(&model.encode_to_vec())?;
    assert_eq!(session.outputs()[1].shape(), [0]);
    for flag in [true, false, true] {
        let condition = [flag];
        let result = session.run(inputs![
            "flag" => TensorRef::from_bool_slice([], &condition)?,
            "idx" => TensorRef::from_i64_slice([], &[1])?,
            "values" => TensorRef::from_slice([1], &[3.])?
        ])?;
        let width = if flag { 2 } else { 1 };
        let expected = if flag { 2.0_f32.tanh() } else { 0.25 };
        assert_eq!(result["out"].shape(), [width]);
        assert!(
            result["out"]
                .as_slice()
                .iter()
                .all(|v| (v - expected).abs() < 1e-6)
        );
        assert_eq!(
            result["state"].as_slice(),
            vec![if flag { -2. } else { -4. }; width]
        );
    }
    Ok(())
}

#[test]
fn missing_external_weights_only_disable_the_selected_branch() -> crate::Result<()> {
    let mut branch = node("If", &["flag"], &["out"]);
    for (name, needs_file) in [("then_branch", true), ("else_branch", false)] {
        let mut weight = floats("bias", &[1], &[2.]);
        if needs_file {
            weight.floats.clear();
            weight.location = 1;
            weight.external.push(crate::onnx::StringEntry {
                key: "location".into(),
                value: "absent.bin".into(),
            });
        }
        branch.attrs.push(Attr {
            name: name.into(),
            g: Some(Box::new(Graph {
                nodes: vec![node("Add", &["x", "bias"], &["sum"])],
                initializers: vec![weight.into()],
                outputs: vec![Value {
                    name: "sum".into(),
                    ty: None,
                }],
                ..Default::default()
            })),
            ..Default::default()
        });
    }
    let bytes = graph(&[("x", 1, &[1]), ("flag", 9, &[])], vec![branch]);
    let mut session = Session::from_memory(&bytes)?;
    for flag in [false, true, false] {
        let flag_data = [flag];
        let result = session.run(inputs![
            "x" => TensorRef::from_slice([1], &[3.])?,
            "flag" => TensorRef::from_bool_slice([], &flag_data)?
        ]);
        if flag {
            assert!(result.is_err());
        } else {
            assert_eq!(result?["out"].as_slice(), [5.]);
        }
    }
    Ok(())
}

#[test]
fn scalar_branch_reuses_each_plan() -> crate::Result<()> {
    conditional_outputs(Cpu::default())
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn wgpu_scalar_branch_reuses_each_plan() -> crate::Result<()> {
    conditional_outputs(crate::gpu::Wgpu)
}

#[test]
fn int32_fill_keeps_integer_division() -> crate::Result<()> {
    let mut fill = node("ConstantOfShape", &["shape"], &["a"]);
    fill.attrs.push(Attr {
        name: "value".into(),
        t: Some(Tensor {
            dims: vec![1],
            dtype: 6,
            int32_data: vec![3],
            ..Default::default()
        }),
        ..Default::default()
    });
    let bytes = model(
        &[1],
        vec![
            fill,
            node("Cast", &["x"], &["b"]).with_int("to", 6),
            node("Div", &["a", "b"], &["y"]),
            cast("y", "out"),
        ],
        vec![integers("shape", &[1])],
        &["out"],
    );
    let mut session = Session::from_memory(&bytes)?;
    let y = session.run(inputs![TensorRef::from_slice([1], &[2.])?])?;
    assert_eq!(y[0].as_slice(), [1.]);
    Ok(())
}

#[test]
fn mixed_integer_and_boolean_feeds_preserve_types_and_values() -> crate::Result<()> {
    let bytes = graph(
        &[("n", 6, &[3]), ("condition", 9, &[3]), ("x", 1, &[3])],
        vec![
            cast("n", "values"),
            node("Where", &["condition", "values", "x"], &["out"]),
        ],
    );
    let mut session = Session::from_memory(&bytes)?;
    let choose = || TensorRef::from_bool_slice([3], &[true, false, true]);
    let x = || TensorRef::from_slice([3], &[2., 4., 1.]);
    let n = TensorRef::from_i32_slice([3], &[3, 5, -6])?;
    assert_eq!(
        session.run(inputs![n, choose()?, x()?])?[0].as_slice(),
        [3., 4., -6.]
    );
    let large = TensorRef::from_i32_slice([3], &[16_777_217, 1, 0])?;
    assert!(session.run(inputs![large, choose()?, x()?]).is_err());
    let wrong = TensorRef::from_i64_slice([3], &[3, 5, -6])?;
    assert!(session.run(inputs![wrong, choose()?, x()?]).is_err());
    Ok(())
}

#[test]
fn dynamic_feeds_reorder_by_name_and_reuse_output_storage() {
    let bytes = difference();
    assert!(
        Session::builder()
            .with_input_shape([2, 2])
            .commit_from_memory(&bytes)
            .is_err()
    );
    let error = Session::builder()
        .with_input_shapes([("misspelled", [2, 2])])
        .commit_from_memory(&bytes)
        .err()
        .expect("unknown input");
    assert!(error.to_string().contains("misspelled"));
    for shapes in [
        [("left", [2, 2]), ("right", [2, 1])],
        [("left", [2, 2]), ("right", [0, 2])],
    ] {
        assert!(
            Session::builder()
                .with_input_shape([2, 2])
                .with_input_shapes(shapes)
                .commit_from_memory(&bytes)
                .is_err()
        );
    }

    let mut session = Session::builder()
        .with_input_shapes([("right", [2, 2]), ("left", [2, 2])])
        .commit_from_memory(&bytes)
        .unwrap();
    assert_eq!(session.inputs()[0].name(), "left");
    assert_eq!(session.inputs()[1].name(), "right");
    assert!(
        session
            .inputs()
            .iter()
            .all(|v| v.is_i64() && v.shape() == [2, 2])
    );
    assert_eq!(session.execution_batch_size(), 2);
    assert!(session.infer(&[0.; 4]).is_err());
    let a = array![[9i64, 4], [0, -1]];
    let b = [2, 0, 3, -7];
    assert!(TensorRef::from_i64_array_view(a.t()).is_err());
    let left = || TensorRef::from_i64_array_view(a.view()).unwrap();
    let right = || TensorRef::from_i64_slice([2, 2], &b).unwrap();
    assert!(matches!(left().data, crate::value::TensorData::Int64(v) if v.as_ptr()==a.as_ptr()));
    let output = session
        .run(inputs!["right"=>right(),"left"=>left()])
        .unwrap();
    assert_eq!(output["out"].shape(), [2, 2]);
    assert_eq!(output["out"].as_slice(), [7., 4., -3., 6.]);
    let ptr = output[0].as_slice().as_ptr();
    let output = session.run(inputs![right(), left()]).unwrap();
    assert_eq!(output[0].as_slice(), [-7., -4., 3., -6.]);
    assert_eq!(output[0].as_slice().as_ptr(), ptr);
}

#[test]
fn rejects_bad_feeds_without_leaving_stale_values() {
    let mut session = Session::builder()
        .with_batch_size(2)
        .commit_from_memory(&difference())
        .unwrap();
    let ids = || TensorRef::from_i64_slice([2, 2], &[2, 3, 4, 5]).unwrap();
    let floats = || TensorRef::from_slice([2, 2], &[1.; 4]).unwrap();
    let wrong_shape = || TensorRef::from_i64_slice([1, 4], &[0; 4]).unwrap();
    assert!(session.run(inputs![ids()]).is_err());
    assert!(session.run(inputs![ids(), ids(), ids()]).is_err());
    assert!(session.run(inputs!["left"=>ids(),"left"=>ids()]).is_err());
    assert!(session.run(inputs!["left"=>ids(),"other"=>ids()]).is_err());
    assert!(session.run([(Some("left"), ids()), (None, ids())]).is_err());
    assert!(session.run(inputs![ids(), floats()]).is_err());
    assert!(session.run(inputs![ids(), wrong_shape()]).is_err());
    for lossy in [16_777_217, -16_777_217, i64::MAX] {
        let values = [8, 7, 6, lossy];
        let bad = TensorRef::from_i64_slice([2, 2], &values).unwrap();
        assert!(session.run(inputs![ids(), bad]).is_err());
    }
    let zeros = TensorRef::from_i64_slice([2, 2], &[0; 4]).unwrap();
    assert_eq!(
        session.run(inputs![zeros, ids()]).unwrap()[0].as_slice(),
        [-2., -3., -4., -5.]
    );
}

#[test]
fn single_int64_input_uses_exact_round_trip_not_a_magnitude_limit() {
    let bytes = graph(&[("ids", 7, &[2])], vec![cast("ids", "out")]);
    let mut session = Session::builder().commit_from_memory(&bytes).unwrap();
    assert!(session.infer(&[0.; 2]).is_err());
    let ids = TensorRef::from_i64_slice([2], &[16_777_218, i64::MIN]).unwrap();
    assert_eq!(
        session.run(inputs!["ids"=>ids]).unwrap()[0].as_slice(),
        [16_777_218., i64::MIN as f32]
    );
    let lossy = TensorRef::from_i64_slice([2], &[0, i64::MAX]).unwrap();
    assert!(session.run(inputs![lossy]).is_err());
}

#[test]
fn integer_and_float_feeds_can_have_different_lengths() {
    let bytes = graph(
        &[("ids", 7, &[-1, 2]), ("scale", 1, &[-1, 1])],
        vec![
            cast("ids", "values"),
            node("Mul", &["values", "scale"], &["out"]),
        ],
    );
    let mut session = Session::builder()
        .with_input_shape([2, 2])
        .with_input_shapes([("scale", [2, 1])])
        .commit_from_memory(&bytes)
        .unwrap();
    assert!(session.inputs()[0].is_i64());
    assert!(!session.inputs()[1].is_i64());
    let ids = || TensorRef::from_i64_slice([2, 2], &[1, 2, 3, 4]).unwrap();
    let wrong = TensorRef::from_i64_slice([2, 1], &[2, 3]).unwrap();
    assert!(session.run(inputs![ids(), wrong]).is_err());
    let scale = TensorRef::from_slice([2, 1], &[0.5, -2.]).unwrap();
    assert_eq!(
        session.run(inputs!["scale"=>scale,"ids"=>ids()]).unwrap()[0].as_slice(),
        [0.5, 1., -6., -8.]
    );
}

#[test]
fn discover_inputs_and_outputs_at_runtime() -> crate::Result<()> {
    let single = model(
        &[2],
        vec![
            node("Abs", &["x"], &["positive"]),
            node("Relu", &["x"], &["relu"]),
        ],
        vec![],
        &["relu", "positive"],
    );
    let mixed = graph(
        &[("indices", 7, &[2]), ("weight", 1, &[2])],
        vec![
            cast("indices", "v"),
            node("Mul", &["v", "weight"], &["out"]),
        ],
    );
    for (bytes, expected) in [
        (single, &[("relu", [0., 4.]), ("positive", [3., 4.])][..]),
        (mixed, &[("out", [-6., 12.])][..]),
    ] {
        let mut session = Session::from_memory(&bytes)?;
        let mut feeds = Vec::with_capacity(session.inputs().len());
        for input in session.inputs() {
            let data = if input.is_i64() {
                TensorRef::from_i64_slice(input.shape(), &[2, 3])?
            } else {
                TensorRef::from_slice(input.shape(), &[-3., 4.])?
            };
            feeds.push(inputs![data]);
        }
        for _ in 0..2 {
            let out = session.run(feeds.as_slice())?;
            assert_eq!(out.len(), expected.len());
            for ((name, tensor), (key, values)) in out.into_iter().zip(expected) {
                assert_eq!(name, *key);
                assert_eq!(tensor.as_slice(), values);
            }
        }
    }
    Ok(())
}

fn external_graph(location: &str, offset: u64) -> Vec<u8> {
    external_indices(location, offset, 7)
}

fn external_indices(location: &str, offset: u64, dtype: i32) -> Vec<u8> {
    let field = |key: &str, value: &str| StringEntry {
        key: key.into(),
        value: value.into(),
    };
    let weight = |name: &str, dtype, start: u64, length: Option<&str>| {
        let mut external = vec![
            field("location", location),
            field("offset", &start.to_string()),
        ];
        if let Some(length) = length {
            external.push(field("length", length));
        }
        Tensor {
            name: name.into(),
            dtype,
            dims: vec![2],
            location: 1,
            external,
            ..Default::default()
        }
    };
    model(
        &[2],
        vec![
            node("Add", &["x", "bias"], &["sum"]),
            node("Gather", &["sum", "indices"], &["out"]),
        ],
        vec![
            weight("bias", 1, offset, Some("8")),
            weight("indices", dtype, 11, None),
        ],
        &["out"],
    )
}

fn external_data() -> Vec<u8> {
    // Unaligned FP32 data followed by INT64 indices extending to EOF.
    let mut data = vec![0xaa, 0xbb, 0xcc];
    data.extend([1.5f32, -4.].into_iter().flat_map(f32::to_le_bytes));
    data.extend([1i64, 0].into_iter().flat_map(i64::to_le_bytes));
    data
}

#[cfg_attr(target_family = "wasm", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_family = "wasm"), test)]
fn external_initializers_from_memory() -> crate::Result<()> {
    let bytes = external_graph("weights.bin", 3);
    let data = external_data();
    let open = |graph: &[u8], data: &[u8]| {
        Session::builder().commit_from_memory_with_weights(graph, &[("weights.bin", data)])
    };
    assert!(open(&external_graph("missing.bin", 3), &data).is_err());
    assert!(open(&external_graph("weights.bin", u64::MAX), &data).is_err());
    assert!(open(&bytes, &data[..data.len() - 1]).is_err());
    for path in ["../weights.bin", "/weights.bin", r"..\weights.bin"] {
        let graph = external_graph(path, 3);
        assert!(
            Session::builder()
                .commit_from_memory_with_weights(&graph, &[(path, &data)])
                .is_err()
        );
    }
    let duplicate = [("weights.bin", &data[..]), ("./weights.bin", &data[..])];
    assert!(
        Session::builder()
            .commit_from_memory_with_weights(&bytes, &duplicate)
            .is_err()
    );
    let mut session = open(&bytes, &data)?;
    assert_eq!(session.infer(&[2., 9.])?["out"].as_slice(), [5., 3.5]);
    Ok(())
}

struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn external_initializers_share_a_bounded_model_relative_file() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("steelix-weights-{}-{stamp}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let fixture = Fixture(root);
    let directory = fixture.0.join("model");
    fs::create_dir(&directory).unwrap();
    let path = directory.join("net.onnx");
    let weights = directory.join("weights.bin");
    let data = external_data();
    fs::write(&weights, &data).unwrap();
    fs::write(fixture.0.join("weights.bin"), &data).unwrap();
    let bytes = external_graph("weights.bin", 3);
    let error = Session::builder().commit_from_memory(&bytes).err().unwrap();
    assert!(format!("{error:#}").contains("commit_from_file"));
    let open = |bytes: &[u8]| {
        fs::write(&path, bytes).unwrap();
        Session::from_file(&path)
    };
    let mut session = open(&bytes).unwrap();
    let [out] = session.infer(&[2., 9.]).unwrap().as_array().unwrap();
    assert_eq!(out.as_slice(), [5., 3.5]);
    let x = TensorRef::from_slice([2], &[2., 9.]).unwrap();
    assert_eq!(
        session.run(inputs![x]).unwrap()["out"].as_slice(),
        [5., 3.5]
    );
    let err = open(&external_graph("missing.bin", 3)).err().unwrap();
    assert!(format!("{err:#}").contains("missing.bin"));
    assert!(open(&external_graph("../weights.bin", 3)).is_err());
    assert!(open(&external_graph(weights.to_str().unwrap(), 3)).is_err());
    assert!(open(&external_graph("weights.bin", u64::MAX)).is_err());
    fs::write(&weights, &data[..data.len() - 1]).unwrap();
    assert!(open(&bytes).is_err());

    let mut data = data[..11].to_vec();
    data.extend([1i32, 0].into_iter().flat_map(i32::to_le_bytes));
    fs::write(&weights, data).unwrap();
    let mut session = open(&external_indices("weights.bin", 3, 6)).unwrap();
    assert_eq!(session.infer(&[2., 9.]).unwrap()[0].as_slice(), [5., 3.5]);
}

#[test]
fn external_input_gather_validates_rows_and_recovers_after_errors() {
    let path = std::env::temp_dir().join(format!("steelix-table-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let fixture = Fixture(path);
    let bytes = graph(
        &[("idx", 7, &[1, 3])],
        vec![node("Gather", &["table", "idx"], &["out"])],
    );
    let mut m = Model::decode(&*bytes).unwrap();
    let mut t = floats("table", &[3, 2], &[]);
    t.location = 1;
    t.external = vec![
        StringEntry {
            key: "location".into(),
            value: "data.bin".into(),
        },
        StringEntry {
            key: "offset".into(),
            value: "3".into(),
        },
    ];
    m.graph.as_mut().unwrap().initializers.push(t.into());
    let mut data = vec![1, 2, 3];
    data.extend(
        [1f32, 2., 3., 4., 5., 6.]
            .into_iter()
            .flat_map(f32::to_le_bytes),
    );
    fs::write(fixture.0.join("data.bin"), data).unwrap();
    let file = fixture.0.join("graph.onnx");
    fs::write(&file, m.encode_to_vec()).unwrap();
    let mut session = Session::builder().commit_from_file(&file).unwrap();
    for invalid in [3, -4] {
        let ids = [1, invalid, 0];
        let input = TensorRef::from_i64_slice([1, 3], &ids).unwrap();
        assert!(session.run(inputs![input]).is_err());
    }
    let input = TensorRef::from_i64_slice([1, 3], &[-1, 0, 1]).unwrap();
    let out = session.run(inputs![input]).unwrap();
    assert_eq!(out["out"].shape(), [1, 3, 2]);
    assert_eq!(out["out"].as_slice(), [5., 6., 1., 2., 3., 4.]);
}

#[test]
fn initialized_indices_are_constants_even_when_listed_as_inputs() {
    let root = std::env::temp_dir().join(format!("steelix-indices-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let fixture = Fixture(root);
    let bytes = graph(
        &[("idx", 7, &[1]), ("x", 1, &[1, 2])],
        vec![
            node("Gather", &["table", "idx"], &["selected"]),
            node("Add", &["x", "selected"], &["out"]),
        ],
    );
    let mut m = Model::decode(&*bytes).unwrap();
    let mut t = floats("table", &[3, 2], &[]);
    t.location = 1;
    t.external.push(StringEntry {
        key: "location".into(),
        value: "data.bin".into(),
    });
    m.graph.as_mut().unwrap().initializers = vec![t.into(), integers("idx", &[1]).into()];
    fs::write(
        fixture.0.join("data.bin"),
        [1f32, 2., 3., 4., 5., 6.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let file = fixture.0.join("graph.onnx");
    fs::write(&file, m.encode_to_vec()).unwrap();
    let mut session = Session::builder().commit_from_file(&file).unwrap();
    assert_eq!(session.inputs().len(), 1);
    let x = TensorRef::from_slice([1, 2], &[10., 20.]).unwrap();
    let out = session.run(inputs![x]).unwrap();
    assert_eq!(out[0].as_slice(), [13., 24.]);
}

#[test]
fn rejects_out_of_range_index_feeds_before_dispatch() {
    for op in ["Gather", "GatherElements"] {
        let bytes = graph(
            &[("idx", 7, &[1, 2])],
            vec![node(op, &["table", "idx"], &["out"])],
        );
        let mut m = Model::decode(&*bytes).unwrap();
        m.graph
            .as_mut()
            .unwrap()
            .initializers
            .push(floats("table", &[3, 2], &[1., 2., 3., 4., 5., 6.]).into());
        let mut s = Session::builder()
            .commit_from_memory(&m.encode_to_vec())
            .unwrap();
        for bad in [3, -4] {
            let ids = [bad, 0];
            assert!(
                s.run(inputs![TensorRef::from_i64_slice([1, 2], &ids).unwrap()])
                    .is_err()
            );
        }
        assert!(
            s.run(inputs![
                TensorRef::from_i64_slice([1, 2], &[-3, 2]).unwrap()
            ])
            .is_ok()
        );
    }
}

#[test]
fn selected_integer_rows_can_index_a_table() -> crate::Result<()> {
    let graph = graph(
        &[("ids", 7, &[2])],
        vec![
            node("SplitToSequence", &["ids", "lengths"], &["parts"]),
            node("SequenceAt", &["parts", "pos"], &["first"]),
            node("Div", &["first", "two"], &["row"]),
            node("Gather", &["table", "row"], &["out"]),
        ],
    );
    let mut m = Model::decode(&*graph)?;
    let mut pos = integers("pos", &[0]);
    pos.dims.clear();
    m.graph.as_mut().unwrap().initializers = vec![
        integers("lengths", &[1, 1]).into(),
        integers("two", &[2]).into(),
        pos.into(),
        floats("table", &[2], &[10., 20.]).into(),
    ];
    let mut session = Session::from_memory(&m.encode_to_vec())?;
    let output = session.run(inputs![TensorRef::from_i64_slice([2], &[3, 0])?])?;
    assert_eq!(output["out"].as_slice(), [20.]);
    Ok(())
}

#[test]
fn float_indices_require_an_integer_cast() {
    for op in ["Gather", "GatherElements"] {
        let bytes = graph(
            &[("x", 1, &[3]), ("ids", 1, &[1])],
            vec![node(op, &["x", "ids"], &["out"])],
        );
        assert!(Session::from_memory(&bytes).is_err(), "{op}");
    }
}

#[test]
fn computed_gather_indices_return_errors_and_allow_retry() -> crate::Result<()> {
    computed_gather_indices(Cpu::default)
}

#[cfg(feature = "wgpu")]
#[test]
fn proven_gather_indices_need_no_gpu_flag() -> crate::Result<()> {
    let gather = node("Gather", &["x", "ids"], &["out"]);
    for bytes in [
        graph(&[("x", 1, &[3]), ("ids", 7, &[1])], vec![gather.clone()]),
        model(&[3], vec![gather], vec![integers("ids", &[1])], &["out"]),
        model(
            &[3],
            vec![node("TopK", &["x", "k"], &["out", "ids"])],
            vec![integers("k", &[2])],
            &["out"],
        ),
    ] {
        let (plan, ..) = crate::import::load_batch(&*bytes, None, None)?;
        assert!(
            crate::backend::ImportedPlan(plan)
                .computed_gathers()
                .is_empty()
        );
    }
    Ok(())
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a WGPU adapter"]
fn gpu_computed_gather_indices_return_errors_and_allow_retry() -> crate::Result<()> {
    computed_gather_indices(|| crate::gpu::Wgpu)
}

fn computed_gather_indices<B: Backend + 'static>(backend: impl Fn() -> B) -> crate::Result<()> {
    let rows = [1., 2., 3., 4., 5., 6., 7., 8.];
    let table = floats("table", &[2, 4], &rows);
    let packed = Tensor {
        dtype: 2,
        int32_data: (1..=8).collect(),
        ..floats("table", &[2, 4], &[])
    };
    for (op, table) in [
        ("Gather", table.clone()),
        ("GatherElements", table),
        ("Gather", packed),
    ] {
        let bytes = model(
            &[1, 4],
            vec![
                node("Cast", &["x"], &["ids"]).with_int("to", 7),
                node(op, &["table", "ids"], &["out"]),
            ],
            vec![table],
            &["out"],
        );
        let mut session = Session::builder()
            .with_backend(backend())
            .commit_from_memory(&bytes)?;
        assert_eq!(&session.infer(&[-1.; 4])?[0].as_slice()[..4], &rows[4..]);
        for bad in [2., -3.] {
            let error = session.infer(&[0., 1., bad, 0.]).err().expect("bad index");
            assert!(error.to_string().contains("gather index out of bounds"));
        }
        assert_eq!(&session.infer(&[0.; 4])?[0].as_slice()[..4], &rows[..4]);
    }

    // Expanded byte rows can become indices themselves, beyond the caller's feed.
    let bytes = graph(
        &[("id", 7, &[1])],
        vec![
            node("Gather", &["codes", "id"], &["raw"]),
            node("Cast", &["raw"], &["idx"]).with_int("to", 7),
            node("Gather", &["table", "idx"], &["out"]),
        ],
    );
    let mut m = Model::decode(&*bytes)?;
    let codes = Tensor {
        dtype: 2,
        int32_data: vec![1, 2],
        ..floats("codes", &[2, 1], &[])
    };
    m.graph.as_mut().unwrap().initializers =
        vec![codes.into(), floats("table", &[2], &[0., 4.]).into()];
    let mut session = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&m.encode_to_vec())?;
    for id in [0, 1, 0] {
        let out = session.run(inputs![TensorRef::from_i64_slice([1], &[id])?]);
        if id == 1 {
            assert!(out.is_err());
        } else {
            assert_eq!(out?[0].as_slice(), [4.]);
        }
    }
    Ok(())
}

#[test]
fn rejects_lossy_integer_prefixes() {
    let bytes = graph(
        &[("x", 7, &[3])],
        vec![node("CumSum", &["x", "axis"], &["out"])],
    );
    let mut m = Model::decode(&*bytes).unwrap();
    let mut a = integers("axis", &[0]);
    a.dims.clear();
    m.graph.as_mut().unwrap().initializers.push(a.into());
    let mut s = Session::builder()
        .commit_from_memory(&m.encode_to_vec())
        .unwrap();
    let values = [16777216, 1, -16777216];
    assert!(
        s.run(inputs![TensorRef::from_i64_slice([3], &values).unwrap()])
            .is_err()
    );
}

#[test]
fn owned_inputs_move_the_vector_and_can_be_borrowed_again() -> crate::Result<()> {
    use crate::value::Tensor;
    let bytes = model(
        &[2],
        vec![node("Mul", &["x", "x"], &["out"])],
        vec![],
        &["out"],
    );
    let mut session = Session::builder().commit_from_memory(&bytes)?;
    let v = vec![2.0_f32, -3.0];
    let ptr = v.as_ptr();
    let input = Tensor::from_array(([2], v))?;
    assert_eq!(input.as_slice().as_ptr(), ptr);
    assert_eq!(session.run(inputs!["x" => &input])?[0].as_slice(), [4., 9.]);
    assert!(session.run(inputs!["missing" => &input]).is_err());
    let mut other = Session::builder().commit_from_memory(&bytes)?;
    let out = session.run(inputs![input])?;
    assert_eq!(other.run(inputs![&out[0]])?[0].as_slice(), [16., 81.]);
    let invalid = Tensor::from_array(([1, 2], vec![1., 2.]))?;
    assert!(other.run(inputs![invalid]).is_err());
    for shape in [vec![3], vec![2, usize::MAX], vec![1; 9]] {
        assert!(Tensor::from_array((shape, vec![1., 2.])).is_err());
    }
    assert!(Tensor::from_array(([0], vec![1.])).is_err());
    assert!(Tensor::from_array(([0], vec![]))?.as_slice().is_empty());
    Ok(())
}

#[test]
fn owned_inputs_with_padding_and_multiple_feeds() -> crate::Result<()> {
    use crate::value::Tensor;
    let bytes = model(
        &[3, 2],
        vec![node("Relu", &["x"], &["out"])],
        vec![],
        &["out"],
    );
    let mut session = Session::builder()
        .commit_from_memory(&bytes)?
        .into_padded_batches()?;
    assert!(
        session
            .run(inputs![TensorRef::from_slice([0, 2], &[])?])
            .is_err()
    );
    let x = Tensor::from_array(([1, 2], vec![-2., 4.]))?;
    assert_eq!(session.run(inputs![&x])?[0].as_slice(), [0., 4.]);
    let y = Tensor::from_array(([3, 2], vec![2.; 6]))?;
    assert_eq!(session.run(inputs![y])?[0].as_slice(), [2.; 6]);

    let bytes = graph(
        &[("a", 1, &[1, 2]), ("b", 1, &[1, 2])],
        vec![node("Sub", &["a", "b"], &["out"])],
    );
    let mut multi = Session::builder().commit_from_memory(&bytes)?;
    let other = TensorRef::from_slice([1, 2], &[1., 2.])?;
    assert_eq!(
        multi.run(inputs!["b"=>other,"a"=>x.view()?])?[0].as_slice(),
        [-3., 2.]
    );
    Ok(())
}
