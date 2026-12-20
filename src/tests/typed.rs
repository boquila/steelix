use super::*;
use crate::{
    backend::{Executable, Plan},
    value::ElementType,
};

fn graph(code: i32) -> Vec<u8> {
    let mut argmax = node("ArgMax", &["x"], &["class"]);
    argmax.attrs.push(Attr {
        name: "axis".into(),
        i: 1,
        ..Default::default()
    });
    let mut cast = node("Cast", &["x"], &["indices"]);
    cast.attrs.push(Attr {
        name: "to".into(),
        i: 6,
        ..Default::default()
    });
    let graph = model(
        &[-1, 3],
        vec![
            argmax,
            node("Greater", &["x", "zero"], &["mask"]),
            cast,
            node("Abs", &["x"], &["scores"]),
        ],
        vec![floats("zero", &[1], &[0.])],
        &["class", "mask", "indices", "scores"],
    );
    let mut graph = Model::decode(graph.as_slice()).unwrap();
    for (out, elem) in graph
        .graph
        .as_mut()
        .unwrap()
        .outputs
        .iter_mut()
        .zip([code, 9, 6, 1])
    {
        out.ty = Some(Type {
            tensor: Some(TensorType { elem, shape: None }),
        });
    }
    graph.encode_to_vec()
}

fn typed_outputs(backend: impl Backend + 'static, execution_batch: usize) -> crate::Result<()> {
    let mut session = Session::builder()
        .with_backend(backend)
        .with_batch_size(2)
        .commit_from_memory(&graph(7))?;
    assert_eq!(session.execution_batch_size(), execution_batch);
    assert_eq!(
        session
            .outputs()
            .iter()
            .map(|o| o.element_type())
            .collect::<Vec<_>>(),
        [
            ElementType::Int64,
            ElementType::Bool,
            ElementType::Int32,
            ElementType::Float32
        ]
    );
    let x = [-3.5, 2., 1., 0., -4., 7.5];
    let out = session.run(inputs![TensorRef::from_slice([2, 3], &x)?])?;
    assert!(!out.is_empty());
    assert_eq!(out.len(), 4);
    assert_eq!(out.values().len(), out.len());
    assert!(out.contains_key("class"));
    assert!(!out.contains_key("missing"));
    assert!(out.keys().eq(["class", "mask", "indices", "scores"]));
    let labels = out["class"].try_extract_array::<i64>()?;
    assert_eq!(labels, array![[1], [2]].into_dyn());
    let (shape, mask) = out["mask"].try_extract_tensor::<bool>()?;
    assert_eq!(shape, [2, 3]);
    assert_eq!(mask, [false, true, true, false, false, true]);
    let (_, indices) = out[2].try_extract_tensor::<i32>()?;
    assert_eq!(indices, [-3, 2, 1, 0, -4, 7]);
    assert_eq!(out[3].try_extract_tensor::<f32>()?.1, x.map(f32::abs));
    assert!(out[0].try_extract_tensor::<f32>().is_err());
    assert!(out[1].try_extract_array::<i32>().is_err());
    assert!(out[2].try_extract_tensor::<i64>().is_err());
    assert!(out[3].try_extract_tensor::<bool>().is_err());
    let addresses = (labels.as_ptr(), mask.as_ptr(), indices.as_ptr());
    let y = x.map(|v| -v);
    let out = session.run(inputs!["x"=>TensorRef::from_slice([2,3], &y)?])?;
    let labels = out[0].try_extract_tensor::<i64>()?.1;
    let mask = out[1].try_extract_tensor::<bool>()?.1;
    let indices = out[2].try_extract_tensor::<i32>()?.1;
    assert_eq!(
        addresses,
        (labels.as_ptr(), mask.as_ptr(), indices.as_ptr())
    );
    assert_eq!(labels, [0, 1]);
    assert_eq!(mask, [true, false, false, false, true, false]);
    assert_eq!(indices, [3, -2, -1, 0, 4, -7]);
    Ok(())
}

#[test]
fn cpu_preserves_output_types() -> crate::Result<()> {
    typed_outputs(Cpu::default(), 2)
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn wgpu_preserves_output_types() -> crate::Result<()> {
    typed_outputs(crate::gpu::Wgpu, 2)
}

#[test]
fn sequential_batch_preserves_output_types() -> crate::Result<()> {
    struct Single;
    impl Backend for Single {
        fn compile(&self, plan: &Plan) -> crate::Result<Box<dyn Executable>> {
            anyhow::ensure!(plan.input_shape[0] == 1, "one sample at a time");
            Cpu::default().compile(plan)
        }
    }
    typed_outputs(Single, 1)
}

#[test]
fn rejects_unsupported_types_and_ambiguous_indices() -> crate::Result<()> {
    assert!(Session::builder().commit_from_memory(&graph(11)).is_err());
    let mut session = Session::builder()
        .with_batch_size(1)
        .commit_from_memory(&graph(7))?;
    for v in [16_777_216., -16_777_216., f32::INFINITY, f32::NAN] {
        assert!(
            session
                .run(inputs![TensorRef::from_slice([1, 3], &[0., 1., v])?])
                .is_err()
        );
    }
    Ok(())
}
