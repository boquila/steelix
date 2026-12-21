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
fn prepared_backend_survives_batch_fallback() -> crate::Result<()> {
    struct Pending;
    struct Ready;
    impl Backend for Pending {
        fn prepare(&self) -> Option<Box<dyn Backend>> {
            Some(Box::new(Ready))
        }
        fn compile(&self, _: &Plan) -> crate::Result<Box<dyn Executable>> {
            unreachable!("the session must use the prepared backend")
        }
    }
    impl Backend for Ready {
        fn prepare(&self) -> Option<Box<dyn Backend>> {
            unreachable!("prepare only once per session")
        }
        fn compile(&self, plan: &Plan) -> crate::Result<Box<dyn Executable>> {
            anyhow::ensure!(plan.input_shape[0] == 1, "joint batches unavailable");
            Cpu::default().compile(plan)
        }
    }
    typed_outputs(Pending, 1)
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

fn partial_batches(backend: impl Backend + 'static) -> crate::Result<()> {
    let mut session = Session::builder()
        .with_backend(backend)
        .with_batch_size(4)
        .commit_from_memory(&graph(7))?;
    let x = [-3.5, 2., 1., 0., -4., 7.5, 3.5, 2., 1., -1., 0., -2.];
    let feed = |n: usize| TensorRef::from_slice([n, 3], &x[..n * 3]).unwrap();
    assert!(session.run(inputs![feed(2)]).is_err());
    let mut batches = session.into_padded_batches()?;
    assert_eq!(batches.session().inputs()[0].shape(), [4, 3]);
    let mut storage = None;
    for n in [4, 3, 1, 2, 4, 1] {
        let outputs = batches.run(inputs!["x"=>feed(n)])?;
        let labels = outputs["class"].try_extract_array::<i64>()?;
        let mask = outputs["mask"].try_extract_array::<bool>()?;
        let indices = outputs["indices"].try_extract_array::<i32>()?;
        let scores = outputs["scores"].try_extract_array::<f32>()?;
        assert_eq!(labels.shape(), [n, 1]);
        assert_eq!(labels.as_slice().unwrap(), &[1, 2, 0, 1][..n]);
        assert_eq!(mask.shape(), [n, 3]);
        assert_eq!(mask.as_slice().unwrap(), &x.map(|v| v > 0.)[..3 * n]);
        assert_eq!(indices.as_slice().unwrap(), &x.map(|v| v as i32)[..3 * n]);
        assert_eq!(scores.as_slice().unwrap(), &x.map(f32::abs)[..3 * n]);
        assert_eq!(outputs["class"].as_slice().len(), n);
        let pointers = (
            labels.as_ptr(),
            mask.as_ptr(),
            indices.as_ptr(),
            scores.as_ptr(),
        );
        assert_eq!(*storage.get_or_insert(pointers), pointers);
    }
    assert!(batches.run(inputs!["wrong"=>feed(1)]).is_err());
    assert!(batches.run(inputs![feed(2), feed(2)]).is_err());
    assert!(
        batches
            .run(inputs![TensorRef::from_i64_slice([2, 3], &[0; 6])?])
            .is_err()
    );
    for shape in [[1, 6], [5, 3]] {
        assert!(
            batches
                .run(inputs![TensorRef::from_slice(
                    shape,
                    &vec![0.; shape[0] * shape[1]]
                )?])
                .is_err()
        );
    }
    assert_eq!(batches.run(inputs![feed(3)])?[0].shape(), [3, 1]);
    let mut full = batches.into_session();
    assert_eq!(full.run(inputs![feed(4)])?[0].shape(), [4, 1]);
    Ok(())
}

#[test]
fn short_batches_reuse_storage() -> crate::Result<()> {
    partial_batches(Cpu::default())
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn short_batches_on_wgpu() -> crate::Result<()> {
    partial_batches(crate::gpu::Wgpu)
}

#[test]
fn short_batches_repeat_an_in_domain_sample() -> crate::Result<()> {
    // Zero is outside this graph's valid input domain. A synthetic zero
    // would incorrectly reject the caller's valid integer result.
    let mut cast = node("Cast", &["inverted"], &["value"]);
    cast.attrs.push(Attr {
        name: "to".into(),
        i: 7,
        ..Default::default()
    });
    let bytes = model(
        &[-1, 1],
        vec![node("Div", &["one", "x"], &["inverted"]), cast],
        vec![floats("one", &[1], &[1.])],
        &["value"],
    );
    let mut graph = Model::decode(bytes.as_slice())?;
    graph.graph.as_mut().unwrap().outputs[0].ty = Some(Type {
        tensor: Some(TensorType {
            elem: 7,
            shape: None,
        }),
    });
    let mut session = Session::builder()
        .with_batch_size(4)
        .commit_from_memory(&graph.encode_to_vec())?
        .into_padded_batches()?;
    assert!(
        session
            .run(inputs![TensorRef::from_slice([1, 1], &[0.])?])
            .is_err()
    );
    let outputs = session.run(inputs![TensorRef::from_slice([2, 1], &[1., 0.5])?])?;
    assert_eq!(outputs["value"].try_extract_tensor::<i64>()?.1, [1, 2]);
    Ok(())
}
