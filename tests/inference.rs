use ndarray::arr2;
use steelix::{Result, Session, TensorData, TensorRef, inputs};

const MODEL: &str = "tests/fixtures/linear.onnx";

fn check_both_apis(mut session: Session) -> Result<()> {
    let input = TensorRef::from_slice([1, 2], &[0.; 2])?;
    assert!(session.run(inputs!["wrong" => input]).is_err());
    let wrong_shape = TensorRef::from_slice([2, 1], &[0.; 2])?;
    assert!(session.run(inputs!["x" => wrong_shape]).is_err());
    assert!(session.infer(&[0.]).is_err());

    // y = x @ [[1, 2, 3], [4, 5, 6]] + [1, 0, -1]
    let mut storage = None;
    for (values, expected) in [([2., -3.], [-9., -11., -13.]), ([-1., 4.], [16., 18., 20.])] {
        let array = arr2(&[values]);
        for input in [
            TensorRef::from_slice([1, 2], &values)?,
            TensorRef::from_array_view(array.view())?,
        ] {
            let outputs = session.run(inputs!["x" => input])?;
            let y = outputs["y"].try_extract_array::<f32>()?;
            assert_eq!(y.shape(), [1, 3]);
            assert_eq!(y.as_slice(), Some(expected.as_slice()));
            assert_eq!(*storage.get_or_insert(y.as_ptr()), y.as_ptr());
        }

        let mut outputs = session.infer(&values)?.into_iter();
        let (name, tensor) = outputs.next().expect("expected output y");
        assert_eq!(name, "y");
        assert_eq!(tensor.shape(), [1, 3]);
        assert_eq!(tensor.data(), TensorData::Float32(&expected));
        assert_eq!(Some(tensor.as_slice().as_ptr()), storage);
        assert!(outputs.next().is_none());
    }
    Ok(())
}

#[test]
fn named_and_flat_inputs_on_cpu() -> Result<()> {
    check_both_apis(Session::from_file(MODEL)?)
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn named_and_flat_inputs_on_wgpu() -> Result<()> {
    let session = Session::builder()
        .with_backend(steelix::gpu::Wgpu)
        .commit_from_file(MODEL)?;
    check_both_apis(session)
}
