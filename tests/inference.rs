use ndarray::arr2;
use steelix::{Result, Session, TensorData, TensorRef, inputs};

#[cfg(not(target_family = "wasm"))]
const MODEL: &str = "tests/fixtures/linear.onnx";

// y = x @ [[1, 2, 3], [4, 5, 6]] + [1, 0, -1]
const CASES: [([f32; 2], [f32; 3]); 2] =
    [([2., -3.], [-9., -11., -13.]), ([-1., 4.], [16., 18., 20.])];

fn check_both_apis(mut session: Session) -> Result<()> {
    let input = TensorRef::from_slice([1, 2], &[0.; 2])?;
    assert!(session.run(inputs!["wrong" => input]).is_err());
    let wrong_shape = TensorRef::from_slice([2, 1], &[0.; 2])?;
    assert!(session.run(inputs!["x" => wrong_shape]).is_err());
    assert!(session.infer(&[0.]).is_err());

    let mut storage = None;
    for (values, expected) in CASES {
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

#[cfg(not(target_family = "wasm"))]
#[test]
fn named_and_flat_inputs_on_cpu() -> Result<()> {
    check_both_apis(Session::from_file(MODEL)?)
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a WGPU adapter"]
fn named_and_flat_inputs_on_wgpu() -> Result<()> {
    let session = Session::builder()
        .with_backend(steelix::gpu::Wgpu)
        .commit_from_file(MODEL)?;
    check_both_apis(session)
}

// lookup.onnx adds the supplied offsets to two rows of an external table
// [[1, 2], [3, 4], [5, 6]] and returns each supported ONNX output type.
fn lookup_inputs(ids: &[i64]) -> impl steelix::session::SessionInputs<'_> {
    let offsets = TensorRef::from_slice([2, 2], &[-1., -8., 0., 2.]).unwrap();
    let ids = TensorRef::from_i64_slice([2], ids).unwrap();
    inputs!["x" => offsets, "ids" => ids]
}

fn check_lookup(out: steelix::session::SessionOutputs<'_>) {
    assert_eq!(out["y"].data(), TensorData::Float32(&[4., -2., 1., 4.]));
    assert_eq!(out["best"].data(), TensorData::Int64(&[0, 1]));
    assert_eq!(
        out["positive"].data(),
        TensorData::Bool(&[true, false, true, true])
    );
    assert_eq!(out["ints"].data(), TensorData::Int32(&[4, -2, 1, 4]));
    assert_eq!(out["peak"].as_slice(), [4., 4.]);
    assert_eq!(out["bytes"].data(), TensorData::UInt8(&[0, 1]));
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn external_lookup() -> Result<()> {
    let mut session = Session::builder()
        .with_batch_size(2)
        .commit_from_file("tests/fixtures/lookup.onnx")?;
    check_lookup(session.run(lookup_inputs(&[-1, 0]))?);
    Ok(())
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod browser {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

    const MODEL: &[u8] = include_bytes!("fixtures/linear.onnx");

    const LOOKUP: &[u8] = include_bytes!("fixtures/lookup.onnx");
    const WEIGHTS: &[(&str, &[u8])] = &[("table.bin", include_bytes!("fixtures/table.bin"))];

    #[wasm_bindgen_test]
    fn external_lookup() -> Result<()> {
        let mut cpu = Session::builder()
            .with_batch_size(2)
            .commit_from_memory_with_weights(LOOKUP, WEIGHTS)?;
        check_lookup(cpu.run(lookup_inputs(&[-1, 0]))?);
        Ok(())
    }

    #[cfg(feature = "wgpu")]
    #[wasm_bindgen_test]
    async fn webgpu_external_lookup() -> Result<()> {
        let mut gpu = Session::builder()
            .with_input_shapes([("ids", vec![2]), ("x", vec![2, 2])])
            .commit_webgpu_from_memory_with_weights(LOOKUP, WEIGHTS)
            .await?;
        assert_eq!(gpu.metadata()?.custom("units").as_deref(), Some("pixels"));
        assert_eq!(gpu.execution_batch_size(), 2);
        assert!(gpu.inputs()[0].is_i64());
        assert!(gpu.infer(&[0.; 2]).await.is_err());
        for bad in [3, -4, 16_777_217] {
            assert!(gpu.run(lookup_inputs(&[bad, 0])).await.is_err());
            check_lookup(gpu.run(lookup_inputs(&[-1, 0])).await?);
        }
        Ok(())
    }

    #[wasm_bindgen_test]
    fn cpu() -> Result<()> {
        check_both_apis(Session::from_memory(MODEL)?)
    }

    #[cfg(feature = "wgpu")]
    #[wasm_bindgen_test]
    async fn webgpu_single_sample_fallback() -> Result<()> {
        // A constant output prevents joint execution. Each sample must
        // land at the right offset before integer conversion.
        let mut gpu = Session::builder()
            .with_batch_size(3)
            .commit_webgpu_from_memory(include_bytes!("fixtures/singleton.onnx"))
            .await?;
        assert_eq!(gpu.execution_batch_size(), 1);
        let x = [1., 2., 4., 3., -2., 0.];
        let out = gpu.infer(&x).await?;
        assert_eq!(out[0].shape(), [3, 2]);
        assert_eq!(out[0].as_slice(), x);
        assert_eq!(out[1].data(), TensorData::Int64(&[1, 0, 1]));
        assert_eq!(out[2].as_slice(), [0.5; 3]);
        Ok(())
    }

    #[cfg(feature = "wgpu")]
    #[wasm_bindgen_test]
    async fn webgpu() -> Result<()> {
        let mut session = steelix::gpu::WebGpuSession::from_memory(MODEL).await?;
        assert!(session.device_name().contains("BrowserWebGpu"));
        assert_eq!(session.input().shape(), [1, 2]);
        assert_eq!(session.outputs()[0].name(), "y");
        assert!(session.infer(&[0.]).await.is_err());
        for (input, expected) in CASES {
            let outputs = session.infer(&input).await?;
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].shape(), [1, 3]);
            assert_eq!(outputs[0].as_slice(), expected);
        }
        Ok(())
    }
}
