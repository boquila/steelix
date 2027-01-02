use ndarray::arr2;
use steelix::{Result, Session, TensorData, TensorRef, inputs};

#[cfg(not(target_family = "wasm"))]
const MODEL: &str = "tests/fixtures/linear.onnx";

// y = x @ [[1, 2, 3], [4, 5, 6]] + [1, 0, -1]
const CASES: [([f32; 2], [f32; 3]); 2] =
    [([2., -3.], [-9., -11., -13.]), ([-1., 4.], [16., 18., 20.])];

#[cfg(not(target_family = "wasm"))]
#[test]
fn input_names_need_no_type_annotations() {
    let input = || TensorRef::from_slice([], &[1.]).unwrap();
    let name = String::from("x");
    let named = inputs![name => input()];
    assert_eq!(named.0.unwrap(), name);
    assert!(inputs![input()].0.is_none());
    assert!(inputs![input(), input()][1].0.is_none());
    assert_eq!(inputs![name => input(), "y" => input()][1].0, Some("y"));
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn missing_model_reports_path_and_io_error() {
    let path = "tests/fixtures/missing.onnx";
    for error in [
        Session::from_file(path).err(),
        Session::inspect_from_file(path).err(),
    ] {
        let error = error.expect("expected a missing model");
        assert!(error.to_string().contains(path));
        assert!(error.is::<std::io::Error>());
    }
}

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
fn supplied_shapes_must_match_the_batch() -> Result<()> {
    let batch = || Session::builder().with_batch_size(2);
    for builder in [
        batch().with_input_shape([1, 2]),
        batch().with_input_shapes([("x", [3, 2])]),
    ] {
        assert!(builder.commit_from_file(MODEL).is_err());
    }
    let session = batch().with_input_shape([2, 2]).commit_from_file(MODEL)?;
    assert_eq!(session.inputs()[0].shape(), [2, 2]);
    let session = batch()
        .with_input_shape([1, 2])
        .with_input_shapes([("x", [2, 2])])
        .commit_from_file(MODEL)?;
    assert_eq!(session.inputs()[0].shape(), [2, 2]);
    Ok(())
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn named_and_flat_inputs_on_cpu() -> Result<()> {
    check_both_apis(Session::from_file(MODEL)?)
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn named_and_flat_inputs_on_cuda() -> Result<()> {
    let session = Session::builder()
        .with_backend(steelix::cuda::Cuda)
        .commit_from_file(MODEL)?;
    assert!(session.device_name().ends_with(" (CUDA)"));
    check_both_apis(session)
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

const LOOKUP: &[u8] = include_bytes!("fixtures/lookup.onnx");
const WEIGHTS: &[(&str, &[u8])] = &[("table.bin", include_bytes!("fixtures/table.bin"))];

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn external_lookup_on_cuda() -> Result<()> {
    let mut session = Session::builder()
        .with_backend(steelix::cuda::Cuda)
        .with_batch_size(2)
        .commit_from_memory_with_weights(LOOKUP, WEIGHTS)?;
    assert!(session.run(lookup_inputs(&[3, 0])).is_err());
    check_lookup(session.run(lookup_inputs(&[-1, 0]))?);
    Ok(())
}

#[cfg_attr(target_family = "wasm", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_family = "wasm"), test)]
fn external_lookup() -> Result<()> {
    let mut session = Session::builder()
        .with_batch_size(2)
        .commit_from_memory_with_weights(LOOKUP, WEIGHTS)?;
    check_lookup(session.run(lookup_inputs(&[-1, 0]))?);
    Ok(())
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn external_lookup_from_file() -> Result<()> {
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

    // The dynamic fixtures use ONNX IR 8 and opset 18.
    #[cfg(feature = "wgpu")]
    #[wasm_bindgen_test]
    async fn webgpu_dynamic_lookup() -> Result<()> {
        // NonZero finds the active positions. Two Gathers read their IDs and table values.
        const MODEL: &[u8] = include_bytes!("fixtures/dynamic-lookup.onnx");
        const TABLE: [i64; 3] = [i64::MIN, (1 << 54) + 1, i64::MAX];
        fn feeds(ids: &[i64; 16]) -> impl steelix::session::SessionInputs<'_> {
            let ids = TensorRef::from_i64_slice([16], ids).unwrap();
            let table = TensorRef::from_i64_slice([3], &TABLE).unwrap();
            inputs!["table" => table, "ids" => ids]
        }

        let mut gpu = Session::builder().commit_webgpu_from_memory(MODEL).await?;
        // Cancel a pending readback. The next run must be able to map the same buffer.
        {
            use std::task::{Context, Waker};
            let mut pending = std::pin::pin!(gpu.run(feeds(&[0; 16])));
            let mut cx = Context::from_waker(Waker::noop());
            assert!(pending.as_mut().poll(&mut cx).is_pending());
        }
        // Force a larger readback, then clear both outputs without changing input shapes.
        let full = gpu.run(feeds(&[1; 16])).await?;
        assert_eq!(full["values"].shape(), [1, 16]);
        assert_eq!(full["values"].data(), TensorData::Int64(&[TABLE[1]; 16]));
        let empty = gpu.run(feeds(&[0; 16])).await?;
        for name in ["positions", "values"] {
            assert_eq!(empty[name].shape(), [1, 0]);
            assert_eq!(empty[name].data(), TensorData::Int64(&[]));
        }

        // The invalid ID has a zero low word. A later valid run must still succeed.
        assert!(gpu.run(feeds(&[1 << 32; 16])).await.is_err());
        let mut ids = [0; 16];
        ids[3] = -3;
        ids[15] = -1;
        let sparse = gpu.run(feeds(&ids)).await?;
        assert_eq!(sparse["positions"].data(), TensorData::Int64(&[3, 15]));
        assert_eq!(sparse["values"].shape(), [1, 2]);
        assert_eq!(
            sparse["values"].data(),
            TensorData::Int64(&[i64::MIN, i64::MAX])
        );
        Ok(())
    }

    #[cfg(feature = "wgpu")]
    #[wasm_bindgen_test]
    async fn webgpu_dynamic_unique() -> Result<()> {
        // Unique(Add(x, bias)) with an embedded scalar bias of 0.5 and a symbolic input length.
        const MODEL: &[u8] = include_bytes!("fixtures/dynamic-unique.onnx");
        const N: usize = 1025; // Duplicate values span three sort tiles.
        let builder = || Session::builder().with_input_shape([N]);
        let split = builder()
            .with_batch_size(N)
            .commit_webgpu_from_memory(MODEL)
            .await;
        assert!(matches!(split, Err(e) if e.to_string().contains("cannot split")));

        let mut gpu = builder().commit_webgpu_from_memory(MODEL).await?;
        assert_eq!(gpu.input().shape(), [N]);
        assert_eq!(gpu.execution_batch_size(), 1);
        assert_eq!(gpu.metadata()?.name(), Some("dynamic-unique"));

        let x: [f32; N] = std::array::from_fn(|i| [3., -1., 2.][i % 3]);
        let mixed = gpu.infer(&x).await?;
        assert_eq!(mixed["values"].shape(), [3]);
        assert_eq!(mixed["values"].as_slice(), [-0.5, 2.5, 3.5]);
        let same = gpu.infer(&[4.; N]).await?;
        assert_eq!(same["values"].shape(), [1]);
        assert_eq!(same["values"].as_slice(), [4.5]);
        Ok(())
    }

    #[wasm_bindgen_test]
    fn cpu() -> Result<()> {
        check_both_apis(Session::from_memory(MODEL)?)
    }

    #[cfg(feature = "wgpu")]
    #[wasm_bindgen_test]
    async fn webgpu_periodic_activation() -> Result<()> {
        // SwiftShader's sine approximation used to miss this tolerance.
        let model = include_bytes!("fixtures/dynamic-periodic.onnx");
        let mut gpu = steelix::gpu::WebGpuSession::from_memory(model).await?;
        let x = [-9.46875, 0., 18.25];
        let out = gpu.infer(&x).await?;
        assert_eq!(out["positions"].data(), TensorData::Int64(&[0, 2]));
        for (&y, x) in out["y"].as_slice().iter().zip(x) {
            let s = (0.25 * x).sin();
            assert!((y - (x + 2. * s * s)).abs() < 5e-6);
        }
        Ok(())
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
            assert_eq!(outputs["y"].as_slice(), expected);
        }
        Ok(())
    }
}
