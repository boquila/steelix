//! Dynamic shape conformance on identical ONNX IR 8, opset 18 fixtures.
use steelix::{Result, Session, TensorData, TensorRef, inputs};

const LOOKUP: &[u8] = include_bytes!("../fixtures/dynamic-lookup.onnx");
const UNIQUE: &[u8] = include_bytes!("../fixtures/dynamic-unique.onnx");
const PERIODIC: &[u8] = include_bytes!("../fixtures/dynamic-periodic.onnx");
const TABLE: [i64; 3] = [i64::MIN, (1 << 54) + 1, i64::MAX];

fn feeds(ids: &[i64; 16]) -> impl steelix::session::SessionInputs<'_> {
    let ids = TensorRef::from_i64_slice([16], ids).unwrap();
    let table = TensorRef::from_i64_slice([3], &TABLE).unwrap();
    inputs!["table" => table, "ids" => ids]
}

// Only browser WebGPU needs .await for opening a session and running inference.
macro_rules! dynamic_cases {
    ($builder:expr, $check:expr, $commit:ident $($wait:tt)*) => {{
        let check_device = $check;

        // NonZero finds the active positions. Two Gathers read their IDs and table values.
        {
            let mut session = $builder.$commit(LOOKUP) $($wait)* ?;
            check_device(session.device_name());
            let full = session.run(feeds(&[1; 16])) $($wait)* ?;
            assert_eq!(full["values"].shape(), [1, 16]);
            assert_eq!(full["values"].data(), TensorData::Int64(&[TABLE[1]; 16]));
            let empty = session.run(feeds(&[0; 16])) $($wait)* ?;
            for name in ["positions", "values"] {
                assert_eq!(empty[name].shape(), [1, 0]);
                assert_eq!(empty[name].data(), TensorData::Int64(&[]));
            }

            // The invalid ID has a zero low word. A later valid run must still succeed.
            assert!(session.run(feeds(&[1 << 32; 16])) $($wait)* .is_err());
            let mut ids = [0; 16];
            ids[3] = -3;
            ids[15] = -1;
            let sparse = session.run(feeds(&ids)) $($wait)* ?;
            assert_eq!(sparse["positions"].data(), TensorData::Int64(&[3, 15]));
            assert_eq!(sparse["values"].shape(), [1, 2]);
            assert_eq!(
                sparse["values"].data(),
                TensorData::Int64(&[i64::MIN, i64::MAX])
            );
        }

        // Unique(Add(x, bias)) has an embedded scalar bias of 0.5 and a symbolic input length.
        {
            const N: usize = 1025; // Duplicate values span three sort tiles.
            let shaped = || $builder.with_input_shape([N]);
            let split = shaped().with_batch_size(N).$commit(UNIQUE) $($wait)*;
            assert!(matches!(split, Err(e) if e.to_string().contains("cannot split")));

            let mut session = shaped().$commit(UNIQUE) $($wait)* ?;
            check_device(session.device_name());
            assert_eq!(session.inputs()[0].shape(), [N]);
            assert_eq!(session.execution_batch_size(), 1);
            assert_eq!(session.metadata()?.name(), Some("dynamic-unique"));

            let x: [f32; N] = std::array::from_fn(|i| [3., -1., 2.][i % 3]);
            let mixed = session.infer(&x) $($wait)* ?;
            assert_eq!(mixed["values"].shape(), [3]);
            assert_eq!(mixed["values"].as_slice(), [-0.5, 2.5, 3.5]);
            let same = session.infer(&[4.; N]) $($wait)* ?;
            assert_eq!(same["values"].shape(), [1]);
            assert_eq!(same["values"].as_slice(), [4.5]);
        }

        // SwiftShader's sine approximation used to miss this tolerance.
        let mut session = $builder.$commit(PERIODIC) $($wait)* ?;
        check_device(session.device_name());
        let x = [-9.46875, 0., 18.25];
        let out = session.infer(&x) $($wait)* ?;
        assert_eq!(out["positions"].data(), TensorData::Int64(&[0, 2]));
        assert_eq!(out["y"].as_slice().len(), x.len());
        for (&y, x) in out["y"].as_slice().iter().zip(x) {
            let s = (0.25 * x).sin();
            assert!((y - (x + 2. * s * s)).abs() < 5e-6);
        }
        Ok(())
    }};
}

#[cfg_attr(target_family = "wasm", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_family = "wasm"), test)]
fn external_fixed_only_backend_rejects_dynamic_graphs() {
    use steelix::backend::{Backend, Executable, Plan};

    struct FixedOnly;
    impl Backend for FixedOnly {
        fn compile(&self, _: &Plan) -> Result<Box<dyn Executable>> {
            unreachable!("dynamic graphs must bypass fixed-shape compilation")
        }
    }

    let result = Session::builder()
        .with_backend(FixedOnly)
        .commit_from_memory(LOOKUP);
    let error = result
        .err()
        .expect("fixed-only backend accepted a dynamic graph");
    assert!(
        error
            .to_string()
            .contains("does not support data-dependent shapes")
    );
}

#[cfg_attr(target_family = "wasm", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_family = "wasm"), test)]
pub(super) fn conformance_on_cpu() -> Result<()> {
    dynamic_cases!(
        Session::builder(),
        |name: &str| assert_eq!(name, "CPU"),
        commit_from_memory
    )
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
pub(super) fn conformance_on_cuda() -> Result<()> {
    dynamic_cases!(
        Session::builder().with_backend(steelix::cuda::Cuda),
        |name: &str| assert!(name.ends_with(" (CUDA)"), "{name}"),
        commit_from_memory
    )
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a WGPU adapter"]
pub(super) fn conformance_on_wgpu() -> Result<()> {
    dynamic_cases!(
        Session::builder().with_backend(steelix::gpu::Wgpu),
        super::check_wgpu_device,
        commit_from_memory
    )
}

#[cfg(all(target_family = "wasm", target_os = "unknown", feature = "wgpu"))]
#[wasm_bindgen_test::wasm_bindgen_test]
async fn conformance_on_webgpu() -> Result<()> {
    dynamic_cases!(
        Session::builder(),
        |name: &str| assert!(name.ends_with(" (BrowserWebGpu)"), "{name}"),
        commit_webgpu_from_memory.await
    )
}

#[cfg(all(target_family = "wasm", target_os = "unknown", feature = "wgpu"))]
#[wasm_bindgen_test::wasm_bindgen_test]
async fn webgpu_cancelled_readback() -> Result<()> {
    let mut gpu = Session::builder().commit_webgpu_from_memory(LOOKUP).await?;
    // Cancel a pending readback. The next run must be able to map the same buffer.
    {
        use std::task::{Context, Waker};
        let mut pending = std::pin::pin!(gpu.run(feeds(&[0; 16])));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(pending.as_mut().poll(&mut cx).is_pending());
    }
    let full = gpu.run(feeds(&[1; 16])).await?;
    assert_eq!(full["values"].data(), TensorData::Int64(&[TABLE[1]; 16]));
    Ok(())
}
