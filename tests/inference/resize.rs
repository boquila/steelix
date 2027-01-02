use steelix::{Result, Session, TensorData, TensorRef, inputs, session::SessionBuilder};

fn resize_sessions(builder: impl Fn() -> SessionBuilder) -> Result<()> {
    super::resize_external_lookup(builder())?;
    let path = super::MODEL;
    let mut session = builder()
        .with_input_shapes([("x", [1, 2])])
        .commit_from_file(path)?;
    let device = session.device_name().to_owned();
    let input = [2., -3., -1., 4., 0., 0., 1., 1.];
    let expected = [-9., -11., -13., 16., 18., 20., 1., 0., -1., 6., 7., 8.];
    for batch in [4, 2, 1] {
        session.set_batch_size(batch)?;
        assert!(session.set_batch_size(0).is_err());
        assert!(session.set_batch_size(usize::MAX).is_err());
        let mut fresh = builder().with_batch_size(batch).commit_from_file(path)?;
        assert_eq!(session.device_name(), device);
        assert_eq!(session.execution_batch_size(), fresh.execution_batch_size());
        assert_eq!(session.metadata()?, fresh.metadata()?);
        assert_eq!(session.inputs()[0].shape(), [batch, 2]);
        assert_eq!(session.outputs()[0].shape(), [batch, 3]);
        let x = &input[..2 * batch];
        let y = session.infer(x)?;
        assert_eq!(y["y"].as_slice(), &expected[..3 * batch]);
        assert_eq!(y["y"].as_slice(), fresh.infer(x)?["y"].as_slice());
    }
    Ok(())
}

#[test]
pub(super) fn resize_on_cpu() -> Result<()> {
    resize_sessions(Session::builder)
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
pub(super) fn resize_on_wgpu() -> Result<()> {
    resize_sessions(|| Session::builder().with_backend(steelix::gpu::Wgpu))
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
pub(super) fn resize_on_cuda() -> Result<()> {
    resize_sessions(|| Session::builder().with_backend(steelix::cuda::Cuda))
}

#[test]
fn resize_does_not_reopen_an_overwritten_or_removed_model() -> Result<()> {
    use std::{fs, io::Write};
    let path = std::env::temp_dir().join(format!("steelix-resize-{}.onnx", std::process::id()));
    fs::File::create_new(&path)?.write_all(include_bytes!("../fixtures/linear.onnx"))?;
    let mut session = Session::from_file(&path)?;
    fs::write(&path, b"changed")?;
    let resized = session.set_batch_size(2);
    fs::remove_file(&path)?;
    resized?;
    let x = [2., -3., -1., 4.];
    let storage = session.infer(&x)?[0].as_slice().as_ptr();
    session.set_batch_size(2)?;
    let out = session.infer(&x)?;
    assert_eq!(out[0].as_slice().as_ptr(), storage);
    assert_eq!(out[0].as_slice(), [-9., -11., -13., 16., 18., 20.]);
    session.set_batch_size(1)?;
    super::check_both_apis(session)
}

#[test]
fn resize_after_dropping_embedded_weights() -> Result<()> {
    fn assert_send<T: Send>() {}
    assert_send::<Session>();
    let _: fn(&mut Session, usize) -> Result<()> = Session::set_batch_size;
    let mut bytes = include_bytes!("../fixtures/linear.onnx").to_vec();
    let mut session = Session::from_memory(&bytes)?;
    bytes.fill(0);
    drop(bytes);
    for batch in [2, 1, 4, 1] {
        session.set_batch_size(batch)?;
        assert_eq!(
            session.infer(&[2., -3.].repeat(batch))?[0].as_slice(),
            [-9., -11., -13.].repeat(batch)
        );
    }
    Ok(())
}

#[test]
fn failed_backend_build_keeps_the_old_session_and_can_retry() -> Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use steelix::backend::{Backend, BatchFactory, Executable, Plan};

    #[derive(Clone)]
    struct Device(Arc<AtomicBool>);
    impl Backend for Device {
        fn batch_factory(&self) -> Option<BatchFactory> {
            let device = self.clone();
            Some(Box::new(move || {
                Session::builder().with_backend(device.clone())
            }))
        }

        fn compile(&self, plan: &Plan) -> Result<Box<dyn Executable>> {
            anyhow::ensure!(self.0.load(Ordering::Relaxed), "device busy");
            steelix::cpu::Cpu::default().compile(plan)
        }
    }

    let ready = Arc::new(AtomicBool::new(true));
    let mut session = Session::builder()
        .with_backend(Device(ready.clone()))
        .commit_from_file(super::MODEL)?;
    ready.store(false, Ordering::Relaxed);
    session.set_batch_size(1)?;
    assert!(session.set_batch_size(4).is_err());
    assert_eq!(session.infer(&[2., -3.])?[0].as_slice(), [-9., -11., -13.]);
    ready.store(true, Ordering::Relaxed);
    session.set_batch_size(4)?;
    assert_eq!(session.infer(&[0.; 8])?[0].shape(), [4, 3]);
    Ok(())
}

#[test]
fn logical_batch_can_change_while_execution_stays_at_one() -> Result<()> {
    let mut session = Session::from_file("tests/fixtures/singleton.onnx")?;
    session.set_batch_size(3)?;
    assert_eq!(session.execution_batch_size(), 1);
    let mut padded = session.into_padded_batches()?;
    let x = TensorRef::from_slice([2, 2], &[1., 2., 4., 3.])?;
    assert_eq!(
        padded.run(inputs![x])?["id"].data(),
        TensorData::Int64(&[1, 0])
    );
    let mut session = padded.into_session();
    session.set_batch_size(1)?;
    assert_eq!(session.inputs()[0].shape(), [1, 2]);
    assert_eq!(
        session.infer(&[3., 1.])?["id"].data(),
        TensorData::Int64(&[0])
    );
    Ok(())
}

#[test]
fn named_inputs_share_external_table_after_model_removal() -> Result<()> {
    use std::fs;
    let dir = std::env::temp_dir().join(format!("steelix-table-{}", std::process::id()));
    let model = dir.join("lookup.onnx");
    let table = dir.join("table.bin");
    fs::create_dir(&dir)?;
    fs::write(&model, super::LOOKUP)?;
    fs::write(&table, super::WEIGHTS[0].1)?;
    let session = Session::builder()
        .with_input_shape([1])
        .with_input_shapes([("x", [1, 2])])
        .commit_from_file(&model);
    // Windows keeps a read-only mapping and denies writes until drop.
    #[cfg(windows)]
    assert!(fs::OpenOptions::new().write(true).open(&table).is_err());
    #[cfg(not(windows))]
    fs::remove_file(&table)?;
    fs::remove_file(model)?;
    let mut session = session?;
    session.set_batch_size(2)?;
    let ids = TensorRef::from_i64_slice([2], &[2, 0])?;
    let x = TensorRef::from_slice([2, 2], &[0.; 4])?;
    let out = session.run(inputs!["ids" => ids, "x" => x])?;
    assert_eq!(out["y"].as_slice(), [5., 6., 1., 2.]);
    assert_eq!(out["best"].data(), TensorData::Int64(&[1, 1]));
    drop(session);
    #[cfg(windows)]
    fs::remove_file(table)?;
    fs::remove_dir(dir)?;
    Ok(())
}

#[test]
fn rejected_resize_preserves_data_dependent_session() -> Result<()> {
    let mut session = Session::builder()
        .with_input_shape([3])
        .commit_from_file("tests/fixtures/dynamic-unique.onnx")?;
    assert!(session.set_batch_size(2).is_err());
    assert_eq!(
        session.infer(&[3., 1., 3.])?["values"].as_slice(),
        [1.5, 3.5]
    );
    Ok(())
}
