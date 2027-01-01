use super::Cuda;
use crate::{
    Result, Session, Tensor,
    backend::{Activation, Backend, Op, Plan, Slot, Step},
};
use cudarc::driver::{CudaContext, result};

// Each operation gets a fresh thread. A separate context on the same GPU
// makes accidental binding of Steelix's primary context observable.
pub(super) fn caller<T: Send + 'static>(
    bound: bool,
    operation: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    std::thread::spawn(move || {
        result::init()?;
        let owner = bound
            .then(|| CudaContext::new_non_primary(0, 0))
            .transpose()?;
        let expected = owner.as_ref().map(|ctx| ctx.cu_ctx());
        assert_eq!(result::ctx::get_current()?, expected);
        let value = operation();
        assert_eq!(result::ctx::get_current()?, expected);
        if owner.is_some() {
            // SAFETY: pop this fresh thread's one test-owned stack entry.
            // A duplicate entry would hide a leak from the equality above.
            unsafe { result::ctx::set_current(std::ptr::null_mut()) }?;
            assert_eq!(result::ctx::get_current()?, None);
        }
        value
    })
    .join()
    .unwrap()
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn shared_primary_context_is_neither_popped_nor_duplicated() -> Result<()> {
    caller(false, || {
        let primary = CudaContext::new(0)?;
        let mut session = Session::builder()
            .with_backend(Cuda)
            .commit_from_file("tests/fixtures/linear.onnx")?;
        session.infer(&[1., 2.])?;
        drop(session);
        assert_eq!(result::ctx::get_current()?, Some(primary.cu_ctx()));
        drop(primary);
        // SAFETY: remove the test's own primary context from its fresh thread.
        unsafe { result::ctx::set_current(std::ptr::null_mut()) }?;
        Ok(())
    })
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn direct_compile_run_and_drop_preserve_each_callers_context() -> Result<()> {
    for bound in [false, true] {
        let mut program = caller(bound, || {
            Cuda.compile(&Plan {
                slots: vec![
                    Slot {
                        size: 2,
                        initial: None
                    };
                    2
                ],
                input: 0,
                input_shape: vec![2],
                outputs: vec![1],
                output_shapes: vec![vec![2]],
                steps: vec![Step {
                    op: Op::Unary(Activation::Relu),
                    src: vec![0],
                    dst: 1,
                    len: 2,
                }],
            })
        })?;
        let program = caller(!bound, move || {
            let mut out = [Tensor::from_array(([2], vec![f32::NAN; 2]))?];
            program.run(&[-1., 2.], &mut out)?;
            assert_eq!(out[0].as_slice(), [0., 2.]);
            Ok(program)
        })?;
        caller(bound, move || {
            drop(program);
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn session_worker_inference_and_drop_preserve_each_callers_context() -> Result<()> {
    for bound in [false, true] {
        let mut session = caller(bound, || {
            Session::builder()
                .with_backend(Cuda)
                .commit_from_file("tests/fixtures/linear.onnx")
        })?;
        let session = caller(!bound, move || {
            let y = session.infer(&[2., -3.])?;
            assert_eq!(y["y"].as_slice(), [-9., -11., -13.]);
            Ok(session)
        })?;
        caller(bound, move || {
            drop(session);
            Ok(())
        })?;

        // Decoding can fail while the setup worker still owns the module.
        caller(bound, || {
            assert!(
                Session::builder()
                    .with_backend(Cuda)
                    .commit_from_memory(&[0xff])
                    .is_err()
            );
            Ok(())
        })?;
    }
    Ok(())
}
