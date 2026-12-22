use super::{model, node};
use crate::{
    Result, Session, TensorData, TensorRef,
    backend::{Backend, Executable, Plan},
    value::Tensor,
};
use std::sync::Arc;

fn graph() -> Vec<u8> {
    model(
        &[3, 3],
        vec![
            node("Abs", &["x"], &["a"]),
            node("Identity", &["a"], &["alias"]),
            node("Add", &["a", "x"], &["sum"]),
        ],
        vec![],
        &["a", "sum", "alias"],
    )
}

#[test]
fn infer_borrows_in_graph_order_and_reuses_run_storage() -> Result<()> {
    let mut session = Session::builder().commit_from_memory(&graph())?;
    let x = [-3., 2., 1., 0., 4., -7., 2., 1., -1.];
    let out = session.run(inputs![TensorRef::from_slice([3, 3], &x)?])?;
    assert!(out.as_array::<2>().is_err());
    let [abs, sum, alias] = out.as_array()?;
    assert!(std::ptr::eq(abs, &out["a"]));
    assert!(std::ptr::eq(sum, &out["sum"]));
    assert!(std::ptr::eq(alias, &out["alias"]));
    let ptr = sum.as_slice().as_ptr();

    let out = session.infer(&x.map(|v| -v))?;
    assert!(
        (&out)
            .into_iter()
            .map(|(name, _)| name)
            .eq(["a", "sum", "alias"])
    );
    let [abs, sum, alias] = out.as_array()?;
    assert_eq!(sum.as_slice().as_ptr(), ptr);
    assert_eq!(sum.as_slice(), x.map(|v| v.abs() - v));
    assert_eq!(abs.as_slice(), x.map(f32::abs));
    assert_eq!(alias.as_slice(), abs.as_slice());
    Ok(())
}

#[test]
fn borrowed_results_outlive_the_outputs_wrapper() -> Result<()> {
    let mut session = Session::builder().commit_from_memory(&graph())?;
    let input = [2.; 9];
    let sum = session.infer(&input)?.get("sum").unwrap();
    assert_eq!(sum.as_slice(), [4.; 9]);
    let keys = session.infer(&input)?.keys();
    assert!(keys.eq(["a", "sum", "alias"]));
    let mut values = session.infer(&input)?.values();
    assert_eq!(values.next().unwrap().as_slice(), input);
    let mut outputs = session.infer(&input)?.iter();
    let (name, tensor) = outputs.next().unwrap();
    assert_eq!(name, "a");
    assert_eq!(tensor.as_slice(), input);
    assert_eq!(outputs.len(), 2);
    Ok(())
}

#[test]
fn infer_checks_the_full_input_length() -> Result<()> {
    let mut session = Session::builder().commit_from_memory(&graph())?;
    assert!(session.infer(&[0.; 8]).is_err());
    assert!(session.infer(&[0.; 10]).is_err());
    assert_eq!(session.infer(&[0.; 9])?.len(), 3);
    Ok(())
}

#[test]
fn shared_output_bounds_and_ownership() -> Result<()> {
    fn check_traits<T: Send + Sync + std::panic::RefUnwindSafe + std::panic::UnwindSafe>() {}
    check_traits::<Tensor>();
    let storage = Arc::new(vec![1., 2., 3., 4.]);
    let mut x = Tensor::from_shared(vec![1, 3], storage.clone(), 1)?;
    let TensorData::Float32(values) = x.data() else {
        panic!("expected shared floats")
    };
    assert!(std::ptr::eq(values, &storage[1..]));
    assert_eq!(x.try_extract_tensor::<f32>()?, (&[1, 3][..], &storage[1..]));
    assert_eq!(
        x.try_extract_array::<f32>()?.as_ptr(),
        storage[1..].as_ptr()
    );
    assert!(x.try_extract_tensor::<i64>().is_err());
    assert!(Tensor::from_shared(vec![4], storage.clone(), 1).is_err());
    assert!(Tensor::from_shared(vec![2, usize::MAX], storage.clone(), 0).is_err());
    assert!(Tensor::from_shared(vec![1], storage.clone(), usize::MAX).is_err());
    x.as_mut_slice()[0] = 10.;
    assert_eq!(x.as_slice(), [10., 3., 4.]);
    assert_eq!(&storage[..], [1., 2., 3., 4.]);
    Ok(())
}

#[test]
fn reject_missing_borrowed_outputs() -> Result<()> {
    struct Missing;
    impl Backend for Missing {
        fn compile(&self, _: &Plan) -> Result<Box<dyn Executable>> {
            Ok(Box::new(Self))
        }
    }
    impl Executable for Missing {
        fn lends_outputs(&self) -> bool {
            true
        }
        fn run(&mut self, _: &[f32], _: &mut [Tensor]) -> Result<()> {
            unreachable!()
        }
        fn run_borrowed<'a>(
            &'a mut self,
            _: &[f32],
            outputs: &'a mut [Tensor],
        ) -> Result<&'a [Tensor]> {
            assert!(outputs.is_empty());
            Ok(outputs)
        }
    }
    let mut s = Session::builder()
        .with_backend(Missing)
        .commit_from_memory(&graph())?;
    assert!(
        s.run(inputs![TensorRef::from_slice([3, 3], &[0.; 9])?])
            .is_err()
    );
    assert!(s.infer(&[0.; 9]).is_err());
    Ok(())
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn readback_reuses_multiple_outputs_and_handles_short_batches() -> Result<()> {
    let mut session = Session::builder()
        .with_backend(crate::gpu::Wgpu)
        .commit_from_memory(&graph())?;
    let mapped = session.device_name().ends_with("(Vulkan HAL)");
    let x = [-3., 2., 1., 0., 4., -7., 2., 1., -1.];
    let full = session.run(inputs![TensorRef::from_slice([3, 3], &x)?])?;
    assert_eq!(full.len(), 3);
    assert!(full.keys().eq(["a", "sum", "alias"]));
    assert_eq!(full["a"].data.is_empty(), mapped);
    let ptr = full[0].as_slice().as_ptr();
    std::thread::scope(|s| {
        s.spawn(|| assert_eq!(full["alias"].as_slice(), x.map(f32::abs)));
        assert_eq!(full[1].as_slice(), x.map(|v| v.abs() + v));
    });
    let mut padded = session.into_padded_batches()?;
    let y = x.map(|v| 3. - v);
    for rows in [2, 3, 1] {
        let out = padded.run(inputs!["x"=>TensorRef::from_slice([rows,3],&y[..3*rows])?])?;
        assert_eq!(out["alias"].shape(), [rows, 3]);
        assert_eq!(
            out["sum"].try_extract_tensor::<f32>()?.1,
            &y.map(|v| v.abs() + v)[..3 * rows]
        );
        assert_eq!(
            out["a"].try_extract_array::<f32>()?.as_slice().unwrap(),
            &y.map(f32::abs)[..3 * rows]
        );
    }
    let mut session = padded.into_session();
    let out = session.run(inputs![TensorRef::from_slice([3, 3], &x)?])?;
    assert_eq!(ptr, out["a"].as_slice().as_ptr());
    assert_eq!(out["sum"].as_slice(), x.map(|v| v.abs() + v));
    Ok(())
}
