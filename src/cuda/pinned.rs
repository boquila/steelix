//! Lend CUDA results from one bounded, page-locked allocation per plan.
use super::{CudaContext, CudaSlice, CudaStream, Plan, Tensor};
use cudarc::driver::{DriverError, PinnedHostSlice};
use std::{ptr::NonNull, sync::Arc};

struct Pages {
    allocation: PinnedHostSlice<f32>,
    base: NonNull<f32>,
}

// SAFETY: CUDA owns these pages at a stable address. Only the executable
// writes to them and only through an exclusive borrow of Readback. No
// reader can retain a Tensor or its Arc across the next exclusive borrow.
unsafe impl Send for Pages {}
unsafe impl Sync for Pages {}
impl std::panic::RefUnwindSafe for Pages {}

impl AsRef<[f32]> for Pages {
    fn as_ref(&self) -> &[f32] {
        // SAFETY: initialized before constructing the views. The executable
        // lends them only after the private stream completes successfully.
        unsafe { std::slice::from_raw_parts(self.base.as_ptr(), self.allocation.len()) }
    }
}

pub(super) struct Readback {
    pages: Arc<Pages>,
    views: Vec<Tensor>,
}

impl Readback {
    pub(super) fn new(ctx: &Arc<CudaContext>, plan: &Plan) -> Option<Self> {
        let len = plan.output_shapes.iter().try_fold(0usize, |total, shape| {
            total.checked_add(shape.iter().copied().try_fold(1usize, usize::checked_mul)?)
        })?;
        // Small copies use the ordinary host path. Cap page-locked output
        // storage at 64 MiB per executable and fall back under memory pressure.
        if !(64 * 1024..=16 * 1024 * 1024).contains(&len) {
            return None;
        }
        // SAFETY: initialize the allocation before creating any Rust slices.
        // Use cacheable host pages for reading (no WRITE_COMBINED flag).
        let mut allocation = unsafe { ctx.alloc_pinned_with_flags::<f32>(len, 0) }.ok()?;
        let base = NonNull::new(allocation.as_mut_ptr().ok()?)?;
        // SAFETY: base covers len floats and is exclusively owned here.
        unsafe { base.as_ptr().write_bytes(0, len) };
        let pages = Arc::new(Pages { allocation, base });
        let mut views = Vec::with_capacity(plan.output_shapes.len());
        let mut offset = 0;
        for shape in &plan.output_shapes {
            views.push(Tensor::from_shared(shape.clone(), pages.clone(), offset).ok()?);
            offset += shape.iter().product::<usize>();
        }
        Some(Self { pages, views })
    }

    /// # Safety
    /// Synchronize this stream even after partial submission before exposing,
    /// reusing or dropping the readback. Never submit to another stream.
    pub(super) unsafe fn enqueue(
        &mut self,
        stream: &Arc<CudaStream>,
        slots: &[CudaSlice<f32>],
        outputs: &[usize],
    ) -> Result<(), DriverError> {
        // SAFETY: this exclusive borrow prevents outstanding readers. All
        // views were created over these pages and are private to this owner.
        let mut dst = unsafe {
            std::slice::from_raw_parts_mut(self.pages.base.as_ptr(), self.pages.allocation.len())
        };
        for (&id, view) in outputs.iter().zip(&self.views) {
            let len = view.shape().iter().product::<usize>();
            if len > 0 {
                let (head, rest) = dst.split_at_mut(len);
                stream.memcpy_dtoh(&slots[id].slice(..len), head)?;
                dst = rest;
            }
        }
        Ok(())
    }

    pub(super) fn views(&self) -> &[Tensor] {
        &self.views
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result, TensorData,
        backend::{Activation, Backend, ImportedPlan, Op, Slot, Step},
        cuda::Cuda,
    };

    fn relu_with_aliases(n: usize) -> ImportedPlan {
        ImportedPlan(Plan {
            slots: vec![
                Slot {
                    size: n,
                    initial: None
                };
                2
            ],
            input: 0,
            input_shape: vec![n],
            outputs: vec![0, 1, 0],
            output_shapes: vec![vec![n]; 3],
            steps: vec![Step {
                op: Op::Unary(Activation::Relu),
                src: vec![0],
                dst: 1,
                len: n,
            }],
        })
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn borrowed_outputs_survive_input_changes_and_direct_writes() -> Result<()> {
        let n = 22_003;
        let mut exec = Cuda.compile_imported(relu_with_aliases(n))?;
        assert!(exec.lends_outputs());
        let mut supplied = (0..3)
            .map(|_| Tensor::from_array(([n], vec![f32::NAN; n])))
            .collect::<Result<Vec<_>>>()?;
        let mut x = (0..n).map(|i| (i % 43) as f32 - 21.).collect::<Vec<_>>();
        assert!(exec.run_borrowed(&x[..n - 1], &mut []).is_err());
        assert!(exec.run(&x, &mut supplied[..2]).is_err());
        let mut wrong = Tensor::from_array(([n - 1], vec![0.; n - 1]))?;
        std::mem::swap(&mut supplied[0], &mut wrong);
        assert!(exec.run(&x, &mut supplied).is_err());
        supplied[0] = wrong;
        let mut address = None;
        for i in 0..4 {
            x.rotate_left(11);
            let values = if i == 2 {
                exec.run(&x, &mut supplied)?;
                &supplied[..]
            } else {
                let values = exec.run_borrowed(&x, &mut [])?;
                let ptr = values[0].as_slice().as_ptr();
                assert_eq!(*address.get_or_insert(ptr), ptr);
                assert!(values.iter().all(|t| t.data.is_empty()));
                values
            };
            assert_eq!(values.len(), 3);
            assert_eq!(values[0].as_slice(), x);
            assert_eq!(values[2].as_slice(), x);
            assert_eq!(values[1].as_slice().len(), n);
            for (&a, &b) in values[1].as_slice().iter().zip(&x) {
                assert_eq!(a, b.max(0.));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn pinned_outputs_can_be_read_and_reused_across_threads() -> Result<()> {
        let n = 22_003;
        let mut exec = Cuda.compile_imported(relu_with_aliases(n))?;
        assert!(exec.lends_outputs());
        let input = vec![3.; n];
        let first = exec.run_borrowed(&input, &mut [])?;
        let address = first[1].as_slice().as_ptr();
        let saved = std::thread::scope(|scope| {
            let reader = scope.spawn(|| first[1].as_slice().to_vec());
            assert_eq!(first[0].data(), TensorData::Float32(&input));
            reader.join().unwrap()
        });
        std::thread::scope(|scope| {
            scope
                .spawn(|| -> Result<()> {
                    let next_input = vec![-7.; n];
                    let next = exec.run_borrowed(&next_input, &mut [])?;
                    assert_eq!(next[2].data(), TensorData::Float32(&next_input));
                    assert!(next[1].as_slice().iter().all(|&x| x == 0.));
                    Ok(())
                })
                .join()
                .unwrap()
        })?;
        let last = exec.run_borrowed(&saved, &mut [])?;
        assert_eq!(last[1].as_slice().as_ptr(), address);
        assert_eq!(last[1].as_slice(), input);
        std::thread::spawn(move || drop(exec)).join().unwrap();
        assert_eq!(saved, input);
        Ok(())
    }
}
