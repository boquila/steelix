//! Reusable page-locked host memory for CUDA uploads and readback.
use super::{CudaContext, CudaStream, Plan, Storage, Tensor, context::Restore, open_context};
use crate::Result;
use anyhow::{Context, ensure};
use cudarc::driver::{DriverError, PinnedHostSlice};
use std::{ptr::NonNull, sync::Arc};

const MAX_FLOATS: usize = 64 * 1024 * 1024 / size_of::<f32>();

struct Pages {
    allocation: PinnedHostSlice<f32>,
    base: NonNull<f32>,
}

// SAFETY: the CUDA allocation owns these pages at a stable address. Input
// writes require an exclusive borrow. Readback views are private to the
// executable and cannot outlive its shared borrow or overlap the next run.
unsafe impl Send for Pages {}
unsafe impl Sync for Pages {}
impl std::panic::RefUnwindSafe for Pages {}

impl Pages {
    fn zeroed(ctx: &Arc<CudaContext>, len: usize) -> Result<Self> {
        // SAFETY: both callers bound len. Use cacheable host pages for
        // ordinary reads and writes. Initialize before creating any slices.
        let mut allocation = unsafe { ctx.alloc_pinned_with_flags::<f32>(len, 0) }
            .context("could not allocate CUDA pinned memory")?;
        let base = NonNull::new(allocation.as_mut_ptr()?).context("null CUDA pinned memory")?;
        // SAFETY: exclusively owned aligned allocation with space for len floats.
        unsafe { base.as_ptr().write_bytes(0, len) };
        Ok(Self { allocation, base })
    }
}

impl AsRef<[f32]> for Pages {
    fn as_ref(&self) -> &[f32] {
        // SAFETY: initialized before constructing views. Input writes use
        // exclusive borrows. Readback follows a completed stream wait.
        unsafe { std::slice::from_raw_parts(self.base.as_ptr(), self.allocation.len()) }
    }
}

/// A reusable, page-locked host buffer for one FP32 input.
///
/// Write the next input directly into [Self::as_mut_slice] and pass
/// [Self::as_slice] to [crate::Session::infer]. CUDA can upload these pages
/// directly. Copying an existing slice into this buffer may cost more than
/// passing that slice to the session.
pub struct PinnedInput {
    pages: Pages,
    // Restore the caller after the pages and their CUDA context are dropped.
    restore: Option<Restore>,
}

impl PinnedInput {
    /// Allocate `len` zeroed floats on the host. Each buffer is limited to
    /// 64 MiB. Returns an error for zero length, unavailable CUDA or a failed
    /// page lock. Allocate once and reuse across calls.
    pub fn new(len: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_FLOATS).contains(&len),
            "CUDA pinned input requires 1 to {MAX_FLOATS} floats"
        );
        let (_caller, ctx) = open_context()?;
        Ok(Self {
            pages: Pages::zeroed(&ctx, len)?,
            restore: None,
        })
    }

    /// Borrow the current input. The session finishes its upload before returning.
    pub fn as_slice(&self) -> &[f32] {
        self.pages.as_ref()
    }

    /// Borrow the entire buffer to prepare the next input.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: the exclusive borrow prevents outstanding input views.
        unsafe {
            std::slice::from_raw_parts_mut(self.pages.base.as_ptr(), self.pages.allocation.len())
        }
    }
}

impl Drop for PinnedInput {
    fn drop(&mut self) {
        self.restore = Restore::bind(self.pages.allocation.context()).unwrap_or_default();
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
        if !(64 * 1024..=MAX_FLOATS).contains(&len) {
            return None;
        }
        let pages = Arc::new(Pages::zeroed(ctx, len).ok()?);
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
        slots: &Storage,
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
                stream.memcpy_dtoh(&slots.view(id).slice(..len), head)?;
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
        Result, Session, TensorData,
        backend::{Activation, Backend, ImportedPlan, Op, Slot, Step},
        cuda::{Cuda, context_tests::caller},
    };

    #[test]
    fn invalid_lengths_are_rejected_before_driver_setup() {
        for len in [0, MAX_FLOATS + 1, usize::MAX] {
            let err = PinnedInput::new(len).err().unwrap();
            assert!(err.to_string().contains("pinned input requires"));
        }
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn pinned_input_replays_and_restores_each_callers_context() -> Result<()> {
        for bound in [false, true] {
            let mut input = caller(bound, || PinnedInput::new(2))?;
            let input = caller(!bound, move || {
                let mut session = Session::builder()
                    .with_backend(Cuda)
                    .commit_from_file("tests/fixtures/linear.onnx")?;
                assert_eq!(input.as_slice(), [0., 0.]);
                let base = input.as_slice().as_ptr();
                for (values, expected) in
                    [([2., -3.], [-9., -11., -13.]), ([-1., 4.], [16., 18., 20.])]
                {
                    input.as_mut_slice().copy_from_slice(&values);
                    let y = session.infer(input.as_slice())?;
                    assert_eq!(y["y"].as_slice(), expected);
                    assert_eq!(input.as_slice().as_ptr(), base);
                    assert_eq!(input.as_slice(), values);
                }
                Ok(input)
            })?;
            caller(bound, move || {
                drop(input);
                Ok(())
            })?;
        }
        Ok(())
    }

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
