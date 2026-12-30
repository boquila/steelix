//! Reusable page-locked host memory for CUDA uploads and readback.
use super::{CudaContext, Tensor, context::Restore, open_context};
use crate::Result;
use anyhow::{Context, ensure};
use cudarc::driver::PinnedHostSlice;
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

    fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: an exclusive borrow covers all the initialized pages.
        // Neither the input nor the readback has outstanding views.
        unsafe { std::slice::from_raw_parts_mut(self.base.as_ptr(), self.allocation.len()) }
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
        self.pages.as_mut_slice()
    }
}

impl Drop for PinnedInput {
    fn drop(&mut self) {
        self.restore = Restore::bind(self.pages.allocation.context()).unwrap_or_default();
    }
}

// Data-dependent outputs include headers and integer words alongside
// the float ranges loaned to the caller. Pin only sizeable readbacks.
pub(crate) struct OutputStorage(Backing);
enum Backing {
    Host(Vec<u32>),
    Pinned(Pages),
}

impl OutputStorage {
    pub(crate) fn new(ctx: &Arc<CudaContext>, words: usize) -> Result<Self> {
        let mut storage = Self(Backing::Host(Vec::new()));
        storage.grow(ctx, words)?;
        Ok(storage)
    }

    pub(crate) fn grow(&mut self, ctx: &Arc<CudaContext>, words: usize) -> Result<()> {
        // Keep the old buffer usable until every fallible step succeeds.
        // Both page-locked slabs count toward the 64 MiB limit.
        let occupied = match &self.0 {
            Backing::Host(_) => 0,
            Backing::Pinned(pages) => pages.allocation.len(),
        };
        if (64 * 1024..=MAX_FLOATS - occupied).contains(&words)
            && let Ok(pages) = Pages::zeroed(ctx, words)
        {
            self.0 = Backing::Pinned(pages);
        } else if let Backing::Host(data) = &mut self.0 {
            data.try_reserve_exact(words.saturating_sub(data.len()))?;
            data.resize(words, 0);
        } else {
            let mut data = Vec::new();
            data.try_reserve_exact(words)?;
            data.resize(words, 0);
            self.0 = Backing::Host(data);
        }
        Ok(())
    }

    pub(crate) fn words_mut(&mut self) -> &mut [u32] {
        match &mut self.0 {
            Backing::Host(words) => words,
            Backing::Pinned(pages) => bytemuck::cast_slice_mut(pages.as_mut_slice()),
        }
    }
}

impl AsRef<[f32]> for OutputStorage {
    fn as_ref(&self) -> &[f32] {
        match &self.0 {
            Backing::Host(words) => bytemuck::cast_slice(words),
            Backing::Pinned(pages) => pages.as_ref(),
        }
    }
}

pub(super) struct Readback {
    pages: Arc<Pages>,
    views: Vec<Tensor>,
}

impl Readback {
    pub(super) fn new(ctx: &Arc<CudaContext>, shapes: Vec<Vec<usize>>) -> Option<Self> {
        let len = shapes.iter().try_fold(0usize, |total, shape| {
            total.checked_add(shape.iter().copied().try_fold(1usize, usize::checked_mul)?)
        })?;
        Self::allocate(ctx, len, shapes.into_iter(), 1)
    }

    fn allocate(
        ctx: &Arc<CudaContext>,
        len: usize,
        shapes: impl Iterator<Item = Vec<usize>>,
        repeats: usize,
    ) -> Option<Self> {
        // Until expansion succeeds the original tile stays live. Count
        // both buffers against the 64 MiB page-locked output limit.
        let available = if repeats > 1 {
            MAX_FLOATS - len
        } else {
            MAX_FLOATS
        };
        let len = len.checked_mul(repeats)?;
        if !(64 * 1024..=available).contains(&len) {
            return None;
        }
        let pages = Arc::new(Pages::zeroed(ctx, len).ok()?);
        let mut views = Vec::with_capacity(shapes.size_hint().0);
        let mut offset = 0;
        for mut shape in shapes {
            if repeats > 1 {
                let batch = shape.first_mut()?;
                *batch = batch.checked_mul(repeats)?;
            }
            let view = Tensor::from_shared(shape, pages.clone(), offset).ok()?;
            offset += view.as_slice().len();
            views.push(view);
        }
        Some(Self { pages, views })
    }

    // Give each tile a separate range in each output. Preserve the original
    // readback if the larger allocation fails or exceeds the page limit.
    pub(super) fn expand(&mut self, repeats: usize) -> Option<()> {
        let ctx = self.pages.allocation.context();
        let _caller = Restore::bind(ctx).ok()?;
        let shapes = self.views.iter().map(|view| view.shape().to_vec());
        *self = Self::allocate(ctx, self.pages.allocation.len(), shapes, repeats)?;
        Some(())
    }

    // Tiles go to disjoint offsets without borrowing earlier in-flight ranges.
    // The program must drain its stream before exposing views or dropping pages.
    pub(super) fn as_mut_ptr(&mut self) -> *mut f32 {
        self.pages.base.as_ptr()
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
        backend::{Activation, Backend, ImportedPlan, Op, Plan, Slot, Step},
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
        for repeats in [1, 3] {
            check_readback(repeats)?;
        }
        Ok(())
    }

    fn check_readback(repeats: usize) -> Result<()> {
        let tile = 22_003;
        let mut exec = Cuda.compile_imported(relu_with_aliases(tile))?;
        assert!(exec.lends_outputs());
        // A failed request must leave the original tile usable.
        assert!(!exec.prepare_repeats(MAX_FLOATS / (3 * tile)));
        if repeats > 1 {
            assert!(exec.prepare_repeats(repeats));
            assert!(!exec.prepare_repeats(2));
        }
        let n = tile * repeats;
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
            assert!(values.iter().all(|v| v.shape() == [n]));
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
    fn repeated_gather_recovers_after_invalid_middle_tile() -> Result<()> {
        // One selected row reaches the pinned readback threshold.
        let n = 64 * 1024;
        let empty = |size| Slot {
            size,
            initial: None,
        };
        let table = Slot {
            size: 3 * n,
            initial: Some((1..=3 * n).map(|i| i as f32).collect()),
        };
        let mut exec = Cuda.compile_imported(ImportedPlan(Plan {
            slots: vec![empty(1), table, empty(n)],
            input: 0,
            input_shape: vec![1],
            outputs: vec![2],
            output_shapes: vec![vec![1, n]],
            steps: vec![Step {
                op: Op::Gather {
                    width: 3,
                    inner: n,
                    indices: 1,
                },
                src: vec![1, 0],
                dst: 2,
                len: n,
            }],
        }))?;
        assert!(exec.prepare_repeats(3));
        for bad in [0, 1, 2] {
            let mut ids = [0., 2., 1.];
            ids[bad] = 3.;
            let Err(error) = exec.run_borrowed(&ids, &mut []) else {
                panic!("invalid index in tile {bad} was ignored");
            };
            assert!(error.to_string().contains("index out of bounds"));
        }

        let values = exec.run_borrowed(&[2., 1., 0.], &mut [])?;
        assert_eq!(values[0].shape(), [3, n]);
        for (i, &v) in values[0].as_slice().iter().enumerate() {
            assert_eq!(v, ((2 - i / n) * n + i % n + 1) as f32);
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
