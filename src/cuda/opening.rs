//! Open the driver during import. Only fixed plans need the common kernels.
use super::{
    Backend, Bound, Cuda, CudaContext, CudaModule, Device, Executable, ImportedPlan, Plan, Restore,
    Result, fixed_module, graph_context,
};
use anyhow::{Context, anyhow};
use std::cell::{Cell, OnceCell};
use std::sync::Arc;
use std::thread::{Builder, JoinHandle};

type Job = JoinHandle<Result<Arc<CudaContext>>>;
type KernelJob = JoinHandle<Result<Arc<CudaModule>>>;

pub(super) mod stream;

struct Opening {
    pending: std::cell::RefCell<Vec<super::Resident>>,
    job: Cell<Option<Job>>,
    warming: Cell<Option<KernelJob>>,
    ready: OnceCell<Result<Arc<CudaContext>>>,
    fixed: OnceCell<Result<Arc<CudaModule>>>,
}

pub(super) fn start() -> Option<Box<dyn Backend>> {
    // If a worker cannot be started, the builder will use Cuda synchronously.
    Some(Box::new(Opening::spawn().ok()?))
}

pub(super) fn resume(previous: &super::BatchWeights) -> Option<Box<dyn Backend>> {
    Some(Box::new(Opening {
        ready: OnceCell::from(Ok(previous.ctx.upgrade()?)),
        fixed: OnceCell::from(Ok(previous.module.upgrade()?)),
        pending: Default::default(),
        job: Default::default(),
        warming: Default::default(),
    }))
}

impl Opening {
    fn spawn() -> std::io::Result<Self> {
        Builder::new()
            .name("steelix-cuda".to_owned())
            .spawn(|| {
                // Restore the worker's context before returning its handle.
                let (_caller, ctx) = graph_context()?;
                Ok(ctx)
            })
            .map(Self::new)
    }

    fn new(job: Job) -> Self {
        Self {
            pending: Default::default(),
            job: Cell::new(Some(job)),
            warming: Default::default(),
            ready: OnceCell::new(),
            fixed: OnceCell::new(),
        }
    }

    fn context(&self) -> Result<&Arc<CudaContext>> {
        let result = self.ready.get_or_init(|| {
            self.job
                .take()
                .context("missing CUDA setup worker")?
                .join()
                .map_err(|_| anyhow!("CUDA device setup panicked"))?
        });
        result.as_ref().map_err(|e| anyhow!("{e:#}"))
    }

    // When the weights are already on the GPU, load the fixed kernels
    // while the caller imports the rest of the graph.
    fn preload(&self) {
        let Some(Ok(ctx)) = self.ready.get() else {
            return;
        };
        let ctx = ctx.clone();
        let job = Builder::new()
            .name("steelix-cuda".to_owned())
            .spawn(move || {
                let _caller = Restore::bind(&ctx)?;
                fixed_module(&ctx)
            });
        self.warming.set(job.ok());
    }

    fn get(&self) -> Result<Bound> {
        let ctx = self.context()?;
        let caller = Restore::bind(ctx)?;
        // Batch retries and branches share one fixed module or its error.
        let module = self
            .fixed
            .get_or_init(|| match self.warming.take() {
                Some(job) => job
                    .join()
                    .map_err(|_| anyhow!("CUDA module setup panicked"))?,
                None => fixed_module(ctx),
            })
            .as_ref()
            .map_err(|e| anyhow!("{e:#}"))?;
        Ok(Bound {
            device: Device {
                resident: self.pending.take(),
                cached: Default::default(),
                tensor: None,
                ctx: ctx.clone(),
                module: module.clone(),
            },
            _caller: caller,
        })
    }
}

impl Drop for Opening {
    fn drop(&mut self) {
        // Decoding or lowering can fail before get() is called.
        let result = self.ready.take().or_else(|| self.job.take()?.join().ok());
        if let Some(Ok(ctx)) = result {
            let _caller = Restore::bind(&ctx).unwrap_or_default();
            if let Some(job) = self.warming.take() {
                let _ = job.join();
            }
            drop(self.pending.take());
            drop(self.fixed.take());
            drop(ctx);
        }
    }
}

impl Opening {
    fn packed(&self, plan: &ImportedPlan) -> bool {
        // Check before layout selection, while each logical weight is
        // still empty. A retry may already have reloaded its full values.
        self.pending.borrow().iter().any(|r| {
            r.packed_columns.is_some()
                && r.slot
                    .get()
                    .and_then(|&id| plan.0.slots.get(id))
                    .is_some_and(|s| s.initial.as_ref().is_some_and(Vec::is_empty))
        })
    }
}

impl Backend for Opening {
    fn image_input_limit(&self) -> usize {
        Cuda.image_input_limit()
    }

    fn image_workspace(&self) -> u64 {
        Cuda.image_workspace()
    }

    fn dynamic_device(&self) -> Result<crate::backend::DynamicDevice> {
        Ok(super::dynamic_context(self.context()?.clone()))
    }

    fn compile(&self, plan: &Plan) -> Result<Box<dyn Executable>> {
        Cuda::direct(plan, || self.get())
    }

    fn compile_imported(&self, plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        let packed = self.packed(&plan);
        Cuda::imported(plan, || self.get(), packed, None)
    }

    fn compile_batch(
        &self,
        plan: ImportedPlan,
        weights: &mut crate::backend::BatchWeights<'_>,
    ) -> Result<Box<dyn Executable>> {
        let packed = self.packed(&plan);
        Cuda::imported(plan, || self.get(), packed, Some(weights))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, thread};

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn only_fixed_plans_load_the_common_module() -> Result<()> {
        let opening = Opening::spawn()?;
        let _dynamic = opening.dynamic_device()?;
        assert!(opening.fixed.get().is_none());
        let first = opening.get()?;
        let retry = opening.get()?;
        assert!(Arc::ptr_eq(&first.device.module, &retry.device.module));
        Ok(())
    }

    #[test]
    fn import_failure_joins_the_setup_worker() {
        let (tx, rx) = mpsc::channel();
        let job = thread::spawn(move || {
            tx.send(()).unwrap();
            Err(anyhow!("unused setup"))
        });
        drop(Opening::new(job));
        rx.try_recv().unwrap();
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn skipped_compile_joins_kernel_loader_and_restores_context() -> Result<()> {
        let _caller = Restore::loading()?;
        let before = cudarc::driver::result::ctx::get_current()?;
        let opening = Opening::spawn()?;
        opening.context()?;
        opening.preload();
        drop(opening);
        assert_eq!(cudarc::driver::result::ctx::get_current()?, before);
        Ok(())
    }

    #[test]
    fn batch_retries_preserve_setup_errors() {
        let job = thread::spawn(|| Err(anyhow!("no device").context("opening CUDA")));
        let opening = Opening::new(job);
        for _ in 0..2 {
            let Err(error) = opening.get() else {
                panic!("unexpected device");
            };
            assert_eq!(error.to_string(), "opening CUDA: no device");
        }
    }

    #[test]
    fn setup_panic_returns_an_error_to_the_importer() {
        let opening = Opening::new(thread::spawn(|| panic!("driver setup")));
        let Err(error) = opening.get() else {
            panic!("unexpected device");
        };
        assert_eq!(error.to_string(), "CUDA device setup panicked");
    }
}
