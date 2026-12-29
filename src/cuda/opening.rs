//! Open the driver and load the common kernels while the importer builds the plan.
use super::{
    Backend, Bound, Cuda, Device, Executable, ImportedPlan, Plan, Result, context::Restore, load,
};
use anyhow::{Context, anyhow};
use std::cell::{Cell, OnceCell};
use std::thread::{Builder, JoinHandle};

struct Opening {
    job: Cell<Option<JoinHandle<Result<Device>>>>,
    ready: OnceCell<Result<Device>>,
}

pub(super) fn start() -> Option<Box<dyn Backend>> {
    // If a worker cannot be started, the builder will use Cuda synchronously.
    let job = Builder::new()
        .name("steelix-cuda".to_owned())
        // Restore the worker's context here. Only the device crosses threads.
        .spawn(|| Ok(load()?.device))
        .ok()?;
    Some(Box::new(Opening::new(job)))
}

impl Opening {
    fn new(job: JoinHandle<Result<Device>>) -> Self {
        Self {
            job: Cell::new(Some(job)),
            ready: OnceCell::new(),
        }
    }

    fn get(&self) -> Result<Bound> {
        // A batch retry or conditional branch can reuse the same module.
        // Each compiled program still owns its stream, graph and buffers.
        let result = self.ready.get_or_init(|| {
            self.job
                .take()
                .context("missing CUDA setup worker")?
                .join()
                .map_err(|_| anyhow!("CUDA device setup panicked"))?
        });
        let device = result.as_ref().map_err(|e| anyhow!("{e:#}"))?;
        let caller = Restore::bind(&device.ctx)?;
        Ok(Bound {
            device: device.clone(),
            _caller: caller,
        })
    }
}

impl Drop for Opening {
    fn drop(&mut self) {
        // Decoding or lowering can fail before get() is called.
        let result = self.ready.take().or_else(|| self.job.take()?.join().ok());
        if let Some(Ok(device)) = result {
            let _caller = Restore::bind(&device.ctx).unwrap_or_default();
            drop(device);
        }
    }
}

impl Backend for Opening {
    fn compile(&self, plan: &Plan) -> Result<Box<dyn Executable>> {
        Cuda::direct(plan, || self.get())
    }

    fn compile_imported(&self, plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        Cuda::imported(plan, || self.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, thread};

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
