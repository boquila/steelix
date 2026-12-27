//! Open the adapter while the builder decodes and plans the model.
use super::{Backend, DeviceContext, Executable, ImportedPlan, Plan, Result, Wgpu};
use std::cell::Cell;
use std::thread::{Builder, JoinHandle};

enum Setup {
    Pending(JoinHandle<Result<DeviceContext>>),
    Reopen,
    Failed,
}

struct Opening(Cell<Setup>);

pub(super) fn start() -> Option<Box<dyn Backend>> {
    let job = Builder::new()
        .name("steelix-wgpu".to_owned())
        .spawn(Wgpu::open)
        .ok()?;
    Some(Box::new(Opening(Cell::new(Setup::Pending(job)))))
}

impl Opening {
    fn take(&self) -> Result<DeviceContext> {
        let context = match self.0.replace(Setup::Failed) {
            Setup::Pending(job) => job
                .join()
                .map_err(|_| anyhow::anyhow!("WGPU device setup panicked"))??,
            // A smaller batch can recover from a plan that does not fit.
            // Give each attempt an exclusive device.
            Setup::Reopen => Wgpu::open()?,
            // A smaller batch cannot repair a failed adapter.
            Setup::Failed => anyhow::bail!("WGPU device setup already failed"),
        };
        self.0.set(Setup::Reopen);
        Ok(context)
    }
}

impl Drop for Opening {
    fn drop(&mut self) {
        // A failed import must not leave a device opening in the background.
        if let Setup::Pending(job) = self.0.replace(Setup::Failed) {
            let _ = job.join();
        }
    }
}

impl Backend for Opening {
    fn dynamic_device(&self) -> Result<crate::backend::DynamicDevice> {
        Ok(crate::backend::DynamicDevice::Gpu(self.take()?))
    }

    fn compile(&self, p: &Plan) -> Result<Box<dyn Executable>> {
        Wgpu::direct(p, || self.take())
    }

    fn compile_imported(&self, plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        Wgpu::imported(plan, || self.take())
    }
}

#[test]
fn failed_device_setup_is_not_repeated_for_smaller_batches() {
    let job = std::thread::spawn(|| anyhow::bail!("adapter unavailable"));
    let pending = Opening(Cell::new(Setup::Pending(job)));
    let error = pending.take().err().unwrap();
    assert_eq!(error.to_string(), "adapter unavailable");
    let retry = pending.take().err().unwrap();
    assert_eq!(retry.to_string(), "WGPU device setup already failed");
}

#[test]
fn dropping_setup_joins_the_worker() {
    let (done, completed) = std::sync::mpsc::channel();
    let job = std::thread::spawn(move || {
        done.send(()).unwrap();
        anyhow::bail!("import cancelled")
    });
    drop(Opening(Cell::new(Setup::Pending(job))));
    completed.try_recv().unwrap();
}
