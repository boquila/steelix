//! Open the adapter while the builder decodes and plans the model.
use super::{Backend, DeviceContext, Executable, ImportedPlan, Plan, Result, Wgpu};
use crate::value::Tensor;
use std::cell::Cell;
use std::sync::{Arc, Mutex};
use std::thread::{Builder, JoinHandle};

enum Setup {
    Pending(JoinHandle<Result<DeviceContext>>),
    Reopen,
    Branches(Shared),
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
            Setup::Branches(_) => anyhow::bail!("device reserved for branches"),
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

    fn compile_branch(&self, mut plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        // Keep only live constants while waiting for the first input.
        let uses = plan.0.uses();
        for (slot, n) in plan.0.slots.iter_mut().zip(uses) {
            if n == 0 {
                slot.initial = None;
            }
        }
        let shared = match self.0.replace(Setup::Failed) {
            Setup::Branches(shared) => shared,
            state => {
                self.0.set(state);
                Arc::new(Mutex::new(Some(self.take()?)))
            }
        };
        self.0.set(Setup::Branches(shared.clone()));
        let info = shared.lock().unwrap().as_ref().unwrap().0.get_info();
        Ok(Box::new(Branch {
            pending: Some((plan, shared)),
            name: format!("{} ({:?})", info.name, info.backend),
            runner: None,
        }))
    }
}

// Whichever path runs first gets the prepared device. Vulkan command
// replay requires exclusive queue ownership, so a second path opens its
// own device only if the input actually selects it.
type Shared = Arc<Mutex<Option<DeviceContext>>>;
struct Branch {
    pending: Option<(ImportedPlan, Shared)>,
    name: String,
    runner: Option<Box<dyn Executable>>,
}

impl Branch {
    fn get(&mut self) -> Result<&mut dyn Executable> {
        if let Some((plan, shared)) = self.pending.take() {
            self.runner = Some(Wgpu::imported(plan, || {
                shared.lock().unwrap().take().map_or_else(Wgpu::open, Ok)
            })?);
        }
        match &mut self.runner {
            Some(runner) => Ok(runner.as_mut()),
            None => anyhow::bail!("branch compilation previously failed"),
        }
    }
}

impl Executable for Branch {
    fn device_name(&self) -> &str {
        self.runner.as_ref().map_or(&self.name, |r| r.device_name())
    }

    fn run(&mut self, input: &[f32], outputs: &mut [Tensor]) -> Result<()> {
        self.get()?.run(input, outputs)
    }

    fn borrows_feeds(&self) -> bool {
        true
    }
    fn run_feeds<'a>(
        &'a mut self,
        input: &[f32],
        feeds: &[(usize, &[f32])],
        outputs: &'a mut [Tensor],
    ) -> Result<&'a [Tensor]> {
        self.get()?.run_feeds(input, feeds, outputs)
    }

    fn run_borrowed<'a>(
        &'a mut self,
        input: &[f32],
        outputs: &'a mut [Tensor],
    ) -> Result<&'a [Tensor]> {
        self.get()?.run_borrowed(input, outputs)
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
