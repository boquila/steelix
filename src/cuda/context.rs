//! Keep a caller's CUDA context stack intact, including on early returns.
use crate::Result;
use anyhow::{Context, ensure};
use cudarc::driver::{CudaContext, DriverError, result, sys};

// A nonempty guard represents exactly one stack entry. Never move a live
// guard to a different thread. Program's last field is populated only in
// Drop, so it always runs on the thread that destroys the other fields.
#[must_use]
pub(super) struct Restore(());

impl Restore {
    // cudarc can replace the calling thread's current context during
    // device creation. Give it a copy of the current stack entry. On an
    // empty stack its first binding creates the entry instead.
    pub(super) fn loading() -> Result<Self> {
        // SAFETY: probe the driver before the lazy symbol loader.
        ensure!(unsafe { sys::is_culib_present() }, "CUDA driver not found");
        result::init().context("could not initialize CUDA device 0")?;
        if let Some(top) = result::ctx::get_current()? {
            // SAFETY: this is the current, live context on this thread.
            unsafe { sys::cuCtxPushCurrent_v2(top) }.result()?;
        }
        Ok(Self(()))
    }

    pub(super) fn bind(ctx: &CudaContext) -> Result<Option<Self>, DriverError> {
        if result::ctx::get_current()? == Some(ctx.cu_ctx()) {
            return Ok(None);
        }
        // SAFETY: the session owns this primary context through the last
        // device resource. Releasing a primary context does not pop it.
        unsafe { sys::cuCtxPushCurrent_v2(ctx.cu_ctx()) }.result()?;
        Ok(Some(Self(())))
    }
}

impl Drop for Restore {
    fn drop(&mut self) {
        // SAFETY: setting null pops the entry and is a no-op on an empty
        // stack (for example if device creation failed before binding).
        let _ = unsafe { sys::cuCtxSetCurrent(std::ptr::null_mut()) };
    }
}
