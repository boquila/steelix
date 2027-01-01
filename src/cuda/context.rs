//! Keep a caller's CUDA context stack intact, including on early returns.
use crate::Result;
use anyhow::{Context, ensure};
use cudarc::driver::{CudaContext, DriverError, result, sys};

// A nonempty guard represents exactly one stack entry. Never move a live
// guard to a different thread. Program's last field is populated only in
// Drop, so it always runs on the thread that destroys the other fields.
#[must_use]
pub(crate) struct Restore(());

impl Restore {
    // cudarc can replace the calling thread's current context during
    // device creation. Give it a copy of the current stack entry. On an
    // empty stack its first binding creates the entry instead.
    pub(super) fn loading() -> Result<Self> {
        // cudarc's probe closes its handle before loading the driver again.
        // Keep the system driver resident through init on Windows.
        #[cfg(windows)]
        let driver = Driver::open();
        #[cfg(not(windows))]
        let driver = None::<()>;
        // SAFETY: retain the fallible probe for other driver locations.
        ensure!(
            driver.is_some() || unsafe { sys::is_culib_present() },
            "CUDA driver not found"
        );
        result::init().context("could not initialize CUDA device 0")?;
        if let Some(top) = result::ctx::get_current()? {
            // SAFETY: this is the current, live context on this thread.
            unsafe { sys::cuCtxPushCurrent_v2(top) }.result()?;
        }
        Ok(Self(()))
    }

    pub(crate) fn bind(ctx: &CudaContext) -> Result<Option<Self>, DriverError> {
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

#[cfg(windows)]
struct Driver(std::ptr::NonNull<std::ffi::c_void>);

#[cfg(windows)]
impl Driver {
    fn open() -> Option<Self> {
        use windows_sys::Win32::System::LibraryLoader::{
            LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        // SAFETY: the name is NUL-terminated and the search is limited to System32.
        let handle = unsafe {
            LoadLibraryExW(
                windows_sys::core::w!("nvcuda.dll"),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        std::ptr::NonNull::new(handle).map(Self)
    }
}

#[cfg(windows)]
impl Drop for Driver {
    fn drop(&mut self) {
        // SAFETY: release only our reference, including on initialization failure.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0.as_ptr()) };
    }
}
