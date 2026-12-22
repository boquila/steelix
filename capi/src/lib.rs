//! C ABI for the public Steelix API. See include/steelix.h for the contract.
mod io;
#[cfg(test)]
mod mixed;

use io::{Metadata, ModelInfo, Runner, Tensor};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::{ptr, slice};
use steelix::{Session, session::SessionBuilder};

#[repr(C)]
pub struct Shape {
    name: *const c_char,
    dims: *const usize,
    rank: usize,
}

#[repr(C)]
pub struct Options {
    backend: u32,
    batch_size: usize,
    shapes: *const Shape,
    shape_count: usize,
}

// Opaque to the caller. Only runner is ever mutably borrowed after construction.
pub struct Handle {
    metadata: Metadata,
    runner: Runner,
}

#[repr(i32)]
#[derive(Debug, PartialEq, Eq)]
pub enum Status {
    Ok = 0,
    InvalidArgument = 1,
    Runtime = 2,
    Panic = 3,
}

enum Failure {
    Invalid(String),
    Runtime(steelix::Error),
}

impl From<steelix::Error> for Failure {
    fn from(err: steelix::Error) -> Self {
        Self::Runtime(err)
    }
}

type Result<T> = std::result::Result<T, Failure>;

thread_local! {
    static ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn call(f: impl FnOnce() -> Result<()>) -> Status {
    // Successful calls never access thread-local storage or format messages.
    // Formatting a runtime error also executes Rust code. Keep that inside
    // the boundary so even a faulty Display implementation cannot unwind to C.
    let (status, message) = match catch_unwind(AssertUnwindSafe(|| {
        f().map_err(|error| match error {
            Failure::Invalid(message) => (Status::InvalidArgument, message),
            Failure::Runtime(err) => (Status::Runtime, format!("{err:#}")),
        })
    })) {
        Ok(Ok(())) => return Status::Ok,
        Ok(Err(error)) => error,
        Err(payload) => {
            // Ordinary panic messages are safe to drop. An unknown
            // payload could panic again in its destructor.
            if !payload.is::<String>() && !payload.is::<&str>() {
                std::mem::forget(payload);
            }
            (
                Status::Panic,
                "Steelix panicked. Close this session.".to_owned(),
            )
        }
    };
    let _ = ERROR.try_with(|e| {
        let message = CString::new(message.replace('\0', "?")).unwrap_or_default();
        e.replace(message);
    });
    status
}

// SAFETY: the caller guarantees readable initialized storage for 'a. Detect
// null, size and alignment mistakes before creating any Rust reference.
unsafe fn array<'a, T>(p: *const T, n: usize) -> Result<&'a [T]> {
    if n == 0 {
        return Ok(&[]);
    }
    if p.is_null() || !p.is_aligned() || n > isize::MAX as usize / size_of::<T>() {
        return Err(Failure::Invalid("invalid buffer address or length".into()));
    }
    Ok(unsafe { slice::from_raw_parts(p, n) })
}

// SAFETY: non-null pointers are required to designate a NUL-terminated string.
unsafe fn text<'a>(p: *const c_char) -> Result<&'a str> {
    if p.is_null() {
        return Err(Failure::Invalid("missing string".into()));
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| Failure::Invalid("expected UTF-8".into()))
}

// SAFETY: options and their nested pointers are borrowed for this call.
unsafe fn builder(options: *const Options) -> Result<SessionBuilder> {
    let mut builder = Session::builder();
    if options.is_null() {
        return Ok(builder);
    }
    if !options.is_aligned() {
        return Err(Failure::Invalid("unaligned options".into()));
    }
    let opts = unsafe { &*options };
    match opts.backend {
        0 => {}
        #[cfg(feature = "wgpu")]
        1 => builder = builder.with_backend(steelix::gpu::Wgpu),
        #[cfg(not(feature = "wgpu"))]
        1 => return Err(Failure::Invalid("WGPU is disabled in this build".into())),
        _ => return Err(Failure::Invalid("unknown backend".into())),
    }
    if opts.batch_size != 0 {
        builder = builder.with_batch_size(opts.batch_size);
    }
    let mut shapes = std::collections::HashMap::new();
    for shape in unsafe { array(opts.shapes, opts.shape_count)? } {
        if shape.rank > 8 {
            return Err(Failure::Invalid(
                "inputs support at most eight dimensions".into(),
            ));
        }
        let name = unsafe { text(shape.name)? };
        let dims = unsafe { array(shape.dims, shape.rank)? };
        if opts.batch_size != 0 && dims.first() != Some(&opts.batch_size) {
            return Err(Failure::Invalid(format!(
                "input {name:?} must start with batch size {}",
                opts.batch_size
            )));
        }
        if dims.contains(&0) || shapes.insert(name, dims).is_some() {
            return Err(Failure::Invalid(format!(
                "duplicate input or zero dimension for {name:?}"
            )));
        }
    }
    Ok(builder.with_input_shapes(shapes))
}

#[unsafe(no_mangle)]
pub extern "C" fn steelix_abi_version() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn steelix_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

#[unsafe(no_mangle)]
pub extern "C" fn steelix_last_error() -> *const c_char {
    ERROR
        .try_with(|e| e.borrow().as_ptr())
        .unwrap_or(c"diagnostic unavailable".as_ptr())
}

// Validate and clear a caller's output pointer before any fallible operation.
// SAFETY: out denotes a writable pointer slot that aliases no other argument.
unsafe fn clear<T: Copy>(out: *mut T, empty: T) -> Result<()> {
    if out.is_null() || !out.is_aligned() {
        return Err(Failure::Invalid(
            "missing or unaligned output pointer".into(),
        ));
    }
    unsafe { out.write(empty) };
    Ok(())
}

unsafe fn open(
    options: *const Options,
    out: *mut *mut Handle,
    load: impl FnOnce(SessionBuilder) -> Result<Session>,
) -> Status {
    call(|| {
        // SAFETY: both exported constructors enforce the same C contract.
        unsafe { clear(out, ptr::null_mut())? };
        let session = load(unsafe { builder(options)? })?;
        let handle = Box::new(Handle {
            metadata: Metadata::new(&session)?,
            runner: Runner::new(session),
        });
        unsafe { out.write(Box::into_raw(handle)) };
        Ok(())
    })
}

/// # Safety
/// Provide a terminated path, readable options or NULL and a writable output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn steelix_open(
    path: *const c_char,
    options: *const Options,
    out: *mut *mut Handle,
) -> Status {
    unsafe { open(options, out, |b| Ok(b.commit_from_file(text(path)?)?)) }
}

/// # Safety
/// Provide len readable bytes, readable options or NULL and a writable output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn steelix_open_memory(
    bytes: *const u8,
    len: usize,
    options: *const Options,
    out: *mut *mut Handle,
) -> Status {
    unsafe {
        open(options, out, |b| {
            Ok(b.commit_from_memory(array(bytes, len)?).map_err(|error| {
                error.context("cannot load embedded model. For external weights use steelix_open")
            })?)
        })
    }
}

/// # Safety
/// The session must be live or NULL. The view borrows the session until close.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn steelix_info(session: *const Handle) -> *const ModelInfo {
    if session.is_null() || !session.is_aligned() {
        return ptr::null();
    }
    unsafe { &raw const (*session).metadata.info }
}

/// # Safety
/// Exclusively borrow a live handle. The input descriptors and their data are
/// readable, and outputs is a separate writable slot. See steelix.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn steelix_run(
    session: *mut Handle,
    inputs: *const Tensor,
    input_count: usize,
    outputs: *mut *const Tensor,
) -> Status {
    call(|| {
        unsafe { clear(outputs, ptr::null())? };
        if session.is_null() || !session.is_aligned() {
            return Err(Failure::Invalid("missing or unaligned session".into()));
        }
        // SAFETY: one caller per handle. Metadata can remain borrowed by C.
        let runner = unsafe { &mut (*session).runner };
        if runner.poisoned {
            return Err(Failure::Invalid("close the session after a panic".into()));
        }
        runner.poisoned = true;
        let result = unsafe { runner.run(inputs, input_count) };
        runner.poisoned = false;
        unsafe { outputs.write(result?) };
        Ok(())
    })
}

/// # Safety
/// Pass NULL or an exclusively owned handle returned by a successful open,
/// exactly once. Discard all views before entering this function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn steelix_close(session: *mut Handle) {
    if !session.is_null() {
        call(|| {
            // SAFETY: the caller returns ownership of this Box exactly once.
            drop(unsafe { Box::from_raw(session) });
            Ok(())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_belong_to_the_calling_thread() {
        let diagnostic = || unsafe { CStr::from_ptr(steelix_last_error()).to_owned() };
        assert_eq!(
            call(|| Err(Failure::Invalid("bad\0shape".into()))),
            Status::InvalidArgument
        );
        std::thread::spawn(move || {
            assert_eq!(
                call(|| Err(steelix::Error::msg("load failed").into())),
                Status::Runtime
            );
            assert_eq!(diagnostic().as_c_str(), c"load failed");
        })
        .join()
        .unwrap();
        assert_eq!(call(|| Ok(())), Status::Ok);
        assert_eq!(diagnostic().as_c_str(), c"bad?shape");
    }

    #[test]
    fn catches_panics_in_error_messages() {
        #[derive(Debug)]
        struct Broken;
        impl std::fmt::Display for Broken {
            fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                panic!("formatting failed")
            }
        }
        assert_eq!(
            call(|| Err(steelix::Error::msg(Broken).into())),
            Status::Panic
        );
        let message = unsafe { CStr::from_ptr(steelix_last_error()) };
        assert!(message.to_str().unwrap().contains("panicked"));
    }
}
