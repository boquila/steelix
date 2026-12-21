//! Dedicated Windows heap census. This executable links the MSVC
//! AddressSanitizer runtime. It is never used for timing or memory samples.
use crate::Result;
use serde_json::{Value, json};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static REQUESTS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static FREES: AtomicU64 = AtomicU64::new(0);

// Called by the allocator on any thread. Do not allocate, lock or log here.
extern "C" fn request(p: *const c_void, n: usize) {
    if !p.is_null() {
        REQUESTS.fetch_add(1, Relaxed);
        BYTES.fetch_add(n as u64, Relaxed);
    }
}
extern "C" fn release(p: *const c_void) {
    if !p.is_null() {
        FREES.fetch_add(1, Relaxed);
    }
}

unsafe extern "C" {
    fn __sanitizer_install_malloc_and_free_hooks(
        a: extern "C" fn(*const c_void, usize),
        d: extern "C" fn(*const c_void),
    ) -> i32;
    fn malloc(n: usize) -> *mut c_void;
    fn realloc(p: *mut c_void, n: usize) -> *mut c_void;
    fn free(p: *mut c_void);
}
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    fn GetModuleFileNameW(module: *mut c_void, buf: *mut u16, len: u32) -> u32;
    fn GetProcessHeap() -> *mut c_void;
    fn HeapCreate(options: u32, initial: usize, maximum: usize) -> *mut c_void;
    fn HeapDestroy(heap: *mut c_void) -> i32;
    fn HeapAlloc(heap: *mut c_void, flags: u32, size: usize) -> *mut c_void;
    fn HeapReAlloc(heap: *mut c_void, flags: u32, ptr: *mut c_void, size: usize) -> *mut c_void;
    fn HeapFree(heap: *mut c_void, flags: u32, ptr: *mut c_void) -> i32;
}

pub(super) fn snapshot() -> [u64; 3] {
    [
        REQUESTS.load(Relaxed),
        FREES.load(Relaxed),
        BYTES.load(Relaxed),
    ]
}
pub(super) fn delta(before: [u64; 3]) -> [u64; 3] {
    let after = snapshot();
    std::array::from_fn(|i| after[i] - before[i])
}

pub struct Probe {
    pub(super) controls: Value,
    pub(super) module: String,
}

fn loaded_runtime() -> Result<String> {
    let name: Vec<_> = "clang_rt.asan_dynamic-x86_64.dll\0"
        .encode_utf16()
        .collect();
    let mut path = vec![0; 32768];
    // SAFETY: name is terminated. The executable imports the runtime for
    // its full lifetime. The module handle is borrowed, not owned.
    let len = unsafe {
        let handle = GetModuleHandleW(name.as_ptr());
        if handle.is_null() {
            return Err("ASan library not loaded".into());
        }
        GetModuleFileNameW(handle, path.as_mut_ptr(), path.len() as u32) as usize
    };
    if len == 0 || len >= path.len() {
        return Err("unknown ASan library path".into());
    }
    Ok(String::from_utf16(&path[..len])?)
}

/// Install and verify the heap collector for one benchmark process.
///
/// # Safety
/// Call exactly once on the main thread, before creating any workers.
/// The MSVC sanitizer registration API is not thread-safe.
pub unsafe fn install() -> Result<Probe> {
    // SAFETY: the caller guarantees single-threaded startup. Both callbacks
    // live for the complete process.
    if unsafe { __sanitizer_install_malloc_and_free_hooks(request, release) } <= 0 {
        return Err("ASan allocation counters unavailable".into());
    }
    let empty = delta(snapshot());
    let before = snapshot();
    drop(std::hint::black_box(vec![0u8; 1597]));
    let rust = delta(before);
    let crt = probe(None)?;
    // SAFETY: The process heap is borrowed. The private control heap is
    // created and destroyed here and only holds the temporary test block.
    let (process, private) = unsafe {
        let process = probe(Some(GetProcessHeap()))?;
        let heap = HeapCreate(0, 0, 0);
        if heap.is_null() {
            return Err("cannot create calibration heap".into());
        }
        let private = probe(Some(heap));
        if HeapDestroy(heap) == 0 {
            return Err("cannot destroy calibration heap".into());
        }
        (process, private?)
    };
    let hits = json!({"empty":empty,"rust":rust,"crt":crt,"process":process,"private":private});
    if empty != [0, 0, 0] || rust != [1, 1, 1597] || [crt, process, private] != [[2, 2, 2146]; 3] {
        return Err(format!("heap control mismatch {hits}").into());
    }
    Ok(Probe {
        controls: hits,
        module: loaded_runtime()?,
    })
}
fn probe(heap: Option<*mut c_void>) -> Result<[u64; 3]> {
    if heap.is_some_and(|h| h.is_null()) {
        return Err("invalid control heap".into());
    }
    let before = snapshot();
    // SAFETY: use the same allocator and heap through allocation, resize
    // and release. A failed resize leaves the original block live.
    unsafe {
        let p = match heap {
            Some(h) => HeapAlloc(h, 0, 509),
            None => malloc(509),
        };
        if p.is_null() {
            return Err("heap control failed".into());
        }
        let q = match heap {
            Some(h) => HeapReAlloc(h, 0, p, 1637),
            None => realloc(p, 1637),
        };
        let block = std::hint::black_box(if q.is_null() { p } else { q });
        match heap {
            Some(h) => {
                if HeapFree(h, 0, block) == 0 {
                    return Err("control free failed".into());
                }
            }
            None => free(block),
        };
        if q.is_null() {
            return Err("control resize failed".into());
        }
    }
    Ok(delta(before))
}
