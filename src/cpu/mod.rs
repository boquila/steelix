//! Select one CPU engine before planning. Each engine owns its packed weights,
//! layout and worker callbacks, so the inner loops never branch on the ISA.
#![allow(
    clippy::duplicate_mod,
    reason = "engine.rs is instantiated with different target features and vector types"
)]
use crate::{
    Result,
    backend::{Backend, Executable, ImportedPlan, Op, Plan},
};
mod quant;

#[cfg(not(target_family = "wasm"))]
mod dispatch;
#[cfg(target_family = "wasm")]
mod dispatch {
    // Browser Wasm has no OS threads. Rayon parallel iterators use their
    // single-thread fallback, so run the whole inference on this thread.
    pub(crate) struct Dispatch;
    impl Dispatch {
        pub(crate) fn infer(&mut self, f: impl FnOnce()) {
            f();
        }
    }
}
pub(crate) use dispatch::Dispatch;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod pack;
#[cfg(windows)]
mod placement;

fn copy(dst: &mut [f32], src: &[f32]) {
    use rayon::prelude::*;
    dst.par_chunks_mut(32768)
        .zip(src.par_chunks(32768))
        .for_each(|(o, v)| o.copy_from_slice(v));
}

pub struct Cpu {
    pub threads: usize,
}

impl Default for Cpu {
    fn default() -> Self {
        Self {
            threads: std::thread::available_parallelism().map_or(1, |n| n.get().min(8)),
        }
    }
}

// The same source specializes for each register width. The macro attaches
// the matching feature requirement to all vector entry points and helpers.
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
macro_rules! vectorized {
    () => {
        use super::avx512 as v;
    };
    ($f:item) => {
        #[target_feature(enable = "avx512f")]
        $f
    };
}
#[cfg(target_arch = "x86_64")]
#[path = "engine.rs"]
mod wide;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod narrow;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! vectorized {
    () => {
        use super::narrow as v;
    };
    ($f:item) => {
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        $f
    };
}
#[path = "engine.rs"]
mod standard;

pub(crate) use standard::index;
#[cfg(test)]
pub(crate) use standard::ops::fuse_scales;

#[cfg(target_arch = "x86_64")]
fn use_wide() -> bool {
    avx512::enabled()
}

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) fn vector_support() -> bool {
    #[cfg(target_arch = "x86_64")]
    if use_wide() {
        return true;
    }
    narrow::enabled()
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn pool(threads: usize) -> Result<rayon::ThreadPool> {
    let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
    #[cfg(windows)]
    let builder = {
        let preferred = placement::preferred_cores(threads);
        builder.start_handler(move |i| {
            if let Some(&cpu) = preferred.get(i) {
                placement::prefer(cpu);
            }
        })
    };
    Ok(builder.build()?)
}

impl Backend for Cpu {
    fn dynamic_device(&self) -> Result<crate::backend::DynamicDevice> {
        Ok(crate::backend::DynamicDevice::Cpu(self.threads))
    }

    fn compile_imported(&self, plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        #[cfg(target_arch = "x86_64")]
        if use_wide() {
            return wide::Cpu {
                threads: self.threads,
            }
            .compile_imported(plan);
        }
        standard::Cpu {
            threads: self.threads,
        }
        .compile_imported(plan)
    }
    fn compile(&self, plan: &Plan) -> Result<Box<dyn Executable>> {
        self.compile_owned(plan.clone())
    }
    fn compile_owned(&self, plan: Plan) -> Result<Box<dyn Executable>> {
        #[cfg(target_arch = "x86_64")]
        if use_wide() {
            return wide::Cpu {
                threads: self.threads,
            }
            .compile_owned(plan);
        }
        standard::Cpu {
            threads: self.threads,
        }
        .compile_owned(plan)
    }
}

// Import-time constant folding must follow the same feature checks.
pub(crate) fn execute<'a>(op: &Op, src: impl Fn(usize) -> &'a [f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if use_wide() {
        return wide::execute(op, src, dst);
    }
    standard::execute(op, src, dst)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! row_kernels {
    ($(fn $name:ident($($arg:ident: $ty:ty),*);)*) => {$(
        pub(crate) fn $name($($arg: $ty),*) -> bool {
            // SAFETY: Each kernel validates the views before vector loads.
            // Select only instructions supported on this processor.
            #[cfg(target_arch = "x86_64")]
            if use_wide() {
                unsafe { wide::$name($($arg),*) };
                return true;
            }
            if narrow::enabled() {
                unsafe { standard::$name($($arg),*) };
                return true;
            }
            false
        }
    )*};
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
row_kernels! {
    fn gather_rows(dims: [usize; 2], rows: &[(usize, usize)], x: &[f32], w: &[f32], dst: &mut [f32]);
    fn attention_rows(dims: [usize; 3], scale: f32, inputs: [&[f32]; 3], dst: &mut [f32]);
    fn convolve_rows(dims: [usize; 5], x: &[f32], w: &[f32], b: Option<&[f32]>, dst: &mut [f32]);
    fn snake_row(params: [f32; 2], x: &[f32], dst: &mut [f32]);
    fn short_matrix(dims: [usize; 3], x: &[f32], w: &[f32], dst: &mut [f32]);
}
