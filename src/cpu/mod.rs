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

#[cfg(not(target_family = "wasm"))]
mod dispatch;
#[cfg(target_family = "wasm")]
mod dispatch {
    // Browser Wasm has no OS threads. Rayon parallel iterators use their
    // single-thread fallback, so run the whole inference on this thread.
    pub(super) struct Dispatch;
    impl Dispatch {
        pub(super) fn infer(&mut self, f: impl FnOnce()) {
            f();
        }
    }
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod pack;
#[cfg(windows)]
mod placement;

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

#[cfg(test)]
pub(crate) fn vector_support() -> bool {
    #[cfg(target_arch = "x86_64")]
    if use_wide() {
        return true;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    return narrow::enabled();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    false
}

impl Backend for Cpu {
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
