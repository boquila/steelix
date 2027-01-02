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
mod weights;
pub(crate) use weights::BatchWeights;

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

fn gather(op: &Op, x: &[f32], ix: &[f32], dst: &mut [f32]) -> Result<()> {
    use crate::backend::TableFormat;
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    // Only failed lookups touch the shared flag. Check it once the workers join.
    let valid = AtomicBool::new(true);
    let index = |value: f32, width: usize| {
        let raw = value as isize;
        let i = if raw < 0 { raw + width as isize } else { raw } as usize;
        if i < width && raw as f32 == value {
            Some(i)
        } else {
            valid.store(false, Ordering::Relaxed);
            None
        }
    };
    match *op {
        Op::Gather {
            inner,
            width,
            indices,
        }
        | Op::GatherRows {
            inner,
            width,
            indices,
        } => {
            let period = if matches!(op, Op::GatherRows { .. }) {
                dst.len() / inner
            } else {
                indices
            };
            dst.par_chunks_exact_mut(inner)
                .with_min_len((4096 / inner).max(1))
                .enumerate()
                .for_each(|(i, out)| {
                    if let Some(j) = index(ix[i % period], width) {
                        let off = (i / indices * width + j) * inner;
                        out.copy_from_slice(&x[off..off + inner]);
                    }
                });
        }
        Op::GatherElements {
            width,
            inner,
            count,
        } => {
            dst.par_iter_mut()
                .with_min_len(4096)
                .enumerate()
                .for_each(|(i, v)| {
                    if let Some(j) = index(ix[i], width) {
                        *v = x[(i / inner / count * width + j) * inner + i % inner];
                    }
                });
        }
        Op::PackedGather {
            width,
            inner,
            format,
        } => {
            for (row, &idx) in dst.chunks_exact_mut(inner).zip(ix) {
                let Some(i) = index(idx, width) else { break };
                if let TableFormat::Half { fp16 } = format {
                    for (j, out) in row.iter_mut().enumerate() {
                        *out = quant::half(x, inner, i, j, fp16);
                    }
                } else {
                    let words = &x[i * (inner / 4)..];
                    for (out, &bits) in row.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                        *out = bits.to_le_bytes().map(|v| {
                            if matches!(format, TableFormat::Byte { signed: true }) {
                                f32::from(v as i8)
                            } else {
                                f32::from(v)
                            }
                        });
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    anyhow::ensure!(valid.into_inner(), "gather index out of bounds");
    Ok(())
}

/// CPU backend. Defaults to at most eight worker threads.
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

impl Cpu {
    fn compile_with(
        &self,
        plan: ImportedPlan,
        packing: &mut weights::Packing,
    ) -> Result<Box<dyn Executable>> {
        #[cfg(target_arch = "x86_64")]
        if use_wide() {
            return wide::Cpu {
                threads: self.threads,
            }
            .compile_with(plan, packing);
        }
        standard::Cpu {
            threads: self.threads,
        }
        .compile_with(plan, packing)
    }
}

impl Backend for Cpu {
    fn batch_factory(&self) -> Option<crate::backend::BatchFactory> {
        let threads = self.threads;
        Some(Box::new(move || {
            crate::Session::builder().with_backend(Cpu { threads })
        }))
    }

    fn dynamic_device(&self) -> Result<crate::backend::DynamicDevice> {
        Ok(crate::backend::DynamicDevice::Cpu(self.threads))
    }

    fn compile_imported(&self, plan: ImportedPlan) -> Result<Box<dyn Executable>> {
        self.compile_with(plan, &mut weights::Packing::default())
    }
    fn compile_batch(
        &self,
        plan: ImportedPlan,
        weights: &mut crate::backend::BatchWeights<'_>,
    ) -> Result<Box<dyn Executable>> {
        let mut packing = weights::Packing::new(&plan.0, weights)?;
        let runner = self.compile_with(plan, &mut packing)?;
        packing.publish(weights);
        Ok(runner)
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
