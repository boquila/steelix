//! Benchmark-only cap. Set once before importing any model, including
//! preflight. Rayon workers observe the same policy as the parent thread.
use std::sync::OnceLock;

static CAP: OnceLock<bool> = OnceLock::new();

fn capped() -> bool {
    *CAP.get_or_init(|| {
        std::env::var_os("STEELIX_BENCH_CPU_ISA").as_deref() == Some("avx2".as_ref())
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn wide() -> bool {
    is_x86_feature_detected!("avx512f") && !capped()
}

pub fn selected() -> Result<&'static str, &'static str> {
    #[cfg(target_arch = "x86_64")]
    {
        if wide() {
            return Ok("avx512");
        }
        if super::narrow::enabled() {
            return Ok("avx2");
        }
    }
    if capped() {
        return Err("--cpu-isa avx2 requires x86-64 with AVX2 and FMA");
    }
    #[cfg(target_arch = "aarch64")]
    if super::narrow::enabled() {
        return Ok("neon");
    }
    Ok("generic")
}
