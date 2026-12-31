//! Native sixteen-lane operations for the wide engine.
use std::arch::x86_64::*;
pub(super) const NARROW: bool = false;
pub(super) use std::arch::x86_64::{
    __m512 as Block, _mm512_abs_ps as abs, _mm512_add_ps as add, _mm512_div_ps as div,
    _mm512_fmadd_ps as fmadd, _mm512_fnmadd_ps as fnmadd, _mm512_loadu_ps as load,
    _mm512_mask_loadu_ps as mask_load, _mm512_mask_storeu_ps as mask_store,
    _mm512_maskz_loadu_ps as maskz_load, _mm512_max_ps as max, _mm512_min_ps as min,
    _mm512_mul_ps as mul, _mm512_reduce_add_ps as reduce_add, _mm512_reduce_max_ps as reduce_max,
    _mm512_scalef_ps as scale_exp, _mm512_set1_ps as splat, _mm512_setzero_ps as zero,
    _mm512_shuffle_f32x4 as groups, _mm512_shuffle_ps as shuffle, _mm512_sqrt_ps as sqrt,
    _mm512_storeu_ps as store, _mm512_sub_ps as sub, _mm512_unpackhi_ps as unpackhi,
    _mm512_unpacklo_ps as unpacklo,
};

#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(feature = "bench-isa")]
    {
        super::benchmark::wide()
    }
    #[cfg(not(feature = "bench-isa"))]
    {
        is_x86_feature_detected!("avx512f")
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn round(x: Block) -> Block {
    _mm512_roundscale_ps::<0>(x)
}
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn scale_masked(a: Block, mask: u16, b: Block) -> Block {
    _mm512_mask_mul_ps(a, mask, a, b)
}
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn add_masked(a: Block, mask: u16, b: Block) -> Block {
    _mm512_mask_add_ps(a, mask, a, b)
}
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn copy_sign_if_negative(u: Block, a: Block) -> Block {
    _mm512_mask_sub_ps(u, _mm512_cmp_ps_mask::<_CMP_LT_OQ>(a, zero()), zero(), u)
}

// SAFETY: p points to sixteen packed pairs of BF16 weights.
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn unpack_bfloat(p: *const f32) -> [Block; 2] {
    let bits = unsafe { _mm512_loadu_si512(p.cast()) };
    [
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(bits)),
        _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32(-65536))),
    ]
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn unpack_fp16(p: *const f32) -> [Block; 2] {
    // SAFETY: Each row holds sixteen complete pairs.
    let bits = unsafe { _mm512_loadu_si512(p.cast()) };
    [bits, _mm512_srli_epi32::<16>(bits)].map(|v| _mm512_cvtph_ps(_mm512_cvtepi32_epi16(v)))
}
