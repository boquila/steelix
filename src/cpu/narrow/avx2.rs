use std::arch::x86_64::*;

pub(in crate::cpu) type Block = [__m256; 2];

#[inline]
pub(in crate::cpu) fn enabled() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

macro_rules! op {
    ($name:ident, $intrinsic:ident, $($x:ident),+) => {
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::cpu) fn $name($($x: Block),+) -> Block {
            [$intrinsic($($x[0]),+), $intrinsic($($x[1]),+)]
        }
    };
}
op!(add, _mm256_add_ps, a, b);
op!(sub, _mm256_sub_ps, a, b);
op!(mul, _mm256_mul_ps, a, b);
op!(div, _mm256_div_ps, a, b);
op!(min, _mm256_min_ps, a, b);
op!(max, _mm256_max_ps, a, b);
op!(fmadd, _mm256_fmadd_ps, a, b, c);
op!(fnmadd, _mm256_fnmadd_ps, a, b, c);
op!(sqrt, _mm256_sqrt_ps, a);
op!(unpackhi, _mm256_unpackhi_ps, a, b);
op!(unpacklo, _mm256_unpacklo_ps, a, b);

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) fn splat(x: f32) -> Block {
    [_mm256_set1_ps(x); 2]
}
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) fn zero() -> Block {
    [_mm256_setzero_ps(); 2]
}
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) fn abs(a: Block) -> Block {
    a.map(|x| _mm256_andnot_ps(_mm256_set1_ps(-0.), x))
}
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) fn round(a: Block) -> Block {
    a.map(|x| _mm256_round_ps::<0>(x))
}
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) fn copy_sign_if_negative(u: Block, a: Block) -> Block {
    std::array::from_fn(|i| {
        let z = _mm256_setzero_ps();
        _mm256_blendv_ps(
            u[i],
            _mm256_sub_ps(z, u[i]),
            _mm256_cmp_ps::<_CMP_LT_OQ>(a[i], z),
        )
    })
}

// In exp the integral exponent lies in [-150,144]. Split it so each
// power of two is normal, even for an overflowing or subnormal product.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) fn scale_exp(p: Block, n: Block) -> Block {
    std::array::from_fn(|i| {
        let k = _mm256_cvttps_epi32(n[i]);
        let half = _mm256_srai_epi32::<1>(k);
        let pow = |x| {
            _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
                x,
                _mm256_set1_epi32(127),
            )))
        };
        _mm256_mul_ps(
            _mm256_mul_ps(p[i], pow(half)),
            pow(_mm256_sub_epi32(k, half)),
        )
    })
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) unsafe fn load(p: *const f32) -> Block {
    // SAFETY: caller provides a complete block.
    unsafe { [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))] }
}
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) unsafe fn store(p: *mut f32, x: Block) {
    // SAFETY: caller provides a complete block.
    unsafe {
        _mm256_storeu_ps(p, x[0]);
        _mm256_storeu_ps(p.add(8), x[1]);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn lanes(mask: u16) -> __m256i {
    _mm256_sllv_epi32(
        _mm256_set1_epi32(mask.into()),
        _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24),
    )
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) unsafe fn maskz_load(mask: u16, p: *const f32) -> Block {
    // SAFETY: caller supplies each selected lane. Never form a pointer
    // to the upper half when fewer than nine elements are available.
    unsafe {
        if mask == u16::MAX {
            return load(p);
        }
        let lo = if mask & 255 == 255 {
            _mm256_loadu_ps(p)
        } else {
            _mm256_maskload_ps(p, lanes(mask))
        };
        let hi = if mask > 255 {
            _mm256_maskload_ps(p.add(8), lanes(mask >> 8))
        } else {
            _mm256_setzero_ps()
        };
        [lo, hi]
    }
}
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) unsafe fn mask_store(p: *mut f32, mask: u16, x: Block) {
    // SAFETY: caller supplies each selected lane, as for maskz_load.
    unsafe {
        if mask == u16::MAX {
            return store(p, x);
        }
        if mask & 255 == 255 {
            _mm256_storeu_ps(p, x[0]);
        } else {
            _mm256_maskstore_ps(p, lanes(mask), x[0]);
        }
        if mask > 255 {
            _mm256_maskstore_ps(p.add(8), lanes(mask >> 8), x[1]);
        }
    }
}
#[inline]
#[target_feature(enable = "avx2,fma")]
fn blend(a: Block, mask: u16, b: Block) -> Block {
    [
        _mm256_blendv_ps(a[0], b[0], _mm256_castsi256_ps(lanes(mask))),
        _mm256_blendv_ps(a[1], b[1], _mm256_castsi256_ps(lanes(mask >> 8))),
    ]
}
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) unsafe fn mask_load(a: Block, mask: u16, p: *const f32) -> Block {
    // SAFETY: the same mask selects the load and merge.
    blend(a, mask, unsafe { maskz_load(mask, p) })
}
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) fn scale_masked(a: Block, mask: u16, b: Block) -> Block {
    blend(a, mask, mul(a, b))
}
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) fn add_masked(a: Block, mask: u16, b: Block) -> Block {
    blend(a, mask, add(a, b))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) fn shuffle<const M: i32>(a: Block, b: Block) -> Block {
    [
        _mm256_shuffle_ps::<M>(a[0], b[0]),
        _mm256_shuffle_ps::<M>(a[1], b[1]),
    ]
}
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) fn groups<const M: i32>(a: Block, b: Block) -> Block {
    const {
        assert!(M == 0x88 || M == 0xdd);
    }
    let pick = |x: Block| {
        if M == 0x88 {
            _mm256_permute2f128_ps::<0x20>(x[0], x[1])
        } else {
            _mm256_permute2f128_ps::<0x31>(x[0], x[1])
        }
    };
    [pick(a), pick(b)]
}
macro_rules! reduction {
    ($name:ident, $op8:ident, $op4:ident) => {
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::cpu) fn $name(x: Block) -> f32 {
            let v = $op8(x[0], x[1]);
            let v = $op4(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            let v = $op4(v, _mm_movehl_ps(v, v));
            _mm_cvtss_f32($op4(v, _mm_shuffle_ps::<0x55>(v, v)))
        }
    };
}
reduction!(reduce_add, _mm256_add_ps, _mm_add_ps);
reduction!(reduce_max, _mm256_max_ps, _mm_max_ps);

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(in crate::cpu) unsafe fn unpack_bfloat(p: *const f32) -> [Block; 2] {
    // SAFETY: p holds sixteen complete pairs.
    let bits = unsafe { load(p) }.map(|v| _mm256_castps_si256(v));
    [
        bits.map(|b| _mm256_castsi256_ps(_mm256_slli_epi32::<16>(b))),
        bits.map(|b| _mm256_castsi256_ps(_mm256_and_si256(b, _mm256_set1_epi32(-65536)))),
    ]
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub(in crate::cpu) unsafe fn unpack_fp16(p: *const f32) -> [Block; 2] {
    // SAFETY: Each row holds sixteen complete pairs.
    let bits = unsafe { load(p) }.map(|v| _mm256_castps_si256(v));
    let convert = |x| {
        _mm256_cvtph_ps(_mm_packus_epi32(
            _mm256_castsi256_si128(x),
            _mm256_extracti128_si256::<1>(x),
        ))
    };
    [
        bits.map(|v| convert(_mm256_and_si256(v, _mm256_set1_epi32(65535)))),
        bits.map(|v| convert(_mm256_srli_epi32::<16>(v))),
    ]
}
