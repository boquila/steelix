use std::arch::aarch64::*;

pub(in crate::cpu) type Block = [float32x4_t; 4];

#[inline]
pub(in crate::cpu) fn enabled() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

macro_rules! op {
    ($name:ident, $intrinsic:ident, $($x:ident),+) => {
        #[inline]
        #[target_feature(enable = "neon")]
        pub(in crate::cpu) fn $name($($x: Block),+) -> Block {
            std::array::from_fn(|i| $intrinsic($($x[i]),+))
        }
    };
}
op!(add, vaddq_f32, a, b);
op!(sub, vsubq_f32, a, b);
op!(mul, vmulq_f32, a, b);
op!(div, vdivq_f32, a, b);
op!(abs, vabsq_f32, a);
op!(sqrt, vsqrtq_f32, a);
op!(round, vrndnq_f32, a);
op!(unpackhi, vzip2q_f32, a, b);
op!(unpacklo, vzip1q_f32, a, b);

#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn min(a: Block, b: Block) -> Block {
    std::array::from_fn(|i| vbslq_f32(vcltq_f32(a[i], b[i]), a[i], b[i]))
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn max(a: Block, b: Block) -> Block {
    std::array::from_fn(|i| vbslq_f32(vcgtq_f32(a[i], b[i]), a[i], b[i]))
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn fmadd(a: Block, b: Block, c: Block) -> Block {
    std::array::from_fn(|i| vfmaq_f32(c[i], a[i], b[i]))
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn fnmadd(a: Block, b: Block, c: Block) -> Block {
    std::array::from_fn(|i| vfmsq_f32(c[i], a[i], b[i]))
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn zero() -> Block {
    splat(0.)
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn splat(x: f32) -> Block {
    [vdupq_n_f32(x); 4]
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn copy_sign_if_negative(u: Block, a: Block) -> Block {
    std::array::from_fn(|i| vbslq_f32(vcltzq_f32(a[i]), vnegq_f32(u[i]), u[i]))
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn scale_exp(p: Block, n: Block) -> Block {
    // Split the exponent to cover subnormal and overflowing results.
    std::array::from_fn(|i| {
        let k = vcvtq_s32_f32(n[i]);
        let half = vshrq_n_s32::<1>(k);
        let pow = |x| vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(x, vdupq_n_s32(127))));
        vmulq_f32(vmulq_f32(p[i], pow(half)), pow(vsubq_s32(k, half)))
    })
}

#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) unsafe fn load(p: *const f32) -> Block {
    // SAFETY: caller provides a complete block.
    std::array::from_fn(|i| unsafe { vld1q_f32(p.add(i * 4)) })
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) unsafe fn store(p: *mut f32, x: Block) {
    for (i, v) in x.into_iter().enumerate() {
        // SAFETY: caller provides a complete block.
        unsafe {
            vst1q_f32(p.add(i * 4), v);
        }
    }
}

// Every partial memory access is a contiguous prefix. Stage just the
// live bytes so a short row can end on the final accessible page.
#[inline]
fn prefix(mask: u16) -> usize {
    assert_eq!(mask & mask.wrapping_add(1), 0);
    mask.count_ones() as usize
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) unsafe fn mask_load(mut a: Block, mask: u16, p: *const f32) -> Block {
    // SAFETY: the prefix contains at most sixteen readable floats and
    // Block is an array of four consecutive four-lane vectors.
    unsafe {
        if mask == u16::MAX {
            return load(p);
        }
        std::ptr::copy_nonoverlapping(p, a.as_mut_ptr().cast(), prefix(mask));
    }
    a
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) unsafe fn maskz_load(mask: u16, p: *const f32) -> Block {
    // SAFETY: same prefix contract as mask_load.
    unsafe { mask_load(zero(), mask, p) }
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) unsafe fn mask_store(p: *mut f32, mask: u16, x: Block) {
    // SAFETY: caller provides the writable prefix.
    unsafe {
        if mask == u16::MAX {
            return store(p, x);
        }
        std::ptr::copy_nonoverlapping(x.as_ptr().cast(), p, prefix(mask));
    }
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn scale_masked(a: Block, mask: u16, b: Block) -> Block {
    // Rotation scales either the whole head or none of it.
    match mask {
        0 => a,
        u16::MAX => mul(a, b),
        _ => unreachable!(),
    }
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn add_masked(a: Block, mask: u16, b: Block) -> Block {
    let sum = add(a, b);
    // SAFETY: the prefix always fits in sum.
    unsafe { mask_load(a, mask, sum.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn shuffle<const M: i32>(a: Block, b: Block) -> Block {
    const {
        assert!(M == 0x44 || M == 0xee);
    }
    std::array::from_fn(|i| {
        if M == 0x44 {
            vcombine_f32(vget_low_f32(a[i]), vget_low_f32(b[i]))
        } else {
            vcombine_f32(vget_high_f32(a[i]), vget_high_f32(b[i]))
        }
    })
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn groups<const M: i32>(a: Block, b: Block) -> Block {
    const {
        assert!(M == 0x88 || M == 0xdd);
    }
    if M == 0x88 {
        [a[0], a[2], b[0], b[2]]
    } else {
        [a[1], a[3], b[1], b[3]]
    }
}

#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn reduce_add(x: Block) -> f32 {
    let v = vaddq_f32(vaddq_f32(x[0], x[2]), vaddq_f32(x[1], x[3]));
    let sum = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    vget_lane_f32::<0>(sum) + vget_lane_f32::<1>(sum)
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) fn reduce_max(x: Block) -> f32 {
    vmaxvq_f32(vmaxq_f32(vmaxq_f32(x[0], x[2]), vmaxq_f32(x[1], x[3])))
}
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) unsafe fn unpack_bfloat(p: *const f32) -> [Block; 2] {
    // SAFETY: p holds sixteen complete pairs.
    let bits = unsafe { load(p) }.map(|v| vreinterpretq_u32_f32(v));
    [
        bits.map(|b| vreinterpretq_f32_u32(vshlq_n_u32::<16>(b))),
        bits.map(|b| vreinterpretq_f32_u32(vandq_u32(b, vdupq_n_u32(0xffff0000)))),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
pub(in crate::cpu) unsafe fn unpack_fp16(p: *const f32) -> [Block; 2] {
    // SAFETY: Each row holds sixteen complete pairs.
    let bits = unsafe { load(p) }.map(|v| vreinterpretq_u32_f32(v));
    let convert = |x| vcvt_f32_f16(vreinterpret_f16_u16(x));
    [
        bits.map(|v| convert(vmovn_u32(v))),
        bits.map(|v| convert(vshrn_n_u32::<16>(v))),
    ]
}
