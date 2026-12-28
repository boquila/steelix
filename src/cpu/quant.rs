use super::Op;
use crate::backend::TableFormat;
use rayon::prelude::*;

// Even the worst-case partial sum of centered byte products fits in FP32.
pub(super) const EXACT_K: usize = (1 << f32::MANTISSA_DIGITS) / (255 * 255);

pub(super) fn parameters(lo: f32, hi: f32, dst: &mut [f32]) {
    let scale = (hi - lo) / 255.;
    dst[0] = if scale > 0. { scale } else { 1. };
    dst[1] = (-lo / dst[0]).round_ties_even().clamp(0., 255.);
}

pub(super) fn half(table: &[f32], width: usize, row: usize, col: usize, fp16: bool) -> f32 {
    let word = table[(row / 32 * width + col) * 16 + row % 16].to_bits();
    let bits = if row % 32 < 16 {
        word << 16
    } else {
        word & 0xffff0000
    };
    if !fp16 {
        return f32::from_bits(bits);
    }
    let sign = bits & 0x80000000;
    let magnitude = (bits >> 16) & 0x7fff;
    let value = if magnitude < 1024 {
        (magnitude as f32 / 16_777_216.).to_bits()
    } else {
        let bias = if magnitude >= 0x7c00 { 224 } else { 112 };
        (magnitude << 13) + (bias << 23)
    };
    f32::from_bits(sign | value)
}

pub(super) fn run<'a>(op: &Op, x: &[f32], src: &dyn Fn(usize) -> &'a [f32], dst: &mut [f32]) {
    match *op {
        Op::PackedGather {
            width,
            inner,
            format,
        } => {
            for (row, &idx) in dst.chunks_exact_mut(inner).zip(src(1)) {
                let i = idx as isize;
                let i = if i < 0 { i + width as isize } else { i } as usize;
                assert!(i < width, "gather index out of bounds");
                if let TableFormat::Half { fp16 } = format {
                    for (j, out) in row.iter_mut().enumerate() {
                        *out = half(x, inner, i, j, fp16);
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
        Op::MatMulNBits {
            k,
            n,
            bits,
            block,
            zero_points,
        } => {
            let (weights, scales) = (src(1), src(2));
            let zeros = zero_points.then(|| src(3));
            let blocks = k.div_ceil(block);
            #[cfg(target_arch = "x86_64")]
            if bits == 4
                && block.is_multiple_of(32)
                && k.is_multiple_of(block)
                && n.is_multiple_of(4)
                && !zero_points
                && is_x86_feature_detected!("avx512f")
            {
                dst.par_chunks_exact_mut(4)
                    .with_min_len((4096 / k).max(1))
                    .enumerate()
                    .for_each(|(i, out)| {
                        let r = i * 4 / n;
                        let c = i * 4 % n;
                        let x = &x[r * k..][..k];
                        let w = &weights[c * k / 8..][..4 * (k / 8)];
                        let s = &scales[c * blocks..][..4 * blocks];
                        // SAFETY: Complete 32-element groups in each of four columns.
                        unsafe {
                            four_bit(x, w, s, block, out);
                        }
                    });
                return;
            }
            let per_word = 32 / bits;
            let mask = (1u32 << bits) - 1;
            let center = (1u32 << (bits - 1)) as f32;
            dst.par_iter_mut()
                .with_min_len((16384 / k).max(1))
                .enumerate()
                .for_each(|(i, out)| {
                    let row = &x[i / n * k..][..k];
                    let mut sum = 0.;
                    for (j, chunk) in row.chunks(block).enumerate() {
                        let group = i % n * blocks + j;
                        let scale = scales[group];
                        let zero = zeros.map_or(center, |z| z[group]);
                        let w = &weights[group * (block / per_word)..];
                        for (l, &a) in chunk.iter().enumerate() {
                            let q = (w[l / per_word].to_bits() >> (l % per_word * bits)) & mask;
                            sum += a * ((q as f32 - zero) * scale);
                        }
                    }
                    *out = sum;
                });
        }
        Op::QuantizationRange { len } => {
            let (mut lo, mut hi) = (0f32, 0f32);
            for &v in &x[..len] {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            parameters(lo, hi, dst);
        }
        Op::LinearQuantization {
            width,
            inner,
            signed,
        } => {
            let (s, z) = (src(1), src(2));
            let apply = |v: f32, j: usize| {
                if let Some(signed) = signed {
                    let lo = if signed { -128. } else { 0. };
                    ((v / s[j]).round_ties_even() + z[j]).clamp(lo, lo + 255.)
                } else {
                    (v - z[j]) * s[j]
                }
            };
            for (i, (o, &v)) in dst.iter_mut().zip(x).enumerate() {
                *o = apply(v, if width == 1 { 0 } else { i / inner % width });
            }
        }
        Op::MatMulInteger {
            m,
            k,
            n,
            row_zero,
            column_zero,
        } => {
            let (b, az, bz) = (src(1), src(2), src(3));
            dst.par_chunks_exact_mut(n)
                .with_min_len((4096 / (k * n)).max(1))
                .enumerate()
                .for_each(|(i, out)| {
                    let a = &x[i * k..][..k];
                    let b = &b[i / m * k * n..][..k * n];
                    let zero = az[if row_zero { i % m } else { 0 }];
                    // Walk contiguous weight rows and reuse each left value.
                    if !column_zero && k <= EXACT_K {
                        out.fill(0.);
                        for (&v, row) in a.iter().zip(b.chunks_exact(n)) {
                            let lhs = v - zero;
                            for (sum, &w) in out.iter_mut().zip(row) {
                                *sum += lhs * (w - bz[0]);
                            }
                        }
                        return;
                    }
                    let zero = zero as i32;
                    for (j, v) in out.iter_mut().enumerate() {
                        let z = bz[if column_zero { j } else { 0 }] as i32;
                        let mut sum = 0i32;
                        for p in 0..k {
                            let lhs = (a[p] as i32).wrapping_sub(zero);
                            let rhs = (b[p * n + j] as i32).wrapping_sub(z);
                            sum = sum.wrapping_add(lhs.wrapping_mul(rhs));
                        }
                        *v = sum as f32;
                    }
                });
        }
        Op::PackedMatMulInteger { k, n } => {
            let w = bytemuck::cast_slice::<_, i32>(src(1));
            let zero = src(2)[0] as i32;
            #[cfg(target_arch = "x86_64")]
            if n.is_multiple_of(64)
                && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("avx512vl")
            {
                dst.par_chunks_mut(n * 4)
                    .zip(x.par_chunks(k * 4))
                    .for_each(|(out, rows)| {
                        // SAFETY: Each output tile holds 64 columns. The final row of
                        // the validated weight matrix contains the correction terms.
                        unsafe {
                            if out.len() == n * 4 {
                                vnni::<4>(k, n, rows, w, zero, out)
                            } else {
                                for (x, y) in rows.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
                                    vnni::<1>(k, n, x, w, zero, y)
                                }
                            }
                        }
                    });
                return;
            }
            dst.par_chunks_exact_mut(n)
                .zip(x.par_chunks_exact(k))
                .for_each(|(out, row)| {
                    for (j, v) in out.iter_mut().enumerate() {
                        let mut sum = 0i32;
                        for (g, x) in row.as_chunks::<4>().0.iter().enumerate() {
                            let bytes = w[g * n + j].to_le_bytes();
                            for p in 0..4 {
                                let a = (x[p] as i32).wrapping_sub(zero);
                                sum = sum.wrapping_add(a.wrapping_mul(i32::from(bytes[p] as i8)));
                            }
                        }
                        *v = sum as f32;
                    }
                });
        }
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn four_bit(x: &[f32], weights: &[f32], scales: &[f32], block: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let blocks = x.len() / block;
    let mut acc = [_mm512_setzero_ps(); 4];
    let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
    let mask = _mm512_set1_epi32(15);
    let center = _mm512_set1_epi32(8);
    // SAFETY: Each step reads 32 consecutive inputs and 16 bytes per column.
    unsafe {
        for i in (0..x.len()).step_by(32) {
            let a = _mm512_loadu_ps(x.as_ptr().add(i));
            let b = _mm512_loadu_ps(x.as_ptr().add(i + 16));
            let lo = _mm512_permutex2var_ps(a, even, b);
            let hi = _mm512_permutex2var_ps(a, odd, b);
            for j in 0..4 {
                let s = _mm512_set1_ps(scales[j * blocks + i / block]);
                let ptr = weights.as_ptr().add((j * x.len() + i) / 8);
                let w = _mm512_cvtepu8_epi32(_mm_loadu_si128(ptr.cast()));
                let decode = |q| _mm512_mul_ps(s, _mm512_cvtepi32_ps(_mm512_sub_epi32(q, center)));
                acc[j] = _mm512_fmadd_ps(lo, decode(_mm512_and_si512(w, mask)), acc[j]);
                acc[j] = _mm512_fmadd_ps(hi, decode(_mm512_srli_epi32::<4>(w)), acc[j]);
            }
        }
    }
    for (v, a) in out.iter_mut().zip(acc) {
        *v = _mm512_reduce_add_ps(a);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512vl")]
unsafe fn vnni<const ROWS: usize>(
    k: usize,
    n: usize,
    x: &[f32],
    w: &[i32],
    zero: i32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_set1_epi32(zero);
    debug_assert!(out.len() == ROWS * n && x.len() == ROWS * k && w.len() >= (k / 4 + 1) * n);
    // SAFETY: Complete 4-byte activation groups and 64-column weight and output tiles.
    unsafe {
        for j in (0..n).step_by(64) {
            // A fixed number of rows keeps the dot products in registers.
            let mut accum = [[_mm512_setzero_si512(); 4]; ROWS];
            for g in 0..k / 4 {
                let weights: [_; 4] = std::array::from_fn(|i| {
                    _mm512_loadu_si512(w.as_ptr().add(g * n + j + i * 16).cast())
                });
                for (r, sums) in accum.iter_mut().enumerate() {
                    let a = _mm_loadu_ps(x.as_ptr().add(r * k + g * 4));
                    let a = _mm512_set1_epi32(_mm_cvtsi128_si32(_mm_cvtepi32_epi8(
                        _mm_cvttps_epi32(a),
                    )));
                    for i in 0..4 {
                        sums[i] = _mm512_dpbusd_epi32(sums[i], a, weights[i]);
                    }
                }
            }
            for i in 0..4 {
                let sums = _mm512_loadu_si512(w.as_ptr().add(k / 4 * n + j + i * 16).cast());
                let correction = _mm512_mullo_epi32(zero, sums);
                for (r, row) in accum.iter().enumerate() {
                    let y = _mm512_cvtepi32_ps(_mm512_sub_epi32(row[i], correction));
                    _mm512_storeu_ps(out.as_mut_ptr().add(r * n + j + i * 16), y);
                }
            }
        }
    }
}
