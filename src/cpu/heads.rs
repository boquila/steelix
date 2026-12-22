//! Read projected tokens in [batch, token, head, channel] order and write
//! rotated query or transposed key heads directly to the consumer.
use super::*;
use std::arch::x86_64::*;

pub(super) use crate::backend::rotary::{Layout, pattern};

pub(super) fn fuse(p: &mut Plan, mut kernels: Vec<Kernel>) -> Vec<Kernel> {
    if !is_x86_feature_detected!("avx512f")
        || !p
            .steps
            .iter()
            .any(|s| matches!(s.op, Op::Rotary { width: 64, .. }))
    {
        return kernels;
    }
    let uses = p.uses();
    let producer = p.producers();
    let mut drop = vec![false; p.steps.len()];
    // Match the longest chain first, including any final scale.
    for i in (0..p.steps.len()).rev() {
        if !drop[i]
            && let Some((step, layout, chain)) = pattern(p, i, &uses, &producer)
            && matches!(kernels[i], Kernel::Generic)
            && chain.iter().all(|&j| matches!(kernels[j], Kernel::Generic))
        {
            for j in chain {
                drop[j] = true;
            }
            p.steps[i] = step;
            kernels[i] = Kernel::Rotated(layout);
        }
    }
    let mut skip = drop.iter();
    p.steps.retain(|_| !*skip.next().unwrap());
    let mut skip = drop.iter();
    kernels.retain(|_| !*skip.next().unwrap());
    kernels
}

// Values often arrive as [batch, token, head, 64], then get rearranged
// just for the probability-times-value product. Its output is rearranged
// back. Read and write the original rows with the same strided product.
pub(super) fn interleave(p: &mut Plan, kernels: &mut Vec<Kernel>) {
    if !p
        .steps
        .iter()
        .any(|s| matches!(s.op, Op::Attention64 { queries: 8.., .. }))
    {
        return;
    }
    let uses = p.uses();
    let producer = p.producers();
    let mut drop = vec![false; p.steps.len()];
    for i in 0..p.steps.len() - 1 {
        let Some((j, heads)) = attention::interleaved(p, i, &uses, &producer) else {
            continue;
        };
        if drop[j]
            || [j, i, i + 1]
                .iter()
                .any(|&id| !matches!(kernels[id], Kernel::Generic))
        {
            continue;
        }
        let input = p.steps[j].src[0];
        let dst = p.steps[i + 1].dst;
        p.steps[i].src[2] = input;
        p.steps[i].dst = dst;
        kernels[i] = Kernel::Interleaved(heads);
        drop[j] = true;
        drop[i + 1] = true;
    }
    let mut skip = drop.iter();
    p.steps.retain(|_| !*skip.next().unwrap());
    let mut skip = drop.into_iter();
    kernels.retain(|_| !skip.next().unwrap());
}

#[target_feature(enable = "avx512f")]
pub(super) fn run(
    Layout {
        heads,
        transpose,
        scale,
    }: Layout,
    prefix: usize,
    period: usize,
    [x, cos, sin]: [&[f32]; 3],
    dst: &mut [f32],
) {
    let stride = prefix.checked_add(period).unwrap();
    assert!(
        heads > 0
            && period > 0
            && period.is_multiple_of(64)
            && prefix.is_multiple_of(64)
            && dst.len().is_multiple_of(heads.checked_mul(stride).unwrap())
            && x.len() >= dst.len()
            && cos.len() >= period
            && sin.len() >= period
    );
    let tokens = stride / 64;
    // With no scale the prefix is a byte-for-byte copy. Multiplying
    // it by one would change signaling NaNs into quiet NaNs.
    let mask = if scale.is_some() { u16::MAX } else { 0 };
    dst.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(h, out)| {
            let base = ((h / heads) * tokens * heads + (h % heads)) * 64;
            // SAFETY: base selects one head of a complete sample. Every token
            // has 64 contiguous channels and every rotated token has a table row.
            unsafe {
                let factor = _mm512_set1_ps(scale.unwrap_or(1.));
                let mut tile = [[_mm512_setzero_ps(); 16]; 4];
                for t in (0..tokens).step_by(16) {
                    let count = (tokens - t).min(16);
                    for r in 0..count {
                        let offset = (t + r) * 64;
                        let src = x.as_ptr().add(base + offset * heads);
                        for j in 0..2 {
                            let col = j * 16;
                            let lo = _mm512_loadu_ps(src.add(col));
                            let hi = _mm512_loadu_ps(src.add(col + 32));
                            let (lo, hi) = if offset < prefix {
                                (lo, hi)
                            } else {
                                let d = offset - prefix + col;
                                let c = cos.as_ptr().add(d);
                                let s = sin.as_ptr().add(d);
                                // Keep the original two products and the addition
                                // separate. Apply the scalar only after rotation.
                                let neg = _mm512_mul_ps(hi, _mm512_set1_ps(-1.));
                                let a = _mm512_add_ps(
                                    _mm512_mul_ps(lo, _mm512_loadu_ps(c)),
                                    _mm512_mul_ps(neg, _mm512_loadu_ps(s)),
                                );
                                let b = _mm512_add_ps(
                                    _mm512_mul_ps(hi, _mm512_loadu_ps(c.add(32))),
                                    _mm512_mul_ps(lo, _mm512_loadu_ps(s.add(32))),
                                );
                                (a, b)
                            };
                            let lo = _mm512_mask_mul_ps(lo, mask, lo, factor);
                            let hi = _mm512_mask_mul_ps(hi, mask, hi, factor);
                            if transpose {
                                tile[j][r] = lo;
                                tile[j + 2][r] = hi;
                            } else {
                                let ptr = out.as_mut_ptr().add(offset + col);
                                _mm512_storeu_ps(ptr, lo);
                                _mm512_storeu_ps(ptr.add(32), hi);
                            }
                        }
                    }
                    if transpose {
                        let mask = ((1u32 << count) - 1) as u16;
                        for (j, rows) in tile.iter_mut().enumerate() {
                            transpose16(rows);
                            // Only the first count lanes were supplied in the last tile.
                            for (c, &v) in rows.iter().enumerate() {
                                let ptr = out.as_mut_ptr().add((16 * j + c) * tokens + t);
                                _mm512_mask_storeu_ps(ptr, mask, v);
                            }
                        }
                    }
                }
            }
        });
}

// Matrix transposes sometimes split the channel axis into heads. Only
// flatten adjacent axes when they cover exactly one contiguous input row.
pub(super) fn transpose_layout(shape: &[usize], strides: &[usize], len: usize) -> Option<Kernel> {
    let (&rows, axes) = shape.split_last()?;
    let (&cols, pitches) = strides.split_last()?;
    if axes.len() != pitches.len()
        || rows < 32
        || cols < 16
        || !rows.is_multiple_of(16)
        || !cols.is_multiple_of(16)
    {
        return None;
    }
    let mut left = cols;
    let mut span = 1usize;
    for (&dim, &pitch) in axes.iter().zip(pitches).rev() {
        if dim == 0 {
            return None;
        }
        if left > 1 {
            if pitch != span || !left.is_multiple_of(dim) {
                return None;
            }
            left /= dim;
        } else if pitch != span.checked_mul(rows)? {
            return None;
        }
        span = span.checked_mul(dim)?;
    }
    (left == 1 && span.checked_mul(rows)? == len).then_some(Kernel::Transpose { rows, cols })
}

// SAFETY: rows and cols must be the whole-tile dimensions returned
// by transpose_layout for this destination.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn transpose(rows: usize, cols: usize, src: &[f32], dst: &mut [f32]) {
    assert!(src.len() >= dst.len());
    dst.par_chunks_exact_mut(16 * rows)
        .enumerate()
        .for_each(|(i, block)| {
            let base = i * 16 / cols * rows * cols + i * 16 % cols;
            // Each worker reads 16 consecutive columns from one matrix
            // and owns the corresponding 16 complete destination rows.
            for r in (0..rows).step_by(16) {
                // SAFETY: transpose_layout checks both dimensions are
                // multiples of 16 and the matrices cover the full output.
                unsafe {
                    let mut tile = std::array::from_fn(|j| {
                        _mm512_loadu_ps(src.as_ptr().add(base + (r + j) * cols))
                    });
                    transpose16(&mut tile);
                    for (j, &v) in tile.iter().enumerate() {
                        _mm512_storeu_ps(block.as_mut_ptr().add(j * rows + r), v);
                    }
                }
            }
        });
}

#[test]
fn transpose_accepts_only_whole_matrices_and_preserves_every_lane() {
    let len = 3 * 48 * 80;
    for (shape, strides) in [
        (&[3, 3, 16, 80][..], &[3840, 16, 1, 48][..]),
        (&[3, 48, 80][..], &[3840, 1, 48][..]),
    ] {
        assert!(matches!(
            transpose_layout(shape, strides, len),
            Some(Kernel::Transpose { rows: 80, cols: 48 })
        ));
        assert!(transpose_layout(shape, strides, len - 1).is_none());
    }
    for (n, p) in [
        ([3, 3, 16, 80], [3840, 1, 3, 48]),
        ([3, 2, 24, 80], [3840, 24, 1, 32]),
        ([3, 3, 16, 79], [3792, 16, 1, 48]),
        ([3, 3, 16, 80], [0, 16, 1, 48]),
    ] {
        assert!(transpose_layout(&n, &p, n.iter().product()).is_none());
    }
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    let x = (0..len)
        .map(|i| f32::from_bits(0x7f800000 + i as u32))
        .collect::<Vec<_>>();
    let mut y = vec![0.; len];
    // SAFETY: checked above.
    unsafe { transpose(80, 48, &x, &mut y) };
    for (i, v) in y.iter().enumerate() {
        let j = i / 3840 * 3840 + i % 80 * 48 + i / 80 % 48;
        assert_eq!(v.to_bits(), x[j].to_bits());
    }
}

#[target_feature(enable = "avx512f")]
pub(super) fn transpose16(rows: &mut [__m512; 16]) {
    for group in rows.as_chunks_mut::<4>().0 {
        let [a, b, c, d] = *group;
        let ab0 = _mm512_unpacklo_ps(a, b);
        let ab1 = _mm512_unpackhi_ps(a, b);
        let cd0 = _mm512_unpacklo_ps(c, d);
        let cd1 = _mm512_unpackhi_ps(c, d);
        *group = [
            _mm512_shuffle_ps::<0x44>(ab0, cd0),
            _mm512_shuffle_ps::<0xee>(ab0, cd0),
            _mm512_shuffle_ps::<0x44>(ab1, cd1),
            _mm512_shuffle_ps::<0xee>(ab1, cd1),
        ];
    }
    for i in 0..4 {
        let [a, b, c, d] = [rows[i], rows[i + 4], rows[i + 8], rows[i + 12]];
        let ab0 = _mm512_shuffle_f32x4::<0x88>(a, b);
        let ab1 = _mm512_shuffle_f32x4::<0xdd>(a, b);
        let cd0 = _mm512_shuffle_f32x4::<0x88>(c, d);
        let cd1 = _mm512_shuffle_f32x4::<0xdd>(c, d);
        rows[i] = _mm512_shuffle_f32x4::<0x88>(ab0, cd0);
        rows[i + 4] = _mm512_shuffle_f32x4::<0x88>(ab1, cd1);
        rows[i + 8] = _mm512_shuffle_f32x4::<0xdd>(ab0, cd0);
        rows[i + 12] = _mm512_shuffle_f32x4::<0xdd>(ab1, cd1);
    }
}

#[test]
fn rotated_heads_preserve_prefix_and_odd_final_key_tiles() {
    let cpu = Cpu { threads: 2 };
    for (mut p, mut x) in crate::backend::rotary::head_cases() {
        let len = x.len();
        let matches = |p: &Plan| pattern(p, p.steps.len() - 1, &p.uses(), &p.producers()).is_some();
        assert!(matches(&p));
        if !matches!(p.steps.last().unwrap().op, Op::Binary { .. }) {
            x[0] = f32::from_bits(0x7f800001);
        }
        if is_x86_feature_detected!("avx512f") {
            let eval = |mut exec: Box<dyn Executable>| {
                let mut out = Tensor {
                    typed: Default::default(),
                    shape: p.output_shapes[0].clone(),
                    data: vec![f32::NAN; len],
                };
                exec.run(&x, std::slice::from_mut(&mut out)).unwrap();
                out.data.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            assert_eq!(
                eval(cpu.compile(&p).unwrap()),
                eval(cpu.compile_imported(ImportedPlan(p.clone())).unwrap())
            );
        }
        p.outputs.push(5);
        assert!(!matches(&p));
        p.outputs.pop();
        if let Op::Permute { strides, .. } = &mut p.steps[1].op {
            strides.swap(1, 2);
        }
        assert!(!matches(&p));
    }
}

#[cfg(test)]
mod interleaved;
