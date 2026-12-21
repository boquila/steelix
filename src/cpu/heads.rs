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
        let s = &p.steps[i];
        let Op::Attention64 {
            tokens,
            queries: count @ 8..,
            ..
        } = s.op
        else {
            continue;
        };
        let &[_, _, v] = s.src.as_slice() else {
            continue;
        };
        let Some(j) = producer[v] else {
            continue;
        };
        let value = &p.steps[j];
        let result = &p.steps[i + 1];
        let (
            Op::Permute {
                shape: x,
                strides: a,
            },
            Op::Permute {
                shape: y,
                strides: b,
            },
        ) = (&value.op, &result.op)
        else {
            continue;
        };
        let &[batch, heads, t, 64] = x.as_slice() else {
            continue;
        };
        let &[input] = value.src.as_slice() else {
            continue;
        };
        if j >= i
            || drop[j]
            || uses[v] != 1
            || uses[s.dst] != 1
            || result.src != [s.dst]
            || producer[input].is_some_and(|last| last >= j)
            || [j, i, i + 1]
                .iter()
                .any(|&id| !matches!(kernels[id], Kernel::Generic))
            || t != tokens
            || heads < 2
            || batch == 0
            || y.as_slice() != [batch, count, heads, 64]
            || value.len != p.slots[input].size
            || result.len != s.len
            || batch.checked_mul(heads).and_then(|h| h.checked_mul(t * 64)) != Some(value.len)
            || batch
                .checked_mul(heads)
                .and_then(|h| h.checked_mul(count * 64))
                != Some(s.len)
            || a.as_slice() != [heads * t * 64, 64, heads * 64, 1]
            || b.as_slice() != [heads * count * 64, 64, count * 64, 1]
        {
            continue;
        }
        let dst = result.dst;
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
