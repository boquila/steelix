//! Read projected tokens in [batch, token, head, channel] order and write
//! rotated, scaled query or transposed key heads directly to the consumer.
use super::*;
use std::arch::x86_64::*;

#[derive(Clone, Copy)]
pub(super) struct Layout {
    heads: usize,
    transpose: bool,
    scale: f32,
}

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
    for i in 0..p.steps.len() {
        if let Some((step, layout, chain)) = pattern(p, i, &uses, &producer)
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

fn pattern(
    p: &Plan,
    i: usize,
    uses: &[usize],
    producer: &[Option<usize>],
) -> Option<(Step, Layout, Vec<usize>)> {
    let mul = &p.steps[i];
    let Op::Binary {
        kind: Binary::Mul,
        shape,
        a,
        b,
    } = &mul.op
    else {
        return None;
    };
    let &[scale] = p.slots[mul.src[1]].initial.as_deref()? else {
        return None;
    };
    if !scale.is_finite() || b.iter().any(|&v| v != 0) || !attention::contiguous(shape, a, 1) {
        return None;
    }
    let prev = |k: usize| {
        let id = p.steps[k].src[0];
        let j = producer[id]?;
        (j < k && uses[id] == 1 && p.steps[j].len == mul.len).then_some(j)
    };
    let last = prev(i)?;
    let transpose = matches!(p.steps[last].op, Op::Permute { .. });
    let rot = if transpose { prev(last)? } else { last };
    let Op::Rotary {
        width: 64,
        period,
        prefix,
    } = p.steps[rot].op
    else {
        return None;
    };
    let input = prev(rot)?;
    let Op::Permute { shape, strides } = &p.steps[input].op else {
        return None;
    };
    let &[batch, heads, tokens, 64] = shape.as_slice() else {
        return None;
    };
    let stride = tokens * 64;
    if strides.as_slice() != [heads * stride, 64, heads * 64, 1]
        || batch * heads * stride != mul.len
        || prefix + period != stride
        || !prefix.is_multiple_of(64)
        || period == 0
    {
        return None;
    }
    let mut chain = vec![input, rot];
    if transpose {
        let Op::Permute { shape, strides } = &p.steps[last].op else {
            return None;
        };
        if shape != &[batch * heads, 64, tokens] || strides != &[stride, 1, 64] {
            return None;
        }
        chain.push(last);
    }
    let mut step = p.steps[rot].clone();
    step.src[0] = p.steps[input].src[0];
    step.dst = mul.dst;
    Some((
        step,
        Layout {
            heads,
            transpose,
            scale,
        },
        chain,
    ))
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
    dst.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(h, out)| {
            let base = ((h / heads) * tokens * heads + (h % heads)) * 64;
            // SAFETY: base selects one head of a complete sample. Every token
            // has 64 contiguous channels and every rotated token has a table row.
            unsafe {
                let factor = _mm512_set1_ps(scale);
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
                            let lo = _mm512_mul_ps(lo, factor);
                            let hi = _mm512_mul_ps(hi, factor);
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
fn scaled_heads_preserve_prefix_and_odd_final_key_tiles() {
    let cpu = Cpu { threads: 2 };
    for (tokens, prefix, transpose) in [(17, 0, false), (9, 64, true), (201, 320, true)] {
        let stride = tokens * 64;
        let len = 6 * stride;
        let period = stride - prefix;
        let values = |n: usize, seed: usize| {
            (0..n)
                .map(|i| (i * seed % 113) as f32 * 0.013 - 0.68)
                .collect::<Vec<_>>()
        };
        let mut slots: Vec<_> = (0..9)
            .map(|_| Slot {
                size: len,
                initial: None,
            })
            .collect();
        slots[2] = Slot {
            size: period,
            initial: Some(values(period, 5)),
        };
        slots[3] = Slot {
            size: period,
            initial: Some(values(period, 7)),
        };
        slots[4] = Slot {
            size: 1,
            initial: Some(vec![0.35355338]),
        };
        let mut steps = vec![
            Step {
                op: Op::Unary(Activation::Identity),
                src: vec![0],
                dst: 1,
                len,
            },
            Step {
                op: Op::Permute {
                    shape: vec![2, 3, tokens, 64],
                    strides: vec![3 * stride, 64, 192, 1],
                },
                src: vec![1],
                dst: 5,
                len,
            },
            Step {
                op: Op::Rotary {
                    width: 64,
                    period,
                    prefix,
                },
                src: vec![5, 2, 3],
                dst: 6,
                len,
            },
        ];
        let (r, c, src) = if transpose {
            steps.push(Step {
                op: Op::Permute {
                    shape: vec![6, 64, tokens],
                    strides: vec![stride, 1, 64],
                },
                src: vec![6],
                dst: 7,
                len,
            });
            (64, tokens, 7)
        } else {
            (tokens, 64, 6)
        };
        steps.push(Step {
            op: Op::Binary {
                kind: Binary::Mul,
                shape: vec![2, 3, r, c],
                a: vec![3 * stride, stride, c, 1],
                b: vec![0; 4],
            },
            src: vec![src, 4],
            dst: 8,
            len,
        });
        let mut p = Plan {
            slots,
            steps,
            input: 0,
            input_shape: vec![2, tokens, 3, 64],
            outputs: vec![8],
            output_shapes: vec![vec![2, 3, r, c]],
        };
        let matches = |p: &Plan| pattern(p, p.steps.len() - 1, &p.uses(), &p.producers()).is_some();
        assert!(matches(&p));
        if is_x86_feature_detected!("avx512f") {
            let x = values(len, 19);
            let eval = |mut exec: Box<dyn Executable>| {
                let mut out = Tensor {
                    name: "out".into(),
                    shape: p.output_shapes[0].clone(),
                    data: vec![f32::NAN; len],
                };
                exec.run(&x, std::slice::from_mut(&mut out)).unwrap();
                out.data
            };
            assert_eq!(
                eval(cpu.compile(&p).unwrap()),
                eval(cpu.compile_imported(ImportedPlan(p.clone())).unwrap())
            );
        }
        p.outputs.push(6);
        assert!(!matches(&p));
        p.outputs.pop();
        if let Op::Permute { strides, .. } = &mut p.steps[1].op {
            strides.swap(1, 2);
        }
        assert!(!matches(&p));
    }
}
