//! Process one window head from packed [batch, window, token, 3, head, 32]
//! projections. Never materialize the split heads or quadratic score tensors.
use super::*;

pub(in crate::cpu) fn pattern(
    add: &Step,
    rest: &[Step],
    uses: &[usize],
    slots: &[Slot],
) -> Option<(Step, Kernel, usize)> {
    let Op::Binary {
        kind: Binary::Add,
        shape,
        a,
        b,
    } = &add.op
    else {
        return None;
    };
    let (batch, groups, t, width, skip) = match *shape.as_slice() {
        [b, g, t, c] => (b, g, t, c, 0),
        [g, t, c] => (1, g, t, c, 1),
        _ => return None,
    };
    if !matches!(t, 16 | 32 | 64)
        || groups == 0
        || batch == 0
        || width == 0
        || !width.is_multiple_of(3 * 32)
        || a != &[0, 0, 0, 1][skip..]
        || !attention::contiguous(shape, b, 1)
    {
        return None;
    }
    let heads = width / (3 * 32);
    let channels = heads * 32;
    let inner = groups * t * channels;
    let len = batch * inner;
    if add.len != 3 * len {
        return None;
    }

    // A single head is already in token order. A strided slice of each
    // input row can replace the transpose and three gathers.
    let (source, offset) = match rest.first()? {
        Step {
            op: Op::Permute { shape, strides },
            src,
            dst,
            len,
            ..
        } if shape == &[batch, 3, groups, heads, t, 32][skip..]
            && strides == &[3 * inner, channels, 3 * t * channels, 32, 3 * channels, 1][skip..]
            && *len == add.len
            && src == &[add.dst]
            && uses[add.dst] == 1 =>
        {
            (*dst, 1)
        }
        Step {
            op: Op::Copy { .. },
            ..
        } if heads == 1 => (add.dst, 0),
        _ => return None,
    };
    let [q, k, v, scale, keys, dot, bias, tail @ ..] = &rest[offset..] else {
        return None;
    };
    let part = |s: &Step, i: usize| {
        s.src.first() == Some(&source)
            && s.len == len
            && match s.op {
                Op::Gather {
                    width: 3,
                    indices: 1,
                    inner: n,
                } => {
                    offset == 1
                        && n == inner
                        && slots[s.src[1]].initial.as_deref() == Some(&[i as f32][..])
                }
                Op::Copy {
                    rows,
                    width: 32,
                    from,
                    to: 0,
                    src_pitch: 96,
                    dst_pitch: 32,
                } => offset == 0 && from == i * 32 && rows * 32 == len && slots[s.dst].size == len,
                _ => false,
            }
    };
    if !(uses[source] == 3
        && part(q, 0)
        && part(k, 1)
        && part(v, 2)
        && matches!(&scale.op, Op::Binary { kind: Binary::Mul, shape, a, b }
            if attention::contiguous(shape, a, 1) && b.iter().all(|&s| s == 0))
        && scale.src[0] == q.dst
        && scale.len == len
        && matches!(&keys.op, Op::Permute { shape, strides }
            if shape == &[batch, groups, heads, 32, t][skip..] && strides == &[inner, channels * t, 32 * t, 1, 32][skip..])
        && keys.src == [k.dst]
        && matches!(dot.op, Op::MatMul { m, k: 32, n } if m == t && n == t)
        && dot.src == [scale.dst, keys.dst])
    {
        return None;
    }
    // The first bias varies by head, the optional second by window.
    // Singleton dimensions may have a zero stride even on a contiguous input.
    let scores = [batch, groups, heads, t, t];
    let check = |s: &Step, prev: &Step, axis: usize| {
        s.src.first() == Some(&prev.dst)
            && matches!(&s.op, Op::Binary { kind: Binary::Add, shape, a, b }
                if shape == &scores[skip..] && attention::contiguous(shape, a, 1) && b.len() == 5-skip
                && b.ends_with(&[t, 1])
                && (skip..3).all(|i| scores[i] == 1 || b[i-skip] == if i == axis { t * t } else { 0 }))
    };
    if !check(bias, dot, 2) {
        return None;
    }
    let mask = tail.first().filter(|s| check(s, bias, 1));
    let masked = usize::from(mask.is_some());
    let [norm, last, ..] = &tail[masked..] else {
        return None;
    };
    let n = rest.len() - tail.len() + masked + 2;
    if !(matches!(norm.op, Op::Softmax { axis, inner: 1 } if axis == t)
        && norm.src == [mask.unwrap_or(bias).dst]
        && matches!(last.op, Op::MatMul { m, k, n: 32 } if m == t && k == t)
        && last.src == [norm.dst, v.dst]
        && last.len == len
        && rest[offset..n - 1].iter().all(|s| uses[s.dst] == 1))
    {
        return None;
    }
    let mut src = vec![add.src[1], add.src[0], scale.src[1], bias.src[1]];
    if let Some(mask) = mask {
        src.push(mask.src[1]);
    }
    let out = Step {
        op: last.op.clone(),
        src,
        dst: last.dst,
        len,
    };
    Some((out, Kernel::Window { groups, heads }, n))
}

vectorized! {
    pub(in crate::cpu) fn run(
        [groups, heads, t]: [usize; 3],
        [packed, bias, scale, relative]: [&[f32]; 4],
        mask: Option<&[f32]>,
        dst: &mut [f32],
    ) {
        assert!(groups > 0 && heads > 0 && matches!(t, 16 | 32 | 64));
        let pitch = heads.checked_mul(32).unwrap();
        let row = pitch.checked_mul(3).unwrap();
        let span = row.checked_mul(t).unwrap();
        assert!(bias.len() >= row && dst.len().is_multiple_of(t * 32));
        dst.par_chunks_exact_mut(t * 32)
            .enumerate()
            .for_each(|(i, out)| {
                let h = i % heads;
                let window = i / heads;
                let qkv = &packed[window * span..][..span];
                let relative = &relative[h * t * t..][..t * t];
                let mask = mask.map(|x| &x[(window % groups) * t * t..][..t * t]);
                // SAFETY: this kernel runs only on SIMD workers. The slices
                // above cover a complete window, including every head.
                unsafe {
                    match t {
                        16 => head::<16>([h, pitch], [qkv, bias, relative], scale[0], mask, out),
                        32 => head::<32>([h, pitch], [qkv, bias, relative], scale[0], mask, out),
                        64 => head::<64>([h, pitch], [qkv, bias, relative], scale[0], mask, out),
                        _ => unreachable!(),
                    }
                }
            });
    }
}

vectorized! {
    unsafe fn head<const T: usize>(
        [h, pitch]: [usize; 2],
        [packed, bias, relative]: [&[f32]; 3],
        scale: f32,
        mask: Option<&[f32]>,
        dst: &mut [f32],
    ) {
        let mut q = [[0.; 32]; T];
        let mut k = [[0.; T]; 32];
        let mut v = [[0.; 32]; T];
        // SAFETY: pitch covers h+1 complete heads. Each QKV row and its
        // bias contain three pitches. T is a multiple of 16. Transpose
        // complete 16x16 key tiles and process eight queries at a time.
        unsafe {
            let factor = v::splat(scale);
            for col in [0, 16] {
                let start = h * 32 + col;
                let load = |offset| v::load(bias.as_ptr().add(start + offset));
                let (bq, bk, bv) = (load(0), load(pitch), load(2 * pitch));
                for base in (0..T).step_by(16) {
                    let mut tile = [v::zero(); 16];
                    for (j, key) in tile.iter_mut().enumerate() {
                        let i = base + j;
                        let p = packed.as_ptr().add(i * 3 * pitch + start);
                        let x = v::add(bq, v::load(p));
                        v::store(q[i].as_mut_ptr().add(col), v::mul(x, factor));
                        *key = v::add(bk, v::load(p.add(pitch)));
                        v::store(
                            v[i].as_mut_ptr().add(col),
                            v::add(bv, v::load(p.add(2 * pitch))),
                        );
                    }
                    heads::transpose16(&mut tile);
                    for (j, key) in tile.into_iter().enumerate() {
                        v::store(k[col + j].as_mut_ptr().add(base), key);
                    }
                }
            }
            let mut raw = [[0.; T]; 8];
            let mut prob = [[0.; T]; 8];
            for (i, out) in dst.as_chunks_mut::<{ 8 * 32 }>().0.iter_mut().enumerate() {
                let rows = q[i * 8..].as_flattened();
                if T == 16 {
                    product::<8, 1>(32, T, rows, k.as_flattened(), raw.as_flattened_mut());
                } else {
                    product::<8, 2>(32, T, rows, k.as_flattened(), raw.as_flattened_mut());
                }
                for j in 0..8 {
                    let start = (i * 8 + j) * T;
                    for (x, y) in raw[j].iter_mut().zip(&relative[start..][..T]) {
                        *x += y;
                    }
                    if let Some(mask) = mask {
                        for (x, y) in raw[j].iter_mut().zip(&mask[start..][..T]) {
                            *x += y;
                        }
                    }
                    softmax_row::<false>(T, &raw[j], &mut prob[j]);
                }
                product::<8, 2>(T, 32, prob.as_flattened(), v.as_flattened(), out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn values(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (i * seed % 251) as f32 * 0.0083 - 1.)
            .collect()
    }
    fn plan([b, g, h, t]: [usize; 4], masked: bool) -> Plan {
        let c = h * 32;
        let inner = g * t * c;
        let len = b * inner;
        let count = b * g * h * t * t;
        let mut slots = vec![Slot {
            size: 3 * len,
            initial: None,
        }];
        for x in [
            values(3 * c, 7),
            vec![0.],
            vec![1.],
            vec![2.],
            vec![0.17677669],
            values(h * t * t, 11),
            values(g * t * t, 19),
        ] {
            slots.push(Slot {
                size: x.len(),
                initial: Some(x),
            });
        }
        let mut steps = vec![];
        let mut emit = |op, src, len| {
            let dst = slots.len();
            slots.push(Slot {
                size: len,
                initial: None,
            });
            steps.push(Step { op, src, dst, len });
            dst
        };
        let sum = emit(
            Op::Binary {
                kind: Binary::Add,
                shape: vec![b, g, t, 3 * c],
                a: vec![0, 0, 0, 1],
                b: vec![3 * inner, 3 * t * c, 3 * c, 1],
            },
            vec![1, 0],
            3 * len,
        );
        let split = emit(
            Op::Permute {
                shape: vec![b, 3, g, h, t, 32],
                strides: vec![3 * inner, c, 3 * t * c, 32, 3 * c, 1],
            },
            vec![sum],
            3 * len,
        );
        let [q, k, v] = [2, 3, 4].map(|id| {
            emit(
                Op::Gather {
                    width: 3,
                    inner,
                    indices: 1,
                },
                vec![split, id],
                len,
            )
        });
        let q = emit(
            Op::Binary {
                kind: Binary::Mul,
                shape: vec![b, g, h, t, 32],
                a: vec![inner, t * c, 32 * t, 32, 1],
                b: vec![0; 5],
            },
            vec![q, 5],
            len,
        );
        let k = emit(
            Op::Permute {
                shape: vec![b, g, h, 32, t],
                strides: vec![inner, t * c, 32 * t, 1, 32],
            },
            vec![k],
            len,
        );
        let mut score = emit(Op::MatMul { m: t, k: 32, n: t }, vec![q, k], count);
        for id in 6..=6 + usize::from(masked) {
            let mut stride = vec![0, 0, 0, t, 1];
            if id == 7 {
                stride[1] = t * t;
            } else if h > 1 {
                stride[2] = t * t;
            }
            score = emit(
                Op::Binary {
                    kind: Binary::Add,
                    shape: vec![b, g, h, t, t],
                    a: vec![
                        g * h * t * t,
                        h * t * t,
                        if h == 1 { 0 } else { t * t },
                        t,
                        1,
                    ],
                    b: stride,
                },
                vec![score, id],
                count,
            );
        }
        let p = emit(Op::Softmax { axis: t, inner: 1 }, vec![score], count);
        let out = emit(Op::MatMul { m: t, k: t, n: 32 }, vec![p, v], len);
        Plan {
            slots,
            steps,
            input: 0,
            input_shape: vec![b, g, t, 3 * c],
            outputs: vec![out],
            output_shapes: vec![vec![b, g, h, t, 32]],
        }
    }

    fn eligible(p: &Plan) -> bool {
        pattern(&p.steps[0], &p.steps[1..], &p.uses(), &p.slots).is_some()
    }

    #[test]
    fn window_attention_rejects_observed_or_misaligned_inputs() {
        let mut p = plan([2, 3, 2, 64], true);
        assert!(eligible(&p));
        for step in &p.steps[..p.steps.len() - 1] {
            p.outputs.push(step.dst);
            assert!(!eligible(&p));
            p.outputs.pop();
        }
        p.steps[2].src[1] = 4;
        assert!(!eligible(&p));
        p.steps[2].src[1] = 2;
        if let Op::Binary { b, .. } = &mut p.steps[9].op {
            b.swap(1, 2);
        }
        assert!(!eligible(&p));
        if let Op::Binary { b, .. } = &mut p.steps[9].op {
            b.swap(1, 2);
        }
        p.steps.truncate(10);
        assert!(!eligible(&p));
        assert!(!eligible(&plan([1, 1, 1, 24], false)));
    }

    fn slices(batch: usize, groups: usize, t: usize, mask: bool) -> Plan {
        // Start with the exporter's leading-axis gathers. The importer
        // folds them into copies before independent batching restores a
        // leading batch axis on the internal tensors.
        let mut p = remove_batch(plan([1, groups, 1, t], mask));
        p.input_shape.insert(0, 1);
        p.output_shapes[0].insert(0, 1);
        crate::import::simplify(&mut p, &mut Default::default());
        assert!(
            p.steps[1..4]
                .iter()
                .all(|s| matches!(s.op, Op::Copy { .. }))
        );
        if batch > 1 {
            crate::session::batch::independent(&mut p, batch).unwrap();
        }
        p
    }

    fn remove_batch(mut p: Plan) -> Plan {
        assert_eq!(p.input_shape.remove(0), 1);
        assert_eq!(p.output_shapes[0].remove(0), 1);
        for s in &mut p.steps {
            match &mut s.op {
                Op::Binary { shape, a, b, .. } => {
                    assert_eq!(shape.remove(0), 1);
                    a.remove(0);
                    b.remove(0);
                }
                Op::Permute { shape, strides } => {
                    assert_eq!(shape.remove(0), 1);
                    strides.remove(0);
                }
                _ => {}
            }
        }
        p
    }

    #[test]
    fn unbatched_windows_distinguish_head_bias_from_window_mask() {
        for index in [8, 9] {
            let mut p = remove_batch(plan([1, 3, 3, 16], true));
            assert!(eligible(&p));
            let Op::Binary { b, .. } = &mut p.steps[index].op else {
                unreachable!()
            };
            b.swap(0, 1);
            assert!(!eligible(&p));
        }
    }

    #[test]
    fn window_slices_need_private_aligned_complete_heads() {
        let base = slices(2, 7, 32, true);
        assert!(eligible(&base));
        for step in &base.steps[..base.steps.len() - 1] {
            let mut p = base.clone();
            p.outputs.push(step.dst);
            assert!(!eligible(&p));
        }
        for i in 1..=3 {
            let mut p = base.clone();
            let Op::Copy { from, .. } = &mut p.steps[i].op else {
                unreachable!()
            };
            *from = (*from + 32) % 96;
            assert!(!eligible(&p));
        }
        let mut p = base.clone();
        let id = p.steps[2].dst;
        p.slots[id].size += 32;
        assert!(!eligible(&p));
        let mut p = base.clone();
        if let Op::Copy { src_pitch, .. } = &mut p.steps[1].op {
            *src_pitch = 128;
        }
        assert!(!eligible(&p));
        let mut p = base;
        p.steps[2].src[0] = p.input;
        assert!(!eligible(&p));
    }

    #[test]
    fn window_slices_and_unbatched_heads_preserve_all_bits() {
        for p in [
            slices(3, 5, 16, true),
            slices(2, 7, 64, false),
            slices(1, 3, 32, true),
            remove_batch(plan([1, 4, 3, 16], false)),
            remove_batch(plan([1, 3, 2, 64], true)),
        ] {
            check(p, false);
        }
    }

    #[test]
    fn window_attention_matches_original_fp32_order() {
        for (dims, masked) in [
            ([1, 3, 1, 64], false),
            ([2, 3, 2, 64], true),
            ([2, 2, 3, 32], false),
            ([2, 3, 4, 16], true),
            ([2, 3, 3, 32], true),
        ] {
            check(plan(dims, masked), masked && dims[1] == dims[2]);
        }
    }

    fn check(mut p: Plan, dynamic_bias: bool) {
        let cpu = Cpu { threads: 2 };
        assert!(eligible(&p));
        if !v::enabled() {
            return;
        }
        let mut fused = p.clone();
        assert!(matches!(
            traffic::fuse(&mut fused).as_slice(),
            [Kernel::Window { .. }]
        ));
        if dynamic_bias {
            // Both biases have the same size and must remain live while
            // the arena reuses other slots. Derive each from the input.
            for (i, dst) in [6, 7].into_iter().enumerate() {
                let len = p.slots[dst].size;
                p.slots[dst].initial = None;
                p.steps.insert(
                    i,
                    Step {
                        op: Op::Copy {
                            rows: 1,
                            width: len,
                            from: i * len,
                            to: 0,
                            src_pitch: p.slots[p.input].size,
                            dst_pitch: len,
                        },
                        src: vec![p.input],
                        dst,
                        len,
                    },
                );
            }
            let mut lowered = p.clone();
            assert!(matches!(
                traffic::fuse(&mut lowered).last(),
                Some(Kernel::Window { .. })
            ));
        }
        let x = values(p.slots[0].size, 43);
        let eval = |mut exec: Box<dyn Executable>| {
            let mut out = Tensor {
                typed: Default::default(),
                shape: p.output_shapes[0].clone(),
                data: vec![f32::NAN; x.len() / 3],
            };
            exec.run(&x, std::slice::from_mut(&mut out)).unwrap();
            out.data
        };
        let reference = eval(cpu.compile(&p).unwrap());
        let actual = eval(cpu.compile_imported(ImportedPlan(p.clone())).unwrap());
        for (a, b) in reference.into_iter().zip(actual) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
