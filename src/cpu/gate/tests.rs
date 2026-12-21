use super::*;

const M: usize = 128;
const K: usize = 128;
const H: usize = 256;
const N: usize = 288;

fn values(size: usize, seed: usize) -> Vec<f32> {
    (0..size)
        .map(|i| ((i * seed + i / 17) % 251) as f32 * 0.0007 - 0.09)
        .collect()
}

fn graph() -> Plan {
    let mut p = Plan {
        slots: vec![],
        steps: vec![],
        input: 0,
        outputs: vec![],
        input_shape: vec![M, K],
        output_shapes: vec![vec![M, N]],
    };
    let mut slot = |size: usize, initial: Option<Vec<f32>>| {
        let id = p.slots.len();
        p.slots.push(Slot { size, initial });
        id
    };
    let x = slot(M * K, None);
    let bias = slot(M * M, Some(vec![0.; M * M]));
    let gate = slot(K * H, Some(values(K * H, 3)));
    let up = slot(K * H, Some(values(K * H, 7)));
    let down = slot(H * N, Some(values(H * N, 5)));
    let mut emit = |op, src: Vec<usize>, len| {
        let dst = slot(len, None);
        p.steps.push(Step { op, src, dst, len });
        dst
    };
    // Preserve repeated queries without assuming a padding pattern.
    let x = emit(
        Op::MultiHeadAttention {
            batch: 1,
            tokens: M,
            heads: 1,
            kv_heads: 1,
            width: K,
            scale: 0.1,
        },
        vec![x, x, x, bias],
        M * K,
    );
    let a = emit(Op::MatMul { m: M, k: K, n: H }, vec![x, gate], M * H);
    let b = emit(Op::MatMul { m: M, k: K, n: H }, vec![x, up], M * H);
    let act = emit(Op::Map(Map::TanhGelu), vec![a], M * H);
    let y = emit(
        Op::Binary {
            kind: Binary::Mul,
            shape: vec![2, M / 2, H],
            a: vec![M / 2 * H, H, 1],
            b: vec![M / 2 * H, H, 1],
        },
        vec![act, b],
        M * H,
    );
    p.outputs
        .push(emit(Op::MatMul { m: M, k: H, n: N }, vec![y, down], M * N));
    p
}

fn marked(p: &Plan) -> bool {
    let mut kernels = vec![Kernel::Generic; p.steps.len()];
    schedule(p, &mut kernels);
    kernels
        .iter()
        .any(|k| matches!(k, Kernel::Compact(Part::Gate, _)))
}

#[test]
fn compact_groups_require_private_values_and_contiguous_inputs() {
    let p = graph();
    assert!(marked(&p));
    for id in p.steps[1..5].iter().map(|s| s.dst) {
        let mut observed = p.clone();
        observed.outputs.push(id);
        assert!(!marked(&observed));
    }
    let mut shared = p.clone();
    shared.steps[2].src[1] = shared.steps[1].src[1];
    assert!(!marked(&shared));
    let mut changed = p.clone();
    changed.steps[2].src[0] = 0;
    assert!(!marked(&changed));
    let mut transpose = p;
    let Op::Binary { b, .. } = &mut transpose.steps[4].op else {
        unreachable!()
    };
    *b = vec![M / 2 * H, 1, M / 2];
    assert!(!marked(&transpose));
}

#[test]
fn gate_matches_ordinary_projections_when_reused_for_other_runs() {
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    for compressed in 0..4 {
        check_gate(Map::TanhGelu, compressed);
    }
    // Other maps still run over the compact prefix.
    check_gate(Map::Abs, 0);
}

fn check_gate(map: Map, compressed: usize) {
    let cpu = Cpu { threads: 2 };
    let mut p = graph();
    p.steps.remove(0);
    p.steps[0].src[0] = p.input;
    p.steps[1].src[0] = p.input;
    p.steps[2].op = Op::Map(map);
    let reversed = compressed.is_multiple_of(2);
    if reversed {
        p.steps[3].src.reverse();
    }
    for i in 0..2 {
        if compressed & (1 << i) != 0 {
            let weights = p.slots[p.steps[i].src[1]].initial.as_mut().unwrap();
            for w in weights {
                *w = f32::from_bits(w.to_bits() & 0xffff0000);
            }
        }
    }
    assert!(marked(&p));
    let mut lowered = p.clone();
    let mut kernels = vec![Kernel::Generic; p.steps.len()];
    fuse(&mut lowered, &mut kernels);
    if matches!(map, Map::TanhGelu) {
        assert!(
            matches!(kernels.as_slice(), [Kernel::TanhGeluGate {gate_first}, Kernel::Compact(Part::Down,_)] if *gate_first!=reversed)
        );
        assert_eq!(lowered.steps[0].dst, p.steps[3].dst);
        assert_eq!(
            lowered.steps[0].src,
            [p.input, p.steps[0].src[1], p.steps[1].src[1]]
        );
    } else {
        assert!(matches!(kernels[2], Kernel::Prefix(H)));
    }
    let mut dense = cpu.compile(&p).unwrap();
    let mut optimized = cpu.compile_imported(ImportedPlan(p)).unwrap();
    let output = || Tensor {
        shape: vec![M, N],
        data: vec![f32::NAN; M * N],
        typed: Default::default(),
    };
    let mut expected = [output()];
    let mut actual = [output()];
    for spans in [
        &[(8, 45), (68, 128)][..],
        &[],
        &[(0, 128)],
        &[(10, 62), (71, 108)],
    ] {
        let mut input = values(M * K, 23);
        for &(start, end) in spans {
            for i in start + 1..end {
                input.copy_within(start * K..(start + 1) * K, i * K);
            }
        }
        dense.run(&input, &mut expected).unwrap();
        optimized.run(&input, &mut actual).unwrap();
        assert!(
            actual[0]
                .data
                .iter()
                .zip(&expected[0].data)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[test]
fn siblings_share_rows_only_for_the_same_source_and_shape() {
    let mut p = graph();
    p.steps.truncate(3);
    p.outputs = vec![p.steps[1].dst, p.steps[2].dst];
    p.output_shapes = vec![vec![M, H]; 2];
    let w = p.slots.len();
    p.slots.push(Slot {
        size: K * N,
        initial: Some(values(K * N, 11)),
    });
    p.slots.push(Slot {
        size: M * N,
        initial: None,
    });
    let source = p.steps[0].dst;
    p.steps.push(Step {
        op: Op::MatMul { m: M, k: K, n: N },
        src: vec![source, w],
        dst: w + 1,
        len: M * N,
    });
    p.outputs.push(w + 1);
    p.output_shapes.push(vec![M, N]);
    let mut k = vec![Kernel::Generic; p.steps.len()];
    schedule(&p, &mut k);
    assert!(matches!(
        k.as_slice(),
        [
            Kernel::Generic,
            Kernel::Compact(Part::First, _),
            Kernel::Compact(Part::Next, _),
            Kernel::Compact(Part::Next, _)
        ]
    ));
    let mut changed = p.clone();
    changed.steps[2].src[0] = 0;
    k.fill(Kernel::Generic);
    schedule(&changed, &mut k);
    assert!(k.iter().all(|op| matches!(op, Kernel::Generic)));
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    let cpu = Cpu { threads: 2 };
    let mut dense = cpu.compile(&p).unwrap();
    let mut optimized = cpu.compile_imported(ImportedPlan(p)).unwrap();
    let outputs = || {
        [H, H, N].map(|n| Tensor {
            shape: vec![M, n],
            data: vec![f32::NAN; M * n],
            typed: Default::default(),
        })
    };
    let mut expected = outputs();
    let mut actual = outputs();
    for distinct in [37, M, 18] {
        let mut input = values(M * K, 29);
        for i in distinct..M {
            input.copy_within((distinct - 1) * K..distinct * K, i * K);
        }
        dense.run(&input, &mut expected).unwrap();
        optimized.run(&input, &mut actual).unwrap();
        for (x, y) in actual.iter().zip(&expected) {
            assert!(
                x.data
                    .iter()
                    .zip(&y.data)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
}

#[test]
fn shared_scan_returns_to_paired_panels_after_repeated_rows() {
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    assert!(matches!(panels(384, 768, 512, 2), Panels::Paired(_)));
    check_shared_scan(384, 768, 512, 1.);
}

#[test]
fn whole_bands_share_a_scan_with_compressed_weights() {
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    // One matrix is losslessly compressible, the other needs all 32 bits.
    check_shared_scan(392, 337, 288, f32::from_bits(0x3f80_0001));
}

fn check_shared_scan(m: usize, k: usize, n: usize, scale: f32) {
    let mut p = Plan {
        input: 0,
        input_shape: vec![m, k],
        slots: vec![Slot {
            size: m * k,
            initial: None,
        }],
        outputs: vec![],
        output_shapes: vec![],
        steps: vec![],
    };
    // Two independent column selections with an exact scalar oracle.
    let selections = [(0, 1.), (k - n, scale)];
    for (offset, factor) in selections {
        let w = p.slots.len();
        let mut weights = vec![0.; k * n];
        for j in 0..n {
            weights[(offset + j) * n + j] = factor;
        }
        p.slots.push(Slot {
            size: k * n,
            initial: Some(weights),
        });
        p.slots.push(Slot {
            size: m * n,
            initial: None,
        });
        p.steps.push(Step {
            op: Op::MatMul { m, k, n },
            src: vec![0, w],
            dst: w + 1,
            len: m * n,
        });
        p.outputs.push(w + 1);
        p.output_shapes.push(vec![m, n]);
    }
    let mut runner = Cpu { threads: 2 }
        .compile_imported(ImportedPlan(p))
        .unwrap();
    let mut out = [0, k - n].map(|_| Tensor {
        shape: vec![m, n],
        data: vec![f32::NAN; m * n],
        typed: Default::default(),
    });
    let x = values(m * k, 13);
    for input in [x[..k].repeat(m), x] {
        runner.run(&input, &mut out).unwrap();
        for (tensor, (offset, factor)) in out.iter().zip(selections) {
            for (row, source) in tensor.as_slice().chunks_exact(n).zip(input.chunks_exact(k)) {
                for (&got, &x) in row.iter().zip(&source[offset..offset + n]) {
                    assert_eq!(got, x * factor);
                }
            }
        }
    }
}
