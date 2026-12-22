use super::*;

fn values(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (i * 47 % 257) as f32 * 0.0031 - 0.41)
        .collect()
}

fn packed(k: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let len = k * n.next_multiple_of(32);
    let mut dense = vec![0.; len];
    let mut weights = values(k * n);
    for (i, w) in weights.iter_mut().enumerate() {
        *w = f32::from_bits(w.to_bits() & 0xffff_0000);
        let col = i % n;
        dense[(col / 32 * k + i / n) * 32 + col % 32] = *w;
    }
    assert_eq!(pack::projection(&mut weights, k, n, len), 0..len / 2);
    assert_eq!(weights.len(), len / 2);
    (dense, weights)
}

fn same(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "index {i}");
    }
}

#[test]
fn exact_bits_and_a_single_low_bit_in_the_last_chunk() {
    let special = [
        0u32, 0x8000, 1, 0x8001, 0x7f7f, 0x7f80, 0xff80, 0x7fc4, 0xff81,
    ];
    let mut weights: Vec<_> = (0..32)
        .map(|i| f32::from_bits(special[i % special.len()] << 16))
        .collect();
    let expected = weights.clone();
    assert_eq!(pack::projection(&mut weights, 1, 32, 32), 0..16);
    assert_eq!(weights.len(), 16);
    for (i, word) in weights.iter().enumerate() {
        assert_eq!(word.to_bits() << 16, expected[i].to_bits());
        assert_eq!(word.to_bits() & 0xffff_0000, expected[i + 16].to_bits());
    }
    if is_x86_feature_detected!("avx512f") {
        let mut actual = [0.; 32];
        // SAFETY: the packed input has 16 words and both destinations have 16 lanes.
        unsafe {
            let [lo, hi] = projection::load::<16>(weights.as_ptr());
            _mm512_storeu_ps(actual.as_mut_ptr(), lo);
            _mm512_storeu_ps(actual.as_mut_ptr().add(16), hi);
        }
        same(&actual, &expected);
    }
    // One late low bit must discard every tentative compact panel,
    // including panels already finished by other workers.
    let k = 1025;
    for n in [33usize, 256, 273] {
        let len = k * n.next_multiple_of(32);
        let mut w = vec![-0.; k * n];
        *w.last_mut().unwrap() = f32::from_bits(1);
        let range = pack::projection(&mut w, k, n, len);
        let w = &w[range];
        assert_eq!(w.as_ptr().align_offset(64), 0);
        assert_eq!(w.len(), len);
        let last = len - 32 + (n - 1) % 32;
        assert!(
            w[..len - 32 * k]
                .iter()
                .all(|v| v.to_bits() == (-0.0f32).to_bits())
        );
        assert_eq!(w[last].to_bits(), 1);
        assert!(w[last + 1..].iter().all(|v| v.to_bits() == 0));
    }
}

#[test]
fn every_projection_schedule_matches_packed_f32() {
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    let [m, k, n] = [97, 257, 128];
    let dims = [m, k, n];
    let (dense, compact) = packed(k, n);
    let x = values(m * k);
    let layout = Panels::Paired(projection::Slabs::plan(m, n / 64, 4).unwrap());
    let mut expected = vec![0.; m * n];
    let mut actual = vec![0.; m * n];
    // SAFETY: AVX-512F detected. All schedules have complete panels and rows.
    unsafe {
        linear::<false>(Panels::Direct, dims, &x, &dense, &mut expected);
        for route in [Panels::Direct, Panels::Strip32, Panels::Strip128, layout] {
            actual.fill(f32::NAN);
            linear::<false>(route, dims, &x, &compact, &mut actual);
            same(&actual, &expected);
        }
        let bias = values(n);
        let residual = values(m * n);
        let scale = values(n);
        for finish in [post::Finish::Gelu(Map::Gelu), post::Finish::Residual(true)] {
            let src = [x.as_slice(), &dense, &bias, &residual, &scale];
            projected(finish, Panels::Direct, dims, |i| src[i], &mut expected);
            actual.fill(f32::NAN);
            let src = [x.as_slice(), &compact, &bias, &residual, &scale];
            projected(finish, layout, dims, |i| src[i], &mut actual);
            same(&actual, &expected);
        }
    }
}

#[test]
fn masked_columns_and_max_reduction_match_packed_f32() {
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    let [m, k, n] = [128, 19, 49];
    let (dense, compact) = packed(k, n);
    let x = values(m * k);
    let mut expected = vec![0.; m / 64 * n];
    let mut actual = vec![f32::NAN; expected.len()];
    // SAFETY: two full 64-row groups and two padded panels per group.
    unsafe {
        linear::<true>(Panels::Direct, [m, k, n], &x, &dense, &mut expected);
        linear::<true>(Panels::Direct, [m, k, n], &x, &compact, &mut actual);
    }
    same(&actual, &expected);
}

#[test]
fn compact_rows_match_dense_through_both_products() {
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    let [m, k, n] = [64, 128, 256];
    let (dense, compact) = packed(k, n);
    let (dense2, compact2) = packed(n, n);
    let mut x = values(m * k);
    for i in 1..m {
        let source = if i < 29 { 0 } else { 29 };
        x.copy_within(source * k..(source + 1) * k, i * k);
    }
    let mut tiles = projection::RowMap::new(m);
    tiles.scan(m, k, &x);
    assert_eq!(tiles.count(), 2);
    let mut hidden = vec![0.; m * n];
    let mut prefix = vec![f32::NAN; m * n];
    let mut expected = vec![0.; m * n];
    let mut actual = vec![f32::NAN; m * n];
    // SAFETY: complete tiles, whole panels, and each buffer spans the logical matrix.
    unsafe {
        linear::<false>(Panels::Direct, [m, k, n], &x, &dense, &mut hidden);
        projection::retained::<false, false>(&tiles, [m, k, n], &x, &compact, &mut actual);
        same(&actual, &hidden);
        projection::retained::<false, true>(&tiles, [m, k, n], &x, &compact, &mut prefix);
        assert!(prefix[tiles.count() * n..].iter().all(|v| v.is_nan()));
        linear::<false>(Panels::Direct, [m, n, n], &hidden, &dense2, &mut expected);
        actual.fill(f32::NAN);
        projection::retained::<true, false>(&tiles, [m, n, n], &prefix, &compact2, &mut actual);
    }
    same(&actual, &expected);
}

#[test]
fn mixed_projections_preserve_visible_weights_and_switch_row_schedules() {
    if !is_x86_feature_detected!("avx512f") {
        return;
    }
    let (m, k, n) = (64, 128, 256);
    let mut p = Plan {
        input: 0,
        input_shape: vec![m, k],
        slots: vec![],
        steps: vec![],
        outputs: vec![],
        output_shapes: vec![],
    };
    let mut slot = |size, initial| {
        let id = p.slots.len();
        p.slots.push(Slot { size, initial });
        id
    };
    let x = slot(m * k, None);
    // Two private projections share a row scan, one compact and one
    // full precision. The third matrix must remain readable in ONNX order.
    let factors = [1., 1. + f32::EPSILON, 1.];
    for factor in factors {
        let mut weights = vec![0.; k * n];
        for j in 0..n {
            weights[(j % k) * n + j] = factor;
        }
        weights[1] = -0.;
        let w = slot(k * n, Some(weights));
        let dst = slot(m * n, None);
        p.steps.push(Step {
            op: Op::MatMul { m, k, n },
            src: vec![x, w],
            dst,
            len: m * n,
        });
        p.outputs.push(dst);
        p.output_shapes.push(vec![m, n]);
    }
    let visible = p.steps[2].src[1];
    let original = p.slots[visible].initial.clone().unwrap();
    p.outputs.push(visible);
    p.output_shapes.push(vec![k, n]);
    let mut kernels = [Kernel::Generic; 3];
    gate::schedule(&p, &mut kernels);
    assert!(matches!(
        kernels,
        [
            Kernel::Compact(gate::Part::First, _),
            Kernel::Compact(gate::Part::Next, _),
            Kernel::Generic,
        ]
    ));
    let mut outputs = [m, m, m, k].map(|rows| Tensor {
        shape: vec![rows, n],
        data: vec![f32::NAN; rows * n],
        typed: Default::default(),
    });
    let mut runner = Cpu { threads: 2 }
        .compile_imported(ImportedPlan(p))
        .unwrap();
    let x: Vec<_> = (1..=m * k).map(|v| v as f32).collect();
    for input in [x[..k].repeat(m), x.clone(), x[k..2 * k].repeat(m)] {
        runner.run(&input, &mut outputs).unwrap();
        same(outputs[3].as_slice(), &original);
        for (tensor, factor) in outputs.iter().zip(factors) {
            for (row, src) in tensor.as_slice().chunks_exact(n).zip(input.chunks_exact(k)) {
                for (j, value) in row.iter().enumerate() {
                    assert_eq!(value.to_bits(), (src[j % k] * factor).to_bits());
                }
            }
        }
    }
}
