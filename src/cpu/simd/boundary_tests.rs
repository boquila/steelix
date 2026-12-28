use super::*;

#[test]
fn padding_skips_unknown_or_exceptional_weights() {
    let c = Conv {
        input: [1, 1, 1, 1],
        output: [1, 1, 1, 8],
        kernel: [3, 3],
        stride: [1, 1],
        pad: [1, 1],
        groups: 1,
        activation: Activation::Identity,
    };
    let slot = |size| Slot {
        size,
        initial: None,
    };
    let mut plan = Plan {
        input: 0,
        input_shape: c.input.to_vec(),
        outputs: vec![3],
        output_shapes: vec![c.output.to_vec()],
        slots: vec![slot(1), slot(72), slot(8), slot(8)],
        steps: vec![Step {
            op: Op::Conv(c),
            src: vec![0, 1, 2],
            dst: 3,
            len: 8,
        }],
    };
    let selected = |p: &Plan| safe_padding(c, &p.slots, &p.steps[0].src);
    let check = |p: &Plan, input: f32, expected: f32| {
        let mut runner = Cpu { threads: 1 }.compile(p).unwrap();
        let mut out = [Tensor::from_array((c.output, vec![0.; 8])).unwrap()];
        runner.run(&[input], &mut out).unwrap();
        assert_eq!(out[0].data[0].to_bits(), expected.to_bits());
    };
    plan.slots[2].initial = Some(vec![0.; 8]);
    assert!(!selected(&plan));
    for (i, v) in [(0, f32::INFINITY), (33, f32::NEG_INFINITY), (71, -f32::NAN)] {
        let mut weights = vec![1.; 72];
        weights[i] = v;
        plan.slots[1].initial = Some(weights);
        assert!(!selected(&plan));
        check(&plan, 1., 1.);
    }
    plan.slots[1].initial = Some(vec![-f32::MAX; 72]);
    assert!(selected(&plan));
    plan.slots[2].initial = Some(vec![-0.; 8]);
    assert!(!selected(&plan));
    plan.slots[1].initial = Some(vec![1.; 72]);
    check(&plan, -0., -0.);
}

#[test]
fn exponential_underflows_to_positive_zero() {
    let mut dst = [1.; 16];
    for x in [f32::NEG_INFINITY, -104.] {
        let input = [x; 16];
        execute(&Op::Map(Map::Exp), |_| &input, &mut dst);
        assert!(dst.iter().all(|v| v.to_bits() == 0));
    }
}
#[test]
fn tanh_preserves_small_values_and_saturates() {
    let mut x = std::array::from_fn::<_, 4096, _>(|i| (i as f32 - 2048.) / 200.);
    x[..6].copy_from_slice(&[f32::NEG_INFINITY, f32::INFINITY, -1e-12, 1e-12, -1e-5, 1e-5]);
    let mut y = [0.; 4096];
    execute(&Op::Map(Map::Tanh), |_| &x, &mut y);
    assert_eq!(&y[2..6], &x[2..6]);
    for (a, b) in x.into_iter().zip(y) {
        assert!((a.tanh() - b).abs() <= 2e-7);
    }
}
#[test]
fn projected_tail_rows_match_scalar_fma() {
    if !v::enabled() {
        return;
    }
    let (k, n) = (37, 96);
    let values = |len| {
        (0..len)
            .map(|i| (i * 37 % 127) as f32 * 0.013 - 0.75)
            .collect::<Vec<_>>()
    };
    for m in [5, 6, 7, 47, 48, 49] {
        let input = [
            values(m * k),
            values(k * n),
            values(n),
            values(m * n),
            values(n),
        ];
        let [x, w, b, skip, scale] = &input;
        let mut actual = vec![f32::NAN; m * n];
        // SAFETY: all input rows and 32-column panels are complete.
        unsafe {
            projected(
                post::Finish::Residual(true),
                Panels::Direct,
                [m, k, n],
                |i| &input[i],
                &mut actual,
            );
        }
        for (i, &y) in actual.iter().enumerate() {
            let j = i % n;
            let sum = (0..k).fold(0., |acc, t| {
                x[i / n * k + t].mul_add(w[(j / 32 * k + t) * 32 + j % 32], acc)
            });
            assert_eq!(y, (sum + b[j]) * scale[j] + skip[i]);
        }
    }
}
