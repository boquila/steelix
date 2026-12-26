use super::*;

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * seed + 17) % 103) as f32 / 96. - 0.5)
        .collect()
}

fn compare(c: Conv) {
    let n = c.output.iter().product();
    let x = values(c.input.iter().product(), 53);
    let weights = values(
        c.kernel[0] * c.kernel[1] * c.input[3] / c.groups * c.output[3],
        31,
    );
    let bias = values(c.output[3], 13);
    let mut expected = vec![0.; n];
    super::super::conv(c, &x, &weights, &bias, &mut expected);
    let mut actual = vec![f32::NAN; n];
    run(c, &x, &weights, &bias, &mut actual);
    for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (a - b).abs() <= 1e-4 * (1. + b.abs()),
            "{c:?} at {i}: {a} vs {b}"
        );
    }
}

fn conv(ic: usize, oc: usize) -> Conv {
    Conv {
        input: [2, 5, 7, ic],
        output: [2, 5, 7, oc],
        kernel: [3, 3],
        stride: [1, 1],
        pad: [1, 1],
        activation: Activation::Silu,
        groups: 1,
    }
}

#[test]
fn dense_tiles_cross_rows_and_batches() {
    compare(conv(6, 16));
    compare(Conv {
        input: [1, 1, 1, 4096],
        output: [1, 1, 1, 8],
        ..conv(4096, 8)
    });
    for (ic, oc) in [(3, 8), (5, 16), (7, 24), (12, 32), (48, 80)] {
        let c = conv(ic, oc);
        compare(c);
        compare(Conv {
            kernel: [1, 1],
            pad: [0, 0],
            activation: Activation::Identity,
            ..c
        });
        compare(Conv {
            output: [2, 3, 4, oc],
            stride: [2, 2],
            activation: Activation::Relu,
            ..c
        });
    }
}

#[test]
fn depthwise_and_small_padded_image() {
    for channels in [8, 24, 64] {
        let c = Conv {
            groups: channels,
            activation: Activation::HardSwish,
            ..conv(channels, channels)
        };
        compare(c);
        compare(Conv {
            input: [1, 1, 1, channels],
            output: [1, 1, 1, channels],
            activation: Activation::Sigmoid,
            ..c
        });
    }
    compare(Conv {
        input: [1, 1, 1, 3],
        output: [1, 1, 1, 32],
        ..conv(3, 32)
    });
}

#[test]
fn activation_extremes() {
    for activation in [
        Activation::Silu,
        Activation::Sigmoid,
        Activation::Relu,
        Activation::HardSwish,
    ] {
        for input in [
            [f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -0.],
            [-1e18, -88., -87., -9.],
            [-89., -88.7, -88.5, -87.5],
            [-0.3, 0., 0.35, 1.],
            [9., 87., 88., 1e18],
        ] {
            let mut out = [0.; 4];
            // SAFETY: NEON is enabled and each array holds four f32 values.
            unsafe {
                vst1q_f32(
                    out.as_mut_ptr(),
                    finish(vld1q_f32(input.as_ptr()), activation),
                );
            }
            for (x, y) in input.into_iter().zip(out) {
                let expected = super::super::activate(activation, x);
                if expected.is_nan() {
                    assert!(y.is_nan());
                } else if !expected.is_finite() || expected == 0. {
                    assert_eq!(y, expected);
                } else {
                    assert!(
                        (y - expected).abs() <= 1e-6 * expected.abs(),
                        "{activation:?}({x}) returned {y} vs {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn unsupported_shapes_stay_generic() {
    assert!(!eligible(conv(4097, 8)));
    assert!(!eligible(conv(4, 17)));
    assert!(!eligible(Conv {
        groups: 2,
        ..conv(8, 16)
    }));
    assert!(!eligible(Conv {
        kernel: [3, 1],
        ..conv(3, 16)
    }));
}

#[test]
fn padding_skips_unknown_or_exceptional_weights() {
    use crate::backend::{Slot, Step};
    let c = Conv {
        input: [1, 1, 1, 1],
        output: [1, 1, 1, 8],
        ..conv(1, 8)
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
    let selected = |p: &Plan| {
        let mut kernels = [Kernel::Generic];
        select(p, &mut kernels);
        matches!(kernels[0], Kernel::NeonConv)
    };
    plan.slots[2].initial = Some(vec![0.; 8]);
    assert!(!selected(&plan));
    for (i, v) in [(0, f32::INFINITY), (33, f32::NEG_INFINITY), (71, -f32::NAN)] {
        let mut weights = vec![1.; 72];
        weights[i] = v;
        plan.slots[1].initial = Some(weights);
        assert!(!selected(&plan));
    }
    plan.slots[1].initial = Some(vec![-f32::MAX; 72]);
    assert!(selected(&plan));
    plan.slots[2].initial = Some(vec![-0.; 8]);
    assert!(!selected(&plan));
}
