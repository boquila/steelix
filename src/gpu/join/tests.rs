use super::*;
use crate::{
    backend::{Activation, Backend, Conv, ImportedPlan, Slot, Step},
    gpu::{Kernel, Wgpu},
    value::Tensor,
};
use wgpu::naga::{front::wgsl, valid};

const ROWS: usize = 120;

fn samples(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * seed + i / 3) % 61) as f32 / 128. - 0.25)
        .collect()
}

fn plan(parts: &[usize], n: usize, resize: bool) -> Plan {
    let k: usize = parts.iter().sum();
    let pixels = if resize { ROWS / 4 } else { ROWS };
    let shape = if resize {
        vec![2, 3, 5, parts[0]]
    } else {
        vec![2, 6, 10, parts[0]]
    };
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let constant = |size, seed| Slot {
        size,
        initial: Some(samples(size, seed)),
    };
    let mut slots = vec![
        empty(pixels * parts[0]),
        empty(ROWS * k),
        constant(k * n, 13),
        constant(n, 23),
        empty(ROWS * n),
    ];
    let mut steps = vec![];
    if resize {
        slots.push(empty(ROWS * parts[0]));
        steps.push(Step {
            op: Op::Resize {
                input: [2, 3, 5, parts[0]],
                scale: [2, 2],
            },
            src: vec![0],
            dst: 5,
            len: ROWS * parts[0],
        });
    }
    let mut to = 0;
    for (i, &width) in parts.iter().enumerate() {
        let from = if i == 0 {
            if resize { 5 } else { 0 }
        } else {
            slots.push(constant(ROWS * width, 7 + i));
            slots.len() - 1
        };
        steps.push(Step {
            op: Op::Copy {
                rows: ROWS,
                width,
                from: 0,
                to,
                src_pitch: width,
                dst_pitch: k,
            },
            src: vec![from],
            dst: 1,
            len: ROWS * k,
        });
        to += width;
    }
    steps.push(Step {
        op: Op::Conv(Conv {
            input: [2, 6, 10, k],
            output: [2, 6, 10, n],
            kernel: [1, 1],
            stride: [1, 1],
            pad: [0, 0],
            groups: 1,
            activation: Activation::Silu,
        }),
        src: vec![1, 2, 3],
        dst: 4,
        len: ROWS * n,
    });
    Plan {
        slots,
        steps,
        input: 0,
        outputs: vec![4],
        input_shape: shape,
        output_shapes: vec![vec![2, 6, 10, n]],
    }
}

#[test]
fn join_preserves_observers_and_requires_a_complete_partition() {
    let p = plan(&[16, 32], 64, true);
    let mut visible = p.clone();
    visible.outputs.push(1);
    assert!(fuse(&mut visible, &mut [], &mut []).is_empty());
    let mut shared = p.clone();
    shared.steps.push(Step {
        op: Op::Unary(Activation::Relu),
        src: vec![1],
        dst: 7,
        len: ROWS * 48,
    });
    shared.slots.push(Slot {
        size: ROWS * 48,
        initial: None,
    });
    assert!(fuse(&mut shared, &mut [], &mut []).is_empty());
    let mut resize = p.clone();
    resize.outputs.push(5);
    let joins = fuse(&mut resize, &mut [], &mut []);
    assert!(!joins[0].1.resize);
    assert_eq!(joins[0].0, 1);
    assert_eq!(resize.steps[1].src, [5, 2, 3, 6]);
    for offset in [0, 15, 17] {
        let mut gap = p.clone();
        if let Op::Copy { to, .. } = &mut gap.steps[2].op {
            *to = offset;
        }
        assert!(fuse(&mut gap, &mut [], &mut []).is_empty());
    }
    let mut rewritten = p.clone();
    rewritten.steps.insert(
        3,
        Step {
            op: Op::Unary(Activation::Relu),
            src: vec![5],
            dst: 5,
            len: ROWS * 16,
        },
    );
    assert!(fuse(&mut rewritten, &mut [], &mut []).is_empty());
    for parts in [&[8, 24][..], &[16, 16, 16, 16]] {
        let mut bad = plan(parts, 64, false);
        assert!(fuse(&mut bad, &mut [], &mut []).is_empty());
    }
}

#[test]
fn join_keeps_inputs_live_across_branches_and_remaps_annotations() {
    let mut p = plan(&[16, 32], 64, true);
    p.slots.push(Slot {
        size: ROWS * 16 / 4,
        initial: Some(samples(ROWS * 16 / 4, 27)),
    });
    // A separate branch between the copies and the convolution.
    p.slots.push(Slot {
        size: ROWS * 16 / 4,
        initial: None,
    });
    p.slots.push(Slot {
        size: ROWS * 16 / 4,
        initial: None,
    });
    for (i, dst) in [8, 9].into_iter().enumerate() {
        p.steps.insert(
            3 + i,
            Step {
                op: Op::Unary(Activation::Relu),
                src: vec![7],
                dst,
                len: ROWS * 16 / 4,
            },
        );
    }
    let mut rotated = [(3, Transform::Normalized { epsilon: 1e-6 })];
    let mut stores = [(4, Store::Dense)];
    let joins = fuse(&mut p, &mut rotated, &mut stores);
    assert_eq!((rotated[0].0, stores[0].0, joins[0].0), (0, 1, 2));
    p.reuse();
    assert_eq!(p.steps[2].src[0], p.input);
    assert!(p.steps.iter().all(|s| s.dst != p.input));
}

const CASES: &[(&[usize], usize, bool)] = &[
    (&[16, 32], 16, true),
    (&[16, 16, 16], 64, false),
    (&[16, 32, 80], 68, true),
    (&[256, 256], 32, false),
    (&[128, 128], 96, true),
    (&[64, 144, 64], 100, false),
];

#[test]
fn join_bindings_and_shader_validate() {
    for &(parts, n, resize) in CASES {
        let mut p = plan(parts, n, resize);
        let joins = fuse(&mut p, &mut [], &mut []);
        assert_eq!(p.steps.len(), 1);
        let layout = joins[0].1;
        assert_eq!(layout.resize, resize);
        assert_eq!(&layout.widths[..parts.len()], parts);
        p.reuse();
        let step = &p.steps[0];
        assert_eq!(step.src.len(), 2 + parts.len());
        assert!(!step.src.contains(&step.dst));
        let Op::Conv(c) = &step.op else { panic!() };
        let (source, _) = Kernel::Joined(c, layout).generate();
        let module =
            wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        assert_eq!(
            module
                .global_variables
                .iter()
                .filter(|(_, v)| v.binding.is_some())
                .count(),
            step.src.len() + 1
        );
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
    }
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn join_on_wgpu() {
    // Check the fused shader against independently materialized inputs.
    // A 32-row tile crosses both the sample boundary and the last row.
    for &(parts, n, resize) in CASES {
        let p = plan(parts, n, resize);
        let mut runner = Wgpu.compile_imported(ImportedPlan(p.clone())).unwrap();
        let constant = |id: usize| p.slots[id].initial.as_deref().unwrap();
        let mut out = Tensor {
            typed: Default::default(),
            shape: p.output_shapes[0].clone(),
            data: vec![f32::NAN; ROWS * n],
        };
        for seed in [11, 19] {
            let input = samples(p.slots[0].size, seed);
            runner.run(&input, std::slice::from_mut(&mut out)).unwrap();
            for (i, &v) in out.as_slice().iter().enumerate() {
                let (row, channel) = (i / n, i % n);
                let mut z = constant(3)[channel];
                let mut j = 0;
                for (piece, &width) in parts.iter().enumerate() {
                    let data = if piece == 0 {
                        &input[..]
                    } else {
                        constant(4 + usize::from(resize) + piece)
                    };
                    let r = if resize && piece == 0 {
                        row / 60 * 15 + row % 60 / 20 * 5 + row % 10 / 2
                    } else {
                        row
                    };
                    for &x in &data[r * width..(r + 1) * width] {
                        z = x.mul_add(constant(2)[j * n + channel], z);
                        j += 1;
                    }
                }
                z /= 1. + (-z).exp();
                assert!((v - z).abs() <= 2e-5 * (1. + z.abs()), "{i}: {v} vs {z}");
            }
        }
    }
}
