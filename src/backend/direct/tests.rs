use super::*;
use crate::{
    backend::{Activation, Backend, Binary, Conv, Slot},
    cpu::Cpu,
};

fn plan() -> Plan {
    // The reused physical slots are larger than the logical input/output.
    Plan {
        slots: vec![
            Slot {
                size: 4,
                initial: None
            };
            2
        ],
        input: 0,
        input_shape: vec![2],
        outputs: vec![1],
        output_shapes: vec![vec![2]],
        steps: vec![Step {
            op: Op::Unary(Activation::Identity),
            src: vec![0],
            dst: 1,
            len: 2,
        }],
    }
}

#[test]
fn direct_run_rejects_bad_buffers_before_writing() {
    let cpu = Cpu { threads: 1 };
    let mut exec = cpu.compile(&plan()).unwrap();
    let tensor = |n| Tensor::from_array(([n], vec![0.; n])).unwrap();
    let mut out = [tensor(2)];
    let mut wrong = [Tensor::from_array(([1, 2], vec![0.; 2])).unwrap()];
    assert!(exec.run(&[1., 2.], &mut wrong).is_err());
    exec.run(&[1., 2.], &mut out).unwrap();
    assert!(exec.run(&[3.], &mut out).is_err());
    assert!(exec.run(&[3., 4., 5.], &mut out).is_err());
    assert!(exec.run(&[3., 4.], &mut []).is_err());
    assert!(exec.run(&[3., 4.], &mut [tensor(1)]).is_err());
    assert!(exec.run(&[3., 4.], &mut [tensor(2), tensor(2)]).is_err());
    assert_eq!(out[0].as_slice(), [1., 2.]);
    exec.run(&[5., 6.], &mut out).unwrap();
    assert_eq!(out[0].as_slice(), [5., 6.]);
}

#[test]
fn direct_compile_rejects_bad_storage_and_sources() {
    let reject = |p: Plan| {
        let cpu = Cpu { threads: 1 };
        assert!(cpu.compile(&p).is_err());
        #[cfg(feature = "wgpu")]
        assert!(crate::gpu::Wgpu.compile(&p).is_err());
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        assert!(crate::cuda::Cuda.compile(&p).is_err());
        assert!(cpu.compile_owned(p).is_err());
    };
    for src in [vec![], vec![0, 0], vec![1], vec![usize::MAX]] {
        let mut p = plan();
        p.steps[0].src = src;
        reject(p);
    }
    let mut p = plan();
    p.steps[0].op = Op::MatMul { m: 8, k: 1, n: 32 };
    p.steps[0].len = 256;
    p.slots[1].size = 256;
    p.output_shapes[0] = vec![8, 32];
    reject(p.clone());
    p.slots.push(Slot {
        size: 32,
        initial: Some(vec![0.; 32]),
    });
    p.steps[0].src.push(2);
    reject(p.clone());
    p.input_shape = vec![8];
    p.slots[0].size = 8;
    assert!(p.direct_io().is_ok());
    // A runtime input must never be treated as a constant by a kernel packer.
    let mut overwrite = p.clone();
    overwrite.input = 2;
    overwrite.input_shape = vec![1, 32];
    overwrite.slots[0].initial = Some(vec![1.; 8]);
    reject(overwrite);
    p.slots[2].initial = Some(vec![0.; 31]);
    reject(p.clone());
    p.slots[2].initial = None;
    reject(p);
    let mut p = plan();
    p.steps[0].len = 3;
    reject(p);
    let mut p = plan();
    p.output_shapes[0] = vec![3];
    reject(p);
    let mut p = plan();
    p.input_shape = vec![usize::MAX, 2];
    reject(p);
}

#[test]
fn reversed_concat_is_live_only_when_complete_and_survives_reuse() {
    let mut p = plan();
    let column = |to| Step {
        op: Op::Copy {
            rows: 2,
            width: 1,
            from: 0,
            to,
            src_pitch: 1,
            dst_pitch: 2,
        },
        src: vec![0],
        dst: 1,
        len: 4,
    };
    p.steps = vec![column(1), column(1)];
    p.output_shapes[0] = vec![2, 2];
    assert!(p.direct_io().is_err());
    p.steps[1] = column(0);
    p.slots.push(Slot {
        size: 4,
        initial: None,
    });
    p.steps.push(Step {
        op: Op::Unary(Activation::Identity),
        src: vec![1],
        dst: 2,
        len: 4,
    });
    p.outputs = vec![2, 2];
    p.output_shapes.push(vec![4]);
    p.reuse();
    assert_eq!(p.outputs[0], p.input);
    let mut exec = Cpu { threads: 1 }.compile_owned(p).unwrap();
    let mut buffers = [
        Tensor::from_array(([2, 2], vec![0.; 4])).unwrap(),
        Tensor::from_array(([4], vec![0.; 4])).unwrap(),
    ];
    for input in [[1., 2.], [3., 4.]] {
        let out = exec.run_borrowed(&input, &mut buffers).unwrap();
        assert_eq!(out[0].as_slice(), [input[0], input[0], input[1], input[1]]);
        assert_eq!(out[0].as_slice(), out[1].as_slice());
    }
}

#[test]
fn direct_spatial_checks_allow_asymmetric_padding_but_reject_invalid_windows() {
    let input = [1, 4, 4, 1];
    let output = [1, 2, 2, 1];
    let mut s = Step {
        op: Op::Conv(Conv {
            input,
            output,
            kernel: [3, 3],
            stride: [2, 2],
            pad: [0, 0],
            groups: 1,
            activation: Activation::Identity,
        }),
        src: vec![0, 1, 2],
        dst: 3,
        len: 4,
    };
    assert_eq!(s.fits(&[16, 9, 1]), Some(true)); // bottom/right pad of one
    if let Op::Conv(c) = &mut s.op {
        c.stride[1] = usize::MAX;
    }
    assert_ne!(s.fits(&[16, 9, 1]), Some(true));
    s.src.truncate(1);
    for (stride, pad) in [
        ([1, 1], [0, 0]),
        ([2, 2], [usize::MAX, 0]),
        ([2, 65_537], [0, 0]),
    ] {
        s.op = Op::MaxPool {
            input,
            output,
            average: false,
            kernel: [1, 1],
            stride,
            pad,
        };
        assert_ne!(s.fits(&[16]), Some(true));
    }
    s.src.push(1);
    s.op = Op::DepthTranspose { input, output };
    assert_ne!(s.fits(&[16, 16]), Some(true));
    s.op = Op::DepthTranspose {
        input: [1; 4],
        output,
    };
    assert_eq!(s.fits(&[1, 16]), Some(true));
}

#[test]
fn direct_checked_offsets_include_frame_base_and_float_rounding() {
    let mut s = Step {
        op: Op::Frames {
            signal: 1,
            frames: 2,
            len: 1,
            hop: usize::MAX - 2,
            left: usize::MAX - 2,
        },
        src: vec![0],
        dst: 1,
        len: 8,
    };
    assert_ne!(s.fits(&[4]), Some(true));
    let width = (1 << 24) + 4;
    s.len = width;
    s.op = Op::Upsample {
        input: [1, 1, width, 1],
        output: [1, 1, width, 1],
    };
    assert_ne!(s.fits(&[width]), Some(true));
}

#[test]
fn direct_constant_indices_use_logical_bounds() {
    let mut p = plan();
    p.steps[0].src.push(2);
    p.slots.push(Slot {
        size: 3,
        initial: Some(vec![-1., 1., 99.]),
    });
    for op in [
        Op::Remap { inner: 1 },
        Op::Gather {
            width: 2,
            inner: 1,
            indices: 2,
        },
        Op::GatherElements {
            width: 2,
            inner: 1,
            count: 2,
        },
    ] {
        p.steps[0].op = op;
        for index in [-1., 2., 0.5, f32::NAN] {
            p.slots[2].initial.as_mut().unwrap()[0] = index;
            assert_eq!(p.direct_io().is_ok(), index == -1.);
        }
    }
}

#[test]
fn direct_runtime_indices_on_cpu() -> Result<()> {
    runtime_indices(Cpu { threads: 1 })
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
#[test]
#[ignore = "requires a WGPU adapter"]
fn direct_runtime_indices_on_wgpu() -> Result<()> {
    runtime_indices(crate::gpu::Wgpu)
}

fn runtime_indices(backend: impl Backend) -> Result<()> {
    let mut p = plan();
    p.steps[0].src.push(0);
    for (op, padding) in [
        (Op::Remap { inner: 1 }, 0.),
        (
            Op::Gather {
                width: 2,
                inner: 1,
                indices: 2,
            },
            1.,
        ),
    ] {
        p.steps[0].op = op;
        let mut exec = backend.compile(&p)?;
        let mut out = [Tensor::from_array(([2], vec![0.; 2]))?];
        // The input slot holds four values, but only two are live.
        for index in [
            2.,
            0.5,
            f32::MAX,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ] {
            assert!(exec.run(&[index, 1.], &mut out).is_err(), "{index}");
        }
        exec.run(&[-1., 1.], &mut out)?;
        assert_eq!(out[0].as_slice(), [padding, 1.]);
    }
    Ok(())
}

#[test]
fn direct_strided_binary_preserves_nonunit_offsets() {
    let mut p = plan();
    p.input_shape = vec![3];
    p.steps[0].src.push(0);
    p.steps[0].op = Op::Binary {
        kind: Binary::Add,
        shape: vec![2],
        a: vec![2],
        b: vec![1],
    };
    let mut exec = Cpu { threads: 1 }.compile_owned(p).unwrap();
    let mut out = [Tensor::from_array(([2], vec![0.; 2])).unwrap()];
    exec.run(&[1., 2., 4.], &mut out).unwrap();
    assert_eq!(out[0].as_slice(), [2., 6.]);
}

#[test]
fn operators_require_exact_source_counts_and_complete_spans() {
    let check = |op, len, sizes: &[usize]| {
        let mut s = Step {
            op,
            src: (0..sizes.len()).collect(),
            dst: sizes.len(),
            len,
        };
        assert_eq!(s.fits(sizes), Some(true), "{:?}", s.op);
        for i in 0..sizes.len() {
            let mut short = sizes.to_vec();
            short[i] -= 1;
            assert_ne!(s.fits(&short), Some(true), "{:?} source {i}", s.op);
        }
        s.src.push(0);
        assert_ne!(s.fits(sizes), Some(true));
        s.src.truncate(sizes.len() - 1);
        assert_ne!(s.fits(sizes), Some(true));
    };
    check(Op::Remap { inner: 2 }, 8, &[2, 4]);
    check(
        Op::Fourier {
            signal: 12,
            frames: 2,
            hop: 4,
            len: 8,
            window: true,
        },
        20,
        &[12, 8],
    );
    check(
        Op::Fourier {
            signal: 4,
            frames: 1,
            hop: 0,
            len: 8,
            window: false,
        },
        10,
        &[4],
    );
    check(
        Op::ResizeSum {
            output: [1, 4, 4, 1],
            scales: vec![[2, 2], [1, 1], [4, 2]],
        },
        16,
        &[4, 16, 2],
    );
    check(
        Op::RotaryEmbedding {
            heads: 3,
            width: 8,
            positions: 5,
        },
        48,
        &[48, 2, 20, 20],
    );
    check(
        Op::MultiHeadAttention {
            batch: 2,
            tokens: 3,
            heads: 4,
            kv_heads: 2,
            width: 8,
            scale: 1.,
        },
        192,
        &[192, 96, 96, 72],
    );
    check(
        Op::Rotary {
            width: 8,
            period: 16,
            prefix: 8,
        },
        48,
        &[48, 16, 16],
    );
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "wgpu"))]
    {
        check(Op::Attention32 { tokens: 32 }, 1024, &[1024, 1024, 1024, 1]);
        check(
            Op::Attention64 {
                tokens: 128,
                queries: 128,
                scale: 1.,
            },
            8192,
            &[8192; 3],
        );
        check(
            Op::BiasResidual {
                width: 16,
                scaled: true,
            },
            32,
            &[32, 16, 32, 16],
        );
        check(
            Op::BiasResidual {
                width: 16,
                scaled: false,
            },
            32,
            &[32, 16, 32],
        );
    }
}
