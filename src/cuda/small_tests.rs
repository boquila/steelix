use super::{Cuda, KERNELS, abi, fuse, schedule};
use crate::{
    Result, Tensor,
    backend::{Activation, Backend, Binary, ImportedPlan, Op, Plan, Slot, Step},
};

// Cross the 32-term boundary and leave a partial block in each kernel.
// Each case includes the expected activation code after fusion.
const CASES: [(usize, usize, usize, Activation, u32); 4] = [
    (1, 31, 9, Activation::Sigmoid, 3),
    (8, 32, 13, Activation::Silu, 7),
    (8, 19, 17, Activation::Silu, 1),
    (3, 47, 19, Activation::Sigmoid, 9),
];

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * seed + 3) % 97) as f32 / 89. - 0.53)
        .collect()
}

fn product(m: usize, k: usize, n: usize, activation: Activation) -> Plan {
    let len = m * n;
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let step = |op, src, dst| Step { op, src, dst, len };
    let bias = Op::Binary {
        kind: Binary::Add,
        shape: vec![m, n],
        a: vec![n, 1],
        b: vec![0, 1],
    };
    Plan {
        slots: vec![
            empty(m * k),
            Slot {
                size: k * n,
                initial: Some(values(k * n, 13)),
            },
            Slot {
                size: n,
                initial: Some(values(n, 37)),
            },
            empty(len),
            empty(len),
            empty(len),
        ],
        input: 0,
        input_shape: vec![m, k],
        outputs: vec![5],
        output_shapes: vec![vec![m, n]],
        steps: vec![
            step(Op::MatMul { m, k, n }, vec![0, 1], 3),
            step(bias, vec![3, 2], 4),
            step(Op::Unary(activation), vec![4], 5),
        ],
    }
}

#[test]
fn short_products_fold_only_private_bias_and_activation() -> Result<()> {
    let lower = |p: &Plan| -> Result<_> {
        let (ops, _) = schedule::lower(p, &[])?;
        Ok(fuse::fuse(&fuse::consumers(p).1, ops))
    };
    for (m, k, n, activation, kind) in CASES {
        let p = product(m, k, n, activation);
        let ops = lower(&p)?;
        abi::verify(&[KERNELS], &ops)?;
        assert_eq!(ops.len(), 1);
        let entry = if k >= 32 { "linear" } else { "matmul_small" };
        assert_eq!(ops[0].entry, entry);
        assert_eq!(ops[0].params, [m as u32, k as u32, n as u32, kind]);
        assert_eq!(ops[0].buffers, [0, 1, 2, 5]);
        for id in [3, 4] {
            let mut retained = p.clone();
            retained.outputs.push(id);
            retained.output_shapes.push(vec![m, n]);
            let separate = lower(&retained)?;
            assert!(separate.len() > 1);
            assert_eq!(separate[0].buffers.last(), Some(&3));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn short_products_apply_bias_after_the_same_partial_sums() -> Result<()> {
    for (m, k, n, activation, _) in CASES {
        let p = product(m, k, n, activation);
        let mut plain = Cuda.compile(&p)?;
        let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
        let mut expected = [Tensor::from_array(([m, n], vec![f32::NAN; m * n]))?];
        let mut actual = [Tensor::from_array(([m, n], vec![f32::NAN; m * n]))?];
        for seed in [11, 23] {
            let input = values(m * k, seed);
            plain.run(&input, &mut expected)?;
            fused.run(&input, &mut actual)?;
            for (i, (&a, &b)) in expected[0]
                .as_slice()
                .iter()
                .zip(actual[0].as_slice())
                .enumerate()
            {
                assert!(a.is_finite());
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{m}x{k}x{n} {activation:?} element {i}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn folded_hard_swish_matches_the_retained_gate() -> Result<()> {
    use crate::backend::Map;

    // At the next float above -3 a contracted gate gives 0.5 after
    // scaling and cancellation. The separately rounded gate gives 2^-22.
    let x = [-8., -3., (-3f32).next_up(), -2.3, -1.5, 0., 0.25, 3., 9.];
    let gain = 33_554_432.;
    let len = x.len();
    let step = |op, dst| Step {
        op,
        src: vec![0],
        dst,
        len,
    };
    let plan = Plan {
        slots: (0..5)
            .map(|_| Slot {
                size: len,
                initial: None,
            })
            .collect(),
        input: 0,
        input_shape: vec![len],
        outputs: vec![1, 2, 3, 4],
        output_shapes: vec![vec![len]; 4],
        steps: vec![
            step(Op::Map(Map::HardSigmoid(1. / 6., 0.5)), 1),
            step(Op::Map(Map::HardSwish), 2),
            step(Op::Unary(Activation::HardSwish), 3),
            step(Op::Map(Map::AffineHardSwish([1., 0., gain, 3.])), 4),
        ],
    };
    let blank = || Tensor::from_array(([len], vec![f32::NAN; len]));
    let mut outputs = [blank()?, blank()?, blank()?, blank()?];
    Cuda.compile(&plan)?.run(&x, &mut outputs)?;
    for (i, &v) in x.iter().enumerate() {
        let gate = (v * (1. / 6.) + 0.5).clamp(0., 1.);
        assert_eq!(outputs[0].as_slice()[i], gate);
        assert_eq!(outputs[1].as_slice()[i], v * gate);
        assert_eq!(outputs[2].as_slice()[i], v * gate);
        assert_eq!(outputs[3].as_slice()[i], v * gate * gain + 3.);
    }
    Ok(())
}
