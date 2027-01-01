use super::{Cuda, fuse, schedule, storage};
use crate::{
    Result, Tensor,
    backend::{Activation, Backend, Binary, Conv, ImportedPlan, Op, Plan, Slot, Step},
};

fn empty(size: usize) -> Slot {
    Slot {
        size,
        initial: None,
    }
}

fn constant(size: usize) -> Slot {
    Slot {
        size,
        initial: Some((0..size).map(|i| (i % 43) as f32 / 29. - 0.6).collect()),
    }
}

fn scale(shape: &[usize], strides: &[usize]) -> Plan {
    let len = shape.iter().product();
    let mut a = vec![1; shape.len()];
    for j in (1..shape.len()).rev() {
        a[j - 1] = a[j] * shape[j];
    }
    Plan {
        slots: vec![
            empty(len),
            constant(shape[0] * shape.last().unwrap()),
            empty(len),
        ],
        input: 0,
        input_shape: shape.to_vec(),
        outputs: vec![2],
        output_shapes: vec![shape.to_vec()],
        steps: vec![Step {
            op: Op::Binary {
                kind: Binary::Mul,
                shape: shape.to_vec(),
                a,
                b: strides.to_vec(),
            },
            src: vec![0, 1],
            dst: 2,
            len,
        }],
    }
}

#[test]
fn vector_scale_needs_contiguous_groups_of_four() -> Result<()> {
    for (shape, strides, expected) in [
        ([7, 5, 12], [12, 0, 1], "channel_scale"),
        ([7, 5, 13], [13, 0, 1], "binary"),
        ([7, 5, 12], [0, 0, 1], "binary_rows"),
        ([7, 5, 12], [1, 0, 7], "binary"),
    ] {
        let (ops, _) = schedule::lower(&scale(&shape, &strides), &[])?;
        assert_eq!(ops[0].entry, expected);
    }
    Ok(())
}

// The sample boundary crosses a tile, and both matrix axes have a tail.
const INPUT: [usize; 4] = [3, 13, 53, 48];
const OUTPUT: [usize; 4] = [3, 13, 53, 244];

fn projection() -> Plan {
    projection_for(INPUT, OUTPUT)
}

fn projection_for(input: [usize; 4], output: [usize; 4]) -> Plan {
    let k = input[3];
    let [_, h, w, n] = output;
    let len = output.iter().product();
    let mut p = scale(&input, &[k, 0, 0, 1]);
    p.slots.extend([
        constant(k * n),
        constant(n),
        empty(len),
        constant(len),
        empty(len),
    ]);
    p.steps.push(Step {
        op: Op::Conv(Conv {
            input,
            output,
            kernel: [1, 1],
            stride: [1, 1],
            pad: [0, 0],
            groups: 1,
            activation: Activation::Identity,
        }),
        src: vec![2, 3, 4],
        dst: 5,
        len,
    });
    let strides = vec![h * w * n, w * n, n, 1];
    p.steps.push(Step {
        op: Op::Binary {
            kind: Binary::Add,
            shape: output.to_vec(),
            a: strides.clone(),
            b: strides,
        },
        src: vec![5, 6],
        dst: 7,
        len,
    });
    p.outputs = vec![7];
    p.output_shapes = vec![output.to_vec()];
    p
}

#[test]
fn gated_projection_preserves_retained_values_and_live_inputs() -> Result<()> {
    let p = projection();
    let (_, counts) = fuse::consumers(&p);
    let p = storage::prepare(ImportedPlan(p))?;
    let lower = || schedule::lower(&p, &[]).map(|x| x.0);
    let ops = fuse::fuse(&counts, lower()?);
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].entry, "matmul_gated_residual");
    assert_eq!(ops[0].params, [2067, 48, 244, 689]);
    for mask in [[2, 1, 1], [1, 2, 1]] {
        assert_eq!(fuse::fuse(&mask, lower()?).len(), 3);
    }
    for &alias in &ops[0].buffers[..5] {
        let mut v = lower()?;
        v[2].buffers[2] = alias;
        assert_eq!(fuse::fuse(&counts, v).len(), 3);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn scale_uses_the_channel_for_each_sample() -> Result<()> {
    let p = scale(&[7, 5, 12], &[12, 0, 1]);
    let x = vec![3.; 420];
    let mut out = [Tensor::from_array(([7, 5, 12], vec![0.; 420]))?];
    Cuda.compile(&p)?.run(&x, &mut out)?;
    let gate = p.slots[1].initial.as_ref().unwrap();
    for (i, &v) in out[0].as_slice().iter().enumerate() {
        assert_eq!(v, 3. * gate[i / 60 * 12 + i % 12]);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn gated_tiles_match_three_separate_operations() -> Result<()> {
    let p = projection();
    let x: Vec<_> = (0..p.slots[0].size)
        .map(|i| (i % 37) as f32 / 27. - 0.7)
        .collect();
    let output = || Tensor::from_array((OUTPUT, vec![f32::NAN; OUTPUT.iter().product()]));
    let mut expected = [output()?];
    let mut actual = [output()?];
    Cuda.compile(&p)?.run(&x, &mut expected)?;
    Cuda.compile_imported(ImportedPlan(p))?
        .run(&x, &mut actual)?;
    assert_eq!(actual[0].as_slice(), expected[0].as_slice());
    Ok(())
}

// Both axes end on a partial tile. Feed the pointwise layer directly.
fn residual_projection() -> Plan {
    let mut p = projection_for([2, 31, 133, 96], [2, 31, 133, 44]);
    p.steps.remove(0);
    p.steps[0].src[0] = p.input;
    p
}

#[test]
fn residual_requires_a_private_projection_and_an_ordered_full_add() -> Result<()> {
    let p = residual_projection();
    let (_, counts) = fuse::consumers(&p);
    let lower = || schedule::lower(&p, &[]).map(|v| v.0);
    let ops = fuse::fuse(&counts, lower()?);
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].entry, "matmul_post");
    assert_eq!(ops[0].params, [8246, 96, 44, schedule::ADD]);
    assert_eq!(ops[0].buffers, [0, 3, 4, 4, 6, 7]);
    assert_eq!(fuse::fuse(&[2, 1], lower()?).len(), 2);
    for alias in [0, 3, 4, 6] {
        let mut v = lower()?;
        v[1].buffers[2] = alias;
        assert_eq!(fuse::fuse(&counts, v).len(), 2);
    }
    let mut reversed = lower()?;
    reversed[1].buffers.swap(0, 1);
    assert_eq!(fuse::fuse(&counts, reversed).len(), 2);
    let mut broadcast = lower()?;
    broadcast[1].params[3] = 44;
    assert_eq!(fuse::fuse(&counts, broadcast).len(), 2);
    let mut activated = lower()?;
    activated[0].params[3] = 1;
    assert_eq!(fuse::fuse(&counts, activated).len(), 2);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn residual_matches_separate_cuda_add_bitwise() -> Result<()> {
    let mut p = residual_projection();
    // A zero first column and negative zero addends exercise the sign bit.
    for slot in [3, 4, 6] {
        for row in p.slots[slot]
            .initial
            .as_mut()
            .unwrap()
            .as_chunks_mut::<44>()
            .0
        {
            row[0] = -0.;
        }
    }
    let x: Vec<_> = (0..p.slots[0].size)
        .map(|i| (i % 37) as f32 / 27. - 0.7)
        .collect();
    let shape = &p.output_shapes[0];
    let output = || Tensor::from_array((shape.clone(), vec![f32::NAN; shape.iter().product()]));
    let (mut expected, mut actual) = ([output()?], [output()?]);
    Cuda.compile(&p)?.run(&x, &mut expected)?;
    Cuda.compile_imported(ImportedPlan(p))?
        .run(&x, &mut actual)?;
    for (i, (&a, &b)) in actual[0]
        .as_slice()
        .iter()
        .zip(expected[0].as_slice())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "output {i}");
    }
    Ok(())
}

fn activated_linear() -> Plan {
    let mut p = projection_for([5, 1, 1, 35], [5, 1, 1, 67]);
    p.steps.remove(0);
    p.steps[0].src[0] = p.input;
    p.steps[1].src = vec![5];
    p.steps[1].op = Op::Unary(Activation::Sigmoid);
    p
}

#[test]
fn linear_folds_only_a_private_unactivated_convolution() -> Result<()> {
    let p = activated_linear();
    let lower = || schedule::lower(&p, &[]).map(|v| v.0);
    let ops = fuse::fuse(&[1, 1], lower()?);
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].entry, "linear");
    assert_eq!(ops[0].params, [5, 35, 67, 3]);
    assert_eq!(ops[0].buffers, [0, 3, 4, 7]);
    assert_eq!(fuse::fuse(&[2, 1], lower()?).len(), 2);
    for kind in [1, 5, 6] {
        let mut v = lower()?;
        v[0].params[3] = kind;
        assert_eq!(fuse::fuse(&[1, 1], v).len(), 2);
    }
    for alias in [0, 3, 4, 5] {
        let mut v = lower()?;
        v[1].buffers[1] = alias;
        assert_eq!(fuse::fuse(&[1, 1], v).len(), 2);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn linear_activations_match_after_the_same_partial_sums() -> Result<()> {
    let mut p = activated_linear();
    let input: Vec<_> = (0..175).map(|i| (i % 41) as f32 / 27. - 0.6).collect();
    let output = || Tensor::from_array(([5, 1, 1, 67], vec![f32::NAN; 335]));
    for kind in [
        Activation::Silu,
        Activation::HardSwish,
        Activation::Sigmoid,
        Activation::Relu,
    ] {
        p.steps[1].op = Op::Unary(kind);
        let (mut reference, mut got) = ([output()?], [output()?]);
        Cuda.compile(&p)?.run(&input, &mut reference)?;
        Cuda.compile_imported(ImportedPlan(p.clone()))?
            .run(&input, &mut got)?;
        for (&a, &b) in got[0].as_slice().iter().zip(reference[0].as_slice()) {
            assert!(b.is_finite());
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    Ok(())
}

#[test]
fn shared_gate_requires_one_full_channel_vector() -> Result<()> {
    let p = projection_for([1, 9, 23, 848], [1, 9, 23, 116]);
    let (_, counts) = fuse::consumers(&p);
    let lower = || schedule::lower(&p, &[]).map(|x| x.0);
    let ops = lower()?;
    assert_eq!(ops[0].entry, "binary_rows");
    let fused = fuse::fuse(&counts, ops);
    assert_eq!(fused.len(), 1);
    assert_eq!(fused[0].entry, "matmul_gated_residual");
    assert_eq!(fused[0].params, [207, 848, 116, 207]);
    for mask in [[2, 1, 1], [1, 2, 1]] {
        assert_eq!(fuse::fuse(&mask, lower()?).len(), 3);
    }
    for (parameter, wrong) in [(1, schedule::ADD), (2, 848), (3, 424)] {
        let mut ops = lower()?;
        ops[0].params[parameter] = wrong;
        assert_eq!(fuse::fuse(&counts, ops).len(), 3);
    }
    let short = projection_for([1, 9, 23, 752], [1, 9, 23, 116]);
    assert_eq!(
        fuse::fuse(&counts, schedule::lower(&short, &[])?.0).len(),
        3
    );
    Ok(())
}

#[test]
fn long_gate_preserves_skip_and_bounds_the_workspace() -> Result<()> {
    // Sample boundaries cross row tiles, and the final group has 16 terms.
    let p = projection_for([3, 7, 11, 784], [3, 7, 11, 84]);
    let (_, counts) = fuse::consumers(&p);
    let lower = || schedule::lower(&p, &[]).map(|v| v.0);
    let fused = || -> Result<_> { Ok(fuse::fuse(&counts, lower()?)) };
    let (ops, words) = super::matrix::split(fused()?, 8, 32);
    assert_eq!(ops.len(), 2);
    assert_eq!(words, 4 * 231 * 84);
    assert_eq!(ops[0].entry, "matmul_gated_split");
    assert_eq!(ops[0].blocks, 32);
    assert_eq!(ops[0].params, [231, 784, 84, 77]);
    assert_eq!(ops[0].buffers, [0, 1, 3, 8]);
    assert_eq!(ops[1].entry, "matmul_finish_post");
    assert_eq!(ops[1].params, [231 * 84, 784, 84, schedule::ADD]);
    assert_eq!(ops[1].buffers, [8, 4, 4, 6, 7]);
    super::abi::verify(&[super::KERNELS], &ops)?;

    // A six by sixteen tile grid reaches 24 MiB at exactly 16 groups.
    // The next group must leave the unsplit projection intact.
    for (k, expected) in [(4096, 6 * 1024 * 1024), (4112, 0)] {
        let mut ops = fused()?;
        ops[0].blocks = 96;
        ops[0].params = vec![384, k, 1024, 64];
        let (ops, words) = super::matrix::split(ops, 8, 96);
        assert_eq!(words, expected);
        if expected == 0 {
            assert_eq!(ops.len(), 1);
            assert_eq!(ops[0].entry, "matmul_gated_residual");
        } else {
            assert_eq!(ops[0].entry, "matmul_gated_split");
            assert_eq!(ops[0].blocks, 96 * 16);
        }
    }

    // 140 blocks just fit one and three quarters waves at 80 processors.
    for (processors, split) in [(79, false), (80, true)] {
        let mut ops = fused()?;
        ops[0].blocks = 140;
        ops[0].params = vec![1792, 1280, 320, 224];
        let (ops, words) = super::matrix::split(ops, 8, processors);
        super::abi::verify(&[super::KERNELS], &ops)?;
        assert_eq!(ops[0].entry == "matmul_gated_split", split);
        assert_eq!(words, if split { 1792 * 320 * 5 } else { 0 });
    }

    // On a smaller device the grid already fills the processors.
    let (single, words) = super::matrix::split(fused()?, 8, 4);
    assert_eq!(words, 0);
    assert_eq!(single.last().unwrap().buffers.last(), Some(&7));
    for mask in [[2, 1, 1], [1, 2, 1]] {
        assert_eq!(fuse::fuse(&mask, lower()?).len(), 3);
    }
    for alias in [0, 1, 3, 4, 6] {
        let mut v = lower()?;
        v[2].buffers[2] = alias;
        assert_eq!(fuse::fuse(&counts, v).len(), 3);
    }
    let mut reversed = lower()?;
    reversed[2].buffers.swap(0, 1);
    assert_eq!(fuse::fuse(&counts, reversed).len(), 3);
    let mut incompatible = lower()?;
    incompatible[0].params[1] -= 4;
    assert_eq!(fuse::fuse(&counts, incompatible).len(), 3);
    let short = projection_for([3, 7, 11, 752], [3, 7, 11, 84]);
    let (ops, _) = schedule::lower(&short, &[])?;
    assert_eq!(fuse::fuse(&counts, ops).len(), 3);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn long_gate_matches_separate_products_bitwise() -> Result<()> {
    for (batch, h, w, k, n) in [
        (1, 9, 23, 848, 116),
        (3, 7, 11, 784, 84),
        (7, 3, 5, 768, 28),
        (8, 14, 16, 1280, 320),
    ] {
        let shape = [batch, h, w, n];
        let p = projection_for([batch, h, w, k], shape);
        let mut plain = Cuda.compile(&p)?;
        let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
        let output = || Tensor::from_array((shape, vec![f32::NAN; shape.iter().product()]));
        let (mut reference, mut got) = ([output()?], [output()?]);
        for seed in [11, 23] {
            let input: Vec<_> = (0..batch * h * w * k)
                .map(|i| (i * seed % 59) as f32 / 31. - 0.9)
                .collect();
            plain.run(&input, &mut reference)?;
            fused.run(&input, &mut got)?;
            for (&a, &b) in got[0].as_slice().iter().zip(reference[0].as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
    Ok(())
}
