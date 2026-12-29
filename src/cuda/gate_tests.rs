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
    let k = INPUT[3];
    let [_, h, w, n] = OUTPUT;
    let len = OUTPUT.iter().product();
    let mut p = scale(&INPUT, &[k, 0, 0, 1]);
    p.slots.extend([
        constant(k * n),
        constant(n),
        empty(len),
        constant(len),
        empty(len),
    ]);
    p.steps.push(Step {
        op: Op::Conv(Conv {
            input: INPUT,
            output: OUTPUT,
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
            shape: OUTPUT.to_vec(),
            a: strides.clone(),
            b: strides,
        },
        src: vec![5, 6],
        dst: 7,
        len,
    });
    p.outputs = vec![7];
    p.output_shapes = vec![OUTPUT.to_vec()];
    p
}

#[test]
fn gated_projection_preserves_retained_values_and_live_inputs() -> Result<()> {
    let p = projection();
    let (_, single) = fuse::single_use(&p);
    let p = storage::prepare(ImportedPlan(p))?;
    let lower = || schedule::lower(&p, &[]).map(|x| x.0);
    let ops = fuse::fuse(&single, lower()?);
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].entry, "matmul_gated_residual");
    assert_eq!(ops[0].params, [2067, 48, 244, 689]);
    for mask in [[false, true, true], [true, false, true]] {
        assert_eq!(fuse::fuse(&mask, lower()?).len(), 3);
    }
    for &alias in &ops[0].buffers[..5] {
        let mut v = lower()?;
        v[2].buffers[2] = alias;
        assert_eq!(fuse::fuse(&single, v).len(), 3);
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
