use super::{Cuda, fuse, schedule, storage};
use crate::{
    Result, Tensor,
    backend::{Backend, Binary, ImportedPlan, Op, Plan, Slot, Step},
};

// Five rows leave the final block with one active warp.
const SHAPE: [usize; 2] = [5, 384];
const LEN: usize = SHAPE[0] * SHAPE[1];

fn residual() -> Plan {
    let width = SHAPE[1];
    let empty = || Slot {
        size: LEN,
        initial: None,
    };
    let constant = |size| Slot {
        size,
        initial: Some((0..size).map(|i| (i % 41) as f32 / 13. - 1.).collect()),
    };
    Plan {
        slots: vec![empty(), constant(width), constant(LEN), empty(), empty()],
        input: 0,
        input_shape: SHAPE.to_vec(),
        outputs: vec![4],
        output_shapes: vec![SHAPE.to_vec()],
        steps: vec![
            Step {
                op: Op::RmsNorm {
                    width,
                    epsilon: 1e-5,
                },
                src: vec![0, 1],
                dst: 3,
                len: LEN,
            },
            Step {
                op: Op::Binary {
                    kind: Binary::Add,
                    shape: SHAPE.to_vec(),
                    a: vec![width, 1],
                    b: vec![width, 1],
                },
                src: vec![2, 3],
                dst: 4,
                len: LEN,
            },
        ],
    }
}

fn lower(p: Plan) -> Result<Vec<schedule::Launch>> {
    let (_, single) = fuse::single_use(&p);
    let plan = storage::prepare(ImportedPlan(p))?;
    Ok(fuse::fuse(&single, schedule::lower(&plan, &[])?.0))
}

#[test]
fn rms_fuses_only_a_single_use_with_full_residual() -> Result<()> {
    let ops = lower(residual())?;
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].entry, "rms_norm_residual");
    // The fused launch reads the input directly and skips the normalized temporary.
    assert_eq!(ops[0].buffers, [0, 1, 2, 4]);
    let mut retained = residual();
    retained.outputs.push(3);
    retained.output_shapes.push(SHAPE.to_vec());
    let mut reversed = residual();
    reversed.steps[1].src.reverse();
    let mut broadcast = residual();
    broadcast.steps[1].src[0] = 1;
    if let Op::Binary { a, .. } = &mut broadcast.steps[1].op {
        a[0] = 0;
    }
    for p in [retained, reversed, broadcast] {
        assert_eq!(lower(p)?.len(), 2);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn fused_rms_matches_separate_cuda_launches() -> Result<()> {
    let mut plain = Cuda.compile(&residual())?;
    let mut fused = Cuda.compile_imported(ImportedPlan(residual()))?;
    let mut expected = [Tensor::from_array((SHAPE, vec![f32::NAN; LEN]))?];
    let mut actual = [Tensor::from_array((SHAPE, vec![f32::NAN; LEN]))?];
    for seed in [3, 29] {
        let x: Vec<_> = (0..LEN)
            .map(|i| ((i * seed) % 97) as f32 / 17. - 2.)
            .collect();
        plain.run(&x, &mut expected)?;
        fused.run(&x, &mut actual)?;
        assert_eq!(actual[0].as_slice(), expected[0].as_slice());
    }
    Ok(())
}
