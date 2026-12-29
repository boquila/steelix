use super::{Cuda, fuse, matrix, schedule};
use crate::{
    Result, Tensor,
    backend::{Backend, Binary, ImportedPlan, Map, Op, Plan, Slot, Step},
};

// Neither matrix axis ends on a tile boundary.
const M: usize = 133;
const N: usize = 68;
const LEN: usize = M * N;

fn projection(k: usize, residual: bool) -> Plan {
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let constant = |size, seed: usize| Slot {
        size,
        initial: Some(
            (0..size)
                .map(|i| ((i * seed) % 43) as f32 / 101. - 0.21)
                .collect(),
        ),
    };
    let binary = |kind, x, y, dst, stride| Step {
        op: Op::Binary {
            kind,
            shape: vec![M, N],
            a: vec![N, 1],
            b: vec![stride, 1],
        },
        src: vec![x, y],
        dst,
        len: LEN,
    };
    let mut slots = vec![
        empty(M * k),
        constant(k * N, 3),
        constant(N, 5),
        empty(LEN),
        empty(LEN),
        empty(LEN),
    ];
    let mut steps = vec![
        Step {
            op: Op::MatMul { m: M, k, n: N },
            src: vec![0, 1],
            dst: 3,
            len: LEN,
        },
        binary(Binary::Add, 3, 2, 4, 0),
    ];
    if residual {
        slots.extend([constant(N, 7), constant(LEN, 11), empty(LEN)]);
        steps.push(binary(Binary::Mul, 4, 6, 5, 0));
        steps.push(binary(Binary::Add, 5, 7, 8, N));
    } else {
        steps.push(Step {
            op: Op::Map(Map::Gelu),
            src: vec![4],
            dst: 5,
            len: LEN,
        });
    }
    // Keep the original input live so the last store cannot reuse it.
    Plan {
        slots,
        input: 0,
        input_shape: vec![M, k],
        outputs: vec![if residual { 8 } else { 5 }, 0],
        output_shapes: vec![vec![M, N], vec![M, k]],
        steps,
    }
}

#[test]
fn projection_applies_bias_once_after_all_partial_sums() -> Result<()> {
    for k in [320, 784] {
        for residual in [false, true] {
            let p = projection(k, residual);
            let (_, single) = fuse::single_use(&p);
            let p = ImportedPlan(p).finish()?;
            let ops = fuse::fuse(&single, schedule::lower(&p, &[])?.0);
            assert_eq!(ops.len(), 1);
            assert_eq!(ops[0].entry, "matmul_post");
            let post = if residual { 2 } else { 15 };
            assert_eq!(ops[0].params, [M as u32, k as u32, N as u32, post]);
            let (ops, scratch) = matrix::split(ops, p.slots.len(), 32);
            if k == 784 {
                assert_eq!(scratch, LEN * 4);
                assert_eq!(ops[0].entry, "matmul_split");
                assert_eq!(ops[1].entry, "matmul_finish_post");
                assert_eq!(ops[1].params, [LEN as u32, 784, N as u32, post]);
            } else {
                assert_eq!(scratch, 0);
                assert_eq!(ops[0].entry, "matmul_post");
            }
        }
    }
    Ok(())
}

#[test]
fn projection_requires_connected_steps_and_disjoint_writes() -> Result<()> {
    for residual in [false, true] {
        let p = projection(320, residual);
        for step in &p.steps[..p.steps.len() - 1] {
            let mut retained = p.clone();
            retained.outputs.push(step.dst);
            retained.output_shapes.push(vec![M, N]);
            let (_, single) = fuse::single_use(&retained);
            let plan = ImportedPlan(retained).finish()?;
            let ops = fuse::fuse(&single, schedule::lower(&plan, &[])?.0);
            assert_eq!(ops[0].entry, "matmul_pipeline");
        }
        let (_, single) = fuse::single_use(&p);
        let plan = ImportedPlan(p).finish()?;
        let lower = || schedule::lower(&plan, &[]).map(|v| v.0);
        let mut disconnected = lower()?;
        disconnected[1].buffers[0] = plan.input;
        assert_eq!(
            fuse::fuse(&single, disconnected)[0].entry,
            "matmul_pipeline"
        );
        let fused = fuse::fuse(&single, lower()?);
        for &alias in &fused[0].buffers[..5] {
            let mut ops = lower()?;
            *ops.last_mut().unwrap().buffers.last_mut().unwrap() = alias;
            assert_eq!(fuse::fuse(&single, ops)[0].entry, "matmul_pipeline");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn projection_matches_unfused_cuda_for_partial_tiles_and_groups() -> Result<()> {
    for k in [320, 784] {
        let x: Vec<_> = (0..M * k).map(|i| (i % 37) as f32 / 31. - 0.5).collect();
        let outputs = || -> Result<_> {
            Ok([
                Tensor::from_array(([M, N], vec![f32::NAN; LEN]))?,
                Tensor::from_array(([M, k], vec![f32::NAN; M * k]))?,
            ])
        };
        for residual in [false, true] {
            let p = projection(k, residual);
            let (mut expected, mut actual) = (outputs()?, outputs()?);
            Cuda.compile(&p)?.run(&x, &mut expected)?;
            Cuda.compile_imported(ImportedPlan(p))?
                .run(&x, &mut actual)?;
            assert_eq!(actual[0].as_slice(), expected[0].as_slice());
            assert_eq!(actual[1].as_slice(), x);
        }
    }
    Ok(())
}
