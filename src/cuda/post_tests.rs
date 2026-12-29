use super::{Cuda, fuse, matrix, schedule};
use crate::{
    Result, Tensor,
    backend::{Backend, Binary, ImportedPlan, Map, Op, Plan, Slot, Step},
    cpu::Cpu,
};

// Neither matrix axis ends on a tile boundary.
const M: usize = 133;
const N: usize = 68;
const LEN: usize = M * N;

fn empty(size: usize) -> Slot {
    Slot {
        size,
        initial: None,
    }
}

fn constant(size: usize, seed: usize) -> Slot {
    Slot {
        size,
        initial: Some(
            (0..size)
                .map(|i| ((i * seed) % 43) as f32 / 101. - 0.21)
                .collect(),
        ),
    }
}

fn projection(k: usize, residual: bool) -> Plan {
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
                assert_eq!(ops[0].entry, "matmul_compact_post");
                assert_eq!(ops[0].threads, 256);
            }
        }
    }
    Ok(())
}

#[test]
fn larger_projection_grids_keep_eight_rows_per_lane() -> Result<()> {
    let graph = projection(320, false);
    let (_, single) = fuse::single_use(&graph);
    let plan = ImportedPlan(graph).finish()?;
    let ops = fuse::fuse(&single, schedule::lower(&plan, &[])?.0);
    assert_eq!(ops[0].blocks, 6);
    let (ops, scratch) = matrix::split(ops, plan.slots.len(), 3);
    assert_eq!(scratch, 0);
    assert_eq!((ops[0].entry, ops[0].threads), ("matmul_post", 128));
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

fn outputs(p: &Plan) -> Result<Vec<Tensor>> {
    p.output_shapes
        .iter()
        .map(|s| Tensor::from_array((s.clone(), vec![f32::NAN; s.iter().product()])))
        .collect()
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn projection_matches_unfused_cuda_for_partial_tiles_and_groups() -> Result<()> {
    for k in [320, 784] {
        let x: Vec<_> = (0..M * k).map(|i| (i % 37) as f32 / 31. - 0.5).collect();
        for residual in [false, true] {
            let p = projection(k, residual);
            let (mut expected, mut actual) = (outputs(&p)?, outputs(&p)?);
            Cuda.compile(&p)?.run(&x, &mut expected)?;
            Cuda.compile_imported(ImportedPlan(p))?
                .run(&x, &mut actual)?;
            assert_eq!(actual[0].as_slice(), expected[0].as_slice());
            assert_eq!(actual[1].as_slice(), x);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn small_grid_projections_replay_against_cpu() -> Result<()> {
    // Both reductions end partway through a second group of 256 terms.
    for (k, residual) in [(272, false), (400, true)] {
        let mut p = projection(k, residual);
        // Keep the fused result and input live across three independent
        // products. Distinct weights expose swapped or overlapping outputs.
        for seed in [13, 17, 19] {
            let weight = p.slots.len();
            p.slots.extend([constant(k * N, seed), empty(LEN)]);
            p.steps.push(Step {
                op: Op::MatMul { m: M, k, n: N },
                src: vec![p.input, weight],
                dst: weight + 1,
                len: LEN,
            });
            p.outputs.push(weight + 1);
            p.output_shapes.push(vec![M, N]);
        }
        let (_, single) = fuse::single_use(&p);
        let plan = ImportedPlan(p.clone()).finish()?;
        let ops = fuse::fuse(&single, schedule::lower(&plan, &[])?.0);
        let (ops, _) = matrix::split(ops, plan.slots.len(), 32);
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[0].entry, "matmul_compact_post");
        assert_eq!(ops[1].entry, "matmul_compact_three");
        assert_eq!((ops[1].threads, ops[1].blocks), (256, 18));
        let (mut reference, mut actual) = (outputs(&p)?, outputs(&p)?);
        let mut cpu = Cpu { threads: 1 }.compile(&p)?;
        let mut cuda = Cuda.compile_imported(ImportedPlan(p))?;
        for seed in [7, 29] {
            let x: Vec<_> = (0..M * k)
                .map(|i| ((i * 11 + seed) % 67) as f32 / 64. - 0.5)
                .collect();
            cpu.run(&x, &mut reference)?;
            cuda.run(&x, &mut actual)?;
            assert_eq!(actual[1].as_slice(), x);
            for (out, (a, b)) in actual.iter().zip(&reference).enumerate() {
                for (i, (&v, &r)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
                    assert!(
                        (v - r).abs() <= 2e-5 * (1. + r.abs()),
                        "k={k}, seed={seed}, output {out}[{i}] CUDA {v}, CPU {r}"
                    );
                }
            }
        }
    }
    Ok(())
}
