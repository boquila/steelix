use super::{Cuda, KERNELS, TENSOR, abi, fuse, matrix, schedule, storage};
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

fn projection(m: usize, k: usize, n: usize, residual: bool) -> Plan {
    let len = m * n;
    let binary = |kind, x, y, dst, stride| Step {
        op: Op::Binary {
            kind,
            shape: vec![m, n],
            a: vec![n, 1],
            b: vec![stride, 1],
        },
        src: vec![x, y],
        dst,
        len,
    };
    let mut slots = vec![
        empty(m * k),
        constant(k * n, 3),
        constant(n, 5),
        empty(len),
        empty(len),
        empty(len),
    ];
    let mut steps = vec![
        Step {
            op: Op::MatMul { m, k, n },
            src: vec![0, 1],
            dst: 3,
            len,
        },
        binary(Binary::Add, 3, 2, 4, 0),
    ];
    if residual {
        slots.extend([constant(n, 7), constant(len, 11), empty(len)]);
        steps.push(binary(Binary::Mul, 4, 6, 5, 0));
        steps.push(binary(Binary::Add, 5, 7, 8, n));
    } else {
        steps.push(Step {
            op: Op::Map(Map::Gelu),
            src: vec![4],
            dst: 5,
            len,
        });
    }
    // Retain the original input alongside the projected result through readback.
    Plan {
        slots,
        input: 0,
        input_shape: vec![m, k],
        outputs: vec![if residual { 8 } else { 5 }, 0],
        output_shapes: vec![vec![m, n], vec![m, k]],
        steps,
    }
}

#[test]
fn projection_applies_bias_once_after_all_partial_sums() -> Result<()> {
    for k in [320, 784] {
        for residual in [false, true] {
            let p = projection(M, k, N, residual);
            let (_, counts) = fuse::consumers(&p);
            let p = storage::prepare(ImportedPlan(p))?;
            let ops = fuse::fuse(&counts, schedule::lower(&p, &[])?.0);
            assert_eq!(ops.len(), 1);
            assert_eq!(ops[0].entry, "matmul_post");
            let post = if residual { 2 } else { 15 };
            assert_eq!(ops[0].params, [M as u32, k as u32, N as u32, post]);
            let (ops, scratch) = matrix::split(ops, p.slots.len(), 32);
            abi::verify(&[KERNELS, TENSOR], &ops)?;
            if k == 784 {
                assert_eq!(scratch, LEN * 4);
                assert_eq!(ops[0].entry, "matmul_compact_split");
                assert_eq!((ops[0].threads, ops[0].blocks), (128, 40));
                assert_eq!(ops[1].entry, "matmul_finish_post");
                assert_eq!(ops[1].params, [LEN as u32, 784, N as u32, post]);
            } else {
                assert_eq!(scratch, 0);
                assert_eq!(ops[0].entry, "matmul_compact_post");
                assert_eq!((ops[0].threads, ops[0].blocks), (128, 10));
            }
        }
    }
    Ok(())
}

#[test]
fn compact_tiles_preserve_batches_and_column_tails() -> Result<()> {
    // Two batches and two column tiles. Each product starts with eight
    // blocks. Four reduction groups give exactly two blocks per SM at 16.
    let product = |m: usize, i: usize| {
        let step = Step {
            op: Op::MatMul { m, k: 784, n: N },
            src: vec![0, i + 1],
            dst: i + 4,
            len: 2 * m * N,
        };
        matrix::dense(&step, m as u32, 784, N as u32, None).unwrap()
    };
    for (m, processors, entry, blocks) in [
        (65, 16, "matmul_compact_split", 48),
        (96, 16, "matmul_compact_split", 48),
        (97, 16, "matmul_split", 32),
        (128, 16, "matmul_split", 32),
        (65, 15, "matmul_split", 32),
    ] {
        let (ops, scratch) = matrix::split(vec![product(m, 0)], 7, processors);
        assert_eq!(scratch, 4 * 2 * m * N);
        assert_eq!(ops[1].entry, "matmul_finish");
        abi::verify(&[KERNELS, TENSOR], &ops)?;
        assert_eq!(
            (ops[0].entry, ops[0].threads, ops[0].blocks),
            (entry, 128, blocks)
        );
    }
    for (m, blocks) in [(65, 36), (128, 48)] {
        let triple = (0..3).map(|i| product(m, i)).collect();
        let (ops, scratch) = matrix::split(triple, 7, 16);
        assert_eq!(scratch, 0);
        assert_eq!(ops.len(), 1);
        abi::verify(&[KERNELS, TENSOR], &ops)?;
        assert_eq!(ops[0].entry, "matmul_compact_three");
        assert_eq!((ops[0].threads, ops[0].blocks), (128, blocks));
    }
    Ok(())
}

#[test]
fn larger_projection_grids_keep_eight_rows_per_lane() -> Result<()> {
    let graph = projection(M, 320, N, false);
    let (_, counts) = fuse::consumers(&graph);
    let plan = storage::prepare(ImportedPlan(graph))?;
    let ops = fuse::fuse(&counts, schedule::lower(&plan, &[])?.0);
    assert_eq!(ops[0].blocks, 6);
    let (ops, scratch) = matrix::split(ops, plan.slots.len(), 3);
    assert_eq!(scratch, 0);
    assert_eq!((ops[0].entry, ops[0].threads), ("matmul_post", 128));
    Ok(())
}

#[test]
fn wide_post_requires_full_columns_and_occupied_waves() -> Result<()> {
    use schedule::{ERF_GELU, GELU, MUL};

    // With 16 processors the first two waves need 14 and 28 wide tiles.
    for (tiles, k, n, post, wide) in [
        (13, 272, 128u32, GELU, false),
        (14, 272, 128, MUL, false),
        (5, 400, 384, MUL, false),
        (4, 576, 512, MUL, true),
        (10, 400, 384, MUL, true),
        (10, 368, 384, MUL, false),
        (10, 400, 384, MUL | fuse::BIAS_FIRST, false),
        (7, 576, 508, MUL, false),
        (7, 576, 512, MUL, true),
        (9, 576, 512, MUL, false),
        (14, 576, 512, MUL, true),
        (19, 576, 512, MUL, false),
        (14, 272, 128, GELU, true),
        (14, 256, 128, GELU, false),
        (14, 272, 124, GELU, false),
        (27, 528, 128, GELU, false),
        (28, 528, 128, GELU, true),
        (30, 528, 128, ERF_GELU, false),
        (31, 528, 128, ERF_GELU, true),
        (32, 528, 128, ERF_GELU, true),
        (24, 400, 384, GELU, true),
        (48, 400, 384, ERF_GELU, true),
    ] {
        let blocks = tiles * n.div_ceil(64);
        let op = schedule::Launch {
            entry: "matmul_post",
            blocks,
            threads: 128,
            buffers: (0..6).collect(),
            params: vec![tiles * 64 - 3, k, n, post],
            layout: None,
        };
        let (ops, scratch) = matrix::split(vec![op], 6, 16);
        abi::verify(&[KERNELS], &ops)?;
        assert_eq!((ops.len(), scratch), (1, 0));
        let expected = if wide {
            ("matmul_wide_post", blocks / 2, 256)
        } else {
            ("matmul_post", blocks, 128)
        };
        assert_eq!((ops[0].entry, ops[0].blocks, ops[0].threads), expected);
    }
    Ok(())
}

#[test]
fn tall_post_prices_complete_waves_and_preserves_batches() -> Result<()> {
    // 765 rows fit eight taller tiles. A ninth needs an extra wave.
    for (m, k, n, batches, selected) in [
        (765u32, 1040, 1024u32, 1, true),
        (765, 1040, 1024, 2, true),
        (769, 1040, 1024, 1, false),
        (765, 1008, 1024, 1, false),
        (765, 1040, 1028, 1, false),
        (1536, 400, 384, 1, true),
        (1537, 400, 384, 1, false),
        (768, 400, 384, 1, false),
        (768, 400, 384, 2, true),
        (1536, 368, 384, 1, false),
        (3072, 448, 320, 1, false),
        (1536, 400, 388, 1, false),
    ] {
        let blocks = batches * m.div_ceil(64) * n.div_ceil(64);
        let op = schedule::Launch {
            entry: "matmul_post",
            blocks,
            threads: 128,
            buffers: (0..6).collect(),
            params: vec![m, k, n, schedule::MUL],
            layout: None,
        };
        let (ops, scratch) = matrix::split(vec![op], 6, 16);
        abi::verify(&[KERNELS], &ops)?;
        assert_eq!((ops.len(), scratch), (1, 0));
        let expected = if selected {
            (
                "matmul_stripe_post",
                batches * m.div_ceil(96) * n.div_ceil(64),
            )
        } else {
            ("matmul_post", blocks)
        };
        assert_eq!((ops[0].entry, ops[0].blocks), expected);
    }
    Ok(())
}

#[test]
fn split_expansion_requires_idle_blocks_and_bounded_scratch() -> Result<()> {
    use schedule::{ERF_GELU, GELU, MUL};

    // 32 processors give three waves 96 slots. Split below 84 blocks.
    for (m, k, n, post, processors, split) in [
        (191u32, 784u32, 1664u32, GELU, 32, true),
        (191, 784, 1664, ERF_GELU | fuse::BIAS_FIRST, 32, true),
        (191, 784, 1792, GELU, 32, false),
        (191, 784, 1660, GELU, 32, false),
        (191, 848, 1664, GELU, 32, false),
        (191, 784, 1664, MUL, 32, false),
        (127, 784, 1728, GELU, 32, false),
        (290, 784, 1664, GELU, 32, false),
        (141, 4096, 8192, GELU, 160, false),
    ] {
        let blocks = m.div_ceil(64) * n.div_ceil(64);
        let op = schedule::Launch {
            entry: "matmul_post",
            blocks,
            threads: 128,
            buffers: (0..6).collect(),
            params: vec![m, k, n, post],
            layout: None,
        };
        let (ops, scratch) = matrix::split(vec![op], 6, processors);
        abi::verify(&[KERNELS], &ops)?;
        if split {
            assert_eq!(scratch, (m * n * 4) as usize);
            assert_eq!((ops[0].entry, ops[0].blocks), ("matmul_split", blocks * 4));
            assert_eq!(ops[1].entry, "matmul_finish_post");
            assert_eq!(ops[1].params, [m * n, k, n, post]);
        } else {
            assert_eq!((ops.len(), scratch), (1, 0));
        }
    }
    Ok(())
}

#[test]
fn projection_requires_connected_steps_and_disjoint_writes() -> Result<()> {
    for residual in [false, true] {
        let p = projection(M, 320, N, residual);
        for step in &p.steps[..p.steps.len() - 1] {
            let mut retained = p.clone();
            retained.outputs.push(step.dst);
            retained.output_shapes.push(vec![M, N]);
            let (_, counts) = fuse::consumers(&retained);
            let plan = storage::prepare(ImportedPlan(retained))?;
            let ops = fuse::fuse(&counts, schedule::lower(&plan, &[])?.0);
            assert_eq!(ops[0].entry, "matmul_pipeline");
        }
        let (_, counts) = fuse::consumers(&p);
        let plan = storage::prepare(ImportedPlan(p))?;
        let lower = || schedule::lower(&plan, &[]).map(|v| v.0);
        let mut disconnected = lower()?;
        disconnected[1].buffers[0] = plan.input;
        assert_eq!(
            fuse::fuse(&counts, disconnected)[0].entry,
            "matmul_pipeline"
        );
        let fused = fuse::fuse(&counts, lower()?);
        for &alias in &fused[0].buffers[..5] {
            let mut ops = lower()?;
            *ops.last_mut().unwrap().buffers.last_mut().unwrap() = alias;
            assert_eq!(fuse::fuse(&counts, ops)[0].entry, "matmul_pipeline");
        }
    }
    Ok(())
}

fn reversed_projection(m: usize, k: usize, n: usize, residual: bool) -> Plan {
    let mut p = projection(m, k, n, residual);
    let reverse = |step: &mut Step| {
        let Op::Binary { a, b, .. } = &mut step.op else {
            unreachable!()
        };
        std::mem::swap(a, b);
        step.src.swap(0, 1);
    };
    reverse(&mut p.steps[1]);
    if residual {
        reverse(&mut p.steps[3]);
    } else {
        p.steps[2].op = Op::Map(Map::ErfGelu);
    }
    p
}

fn unscaled_projection(m: usize, k: usize, n: usize, bias_first: bool, skip_first: bool) -> Plan {
    let mut p = if bias_first {
        reversed_projection(m, k, n, true)
    } else {
        projection(m, k, n, true)
    };
    p.steps.remove(2);
    p.steps[2].src[usize::from(bias_first)] = 4;
    // Both operands of the final add have identical full-row strides.
    if skip_first != bias_first {
        p.steps[2].src.swap(0, 1);
    }
    p
}

#[test]
fn short_projection_tails_require_large_private_fp32_products() -> Result<()> {
    // With N = 68 the extra row crosses the 512-block threshold.
    let short = projection(16_320, 80, N, false);
    let (_, counts) = fuse::consumers(&short);
    let ops = fuse::fuse(&counts, schedule::lower(&short, &[])?.0);
    assert_eq!(ops[0].entry, "matmul_pipeline");
    for (p, post) in [
        (projection(16_321, 80, N, false), 15),
        (reversed_projection(16_321, 80, N, false), 32 | 17),
        (unscaled_projection(16_321, 80, N, true, true), 32 | 64),
        (projection(16_321, 256, N, true), 2),
    ] {
        let (_, counts) = fuse::consumers(&p);
        let lower = || schedule::lower(&p, &[]).map(|r| r.0);
        let ops = fuse::fuse(&counts, lower()?);
        assert_eq!(ops.len(), 1);
        assert_eq!((ops[0].entry, ops[0].blocks), ("matmul_post", 512));
        assert_eq!(ops[0].params[3], post);
        for i in 0..counts.len() - 1 {
            let mut retained = counts.clone();
            retained[i] += 1;
            assert_eq!(fuse::fuse(&retained, lower()?)[0].entry, "matmul_pipeline");
        }
    }
    Ok(())
}

#[test]
fn projection_preserves_shared_bias_outputs_and_never_skips_a_visible_scale() -> Result<()> {
    for scale in [false, true] {
        let p = bias_tail(16_321, 32, N, scale, true);
        let (_, mut counts) = fuse::consumers(&p);
        counts[1] += 2;
        let ops = fuse::fuse(&counts, schedule::lower(&p, &[])?.0);
        if scale {
            assert_eq!(ops[0].entry, "matmul_pipeline");
        } else {
            assert_eq!(ops.len(), 1);
            assert_eq!(ops[0].entry, "matmul_post");
            assert_eq!(ops[0].params[3], 128 | 32);
            assert_eq!(ops[0].buffers.last(), Some(&p.outputs[0]));
        }
    }
    Ok(())
}

#[test]
fn projection_tails_require_private_steps_and_disjoint_writes() -> Result<()> {
    for (p, post) in [
        (reversed_projection(M, 320, N, false), 32 | 17),
        (reversed_projection(M, 320, N, true), 32 | 64 | 2),
        (unscaled_projection(M, 320, N, false, false), 0),
        (unscaled_projection(M, 320, N, true, false), 32),
        (unscaled_projection(M, 320, N, false, true), 64),
        (unscaled_projection(M, 320, N, true, true), 32 | 64),
    ] {
        let (_, counts) = fuse::consumers(&p);
        let lower = || schedule::lower(&p, &[]).map(|v| v.0);
        let ops = fuse::fuse(&counts, lower()?);
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].entry, "matmul_post");
        assert_eq!(ops[0].params[3], post);
        if post & 31 == 0 {
            assert_eq!(ops[0].buffers, [0, 1, 2, 2, 7, 8]);
            // A broadcast add cannot feed a full-size residual load.
            let mut rows = lower()?;
            rows[2].params[if post & 64 == 0 { 3 } else { 2 }] = N as u32;
            assert_eq!(fuse::fuse(&counts, rows)[0].entry, "matmul_pipeline");
        }
        for i in 0..counts.len() - 1 {
            let mut retained = counts.clone();
            retained[i] += 1;
            assert_eq!(fuse::fuse(&retained, lower()?)[0].entry, "matmul_pipeline");
        }
        for &alias in &ops[0].buffers[..5] {
            let mut ops = lower()?;
            *ops.last_mut().unwrap().buffers.last_mut().unwrap() = alias;
            assert_eq!(fuse::fuse(&counts, ops)[0].entry, "matmul_pipeline");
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
    use super::sys::CUdevice_attribute;

    // Fill exactly one and two waves of wide tiles on the current GPU.
    let count = CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
    let sm = super::load()?.device.ctx.attribute(count)? as usize;
    for (m, k, n) in [
        (M, 320, N),
        (M, 784, N),
        (16_321, 80, N), // 512 tiles, partial final row and column tiles.
        (sm * 64 - 3, 272, 128),
        (sm * 64, 528, 256),
        (sm.div_ceil(4) * 64 - 3, 528, 512),
        (765, 1040, 1024),
        (232, 816, 3072),
    ] {
        let x: Vec<_> = (0..m * k).map(|i| (i % 37) as f32 / 31. - 0.5).collect();
        for p in [
            projection(m, k, n, false),
            projection(m, k, n, true),
            reversed_projection(m, k, n, false),
            reversed_projection(m, k, n, true),
            unscaled_projection(m, k, n, false, false),
            unscaled_projection(m, k, n, true, false),
            unscaled_projection(m, k, n, false, true),
            unscaled_projection(m, k, n, true, true),
        ] {
            let (mut expected, mut actual) = (outputs(&p)?, outputs(&p)?);
            Cuda.compile(&p)?.run(&x, &mut expected)?;
            Cuda.compile_imported(ImportedPlan(p))?
                .run(&x, &mut actual)?;
            assert_eq!(actual[0].as_slice().len(), expected[0].as_slice().len());
            for (a, b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
            assert_eq!(actual[1].as_slice(), x);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn small_grid_projections_replay_against_cpu() -> Result<()> {
    // Check partial and full row tiles with and without split reductions.
    for (m, k, residual, entry) in [
        (133, 272, false, "matmul_compact_post"),
        (128, 400, true, "matmul_compact_post"),
        (65, 784, true, "matmul_compact_split"),
        (128, 784, false, "matmul_split"),
    ] {
        let mut p = projection(m, k, N, residual);
        // Keep the fused result and input live across three independent
        // products. Distinct weights expose swapped or overlapping outputs.
        for seed in [13, 17, 19] {
            let weight = p.slots.len();
            p.slots.extend([constant(k * N, seed), empty(m * N)]);
            p.steps.push(Step {
                op: Op::MatMul { m, k, n: N },
                src: vec![p.input, weight],
                dst: weight + 1,
                len: m * N,
            });
            p.outputs.push(weight + 1);
            p.output_shapes.push(vec![m, N]);
        }
        let (_, counts) = fuse::consumers(&p);
        let plan = storage::prepare(ImportedPlan(p.clone()))?;
        let ops = fuse::fuse(&counts, schedule::lower(&plan, &[])?.0);
        let (ops, _) = matrix::split(ops, plan.slots.len(), 32);
        assert_eq!(ops.len(), if k == 784 { 3 } else { 2 });
        assert_eq!(ops[0].entry, entry);
        assert_eq!(ops.last().unwrap().entry, "matmul_compact_three");
        let (mut reference, mut actual) = (outputs(&p)?, outputs(&p)?);
        let mut cpu = Cpu { threads: 1 }.compile(&p)?;
        let mut cuda = Cuda.compile_imported(ImportedPlan(p))?;
        for seed in [7, 29] {
            let x: Vec<_> = (0..m * k)
                .map(|i| ((i * 11 + seed) % 67) as f32 / 64. - 0.5)
                .collect();
            cpu.run(&x, &mut reference)?;
            cuda.run(&x, &mut actual)?;
            assert_eq!(actual[1].as_slice(), x);
            for (out, (a, b)) in actual.iter().zip(&reference).enumerate() {
                for (i, (&v, &r)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
                    assert!(
                        (v - r).abs() <= 2e-5 * (1. + r.abs()),
                        "m={m}, k={k}, seed={seed}, output {out}[{i}] CUDA {v}, CPU {r}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn split_products_share_the_largest_workspace_within_both_limits() {
    const PROCESSORS: u32 = 64;
    const MAX_BLOCKS: usize = 96;
    const MAX_MIB: usize = 24;
    const SCRATCH: usize = 6;
    // Each group of 256 terms writes one MiB for a 1024 by 256 result.
    let product = |m: usize, k: usize, n: usize, base: usize| {
        let step = Step {
            op: Op::MatMul { m, k, n },
            src: vec![base, base + 1],
            dst: base + 2,
            len: m * n,
        };
        matrix::dense(&step, m as u32, k as u32, n as u32, None).unwrap()
    };
    let memory = |extra: usize| product(1024, MAX_MIB * 256 + extra, 256, 0);
    // One column tile makes one extra row sufficient to add a block.
    let grid = |extra: usize| product(MAX_BLOCKS * 64 + extra, 768, 64, 3);
    let (ops, words) = matrix::split(vec![memory(0), grid(0)], SCRATCH, PROCESSORS);
    assert_eq!(words * size_of::<f32>(), MAX_MIB * 1024 * 1024);
    assert_eq!(ops.len(), 4);
    for [split, finish] in ops.as_chunks::<2>().0 {
        assert_eq!(
            (split.entry, finish.entry),
            ("matmul_split", "matmul_finish")
        );
        assert_eq!(split.buffers[2], SCRATCH);
        assert_eq!(finish.buffers[0], SCRATCH);
    }
    for op in [memory(16), grid(1)] {
        let (ops, words) = matrix::split(vec![op], SCRATCH, PROCESSORS);
        assert_eq!((ops.len(), words), (1, 0));
        assert_eq!(ops[0].entry, "matmul_pipeline");
    }
}

fn packed_tail(rows: usize, residual: bool, reverse: bool) -> Plan {
    let mut p = if residual {
        unscaled_projection(rows, 384, 256, reverse, reverse)
    } else if reverse {
        reversed_projection(rows, 384, 256, false)
    } else {
        projection(rows, 384, 256, false)
    };
    // These constants round-trip through BF16 without any discarded bits.
    for (i, v) in p.slots[1].initial.as_mut().unwrap().iter_mut().enumerate() {
        *v = ((i * 43 % 251) as f32 - 125.) / 256.;
    }
    p
}

#[test]
fn packed_tails_keep_scans_and_require_private_products() -> Result<()> {
    for (m, skip, reverse, post) in [
        (37, false, false, 15),
        (37, true, true, 32 | 64),
        (384, false, true, 32 | 17),
        (384, true, false, 0),
    ] {
        let mut p = packed_tail(m, skip, reverse);
        let (uses, counts) = fuse::consumers(&p);
        let mut launches = schedule::lower(&p, &[])?.0;
        matrix::pack(&uses, &mut p, &mut launches);
        let fused = fuse::fuse(&counts, launches);
        assert_eq!(fused.len(), 1);
        let (ops, words) = matrix::split(fused, p.slots.len(), 32);
        abi::verify(&[KERNELS, TENSOR], &ops)?;
        let op = ops.last().unwrap();
        assert_eq!(op.entry, "matmul_panels_post");
        assert!(op.tensor());
        let scan = u32::from(m == 384);
        assert_eq!(op.params, [m as u32, 384, 256, scan, post]);
        assert_eq!(words, if m == 384 { m / 16 } else { 0 });
        if scan != 0 {
            assert_eq!(ops[0].entry, "panel_changes");
            assert_eq!(op.buffers[2], p.slots.len());
        }
        let lower = || -> Result<Vec<schedule::Launch>> {
            let mut p = packed_tail(m, skip, reverse);
            let mut ops = schedule::lower(&p, &[])?.0;
            matrix::pack(&uses, &mut p, &mut ops);
            Ok(ops)
        };
        for i in 0..2 {
            let mut retained = counts.clone();
            retained[i] += 1;
            assert_eq!(fuse::fuse(&retained, lower()?)[0].entry, "matmul_panels");
        }
        for &alias in &[0, 1, 2, 7][..if skip { 4 } else { 3 }] {
            let mut launches = lower()?;
            *launches.last_mut().unwrap().buffers.last_mut().unwrap() = alias;
            assert_eq!(fuse::fuse(&counts, launches)[0].entry, "matmul_panels");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device with compute capability 8.0+"]
fn packed_tails_match_unfused_panels_for_partial_and_repeated_rows() -> Result<()> {
    if super::load()?.device.ctx.compute_capability()? < (8, 0) {
        return Ok(());
    }
    for (m, skip, reverse) in [
        (37, false, false),
        (37, true, true),
        (384, false, true),
        (384, true, false),
        (4093, false, true),
        (4093, true, true),
    ] {
        let p = packed_tail(m, skip, reverse);
        let mut actual = outputs(&p)?;
        let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
        // A retained matrix output prevents fusion without disabling packing.
        // For large grids, padding to full rows enables the comparison
        // scan and keeps the reference on the original 32-column path.
        let rows = m.next_multiple_of(16);
        let mut reference = packed_tail(rows, skip, reverse);
        reference.outputs.push(3);
        reference.output_shapes.push(vec![rows, 256]);
        let mut expected = outputs(&reference)?;
        let mut plain = Cuda.compile_imported(ImportedPlan(reference))?;
        for width in [m, 1, 7] {
            let x: Vec<_> = (0..rows * 384)
                .map(|i| ((i / 384 / width + i % 384) % 37) as f32 / 31. - 0.5)
                .collect();
            plain.run(&x, &mut expected)?;
            fused.run(&x[..m * 384], &mut actual)?;
            for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
    Ok(())
}

fn bias_tail(m: usize, k: usize, n: usize, scale: bool, reverse: bool) -> Plan {
    let mut p = if reverse {
        reversed_projection(m, k, n, false)
    } else {
        projection(m, k, n, false)
    };
    p.steps.pop();
    p.slots.pop();
    p.outputs[0] = 4;
    if scale {
        p.slots.extend([constant(1, 5), empty(m * n)]);
        p.steps.push(Step {
            op: Op::Binary {
                kind: Binary::Mul,
                shape: vec![m, n],
                a: vec![n, 1],
                b: vec![0, 0],
            },
            src: vec![4, 5],
            dst: 6,
            len: m * n,
        });
        p.outputs[0] = 6;
    }
    p
}

#[test]
fn bias_tails_require_single_consumers_and_an_exact_scalar() -> Result<()> {
    for (scale, reverse, post) in [(false, true, 160), (true, false, 130), (true, true, 162)] {
        let p = bias_tail(M, 320, N, scale, reverse);
        let lower = || schedule::lower(&p, &[]).map(|r| r.0);
        let (_, uses) = fuse::consumers(&p);
        let ops = fuse::fuse(&uses, lower()?);
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].entry, "matmul_post");
        assert_eq!(ops[0].params[3], post);
        let mut retained = uses.clone();
        retained[0] += 1;
        assert_eq!(fuse::fuse(&retained, lower()?)[0].entry, "matmul_pipeline");
        for alias in 0..=2 {
            let mut collision = lower()?;
            *collision.last_mut().unwrap().buffers.last_mut().unwrap() = alias;
            assert_eq!(fuse::fuse(&uses, collision)[0].entry, "matmul_pipeline");
        }
        if scale {
            let mut row = lower()?;
            row[2].params[3] = N as u32;
            assert_eq!(fuse::fuse(&uses, row)[0].entry, "matmul_pipeline");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn bias_tails_match_ordinary_products_across_group_boundaries() -> Result<()> {
    for (m, k, n) in [(M, 320, N), (M, 784, N), (1041, 384, 512), (8191, 256, 256)] {
        let x: Vec<_> = (0..m * k).map(|i| (i % 37) as f32 / 31. - 0.5).collect();
        for (scale, reverse) in [(false, true), (true, false), (true, true)] {
            let p = bias_tail(m, k, n, scale, reverse);
            let mut expected = outputs(&p)?;
            let mut actual = outputs(&p)?;
            Cuda.compile(&p)?.run(&x, &mut expected)?;
            Cuda.compile_imported(ImportedPlan(p))?
                .run(&x, &mut actual)?;
            assert_eq!(actual[0].as_slice().len(), expected[0].as_slice().len());
            for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
    Ok(())
}

fn three_with_bias(left: bool, m: usize, n: usize) -> Plan {
    let k = 784;
    let len = m * n;
    let mul = |w, dst| Step {
        op: Op::MatMul { m, k, n },
        src: vec![0, w],
        dst,
        len,
    };
    let add = |value, bias, dst| {
        let (mut x, mut y) = ((value, n), (bias, 0));
        if left {
            std::mem::swap(&mut x, &mut y);
        }
        Step {
            op: Op::Binary {
                kind: Binary::Add,
                shape: vec![m, n],
                a: vec![x.1, 1],
                b: vec![y.1, 1],
            },
            src: vec![x.0, y.0],
            dst,
            len,
        }
    };
    let mut slots = vec![
        empty(m * k),
        constant(k * n, 3),
        constant(k * n, 5),
        constant(k * n, 7),
        constant(n, 13),
        constant(n, 17),
    ];
    slots.extend((0..5).map(|_| empty(len)));
    Plan {
        slots,
        input: 0,
        input_shape: vec![m, k],
        outputs: vec![8, 9, 10],
        output_shapes: vec![vec![m, n]; 3],
        steps: vec![mul(1, 6), add(6, 4, 8), mul(2, 9), mul(3, 7), add(7, 5, 10)],
    }
}

#[test]
fn grouped_bias_preserves_operand_order_and_requires_independent_outputs() -> Result<()> {
    for left in [false, true] {
        let p = three_with_bias(left, 149, 788);
        let (_, counts) = fuse::consumers(&p);
        let plan = storage::prepare(ImportedPlan(p))?;
        let launches = || -> Result<_> { Ok(fuse::fuse(&counts, schedule::lower(&plan, &[])?.0)) };
        let (ops, space) = matrix::split(launches()?, plan.slots.len(), 84);
        abi::verify(&[KERNELS], &ops)?;
        assert_eq!((ops.len(), space), (1, 0));
        assert_eq!(ops[0].entry, "matmul_three_bias");
        assert_eq!(ops[0].params, [149, 784, 788, if left { 160 } else { 128 }]);
        assert_eq!(ops[0].blocks, 3 * 3 * 13);
        assert_eq!(ops[0].buffers, [0, 1, 2, 3, 4, 5, 8, 9, 10]);
        // All widths use 13 column tiles. The taller grid has 78 blocks per batch.
        for (batch, n, processors, tall) in [
            (1, 832, 13, true),
            (1, 832, 12, false),
            (1, 832, 14, false),
            (2, 832, 26, true),
            (2, 828, 13, false),
        ] {
            let mut raw = launches()?;
            for op in &mut raw {
                op.params[2] = n;
                op.blocks *= batch;
            }
            let (ops, space) = matrix::split(raw, plan.slots.len(), processors);
            abi::verify(&[KERNELS], &ops)?;
            assert_eq!((ops.len(), space), (1, 0));
            let (entry, tiles) = if tall {
                ("matmul_three_bias_tall", 78)
            } else {
                ("matmul_three_bias", 117)
            };
            assert_eq!((ops[0].entry, ops[0].blocks), (entry, tiles * batch));
        }
        for case in 0..5 {
            let mut raw = launches()?;
            match case {
                0 => raw[2].buffers[2] = 8,
                1 => raw[1].buffers[1] = 8,
                2 => raw[2].buffers[5] = 9,
                3 => raw[2].params[3] ^= 32,
                _ => {
                    raw[0].params[3] = schedule::GELU;
                    raw[2].params[3] = schedule::GELU;
                }
            }
            let (ops, _) = matrix::split(raw, plan.slots.len(), 84);
            assert!(ops.iter().all(|op| op.entry != "matmul_three_bias"));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn grouped_bias_matches_separate_projections_bit_for_bit() -> Result<()> {
    for (m, n, left) in [
        (149, 788, false),
        (149, 788, true),
        (1681, 960, false),
        (1681, 960, true),
    ] {
        let p = three_with_bias(left, m, n);
        let mut together = Cuda.compile_imported(ImportedPlan(p.clone()))?;
        let mut separate = Cuda.compile(&p)?;
        let mut x = constant(p.slots[0].size, 19).initial.unwrap();
        let (mut a, mut b) = (outputs(&p)?, outputs(&p)?);
        for _ in 0..2 {
            together.run(&x, &mut a)?;
            separate.run(&x, &mut b)?;
            for (l, r) in a.iter().zip(&b) {
                for (&v, &w) in l.as_slice().iter().zip(r.as_slice()) {
                    assert!(w.is_finite());
                    assert_eq!(v.to_bits(), w.to_bits());
                }
            }
            x.reverse();
        }
    }
    Ok(())
}

fn cubic_gate(len: usize, coefficients: [f32; 4]) -> Plan {
    let mut slots = vec![empty(len)];
    slots.extend(coefficients.map(|value| Slot {
        size: 1,
        initial: Some(vec![value]),
    }));
    slots.extend((0..9).map(|_| empty(len)));
    let binary = |kind, lhs, rhs, dst| Step {
        op: Op::Binary {
            kind,
            shape: vec![len],
            a: vec![usize::from(lhs == 0)],
            b: vec![1],
        },
        src: vec![lhs, rhs],
        dst,
        len,
    };
    Plan {
        slots,
        input: 0,
        input_shape: vec![len],
        outputs: vec![13],
        output_shapes: vec![vec![len]],
        steps: vec![
            binary(Binary::Mul, 1, 0, 5),
            binary(Binary::Mul, 0, 5, 6),
            binary(Binary::Mul, 0, 6, 7),
            binary(Binary::Add, 0, 7, 8),
            binary(Binary::Mul, 2, 8, 9),
            Step {
                op: Op::Map(Map::Tanh),
                src: vec![9],
                dst: 10,
                len,
            },
            binary(Binary::Add, 3, 10, 11),
            binary(Binary::Mul, 4, 11, 12),
            binary(Binary::Mul, 0, 12, 13),
        ],
    }
}

#[test]
fn cubic_tanh_requires_private_edges_and_scalar_coefficients() -> Result<()> {
    let p = cubic_gate(521, [0.125, -0.75, 0.9, 0.25]);
    let (_, counts) = fuse::consumers(&p);
    let lower = || schedule::lower(&p, &[]).map(|(ops, _)| ops);
    let ops = fuse::fuse(&counts, lower()?);
    abi::verify(&[KERNELS], &ops)?;
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].entry, "cubic_tanh");
    assert_eq!(ops[0].buffers, [0, 1, 2, 3, 4, 13]);
    assert_eq!(ops[0].params, [521]);
    assert_eq!((ops[0].blocks, ops[0].threads), (3, 256));
    for i in 0..8 {
        let mut shared = counts.clone();
        shared[i] += 1;
        assert_ne!(fuse::fuse(&shared, lower()?)[0].entry, "cubic_tanh");
    }
    let mut period = lower()?;
    period[4].params[2] = 521;
    assert_ne!(fuse::fuse(&counts, period)[0].entry, "cubic_tanh");
    for (op, input, slot) in [(2, 1, 5), (5, 0, 8), (6, 0, 7), (8, 0, 6), (8, 2, 4)] {
        let mut alias = lower()?;
        alias[op].buffers[input] = slot;
        assert_ne!(fuse::fuse(&counts, alias)[0].entry, "cubic_tanh");
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn cubic_tanh_matches_separate_cuda_operations_bitwise() -> Result<()> {
    for (len, coefficients) in [
        (521, [0.125, -0.75, 0.9, -0.25]),
        (2048, [0.044715, 0.797_884_6, 1., 0.5]),
    ] {
        let p = cubic_gate(len, coefficients);
        let mut actual = outputs(&p)?;
        let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
        // A public intermediate keeps the original chain intact.
        let mut p = cubic_gate(len, coefficients);
        p.outputs.push(5);
        p.output_shapes.push(vec![len]);
        let mut expected = outputs(&p)?;
        let mut plain = Cuda.compile_imported(ImportedPlan(p))?;
        for scale in [0.001, 0.75, 97.] {
            let mut x: Vec<_> = (0..len)
                .map(|i| (i as f32 / len as f32 - 0.5) * scale)
                .collect();
            x[..5].copy_from_slice(&[-0., 0., f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
            plain.run(&x, &mut expected)?;
            fused.run(&x, &mut actual)?;
            for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!(a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits());
            }
        }
    }
    Ok(())
}

fn gate_rows(m: usize, n: usize) -> Plan {
    let len = m * n;
    let binary = |kind, x, y, dst, stride| Step {
        op: Op::Binary {
            kind,
            shape: vec![m, n],
            a: vec![n, 1],
            b: vec![stride, 1],
        },
        src: vec![x, y],
        dst,
        len,
    };
    let mut bias = constant(n, 5);
    bias.initial.as_mut().unwrap()[..2].copy_from_slice(&[-0., 0.]);
    let mut slots = vec![empty(len), bias, constant(len, 7), constant(n, 13)];
    slots.extend((0..5).map(|_| empty(len)));
    Plan {
        slots,
        input: 0,
        input_shape: vec![m, n],
        outputs: vec![8],
        output_shapes: vec![vec![m, n]],
        steps: vec![
            binary(Binary::Add, 0, 1, 4, 0),
            binary(Binary::Add, 2, 3, 5, 0),
            Step {
                op: Op::Unary(crate::backend::Activation::Sigmoid),
                src: vec![4],
                dst: 6,
                len,
            },
            binary(Binary::Mul, 4, 6, 7, n),
            binary(Binary::Mul, 7, 5, 8, n),
        ],
    }
}

#[test]
fn biased_gate_requires_private_sums_and_matching_rows() -> Result<()> {
    let p = gate_rows(29, 19);
    let (_, counts) = fuse::consumers(&p);
    let lower = || schedule::lower(&p, &[]).map(|(ops, _)| ops);
    let ops = fuse::fuse(&counts, lower()?);
    abi::verify(&[KERNELS], &ops)?;
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].entry, "biased_gate");
    assert_eq!(ops[0].buffers, [0, 1, 2, 3, 8]);
    assert_eq!(ops[0].params, [551, 19]);
    assert_eq!((ops[0].blocks, ops[0].threads), (3, 256));
    for i in 0..4 {
        let mut shared = counts.clone();
        shared[i] += 1;
        assert_ne!(fuse::fuse(&shared, lower()?)[0].entry, "biased_gate");
    }
    for (op, input, slot) in [(1, 0, 4), (2, 0, 5), (3, 1, 5), (4, 1, 4), (4, 2, 3)] {
        let mut aliases = lower()?;
        aliases[op].buffers[input] = slot;
        assert_ne!(fuse::fuse(&counts, aliases)[0].entry, "biased_gate");
    }
    let mut different = lower()?;
    different[1].params[3] = 1;
    assert_ne!(fuse::fuse(&counts, different)[0].entry, "biased_gate");
    let mut activation = lower()?;
    activation[2].params[1] = 1;
    assert_ne!(fuse::fuse(&counts, activation)[0].entry, "biased_gate");
    for (m, n, entry, lanes) in [
        (11, 256, "biased_gate", 256),
        (1025, 257, "biased_gate", 256),
        (523, 516, "biased_gate4", 1024),
    ] {
        let p = gate_rows(m, n);
        let (_, counts) = fuse::consumers(&p);
        let ops = fuse::fuse(&counts, schedule::lower(&p, &[])?.0);
        abi::verify(&[KERNELS], &ops)?;
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].entry, entry);
        assert_eq!(ops[0].blocks, ((m * n) as u32).div_ceil(lanes));
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn biased_gate_matches_separate_cuda_operations_bitwise() -> Result<()> {
    for (m, n) in [(29, 19), (11, 256), (523, 516)] {
        let p = gate_rows(m, n);
        let mut actual = outputs(&p)?;
        let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
        let mut p = gate_rows(m, n);
        p.outputs.push(4);
        p.output_shapes.push(vec![m, n]);
        let mut expected = outputs(&p)?;
        let mut separate = Cuda.compile_imported(ImportedPlan(p))?;
        for scale in [0.07, 3., 197.] {
            let mut x: Vec<_> = (0..m * n)
                .map(|i| (i as f32 / (m * n) as f32 - 0.5) * scale)
                .collect();
            x[..5].copy_from_slice(&[-0., 0., f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
            separate.run(&x, &mut expected)?;
            fused.run(&x, &mut actual)?;
            for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!(a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn split_only_private_short_rows_of_long_contractions() -> Result<()> {
    use schedule::MUL;

    // 32 SMs, 8 column tiles. Eight 96-row tiles fill two waves.
    // The last 33 rows use nine ordered 256-wide groups.
    let select = |m: u32, k: u32, n: u32, batches: u32, kind, dst| {
        let op = schedule::Launch {
            entry: "matmul_post",
            blocks: batches * m.div_ceil(64) * n.div_ceil(64),
            threads: 128,
            buffers: vec![0, 1, 2, 3, 4, dst],
            params: vec![m, k, n, kind],
            layout: None,
        };
        matrix::split(vec![op], 6, 32)
    };
    for kind in [MUL, MUL | fuse::BIAS_FIRST | fuse::SKIP_FIRST] {
        let (ops, scratch) = select(801, 2064, 512, 1, kind, 5);
        abi::verify(&[KERNELS], &ops)?;
        assert_eq!(scratch, 33 * 512 * 9);
        assert_eq!(ops.len(), 3);
        assert_eq!(ops[0].entry, "matmul_split");
        assert_eq!(ops[0].params, [33, 2064, 512, 33 * 512]);
        assert_eq!(ops[1].entry, "matmul_finish_post");
        assert_eq!(ops[1].buffers, [6, 2, 3, 4, 5]);
        assert_eq!(ops[1].params, [33 * 512, 2064, 512, kind]);
        assert_eq!(ops[2].entry, "matmul_stripe_tail");
        assert_eq!(ops[2].blocks, 64);
        assert_eq!(ops[2].params, [768, 2064, 512, kind, 33]);
        assert_eq!(ops[2].buffers, [0, 1, 2, 3, 4, 5]);
    }
    // Nine column tiles leave room for seven full stripes in two waves.
    let (ops, scratch) = select(701, 2080, 576, 1, MUL, 5);
    assert_eq!(ops[0].params, [29, 2080, 576, 29 * 576]);
    assert_eq!(ops[2].blocks, 63);
    assert_eq!(ops[2].params, [672, 2080, 576, MUL, 29]);
    assert_eq!(scratch, 29 * 576 * 9);

    // A one-row prefix still uses the compact split tile.
    let (ops, scratch) = select(769, 2048, 512, 1, MUL, 5);
    abi::verify(&[KERNELS], &ops)?;
    assert_eq!(scratch, 512 * 8);
    assert_eq!(ops[0].entry, "matmul_compact_split");
    assert_eq!(ops[0].blocks, 64);
    assert_eq!(ops[0].params, [1, 2048, 512, 512]);
    assert_eq!(ops[1].entry, "matmul_finish_post");
    assert_eq!(ops[2].params, [768, 2048, 512, MUL, 1]);
    for (m, k, n, batches, post, dst) in [
        (768, 2064, 512, 1, MUL, 5),
        (801, 2032, 512, 1, MUL, 5),
        (801, 2064, 516, 1, MUL, 5),
        (801, 2064, 512, 2, MUL, 5),
        (801, 2064, 512, 1, MUL | fuse::NO_SKIP, 5),
        (801, 2064, 512, 1, MUL, 0),
        (1023, 2064, 512, 1, MUL, 5),
        (959, 32_768, 512, 1, MUL, 5),
    ] {
        let (ops, scratch) = select(m, k, n, batches, post, dst);
        assert_eq!((ops.len(), scratch), (1, 0));
        assert_eq!(ops[0].params[0], m);
        // The last two grids now fit two full or nearly full wide waves.
        let wide = matches!(m, 1023 | 959);
        assert_eq!(ops[0].entry == "matmul_wide_post", wide);
        let width = if wide { 128 } else { 64 };
        assert_eq!(ops[0].blocks, batches * m.div_ceil(64) * n.div_ceil(width));
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn shifted_stripe_matches_unfused_bias_scale_and_skip() -> Result<()> {
    use crate::backend::Executable;

    // Force the offset independently of the test GPU's processor count.
    // Shift both input and residual, including a one-row compact prefix.
    for (m, k, n, start) in [
        (801, 2080, 512, 33),
        (769, 2048, 512, 1),
        (701, 2080, 576, 29),
    ] {
        let p = reversed_projection(m, k, n, true);
        let (mut expected, mut actual) = (outputs(&p)?, outputs(&p)?);
        let mut plain = Cuda.compile(&p)?;
        let (_, counts) = fuse::consumers(&p);
        let (ops, words) = schedule::lower(&p, &[])?;
        let (ops, scratch) = matrix::split(fuse::fuse(&counts, ops), p.slots.len(), 32);
        assert_eq!(ops.len(), 3);
        assert_eq!(ops[2].entry, "matmul_stripe_tail");
        assert_eq!(ops[2].params[4], start);
        let bound = super::load()?;
        let mut fused = super::Program::upload(&p, bound.device, ops, words, scratch)?;
        let mut x: Vec<_> = (0..m * k).map(|i| (i % 997) as f32 / 1024. - 0.5).collect();
        for _ in 0..2 {
            plain.run(&x, &mut expected)?;
            fused.run(&x, &mut actual)?;
            for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
            x.reverse();
        }
    }
    Ok(())
}

fn indexed_gate(count: usize) -> Plan {
    let len = count * 7;
    let mut p = cubic_gate(len, [0.125, -0.75, 0.9, 0.25]);
    p.input = 14;
    p.input_shape = vec![count];
    p.slots.extend([
        empty(count),
        empty(count),
        constant(35, 3),
        empty(len),
        constant(7, 5),
    ]);
    p.steps.splice(
        0..0,
        [
            Step {
                op: Op::Map(Map::ClassIndex(5)),
                src: vec![14],
                dst: 15,
                len: count,
            },
            Step {
                op: Op::Remap { inner: 7 },
                src: vec![16, 15],
                dst: 17,
                len,
            },
            Step {
                op: Op::Binary {
                    kind: Binary::Add,
                    shape: vec![count, 7],
                    a: vec![7, 1],
                    b: vec![0, 1],
                },
                src: vec![17, 18],
                dst: 0,
                len,
            },
        ],
    );
    p
}

#[test]
fn class_table_requires_private_rows_and_a_matching_sentinel() -> Result<()> {
    let lower = |mut p: Plan| -> Result<_> {
        let (uses, counts) = fuse::consumers(&p);
        let mut ops = fuse::fuse(&counts, schedule::lower(&p, &[])?.0);
        fuse::class_tables(&mut p, &uses, &mut ops);
        abi::verify(&[KERNELS], &ops)?;
        Ok((p, ops))
    };
    let (p, ops) = lower(indexed_gate(103))?;
    assert_eq!(ops.len(), 4);
    assert_eq!(ops[1].params, [42, 0, 42, 7]);
    assert_eq!(ops[2].buffers, [0, 1, 2, 3, 4, 17]);
    assert_eq!(ops[3].buffers, [17, 15, 13]);
    assert_eq!(ops[3].params, [721, 6, 7, 103, 0]);
    assert_eq!(&p.slots[16].initial.as_ref().unwrap()[35..], &[0.; 7]);
    for id in [0, 16, 17] {
        let mut p = indexed_gate(103);
        p.outputs.push(id);
        p.output_shapes.push(vec![p.slots[id].size]);
        assert_eq!(lower(p)?.1[1].entry, "gather");
    }
    let mut p = indexed_gate(103);
    p.steps[0].op = Op::Map(Map::ClassIndex(6));
    assert_eq!(lower(p)?.1[1].entry, "gather");
    assert_eq!(lower(indexed_gate(79))?.1[1].entry, "gather");
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn class_table_preserves_padding_before_bias() -> Result<()> {
    let mut p = indexed_gate(103);
    let mut actual = outputs(&p)?;
    let mut fast = Cuda.compile_imported(ImportedPlan(p.clone()))?;
    p.outputs.push(17); // Retain the raw Remap result to prevent moving the gate.
    p.output_shapes.push(vec![721]);
    let mut expected = outputs(&p)?;
    let mut plain = Cuda.compile_imported(ImportedPlan(p))?;
    let labels = [-1., -8., 0., 1., 4., 5., 0.5, f32::NAN, f32::INFINITY];
    let mut x: Vec<_> = labels.into_iter().cycle().take(103).collect();
    for _ in 0..2 {
        plain.run(&x, &mut expected)?;
        fast.run(&x, &mut actual)?;
        assert_ne!(expected[0].as_slice()[0], 0.);
        for (&a, &b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        x.reverse();
    }
    Ok(())
}
