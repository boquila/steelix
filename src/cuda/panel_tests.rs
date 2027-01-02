use super::{Cuda, matrix, schedule, storage};
use crate::{
    Result, Tensor,
    backend::{Backend, ImportedPlan, Op, Plan, Slot, Step},
    cpu::Cpu,
};

const M: usize = 37;
const K: usize = 256;
const N: usize = 128;

fn product(m: usize, k: usize, n: usize) -> Plan {
    let weights = (0..k * n)
        .map(|i| ((i * 43 % 251) as f32 - 125.) / 256.)
        .collect();
    let empty = |size| Slot {
        size,
        initial: None,
    };
    Plan {
        slots: vec![
            empty(m * k),
            Slot {
                size: k * n,
                initial: Some(weights),
            },
            empty(m * n),
        ],
        input: 0,
        input_shape: vec![m, k],
        outputs: vec![2],
        output_shapes: vec![vec![m, n]],
        steps: vec![Step {
            op: Op::MatMul { m, k, n },
            src: vec![0, 1],
            dst: 2,
            len: m * n,
        }],
    }
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn resize_shares_compatible_panels_and_repacks_changed_layouts() -> Result<()> {
    // Both intermediate grids keep the original FP32 matrix on device.
    super::batch::check_shared([1024, 1025, 1, 4, 17, 18, 1024].map(|m| product(m, 1024, 1024)))
}

#[test]
fn packed_linear_respects_shape_lifetime_and_precision() -> Result<()> {
    for (m, k, n) in [(1, 128, 32), (3, 384, 96), (8, 256, 64)] {
        let mut plan = product(m, k, n);
        let (mut launches, _) = schedule::lower(&plan, &[])?;
        matrix::pack_linear(&plan.uses(), &mut plan, &mut launches);
        let op = &launches[0];
        assert_eq!(op.entry, "linear_packed");
        assert_eq!(op.params, [m as u32, k as u32, n as u32, matrix::NO_BIAS]);
        assert_eq!(op.blocks as usize, m * n / 8);
        assert_eq!(op.threads, 128);
        assert!(!op.tensor());
        assert_eq!(plan.slots[1].size, k * n / 2);
        super::abi::verify(&[super::KERNELS], &launches)?;
    }
    for (k, n, retained, inexact, batch, kind) in [
        (129, 32, false, false, 1, 5),
        (128, 33, false, false, 1, 5),
        (128, 32, true, false, 1, 5),
        (128, 32, false, true, 1, 5),
        (128, 32, false, false, 2, 5),
        (128, 32, false, false, 1, 0),
        (128, 32, false, false, 1, 6),
    ] {
        let mut plan = product(2, k, n);
        if retained {
            plan.outputs.push(1);
            plan.output_shapes.push(vec![k, n]);
        }
        if inexact {
            plan.slots[1].initial.as_mut().unwrap()[k * n - 1] = 1. + f32::EPSILON;
        }
        let (mut launches, _) = schedule::lower(&plan, &[])?;
        launches[0].blocks *= batch;
        launches[0].params[3] = kind;
        let before = plan.slots[1].initial.clone();
        matrix::pack_linear(&plan.uses(), &mut plan, &mut launches);
        assert_eq!(launches[0].entry, "linear");
        assert_eq!(plan.slots[1].size, k * n);
        assert_eq!(plan.slots[1].initial, before);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn packed_linear_matches_ordinary_cuda_bit_for_bit() -> Result<()> {
    let (m, k, n) = (3, 384, 96);
    let mut plan = product(m, k, n);
    let weights = plan.slots[1].initial.as_mut().unwrap();
    weights[0] = -0.;
    weights[n] = 0.;
    weights[(k - 2) * n + n - 1] = -1.;
    weights[k * n - 1] = 0.125;
    // Direct plans retain the original FP32 weight matrix.
    let mut ordinary = Cuda.compile(&plan)?;
    let mut packed = Cuda.compile_imported(ImportedPlan(plan))?;
    let mut a = [Tensor::from_array(([m, n], vec![0.; m * n]))?];
    let mut b = [Tensor::from_array(([m, n], vec![0.; m * n]))?];
    for seed in [29, 47] {
        let x: Vec<_> = (0..m * k)
            .map(|i| (((i * 43 + seed) % 211) as f32 - 101.) / 187.)
            .collect();
        ordinary.run(&x, &mut a)?;
        packed.run(&x, &mut b)?;
        for (&left, &right) in a[0].as_slice().iter().zip(b[0].as_slice()) {
            assert_eq!(left.to_bits(), right.to_bits());
        }
    }
    Ok(())
}

#[test]
fn packed_words_preserve_each_adjacent_pair_of_rows() -> Result<()> {
    let mut plan = storage::prepare(ImportedPlan(product(M, K, N)))?;
    let (mut launches, _) = schedule::lower(&plan, &[])?;
    let id = plan.steps[0].src[1];
    let original = plan.slots[id].initial.clone().unwrap();
    matrix::pack(&plan.uses(), &mut plan, &mut launches);
    assert!(launches[0].tensor());
    assert_eq!(plan.slots[id].size, K * N / 2);
    let packed = plan.slots[id].initial.as_ref().unwrap();
    assert_eq!(packed.len(), K * N / 2);
    for (i, word) in packed.iter().enumerate() {
        let j = i / N * 2 * N + i % N;
        assert_eq!(word.to_bits() << 16, original[j].to_bits());
        assert_eq!(word.to_bits() & 0xffff_0000, original[j + N].to_bits());
    }
    Ok(())
}

#[test]
fn retained_inexact_or_extreme_weights_stay_unpacked() -> Result<()> {
    for value in [
        None,
        Some(1.0 + f32::EPSILON),
        Some(f32::from_bits(1 << 16)),
        Some(-2.0_f32.powi(65)),
        Some(2.0_f32.powi(127)),
        Some(f32::INFINITY),
        Some(f32::NAN),
    ] {
        let mut plan = product(M, K, N);
        if let Some(value) = value {
            // A bad value after the initial sample must reject the entire matrix.
            plan.slots[1].initial.as_mut().unwrap()[K * N - 1] = value;
        } else {
            plan.outputs.push(1);
            plan.output_shapes.push(vec![K, N]);
        }
        let mut plan = storage::prepare(ImportedPlan(plan))?;
        let (mut launches, _) = schedule::lower(&plan, &[])?;
        let id = plan.steps[0].src[1];
        let before = plan.slots[id].initial.clone().unwrap();
        matrix::pack(&plan.uses(), &mut plan, &mut launches);
        assert!(!launches[0].tensor());
        let after = plan.slots[id].initial.as_ref().unwrap();
        assert_eq!(plan.slots[id].size, K * N);
        assert!(
            after
                .iter()
                .map(|x| x.to_bits())
                .eq(before.into_iter().map(f32::to_bits))
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device, compute capability 8.0+ for packed execution"]
fn packed_projection_matches_cpu_on_partial_row_tiles() -> Result<()> {
    let plan = product(M, K, N);
    let mut cpu = Cpu { threads: 1 }.compile(&plan)?;
    let mut cuda = Cuda.compile_imported(ImportedPlan(plan))?;
    let mut reference = [Tensor::from_array(([M, N], vec![f32::NAN; M * N]))?];
    let mut output = [Tensor::from_array(([M, N], vec![f32::NAN; M * N]))?];
    for seed in [3, 83] {
        let input: Vec<_> = (0..M * K)
            .map(|i| (((i * 41 + seed) % 257) as f32 - 128.) / 171.)
            .collect();
        cpu.run(&input, &mut reference)?;
        cuda.run(&input, &mut output)?;
        for (i, (&x, &y)) in output[0]
            .as_slice()
            .iter()
            .zip(reference[0].as_slice())
            .enumerate()
        {
            assert!(
                (x - y).abs() <= 2e-5 * (1. + y.abs()),
                "output[{i}] CUDA {x}, CPU {y}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn large_weights_do_not_erase_subnormal_activations() -> Result<()> {
    // BF16 rounds 2^-134 to zero. FP32 gives 128 * 2^127 * 2^-134 = 1.
    let (m, k, n) = (32, 128, 32);
    let mut plan = product(m, k, n);
    plan.slots[1]
        .initial
        .as_mut()
        .unwrap()
        .fill(2.0_f32.powi(127));
    let input = vec![f32::from_bits(1 << 15); m * k];
    let mut output = [Tensor::from_array(([m, n], vec![f32::NAN; m * n]))?];
    let mut cuda = Cuda.compile_imported(ImportedPlan(plan))?;
    cuda.run(&input, &mut output)?;
    assert!(output[0].as_slice().iter().all(|&x| x == 1.));
    Ok(())
}

#[test]
fn only_adjacent_projections_of_the_same_input_share_a_scan() {
    let projection = |source, m: u32, k, n| schedule::Launch {
        entry: "matmul_panels",
        blocks: m.div_ceil(16) * (n / 32),
        threads: 128,
        buffers: vec![source, 2, source, 3],
        params: vec![m, k, n, 0],
        layout: None,
    };
    let scratch = 4;
    let (ops, words) = matrix::split(
        vec![
            projection(0, 384, 384, 256),
            projection(0, 384, 384, 320),
            projection(1, 384, 384, 256),
            projection(1, 384, 512, 256),
            projection(1, 400, 512, 256),
            projection(1, 399, 512, 256),
            projection(1, 400, 512, 256),
        ],
        scratch,
        80,
    );
    assert_eq!(words, 400 / 16);
    let mut scans = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        if op.entry == "panel_changes" {
            assert_eq!(op.buffers, [ops[i + 1].buffers[0], scratch]);
            assert_eq!(op.blocks, ops[i + 1].params[0] / 4);
            assert_eq!(op.params, [ops[i + 1].params[1]]);
            scans.push(i);
        } else {
            let repeated = op.params[0] != 399;
            assert_eq!(op.params[3], u32::from(repeated));
            assert_eq!(op.buffers[2] == scratch, repeated);
        }
    }
    assert_eq!(scans, [0, 3, 5, 7, 10]);
    for (m, k, n) in [(368, 384, 256), (384, 256, 256), (384, 384, 224)] {
        let (ops, words) = matrix::split(vec![projection(0, m, k, n)], scratch, 80);
        assert_eq!((ops.len(), words, ops[0].params[3]), (1, 0, 0));
    }
}

#[test]
#[ignore = "requires an NVIDIA CUDA device, compute capability 8.0+ for panel reuse"]
fn repeated_panels_rescan_the_last_lane_on_every_replay() -> Result<()> {
    let (m, k, n) = (384, 384, 256);
    let mut plan = product(m, k, n);
    // Project the last n columns exactly, including single-bit changes.
    let weights = plan.slots[1].initial.as_mut().unwrap();
    weights.fill(0.);
    for col in 0..n {
        weights[(k - n + col) * n + col] = 1.;
    }
    let mut cuda = Cuda.compile_imported(ImportedPlan(plan))?;
    let mut output = [Tensor::from_array(([m, n], vec![f32::NAN; m * n]))?];
    let mut input = vec![1.0; m * k];
    // Three runs of eight equal panels. Break a different four-row group
    // in each panel, then move the change to the final lane of the input.
    for rows in [&[][..], &[0, 7, 14], &[19, 55, 91, 127], &[m - 1], &[]] {
        input.fill(1.);
        for &row in rows {
            input[(row + 1) * k - 1] += f32::EPSILON;
        }
        cuda.run(&input, &mut output)?;
        for (row, actual) in output[0].as_slice().chunks_exact(n).enumerate() {
            let end = (row + 1) * k;
            assert_eq!(actual, &input[end - n..end], "row {row}");
        }
    }
    Ok(())
}

const GROUPS: &[(usize, usize, &[usize])] = &[(M, K, &[64, 96]), (384, 384, &[256, 320, 288])];

fn grouped(m: usize, k: usize, widths: &[usize]) -> Plan {
    let mut p = product(m, k, widths[0]);
    for &n in &widths[1..] {
        let weight = p.slots.len();
        p.slots.extend(product(m, k, n).slots.into_iter().skip(1));
        p.steps.push(Step {
            op: Op::MatMul { m, k, n },
            src: vec![0, weight],
            dst: weight + 1,
            len: m * n,
        });
        p.outputs.push(weight + 1);
        p.output_shapes.push(vec![m, n]);
    }
    p
}

#[test]
fn packed_groups_keep_distinct_widths_and_share_one_scan() -> Result<()> {
    for &(m, k, widths) in GROUPS {
        let mut p = storage::prepare(ImportedPlan(grouped(m, k, widths)))?;
        let (mut launches, _) = schedule::lower(&p, &[])?;
        matrix::pack(&p.uses(), &mut p, &mut launches);
        let (ops, words) = matrix::split(launches, p.slots.len(), 80);
        super::abi::verify(&[super::KERNELS, super::TENSOR], &ops)?;
        let op = ops.last().unwrap();
        assert_eq!(op.entry, "matmul_panels_group");
        assert!(op.tensor());
        assert_eq!(op.threads, 128);
        assert_eq!(
            op.blocks as usize,
            m.div_ceil(16) * (widths.iter().sum::<usize>() / 32)
        );
        if widths.len() == 2 {
            assert_eq!((ops.len(), words), (1, 0));
            assert_eq!(op.params, [M as u32, K as u32, 64, 96, 0, 0]);
            assert_eq!(op.buffers, [0, 0, 1, 3, 1, 2, 4, 2]);
        } else {
            assert_eq!((ops.len(), words), (2, m / 16));
            assert_eq!(ops[0].entry, "panel_changes");
            assert_eq!(ops[0].buffers, [0, 7]);
            assert_eq!(op.params, [384, 384, 256, 320, 288, 1]);
            assert_eq!(op.buffers, [0, 7, 1, 3, 5, 2, 4, 6]);
        }
    }
    Ok(())
}

fn panel(weight: usize, dst: usize, width: u32) -> schedule::Launch {
    schedule::Launch {
        entry: "matmul_panels",
        threads: 128,
        blocks: 24 * (width / 32),
        buffers: vec![0, weight, 0, dst],
        params: vec![384, 384, width, 0],
        layout: None,
    }
}

#[test]
fn wide_panels_require_full_columns_and_enough_independent_tiles() -> Result<()> {
    // Both 383 and 384 rows use 24 row tiles. Only 384 qualifies for reuse.
    let tail = |width| {
        let mut op = panel(1, 2, width);
        op.params[0] = 383;
        op
    };
    let mut post = tail(1536);
    post.entry = "matmul_panels_post";
    post.buffers = vec![0, 1, 0, 3, 4, 2];
    post.params.push(96);
    for (op, bias, skip, kind) in [(tail(1536), 0, 0, matrix::NO_BIAS), (post, 3, 4, 96)] {
        let (ops, words) = matrix::split(vec![op], 5, 64);
        assert_eq!((ops.len(), words), (1, 0));
        let wide = &ops[0];
        assert!(wide.tensor());
        assert_eq!(wide.entry, "matmul_panels_wide");
        assert_eq!((wide.blocks, wide.threads), (576, 128));
        assert_eq!(wide.params, [383, 384, 1536, kind]);
        assert_eq!(wide.buffers, [0, 1, bias, skip, 2]);
        super::abi::verify(&[super::TENSOR], &ops)?;
    }
    for (op, processors) in [(tail(1536), 65), (tail(1568), 64), (panel(1, 2, 1536), 64)] {
        let (ops, _) = matrix::split(vec![op], 5, processors);
        assert_eq!(ops.last().unwrap().entry, "matmul_panels");
    }
    let mut other = tail(1536);
    other.buffers = vec![0, 3, 0, 4];
    let (ops, _) = matrix::split(vec![tail(1536), other], 5, 64);
    assert_eq!(ops[0].entry, "matmul_panels_group");
    Ok(())
}

#[test]
fn five_projections_share_one_scan_across_a_triple_and_a_pair() {
    let projections = vec![
        panel(1, 2, 256),
        panel(3, 4, 288),
        panel(5, 6, 320),
        panel(7, 8, 352),
        panel(9, 10, 384),
    ];
    let scratch = 11;
    let (ops, words) = matrix::split(projections, scratch, 80);
    let [scan, triple, pair] = ops.as_slice() else {
        panic!("expected one scan and two projection groups");
    };
    assert_eq!(words, 384 / 16);
    assert_eq!(scan.entry, "panel_changes");
    assert_eq!(scan.buffers, [0, scratch]);
    assert_eq!(triple.entry, "matmul_panels_group");
    assert_eq!(triple.params, [384, 384, 256, 288, 320, 1]);
    assert_eq!(triple.buffers, [0, scratch, 1, 3, 5, 2, 4, 6]);
    assert_eq!(triple.blocks, 24 * (8 + 9 + 10));
    assert_eq!(pair.entry, "matmul_panels_group");
    assert_eq!(pair.params, [384, 384, 352, 384, 0, 1]);
    assert_eq!(pair.buffers, [0, scratch, 7, 9, 7, 8, 10, 8]);
    assert_eq!(pair.blocks, 24 * (11 + 12));
}

#[test]
fn packed_groups_reject_aliases_and_different_scan_requirements() {
    for (weight, dst, width) in [(2, 4, 320), (3, 2, 320), (3, 1, 320), (3, 4, 224)] {
        let (ops, _) = matrix::split(vec![panel(1, 2, 256), panel(weight, dst, width)], 5, 80);
        assert_eq!(
            ops.iter().filter(|op| op.entry == "matmul_panels").count(),
            2
        );
    }
}

#[test]
#[ignore = "requires an NVIDIA CUDA device, compute capability 8.0+ for packed execution"]
fn packed_groups_replay_like_separate_projections() -> Result<()> {
    for &(m, k, widths) in GROUPS {
        let mut group = Cuda.compile_imported(ImportedPlan(grouped(m, k, widths)))?;
        let mut singles = Vec::new();
        let mut actual = Vec::new();
        for &n in widths {
            let single = Cuda.compile_imported(ImportedPlan(product(m, k, n)))?;
            let output = || Tensor::from_array(([m, n], vec![f32::NAN; m * n]));
            singles.push((single, [output()?]));
            actual.push(output()?);
        }
        // Change just the last lane of a repeated panel, then restore it.
        let base: Vec<_> = (0..m * k).map(|i| (i % k) as f32 / 173. - 1.).collect();
        for row in [None, Some(31), Some(m - 1), None] {
            let mut input = base.clone();
            if let Some(r) = row {
                input[(r + 1) * k - 1] = -3.;
            }
            group.run(&input, &mut actual)?;
            for ((single, expected), out) in singles.iter_mut().zip(&actual) {
                single.run(&input, expected)?;
                for (i, (&x, &y)) in out
                    .as_slice()
                    .iter()
                    .zip(expected[0].as_slice())
                    .enumerate()
                {
                    assert_eq!(x.to_bits(), y.to_bits(), "row {row:?}, element {i}");
                }
            }
        }
    }
    Ok(())
}

// Two projections, a row-local gate, a third projection and a residual.
// The final projection must still observe every nonrepeated output row.
fn gated_residual(m: usize) -> Plan {
    gated_widths(m, 384, 512)
}

fn gated_widths(m: usize, k: usize, n: usize) -> Plan {
    use crate::backend::{Binary, Map};
    let mut p = grouped(m, k, &[n, n]);
    p.slots[3].initial.as_mut().unwrap().rotate_left(37);
    let empty = |width| Slot {
        size: m * width,
        initial: None,
    };
    let norm = |x, dst| Step {
        op: Op::RmsNorm {
            width: k,
            epsilon: 1e-5,
        },
        src: vec![x, 5],
        dst,
        len: m * k,
    };
    let binary = |kind, width, x, y, dst| Step {
        op: Op::Binary {
            kind,
            shape: vec![m, width],
            a: vec![width, 1],
            b: vec![width, 1],
        },
        src: vec![x, y],
        dst,
        len: m * width,
    };
    p.slots.push(Slot {
        size: k,
        initial: Some(vec![1.; k]),
    });
    p.slots.extend([empty(k), empty(n), empty(n)]);
    for step in &mut p.steps {
        step.src[0] = 6;
    }
    p.steps.insert(0, norm(0, 6));
    p.steps.push(Step {
        op: Op::Map(Map::TanhGelu),
        src: vec![2],
        dst: 7,
        len: m * n,
    });
    p.steps.push(binary(Binary::Mul, n, 7, 4, 8));
    p.slots.extend(product(m, n, k).slots.into_iter().skip(1));
    p.steps.push(Step {
        op: Op::MatMul { m, k: n, n: k },
        src: vec![8, 9],
        dst: 10,
        len: m * k,
    });
    p.slots.extend([empty(k), empty(k), empty(k)]);
    p.steps.extend([
        norm(10, 11),
        binary(Binary::Add, k, 0, 11, 12),
        norm(12, 13),
    ]);
    p.slots.extend(product(m, k, k).slots.into_iter().skip(1));
    p.steps.push(Step {
        op: Op::MatMul { m, k, n: k },
        src: vec![13, 14],
        dst: 15,
        len: m * k,
    });
    p.outputs = vec![15];
    p.output_shapes = vec![vec![m, k]];
    p
}

#[test]
fn share_only_proven_row_repetitions() -> Result<()> {
    for (m, change, expected) in [
        (128, "", 0),
        (384, "", 1),
        (384, "gate", 3),
        (384, "skip", 2),
    ] {
        let mut p = gated_residual(m);
        // An unrelated input of the very same dimensions must force a new scan.
        if !change.is_empty() {
            let (step, arg, size) = if change == "gate" {
                (4, 1, m * 512)
            } else {
                (7, 0, m * 384)
            };
            p.steps[step].src[arg] = p.slots.len();
            p.slots.push(Slot {
                size,
                initial: Some(vec![0.; size]),
            });
        }
        let (uses, counts) = super::fuse::consumers(&p);
        let (mut launches, _) = schedule::lower(&p, &[])?;
        matrix::pack(&uses, &mut p, &mut launches);
        let (ops, _) = matrix::split(super::fuse::fuse(&counts, launches), p.slots.len(), 80);
        let scans: Vec<_> = ops
            .iter()
            .filter(|op| op.entry == "panel_changes")
            .collect();
        assert_eq!(scans.len(), expected, "m={m} change={change}");
        if m == 384 {
            assert_eq!(scans[0].buffers[0], 0);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device, compute capability 8.0+"]
fn shared_row_flags_refresh_across_replays() -> Result<()> {
    assert!(super::load()?.device.ctx.compute_capability()? >= (8, 0));
    let (m, k) = (384, 384);
    let mut all = Cuda.compile_imported(ImportedPlan(gated_residual(m)))?;
    // At 128 rows no scans run, but every projection uses the same arithmetic.
    let mut reference = gated_residual(128);
    reference.outputs.push(8);
    reference.output_shapes.push(vec![128, 512]);
    let mut part = Cuda.compile_imported(ImportedPlan(reference))?;
    let mut actual = [Tensor::from_array(([m, k], vec![f32::NAN; m * k]))?];
    let mut expected = [
        Tensor::from_array(([128, k], vec![f32::NAN; 128 * k]))?,
        Tensor::from_array(([128, 512], vec![f32::NAN; 128 * 512]))?,
    ];
    for end in [0, 15, 16, 31, 127, 383, 0] {
        let mut input = vec![1.; m * k];
        input[(end + 1) * k - 1] = -1.;
        all.run(&input, &mut actual)?;
        for (src, dst) in input
            .chunks_exact(128 * k)
            .zip(actual[0].as_slice().chunks_exact(128 * k))
        {
            part.run(src, &mut expected)?;
            assert!(
                dst.iter()
                    .zip(expected[0].as_slice())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device with compute capability 8.0+"]
fn wide_panels_without_bias_preserve_each_column_and_the_last_row() -> Result<()> {
    if super::load()?.device.ctx.compute_capability()? < (8, 0) {
        return Ok(());
    }
    // 97 * 24 wide blocks satisfy the occupancy gate through 256 SMs.
    // Each column selects one input, scaled exactly by a power of two.
    let (m, k, n) = (1537, 256, 1536);
    let mut p = product(m, k, n);
    let w = p.slots[1].initial.as_mut().unwrap();
    w.fill(0.);
    for col in 0..n {
        w[(k - 1 - col % k) * n + col] = (1u32 << (col / k)) as f32;
    }
    let mut gpu = Cuda.compile_imported(ImportedPlan(p))?;
    let mut out = [Tensor::from_array(([m, n], vec![f32::NAN; m * n]))?];
    for sign in [-1., 1.] {
        let x: Vec<_> = (1..=m * k).map(|i| sign * i as f32).collect();
        gpu.run(&x, &mut out)?;
        for (i, &v) in out[0].as_slice().iter().enumerate() {
            let col = i % n;
            let input = x[(i / n + 1) * k - 1 - col % k];
            assert_eq!(v, input * (1u32 << (col / k)) as f32, "output[{i}]");
        }
    }
    Ok(())
}

#[test]
fn private_gates_require_one_matching_consumer() -> Result<()> {
    for case in 0..10 {
        let mut p = gated_residual(if case == 9 { 399 } else { 400 });
        if case == 1 {
            p.steps[3].src[0] = 4;
            p.steps[4].src[1] = 2;
        }
        let (uses, counts) = super::fuse::consumers(&p);
        let (mut launches, _) = schedule::lower(&p, &[])?;
        matrix::pack(&uses, &mut p, &mut launches);
        let scratch = p.slots.len();
        let (mut ops, _) = matrix::split(super::fuse::fuse(&counts, launches), scratch, 80);
        let i = ops
            .iter()
            .position(|op| op.entry == "matmul_panels_group")
            .unwrap();
        match case {
            2..=4 => p.outputs.push([2, 4, 8][case - 2]),
            5 => ops[i + 2].params[3] = 0,
            6 => ops[i + 2].buffers[2] = 1,
            7 => ops[i + 1].buffers[2] = 6,
            8 => ops[i + 3].buffers[0] = 8,
            _ => {}
        }
        assert_eq!(matrix::private_gates(&mut ops, &p.outputs, scratch), 0);
        if case <= 1 || case == 9 {
            let (gate, value) = if case == 1 { (3, 1) } else { (1, 3) };
            let flags = if case == 9 { 6 } else { scratch };
            assert_eq!(ops[i].entry, "matmul_gate_wide");
            assert_eq!(ops[i].blocks, 25 * 16);
            assert_eq!(ops[i].buffers, [6, gate, flags, value, 8]);
            assert_eq!(ops[i + 1].buffers[0], 8);
            assert_eq!(ops[i + 1].buffers[2], if case == 9 { 8 } else { scratch });
            super::abi::verify(&[super::KERNELS, super::TENSOR], &ops)?;
        } else {
            assert_eq!(ops[i].entry, "matmul_panels_group", "case {case}");
        }
    }
    Ok(())
}

#[test]
fn wide_short_gates_add_one_private_scan_only_for_whole_tiles() -> Result<()> {
    let input = |m: u32, k, n| {
        let op = |entry, buffers, params| schedule::Launch {
            entry,
            blocks: 1,
            threads: 128,
            buffers,
            params,
            layout: None,
        };
        let len = m * n;
        vec![
            op(
                "matmul_panels_group",
                vec![0, 0, 1, 3, 1, 2, 4, 2],
                vec![m, k, n, n, 0, 0],
            ),
            op(
                "elementwise_chain",
                vec![2, 2, 4, 2, 5],
                vec![len, 16, len, 2, len, 0],
            ),
            op("matmul_panels", vec![5, 6, 5, 7], vec![m, n, k, 0]),
        ]
    };
    for (m, k, n, scan) in [
        (128, 768, 1024, true),
        (368, 896, 1280, true),
        (112, 768, 1024, false),
        (129, 768, 1024, false),
        (128, 640, 1152, false),
        (128, 768, 896, false),
    ] {
        let mut ops = input(m, k, n);
        let words = matrix::private_gates(&mut ops, &[7], 8);
        assert_eq!(words, if scan { m as usize / 16 } else { 0 });
        if scan {
            assert_eq!(ops[0].entry, "panel_changes");
            assert_eq!(ops[0].buffers, [0, 8]);
            assert_eq!(ops[0].blocks, m / 4);
            assert_eq!(ops[0].params, [k]);
        }
        let [gate, down] = &ops[usize::from(scan)..] else {
            panic!()
        };
        assert_eq!(gate.entry, "matmul_gate_wide");
        assert_eq!(gate.buffers[2], if scan { 8 } else { 0 });
        assert_eq!(down.buffers[2], if scan { 8 } else { 5 });
        assert_eq!(gate.params[3], u32::from(scan));
        assert_eq!(down.params[3], gate.params[3]);
        super::abi::verify(&[super::KERNELS, super::TENSOR], &ops)?;
    }
    let mut visible = input(128, 768, 1024);
    assert_eq!(matrix::private_gates(&mut visible, &[5, 7], 8), 0);
    assert_eq!(visible[0].entry, "matmul_panels_group");
    Ok(())
}

// Add an incoming residual and two further independent output widths to
// the gate fixture. Its input, skip, and three outputs are all distinct.
fn gate_then_triple(collapse: bool) -> Plan {
    let (m, k) = (160, 768);
    let mut p = gated_widths(m, k, 1024);
    let tmp = p.slots.len();
    p.slots.extend([p.slots[0].clone(), p.slots[0].clone()]);
    let mut norm = p.steps[0].clone();
    norm.dst = tmp;
    let mut sum = p.steps[7].clone();
    sum.src[1] = tmp;
    sum.dst = tmp + 1;
    p.steps[0].src[0] = sum.dst;
    p.steps[7].src[0] = sum.dst;
    if collapse {
        // All positive rows map to +0, but the skip is still different.
        p.steps[0].src[1] = p.slots.len();
        p.slots.push(Slot {
            size: k,
            initial: Some(vec![0.; k]),
        });
    }
    p.steps.splice(..0, [norm, sum]);
    for n in [320, 448] {
        let w = p.slots.len();
        p.slots.extend(product(m, k, n).slots.into_iter().skip(1));
        p.steps.push(Step {
            op: Op::MatMul { m, k, n },
            src: vec![13, w],
            dst: w + 1,
            len: m * n,
        });
        p.outputs.push(w + 1);
        p.output_shapes.push(vec![m, n]);
    }
    p
}

#[test]
fn short_scan_reaches_only_the_matching_residual_and_triple() -> Result<()> {
    let mut p = gate_then_triple(false);
    let scratch = p.slots.len();
    let (uses, counts) = super::fuse::consumers(&p);
    let (mut launches, _) = schedule::lower(&p, &[])?;
    matrix::pack(&uses, &mut p, &mut launches);
    let (base, _) = matrix::split(super::fuse::fuse(&counts, launches), scratch, 80);
    assert_eq!(base.len(), 6);
    for case in 0..12 {
        let mut ops: Vec<_> = base
            .iter()
            .map(|op| schedule::Launch {
                buffers: op.buffers.clone(),
                params: op.params.clone(),
                ..*op
            })
            .collect();
        match case {
            1 => ops[4].buffers[2] = 0,
            2 => ops[4].params[1] = 384,
            3 => ops[5].buffers[0] = 0,
            4 => ops[5].params[4] = 0,
            5 => ops[5].params[5] = 1,
            6 => ops[3].buffers[3] = ops[0].buffers[4],
            7 => ops[0].buffers[5] = 0,
            8 => ops[4].buffers[0] = 0,
            9 => ops[4].buffers[4] = scratch,
            10 => ops[5].params[0] = 128,
            11 => ops[5].buffers[1] = 0,
            _ => {}
        }
        let original = (ops[5].buffers[1], ops[5].params[5]);
        matrix::private_gates(&mut ops, &p.outputs, scratch);
        assert_eq!(ops.len(), 6);
        assert_eq!(ops[1].entry, "panel_changes");
        assert_eq!(ops[2].entry, "matmul_gate_wide");
        let scan = if case == 0 {
            base[0].buffers[4]
        } else {
            base[1].buffers[0]
        };
        assert_eq!(ops[1].buffers[0], scan, "case {case}");
        let expected = if case == 0 { (scratch, 1) } else { original };
        assert_eq!(
            (ops[5].buffers[1], ops[5].params[5]),
            expected,
            "case {case}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device with compute capability 8.0+"]
fn short_scan_replays_sparse_and_distinct_residuals_exactly() -> Result<()> {
    if super::load()?.device.ctx.compute_capability()? < (8, 0) {
        return Ok(());
    }
    for collapse in [false, true] {
        let p = gate_then_triple(collapse);
        let mut reference = p.clone();
        // The visible hidden activation prevents both gate and scan fusion.
        reference.outputs.push(8);
        reference.output_shapes.push(vec![160, 1024]);
        let mut full = Cuda.compile_imported(ImportedPlan(reference))?;
        let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
        let output = |n| Tensor::from_array(([160, n], vec![f32::NAN; 160 * n]));
        let mut expected = [output(768)?, output(320)?, output(448)?, output(1024)?];
        let mut actual = [output(768)?, output(320)?, output(448)?];
        for period in [0, 29, 1, 0] {
            let input: Vec<_> = (0..160 * 768)
                .map(|i| {
                    let row = i / 768;
                    let offset = if period != 0 && row % period == 0 {
                        row
                    } else {
                        0
                    };
                    (1 + (i % 768 * 13 + offset) % 191) as f32 / 193.
                })
                .collect();
            full.run(&input, &mut expected)?;
            fused.run(&input, &mut actual)?;
            for (a, b) in actual.iter().zip(&expected) {
                assert!(
                    a.as_slice()
                        .iter()
                        .zip(b.as_slice())
                        .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
                );
            }
        }
    }
    Ok(())
}

#[test]
fn panel_validation_checks_tail_lanes_before_any_overwrite() -> Result<()> {
    for (bits, expected) in [
        (0, true),
        (0x0080_0000, true),
        (0x5f80_0000, true),
        (0x0001_0000, false),
        (0x5f81_0000, false),
        (0x3f80_0001, false),
        (0x7f80_0000, false),
        (0x7fc0_0000, false),
    ] {
        for lane in 0..8 {
            let mut p = product(85, 128, 96);
            let w = p.slots[1].initial.as_mut().unwrap();
            let at = w.len() - 8 + lane;
            w[at] = f32::from_bits(bits | (lane as u32 % 2) << 31);
            let before = w.clone();
            let (mut launches, _) = schedule::lower(&p, &[])?;
            matrix::pack(&p.uses(), &mut p, &mut launches);
            assert_eq!(launches[0].tensor(), expected);
            if !expected {
                let after = p.slots[1].initial.as_ref().unwrap();
                assert!(
                    after
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(before.into_iter().map(f32::to_bits))
                );
            }
        }
    }
    Ok(())
}

mod checked;
