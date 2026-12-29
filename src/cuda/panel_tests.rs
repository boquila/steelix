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
    assert_eq!(words, 400 / 4);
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
            assert_eq!((ops.len(), words), (2, m / 4));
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
    assert_eq!(words, 384 / 4);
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
