use super::{Cuda, schedule};
use crate::{
    Result, Tensor,
    backend::{Backend, ImportedPlan, Op, Plan, Slot, Step},
    cpu::Cpu,
};

const M: usize = 37;
const K: usize = 256;
const N: usize = 128;

fn product() -> Plan {
    let weights = (0..K * N)
        .map(|i| ((i * 43 % 251) as f32 - 125.) / 256.)
        .collect();
    let empty = |size| Slot {
        size,
        initial: None,
    };
    Plan {
        slots: vec![
            empty(M * K),
            Slot {
                size: K * N,
                initial: Some(weights),
            },
            empty(M * N),
        ],
        input: 0,
        input_shape: vec![M, K],
        outputs: vec![2],
        output_shapes: vec![vec![M, N]],
        steps: vec![Step {
            op: Op::MatMul { m: M, k: K, n: N },
            src: vec![0, 1],
            dst: 2,
            len: M * N,
        }],
    }
}

#[test]
fn packed_words_preserve_each_adjacent_pair_of_rows() -> Result<()> {
    let mut plan = ImportedPlan(product()).finish()?;
    let (mut launches, _) = schedule::lower(&plan, &[])?;
    let id = plan.steps[0].src[1];
    let original = plan.slots[id].initial.clone().unwrap();
    schedule::pack(&mut plan, &mut launches);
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
fn retained_or_inexact_or_nonfinite_weights_stay_unpacked() -> Result<()> {
    for value in [
        None,
        Some(1.0 + f32::EPSILON),
        Some(f32::INFINITY),
        Some(f32::NAN),
    ] {
        let mut plan = product();
        if let Some(value) = value {
            // A bad value after the initial sample must reject the entire matrix.
            plan.slots[1].initial.as_mut().unwrap()[K * N - 1] = value;
        } else {
            plan.outputs.push(1);
            plan.output_shapes.push(vec![K, N]);
        }
        let mut plan = ImportedPlan(plan).finish()?;
        let (mut launches, _) = schedule::lower(&plan, &[])?;
        let id = plan.steps[0].src[1];
        let before = plan.slots[id].initial.clone().unwrap();
        schedule::pack(&mut plan, &mut launches);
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
    let plan = product();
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
