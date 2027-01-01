use super::{Cuda, matrix, schedule};
use crate::{
    Result, Tensor,
    backend::{Backend, Op, Plan, Slot, Step},
};

// Two batches, with incomplete 64-row and 64-column tiles.
const B: usize = 2;
const M: usize = 67;
const SHORT: usize = 48;
const N: usize = 68;

fn projections<const K: usize>() -> Plan {
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let mut slots = vec![empty(B * M * K)];
    for j in 0..3 {
        let weights = (0..B * K * N)
            .map(|i| (((i * 13 + j * 7) % 31) as f32 - 15.) / 32.)
            .collect();
        slots.push(Slot {
            size: B * K * N,
            initial: Some(weights),
        });
    }
    slots.extend((0..3).map(|_| empty(B * M * N)));
    Plan {
        slots,
        input: 0,
        input_shape: vec![B, M, K],
        outputs: vec![4, 5, 6],
        output_shapes: vec![vec![B, M, N]; 3],
        steps: (0..3)
            .map(|j| Step {
                op: Op::MatMul { m: M, k: K, n: N },
                src: vec![0, j + 1],
                dst: j + 4,
                len: B * M * N,
            })
            .collect(),
    }
}

fn lower(p: &Plan) -> Result<Vec<schedule::Launch>> {
    let (_, lookups) = p.direct_io()?;
    let (ops, _) = schedule::lower(p, &lookups)?;
    let (ops, workspace) = matrix::split(ops, p.slots.len(), 80);
    assert_eq!(workspace, 0);
    Ok(ops)
}

#[test]
fn groups_independent_projections_in_operand_order() -> Result<()> {
    let ops = lower(&projections::<SHORT>())?;
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].entry, "matmul_three");
    assert_eq!((ops[0].blocks, ops[0].threads), (3 * 2 * 2 * 2, 128));
    assert_eq!(ops[0].params, [M as u32, SHORT as u32, N as u32]);
    assert_eq!(ops[0].buffers, [0, 1, 2, 3, 4, 5, 6]);
    Ok(())
}

#[test]
fn keeps_dependent_or_overwriting_products_sequential() -> Result<()> {
    let mut dependent = projections::<SHORT>();
    // The last product reads the first result as its right operand.
    dependent.steps[2].src[1] = 4;
    let mut overwritten = projections::<SHORT>();
    // The second product replaces the first in the same physical slot.
    overwritten.steps[1].dst = 4;
    overwritten.outputs.remove(1);
    overwritten.output_shapes.remove(1);
    let mut different = projections::<SHORT>();
    different.steps[2].src[0] = 1;
    for p in [dependent, overwritten, different] {
        let ops = lower(&p)?;
        assert_eq!(ops.len(), 3);
        assert!(ops.iter().all(|op| op.entry == "matmul_short"));
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn three_products_replay_with_distinct_batched_weights() -> Result<()> {
    replay::<SHORT>()?;
    // Two reduction groups and multiple batches on the compact path.
    replay::<272>()
}

fn replay<const K: usize>() -> Result<()> {
    let p = projections::<K>();
    let mut exec = Cuda.compile(&p)?;
    let mut outputs = (0..3)
        .map(|_| Tensor::from_array(([B, M, N], vec![f32::NAN; B * M * N])))
        .collect::<Result<Vec<_>>>()?;
    for seed in [3, 17] {
        let input: Vec<_> = (0..B * M * K)
            .map(|i| (((i * 11 + seed) % 29) as f32 - 14.) / 32.)
            .collect();
        exec.run(&input, &mut outputs)?;
        for (j, out) in outputs.iter().enumerate() {
            let weights = p.slots[j + 1].initial.as_ref().unwrap();
            for (i, &actual) in out.as_slice().iter().enumerate() {
                let row = i / N;
                let base = row / M * K * N + i % N;
                // All partial sums are exact multiples of 1/1024.
                let expected: f32 = (0..K)
                    .map(|k| input[row * K + k] * weights[base + k * N])
                    .sum();
                assert_eq!(actual, expected, "projection {j}, element {i}");
            }
        }
    }
    Ok(())
}
