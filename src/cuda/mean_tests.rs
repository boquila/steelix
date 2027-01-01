use super::{Cuda, fuse, schedule};
use crate::{
    Result, Tensor,
    backend::{Backend, Binary, ImportedPlan, Op, Plan, Reduction, Slot, Step},
};

// An incomplete warp of reduction terms and a partial final channel group.
const WIDTH: usize = 37;
const CHANNELS: usize = 19;
const ROWS: usize = 3 * CHANNELS;

fn columns() -> Plan {
    let output = [3, CHANNELS];
    let empty = |size| Slot {
        size,
        initial: None,
    };
    Plan {
        slots: vec![
            empty(WIDTH * ROWS),
            empty(ROWS),
            Slot {
                size: 1,
                initial: Some(vec![WIDTH as f32]),
            },
            empty(ROWS),
        ],
        input: 0,
        input_shape: vec![3, WIDTH, CHANNELS],
        outputs: vec![3],
        output_shapes: vec![output.to_vec()],
        steps: vec![
            Step {
                op: Op::Reduce {
                    kind: Reduction::Sum,
                    width: WIDTH,
                    inner: CHANNELS,
                },
                src: vec![0],
                dst: 1,
                len: ROWS,
            },
            Step {
                op: Op::Binary {
                    kind: Binary::Div,
                    shape: output.to_vec(),
                    a: vec![CHANNELS, 1],
                    b: vec![0, 0],
                },
                src: vec![1, 2],
                dst: 3,
                len: ROWS,
            },
        ],
    }
}

#[test]
fn column_mean_requires_a_private_sum_and_exact_divisor() -> Result<()> {
    let mut p = columns();
    let mut ops = schedule::lower(&p, &[])?.0;
    fuse::column_means(&p, &p.uses(), &mut ops);
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].entry, "reduce_columns");
    assert_eq!(
        ops[0].params,
        [ROWS as u32, WIDTH as u32, CHANNELS as u32, 1]
    );
    assert_eq!(ops[0].buffers, [0, 3]);

    let mut retained = columns();
    retained.outputs.push(1);
    retained.output_shapes.push(vec![3, CHANNELS]);
    let mut adjacent = columns();
    adjacent.slots[2].initial = Some(vec![(WIDTH as f32).next_up()]);
    let mut reverse = columns();
    reverse.steps[1].src.reverse();
    if let Op::Binary { a, b, .. } = &mut reverse.steps[1].op {
        std::mem::swap(a, b);
    }
    let mut integer = columns();
    if let Op::Binary { kind, .. } = &mut integer.steps[1].op {
        *kind = Binary::IntDiv;
    }
    p.slots[2].initial = None;
    p.steps.insert(
        0,
        Step {
            op: Op::Reduce {
                kind: Reduction::Sum,
                width: WIDTH * ROWS,
                inner: 1,
            },
            src: vec![0],
            dst: 2,
            len: 1,
        },
    );
    for plan in [retained, adjacent, reverse, integer, p] {
        let mut ops = schedule::lower(&plan, &[])?.0;
        fuse::column_means(&plan, &plan.uses(), &mut ops);
        assert_eq!(ops.len(), plan.steps.len());
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn column_mean_matches_separate_cuda_launches_bitwise() -> Result<()> {
    let mut plain = Cuda.compile(&columns())?;
    let mut fused = Cuda.compile_imported(ImportedPlan(columns()))?;
    let output = || Tensor::from_array(([3, CHANNELS], vec![f32::NAN; ROWS]));
    let mut expected = [output()?];
    let mut actual = [output()?];
    for seed in [11, 23] {
        let x: Vec<_> = (0..WIDTH * ROWS)
            .map(|i| ((i * seed) % 103) as f32 / 31. - 1.5)
            .collect();
        plain.run(&x, &mut expected)?;
        fused.run(&x, &mut actual)?;
        for (lhs, rhs) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
            assert_eq!(lhs.to_bits(), rhs.to_bits());
        }
    }
    Ok(())
}
