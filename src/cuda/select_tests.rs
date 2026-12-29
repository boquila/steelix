//! Static row selection must preserve the projection reduction order.
use super::{Cuda, KERNELS, TENSOR, abi, fuse, layout, matrix, schedule, storage};
use crate::{
    Result, Tensor,
    backend::{Backend, Binary, ImportedPlan, Map, Op, Plan, Slot, Step},
};

const TOKENS: usize = 137;
const ROWS: usize = 2 * TOKENS;
const C: usize = 384;
const KEEP: usize = 2 * 3;
const INDEX: usize = 5;

fn values(size: usize, seed: usize) -> Vec<f32> {
    (0..size)
        .map(|i| ((i * seed + i / 11) % 103) as f32 / 173. - 0.3)
        .collect()
}

// The residual and the first projection share a source. Each sample
// selects the final row twice, with a different token in between.
fn graph(batch: usize, tokens: usize) -> Plan {
    let rows = batch * tokens;
    let len = rows * C;
    let constant = |size, seed| Slot {
        size,
        initial: Some(values(size, seed)),
    };
    let mut slots = vec![
        Slot {
            size: len,
            initial: None,
        },
        constant(C * C, 7),
        constant(C * C, 13),
        constant(C, 19),
        constant(C, 23),
        Slot {
            size: 3,
            initial: Some(vec![-1., 2., -1.]),
        },
    ];
    let mut steps = Vec::new();
    let mut emit = |op, src: &[usize], len| {
        let dst = slots.len();
        slots.push(Slot {
            size: len,
            initial: None,
        });
        steps.push(Step {
            op,
            src: src.to_vec(),
            dst,
            len,
        });
        dst
    };
    let product = || Op::MatMul {
        m: rows,
        k: C,
        n: C,
    };
    let binary = |kind, stride| Op::Binary {
        kind,
        shape: vec![rows, C],
        a: vec![C, 1],
        b: vec![stride, 1],
    };
    let up = emit(product(), &[0, 1], len);
    let up = emit(binary(Binary::Add, 0), &[up, 3], len);
    let up = emit(Op::Map(Map::Gelu), &[up], len);
    let down = emit(product(), &[up, 2], len);
    let down = emit(binary(Binary::Add, 0), &[down, 3], len);
    let down = emit(binary(Binary::Mul, 0), &[down, 4], len);
    let sum = emit(binary(Binary::Add, C), &[down, 0], len);
    let norm = emit(
        Op::LayerNorm {
            width: C,
            epsilon: 1e-5,
        },
        &[sum, 4, 3],
        len,
    );
    let selected = emit(
        Op::Gather {
            width: tokens,
            inner: C,
            indices: 3,
        },
        &[norm, INDEX],
        batch * 3 * C,
    );
    Plan {
        slots,
        steps,
        input: 0,
        input_shape: vec![batch, tokens, C],
        outputs: vec![selected],
        output_shapes: vec![vec![batch, 3, C]],
    }
}

fn projection_rows(p: &Plan) -> Vec<usize> {
    p.steps
        .iter()
        .filter_map(|s| match s.op {
            Op::MatMul { m, .. } => Some(m),
            _ => None,
        })
        .collect()
}

#[test]
fn short_grids_keep_full_projections() {
    for (tokens, expected) in [(255, 255), (256, 3)] {
        let mut p = graph(1, tokens);
        layout::fuse(&mut p);
        assert_eq!(projection_rows(&p), [expected; 2], "{tokens} tokens");
    }
}

#[test]
fn shared_rows_are_selected_once_before_tiled_projections() -> Result<()> {
    let mut p = graph(2, TOKENS);
    let layouts = layout::fuse(&mut p);
    let (_, counts) = fuse::consumers(&p);
    let mut p = storage::prepare(ImportedPlan(p))?;
    let (mut launches, _) = schedule::lower(&p, &[])?;
    layout::apply(&p, &mut launches, layouts);
    matrix::pack(&p.uses(), &mut p, &mut launches);
    let (ops, scratch) = matrix::split(fuse::fuse(&counts, launches), p.slots.len(), 32);
    abi::verify(&[KERNELS, TENSOR], &ops)?;
    assert_eq!(scratch, 0);
    assert_eq!(ops.len(), 4);
    assert_eq!(ops[0].entry, "gather");
    assert_eq!(&ops[0].buffers[..2], &[0, INDEX]);
    let gathered = ops[0].buffers[2];
    assert_eq!(p.slots[gathered].size, KEEP * C);
    assert_eq!(ops[1].buffers[0], gathered);
    assert_eq!(ops[2].buffers[4], gathered);
    for (op, post) in ops[1..3].iter().zip([schedule::GELU, schedule::MUL]) {
        assert_eq!(op.entry, "matmul_compact_post");
        assert_eq!(op.params, [KEEP as u32, C as u32, C as u32, post]);
        assert_eq!(op.blocks, (C / 64) as u32);
    }
    assert_eq!(ops[3].entry, "layer_norm_unrolled");
    assert_eq!(ops[3].params[0], KEEP as u32);
    Ok(())
}

#[test]
fn retain_rows_for_visible_results_variable_indices_or_packed_weights() {
    let unchanged = |mut p: Plan| {
        layout::fuse(&mut p);
        assert_eq!(projection_rows(&p), [ROWS; 2]);
        assert!(matches!(p.steps.last().unwrap().op, Op::Gather { .. }));
    };
    let mut p = graph(2, TOKENS);
    p.outputs.push(p.steps.last().unwrap().src[0]);
    p.output_shapes.push(vec![2, TOKENS, C]);
    unchanged(p);
    for invalid in [1.5, TOKENS as f32, -(TOKENS as f32) - 1.] {
        let mut p = graph(2, TOKENS);
        p.slots[INDEX].initial.as_mut().unwrap()[2] = invalid;
        unchanged(p);
    }
    let mut p = graph(2, TOKENS);
    p.slots[INDEX].initial = None;
    p.steps.insert(
        0,
        Step {
            op: Op::Copy {
                rows: 1,
                width: 3,
                from: 0,
                to: 0,
                src_pitch: ROWS * C,
                dst_pitch: 3,
            },
            src: vec![p.input],
            dst: INDEX,
            len: 3,
        },
    );
    unchanged(p);
    let mut p = graph(2, TOKENS);
    for weight in &mut p.slots[1..=2] {
        weight.initial.as_mut().unwrap().fill(0.125);
    }
    unchanged(p);
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn selected_rows_replay_bitwise_against_full_cuda_projections() -> Result<()> {
    let p = graph(2, TOKENS);
    let mut full = Cuda.compile(&p)?;
    let mut selected = Cuda.compile_imported(ImportedPlan(p))?;
    let output = || Tensor::from_array(([2, 3, C], vec![f32::NAN; KEEP * C]));
    let (mut reference, mut actual) = ([output()?], [output()?]);
    for seed in [29, 31, 29] {
        let x = values(ROWS * C, seed);
        full.run(&x, &mut reference)?;
        selected.run(&x, &mut actual)?;
        for (i, (&a, &b)) in reference[0]
            .as_slice()
            .iter()
            .zip(actual[0].as_slice())
            .enumerate()
        {
            assert!(a.is_finite());
            assert_eq!(a.to_bits(), b.to_bits(), "seed {seed}, output {i}");
        }
    }
    Ok(())
}
