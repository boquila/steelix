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
    for (tokens, expected) in [(127, 127), (128, 3), (199, 3), (256, 3)] {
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
    assert_eq!(ops[3].entry, "layer_norm_short");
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

const H: usize = 512;

fn packed_tail(batch: usize, tokens: usize, ids: &[f32]) -> Plan {
    let rows = batch * tokens;
    let mut p = graph(batch, tokens);
    // Replace the scale by a second layer norm at the input, use an
    // independent expansion width and put both additions on the left.
    let mut norm = p.steps[7].clone();
    norm.src[0] = p.input;
    norm.dst = p.steps.remove(5).dst;
    p.steps[5].src = vec![p.input, p.steps[4].dst];
    p.steps[0].src[0] = norm.dst;
    p.steps.insert(0, norm);
    for (id, seed) in [(1, 13), (2, 23)] {
        p.slots[id] = Slot {
            size: C * H,
            initial: Some(
                (0..C * H)
                    .map(|i| ((i * seed % 97) as f32 - 48.) / 2048.)
                    .collect(),
            ),
        };
    }
    let bias = p.slots.len();
    p.slots.push(Slot {
        size: H,
        initial: Some(values(H, 47)),
    });
    p.steps[1].op = Op::MatMul {
        m: rows,
        k: C,
        n: H,
    };
    p.steps[4].op = Op::MatMul {
        m: rows,
        k: H,
        n: C,
    };
    for s in &mut p.steps[1..4] {
        s.len = rows * H;
        p.slots[s.dst].size = s.len;
    }
    p.steps[2].op = Op::Binary {
        kind: Binary::Add,
        shape: vec![rows, H],
        a: vec![0, 1],
        b: vec![H, 1],
    };
    p.steps[2].src = vec![bias, p.steps[1].dst];
    p.steps[3].op = Op::Map(Map::ErfGelu);
    let indices = ids.len();
    p.slots[INDEX] = Slot {
        size: indices,
        initial: Some(ids.to_vec()),
    };
    let g = p.steps.last_mut().unwrap();
    g.op = Op::Gather {
        width: tokens,
        inner: C,
        indices,
    };
    g.len = batch * indices * C;
    p.slots[g.dst].size = g.len;
    p.output_shapes[0][1] = indices;
    p
}

fn packed_ops(mut p: Plan) -> Result<(Plan, Vec<schedule::Launch>)> {
    let layouts = layout::fuse(&mut p);
    let (uses, counts) = fuse::consumers(&p);
    let mut p = storage::prepare(ImportedPlan(p))?;
    let (mut ops, _) = schedule::lower(&p, &[])?;
    layout::apply(&p, &mut ops, layouts);
    matrix::pack(&uses, &mut p, &mut ops);
    let ops = fuse::fuse(&counts, ops);
    Ok((p, ops))
}

#[test]
fn packed_selection_keeps_panel_math_and_skip_order() -> Result<()> {
    for (batch, tokens, ids) in [(1, 269, &[-1.][..]), (7, TOKENS, &[-1., 2., -1.])] {
        let (mut p, mut ops) = packed_ops(packed_tail(batch, tokens, ids))?;
        let uses = p.uses();
        fuse::select_panels(&mut p, &uses, &mut ops);
        let [pick, first, up, down, last] = &ops[..] else {
            panic!()
        };
        let m = (batch * ids.len()) as u32;
        assert_eq!(pick.entry, "gather");
        assert_eq!(&pick.buffers[..2], &[0, INDEX]);
        assert_eq!(first.buffers[0], pick.buffers[2]);
        assert_eq!(down.buffers[4], pick.buffers[2]);
        assert_eq!(last.buffers[3], p.outputs[0]);
        assert_eq!(
            up.params,
            [m, C as u32, H as u32, 0, 32 | schedule::ERF_GELU]
        );
        assert_eq!(down.params, [m, H as u32, C as u32, 0, 64]);
        for op in [first, last] {
            assert_eq!(op.blocks, m.div_ceil(4));
            assert_eq!(op.params[0], m);
        }
        for op in [up, down] {
            assert_eq!(op.entry, "matmul_panels_post");
            assert_eq!(op.blocks, m.div_ceil(16) * (op.params[2] / 32));
            assert_eq!(p.slots[op.buffers[5]].size, (m * op.params[2]) as usize);
        }
        let (ops, _) = matrix::split(ops, p.slots.len(), 32);
        abi::verify(&[KERNELS, TENSOR], &ops)?;
    }
    Ok(())
}

#[test]
fn packed_selection_rejects_shared_or_variable_data() -> Result<()> {
    let (base, mut ops) = packed_ops(packed_tail(2, TOKENS, &[-1., 1.]))?;
    assert_eq!(ops.len(), 5);
    let original = ops.iter().map(|op| op.buffers.clone()).collect::<Vec<_>>();
    for case in 0..11 {
        let mut p = base.clone();
        match case {
            0..=3 => p.outputs.push(*ops[case].buffers.last().unwrap()),
            4 => p.slots[INDEX].initial = None,
            5 => p.slots[INDEX].initial = Some(vec![0., TOKENS as f32]),
            6 => p.slots[INDEX].initial = Some(vec![1.5, 1.]),
            7 => p.slots[ops[0].buffers[1]].initial = None,
            8 => p.slots[ops[1].buffers[3]].initial = None,
            9 => ops[2].buffers[4] = ops[0].buffers[3],
            _ => ops[4].params[4] = 1,
        }
        let uses = p.uses();
        fuse::select_panels(&mut p, &uses, &mut ops);
        assert_eq!(ops[4].entry, "gather", "case {case}");
        ops[2].buffers[4] = original[2][4];
        assert!(ops.iter().zip(&original).all(|(op, b)| op.buffers == *b));
    }
    // Fusion can introduce a second reader after the original use counts
    // were collected. It must still be able to read every normalized row.
    let (mut plan, mut ops) = packed_ops(packed_tail(2, TOKENS, &[0.]))?;
    let uses = plan.uses();
    let rows = ops[0].buffers[3];
    let len = plan.slots[rows].size;
    let extra = plan.slots.len();
    plan.slots.push(Slot {
        size: len,
        initial: None,
    });
    ops.push(schedule::Launch {
        entry: "copy_vectors",
        threads: 256,
        blocks: len.div_ceil(1024) as u32,
        buffers: vec![rows, extra],
        params: vec![len as u32, C as u32, 0, 0, C as u32, C as u32],
        layout: None,
    });
    fuse::select_panels(&mut plan, &uses, &mut ops);
    assert_eq!(ops[4].entry, "gather");
    assert_eq!(plan.slots[rows].size, len);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device with SM80 or later"]
fn packed_selection_replays_exactly_against_all_rows() -> Result<()> {
    for (batch, tokens, ids) in [(1, 269, &[-1.][..]), (7, TOKENS, &[-1., 2., -1.])] {
        let p = packed_tail(batch, tokens, ids);
        let mut visible = p.clone();
        visible.outputs.push(p.steps[7].dst);
        visible.output_shapes.push(vec![batch, tokens, C]);
        let mut full = Cuda.compile_imported(ImportedPlan(visible))?;
        let mut short = Cuda.compile_imported(ImportedPlan(p))?;
        let size = batch * ids.len() * C;
        let output = || Tensor::from_array(([batch, ids.len(), C], vec![f32::NAN; size]));
        let all = Tensor::from_array(([batch, tokens, C], vec![f32::NAN; batch * tokens * C]))?;
        let (mut expected, mut actual) = ([output()?, all], [output()?]);
        for seed in [11, 23, 11] {
            let x = values(batch * tokens * C, seed);
            full.run(&x, &mut expected)?;
            short.run(&x, &mut actual)?;
            for (&a, &b) in expected[0].as_slice().iter().zip(actual[0].as_slice()) {
                assert!(a.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
    Ok(())
}
