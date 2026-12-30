use super::{Cuda, fuse, schedule, storage};
use crate::{
    Result, Tensor,
    backend::{Backend, Binary, Executable, ImportedPlan, Op, Plan, Slot, Step},
};

// Five rows leave the final block with one active warp.
const SHAPE: [usize; 2] = [5, 384];
const LEN: usize = SHAPE[0] * SHAPE[1];

fn residual() -> Plan {
    residual_at(SHAPE)
}

fn residual_at(shape: [usize; 2]) -> Plan {
    let len = shape[0] * shape[1];
    let width = shape[1];
    let empty = || Slot {
        size: len,
        initial: None,
    };
    let constant = |size| Slot {
        size,
        initial: Some((0..size).map(|i| (i % 41) as f32 / 13. - 1.).collect()),
    };
    Plan {
        slots: vec![empty(), constant(width), constant(len), empty(), empty()],
        input: 0,
        input_shape: shape.to_vec(),
        outputs: vec![4],
        output_shapes: vec![shape.to_vec()],
        steps: vec![
            Step {
                op: Op::RmsNorm {
                    width,
                    epsilon: 1e-5,
                },
                src: vec![0, 1],
                dst: 3,
                len,
            },
            Step {
                op: Op::Binary {
                    kind: Binary::Add,
                    shape: shape.to_vec(),
                    a: vec![width, 1],
                    b: vec![width, 1],
                },
                src: vec![2, 3],
                dst: 4,
                len,
            },
        ],
    }
}

fn lower(p: Plan) -> Result<Vec<schedule::Launch>> {
    let (_, counts) = fuse::consumers(&p);
    let plan = storage::prepare(ImportedPlan(p))?;
    Ok(fuse::fuse(&counts, schedule::lower(&plan, &[])?.0))
}

#[test]
fn rms_fuses_only_a_single_use_with_full_residual() -> Result<()> {
    let ops = lower(residual())?;
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].entry, "rms_norm_residual");
    // The fused launch reads the input directly and skips the normalized temporary.
    assert_eq!(ops[0].buffers, [0, 1, 2, 4]);
    let mut retained = residual();
    retained.outputs.push(3);
    retained.output_shapes.push(SHAPE.to_vec());
    let mut reversed = residual();
    reversed.steps[1].src.reverse();
    let mut broadcast = residual();
    broadcast.steps[1].src[0] = 1;
    if let Op::Binary { a, .. } = &mut broadcast.steps[1].op {
        a[0] = 0;
    }
    for p in [retained, reversed, broadcast] {
        assert_eq!(lower(p)?.len(), 2);
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn fused_rms_matches_separate_cuda_launches() -> Result<()> {
    let mut plain = Cuda.compile(&residual())?;
    let mut fused = Cuda.compile_imported(ImportedPlan(residual()))?;
    let mut expected = [Tensor::from_array((SHAPE, vec![f32::NAN; LEN]))?];
    let mut actual = [Tensor::from_array((SHAPE, vec![f32::NAN; LEN]))?];
    for seed in [3, 29] {
        let x: Vec<_> = (0..LEN)
            .map(|i| ((i * seed) % 97) as f32 / 17. - 2.)
            .collect();
        plain.run(&x, &mut expected)?;
        fused.run(&x, &mut actual)?;
        assert_eq!(actual[0].as_slice(), expected[0].as_slice());
    }
    Ok(())
}

const TOKENS: usize = 5;
const POSITIONS: usize = 7;

fn rotations(heads: &[usize], width: usize) -> Plan {
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let constant = |size, seed| Slot {
        size,
        initial: Some(
            (0..size)
                .map(|i| ((i * seed + 3) % 79) as f32 / 37. - 1.)
                .collect(),
        ),
    };
    let table = POSITIONS * (width / 2);
    let mut slots = vec![
        empty(TOKENS * heads[0] * width),
        // Exercise both clamps and repeated positions on distinct tokens.
        Slot {
            size: TOKENS,
            initial: Some(vec![-2., 4., 1., 40., 4.]),
        },
        constant(table, 11),
        constant(table, 17),
    ];
    let mut steps = Vec::new();
    let mut rotations = Vec::new();
    let mut outputs = Vec::new();
    let mut output_shapes = Vec::new();
    for (i, &heads) in heads.iter().enumerate() {
        let len = TOKENS * heads * width;
        let x = if i == 0 {
            0
        } else {
            slots.push(constant(len, 47));
            slots.len() - 1
        };
        let scale = slots.len();
        let tmp = scale + 1;
        let dst = scale + 2;
        slots.extend([constant(width, 13 + i), empty(len), empty(len)]);
        steps.push(Step {
            op: Op::RmsNorm {
                width,
                epsilon: if i == 0 { 1e-5 } else { 1e-6 },
            },
            src: vec![x, scale],
            dst: tmp,
            len,
        });
        rotations.push(Step {
            op: Op::RotaryEmbedding {
                heads,
                width,
                positions: POSITIONS,
            },
            src: vec![tmp, 1, 2, 3],
            dst,
            len,
        });
        outputs.push(dst);
        output_shapes.push(vec![1, TOKENS, heads, width]);
    }
    steps.extend(rotations);
    Plan {
        slots,
        input: 0,
        input_shape: output_shapes[0].clone(),
        steps,
        outputs,
        output_shapes,
    }
}

#[test]
fn rotations_require_private_normalized_rows_of_matching_width() -> Result<()> {
    for heads in [&[1][..], &[2, 5]] {
        let p = rotations(heads, 256);
        let ops = lower(p.clone())?;
        super::abi::verify(&[super::KERNELS, super::TENSOR], &ops)?;
        assert_eq!(ops.len(), heads.len());
        for (i, op) in ops.iter().enumerate() {
            let norm = &p.steps[i];
            let Op::RmsNorm { epsilon, .. } = norm.op else {
                unreachable!()
            };
            let rows = (TOKENS * heads[i]) as u32;
            assert_eq!(op.entry, "rms_rotary_embedding");
            assert_eq!((op.blocks, op.threads), (rows.div_ceil(4), 128));
            assert_eq!(
                op.buffers,
                [norm.src[0], norm.src[1], 1, 2, 3, p.outputs[i]]
            );
            assert_eq!(
                op.params,
                [rows, heads[i] as u32, POSITIONS as u32, epsilon.to_bits()]
            );
            let mut retained = p.clone();
            retained.outputs.push(norm.dst);
            retained.output_shapes.push(p.output_shapes[i].clone());
            let retained = lower(retained)?;
            assert!(
                retained
                    .iter()
                    .any(|op| op.entry == "rms_norm_unrolled" && op.buffers[2] == norm.dst)
            );
        }
    }
    assert_eq!(lower(rotations(&[3], 128))?.len(), 2);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn normalized_rotations_match_separate_launches_bitwise() -> Result<()> {
    for heads in [&[3][..], &[1, 5]] {
        let p = rotations(heads, 256);
        let n = p.slots[p.input].size;
        let outputs = || {
            p.output_shapes
                .iter()
                .map(|shape| {
                    Tensor::from_array((shape.clone(), vec![f32::NAN; shape.iter().product()]))
                })
                .collect::<Result<Vec<_>>>()
        };
        let (mut reference, mut actual) = (outputs()?, outputs()?);
        let mut plain = Cuda.compile(&p)?;
        let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
        for seed in [3, 29, 3] {
            let x: Vec<_> = (0..n)
                .map(|i| ((i * seed) % 97) as f32 / 17. - 2.)
                .collect();
            plain.run(&x, &mut reference)?;
            fused.run(&x, &mut actual)?;
            for (j, (a, b)) in reference.iter().zip(&actual).enumerate() {
                for (i, (&x, &y)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
                    assert!(x.is_finite());
                    assert_eq!(x.to_bits(), y.to_bits(), "heads={heads:?}, output {j}[{i}]");
                }
            }
        }
    }
    Ok(())
}

fn layer(width: usize) -> Plan {
    let rows = 5; // Only the first warp in the last block has a row.
    let len = rows * width;
    let vector = |seed| Slot {
        size: width,
        initial: Some(
            (0..width)
                .map(|i| ((i * seed) % 47) as f32 / 31. - 0.6)
                .collect(),
        ),
    };
    let empty = || Slot {
        size: len,
        initial: None,
    };
    Plan {
        slots: vec![empty(), vector(11), vector(17), empty()],
        input: 0,
        input_shape: vec![rows, width],
        outputs: vec![3],
        output_shapes: vec![vec![rows, width]],
        steps: vec![Step {
            op: Op::LayerNorm {
                width,
                epsilon: 1e-5,
            },
            src: vec![0, 1, 2],
            dst: 3,
            len,
        }],
    }
}

#[test]
fn short_layer_norm_respects_width_and_segment_limits() -> Result<()> {
    for (width, entry) in [
        (128, "layer_norm_short"),
        (256, "layer_norm_short"),
        (352, "layer_norm"),
        (384, "layer_norm_short"),
        (512, "layer_norm_unrolled"),
        (1024, "layer_norm_unrolled"),
        (1152, "layer_norm"),
    ] {
        let ops = lower(layer(width))?;
        assert_eq!(
            (ops[0].entry, ops[0].blocks, ops[0].threads),
            (entry, 2, 128)
        );
        super::abi::verify(&[super::KERNELS], &ops)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn short_layer_norm_matches_full_cuda_bitwise() -> Result<()> {
    for width in [128, 256, 384] {
        let p = layer(width);
        let mut short = Cuda.compile(&p)?;
        let (mut ops, words) = schedule::lower(&p, &[])?;
        assert_eq!(ops[0].entry, "layer_norm_short");
        ops[0].entry = "layer_norm_unrolled";
        let bound = super::load()?;
        let mut full = super::Program::build(&p, bound.device, ops, words)?;
        let len = p.slots[0].size;
        let output = || Tensor::from_array(([5, width], vec![f32::NAN; len]));
        let (mut expected, mut actual) = ([output()?], [output()?]);
        for seed in [11, 37] {
            let mut x: Vec<_> = (0..len)
                .map(|i| ((i * seed + i / 13) % 173) as f32 / 19. - 4.)
                .collect();
            x[..width].fill(-0.);
            x[width..2 * width].fill(3.125);
            full.run(&x, &mut expected)?;
            short.run(&x, &mut actual)?;
            for (a, b) in actual[0].as_slice().iter().zip(expected[0].as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits(), "width {width}");
            }
        }
    }
    Ok(())
}

// Keep this independent of the importer's own LayerNormalization operator.
fn decomposition(batch: usize, tokens: usize, width: usize) -> Plan {
    use crate::backend::{Map, Reduction};
    let rows = batch * tokens;
    let len = rows * width;
    let mut p = layer(width);
    p.input_shape = vec![batch, tokens, width];
    p.output_shapes = vec![p.input_shape.clone()];
    p.slots[0].size = len;
    p.slots[3].size = len;
    for v in [2., 1e-5] {
        p.slots.push(Slot {
            size: 1,
            initial: Some(vec![v]),
        });
    }
    for size in [rows, len, len, rows, rows, rows, len, len] {
        p.slots.push(Slot {
            size,
            initial: None,
        });
    }
    let mean = || Op::Reduce {
        kind: Reduction::Mean,
        width,
        inner: 1,
    };
    let by = |kind, b| Op::Binary {
        kind,
        shape: vec![batch, tokens, width],
        a: vec![tokens * width, width, 1],
        b,
    };
    let step = |op, src, dst, len| Step { op, src, dst, len };
    let shift = Op::Binary {
        kind: Binary::Add,
        shape: vec![rows],
        a: vec![1],
        b: vec![0],
    };
    p.steps = vec![
        step(mean(), vec![0], 6, rows),
        step(by(Binary::Sub, vec![tokens, 1, 0]), vec![0, 6], 7, len),
        step(by(Binary::Pow, vec![0; 3]), vec![7, 4], 8, len),
        step(mean(), vec![8], 9, rows),
        step(shift, vec![9, 5], 10, rows),
        step(Op::Map(Map::Sqrt), vec![10], 11, rows),
        step(by(Binary::Div, vec![tokens, 1, 0]), vec![7, 11], 12, len),
        step(by(Binary::Mul, vec![0, 0, 1]), vec![12, 1], 13, len),
        step(by(Binary::Add, vec![0, 0, 1]), vec![13, 2], 3, len),
    ];
    p
}

fn lower_decomposition(p: &Plan) -> Result<Vec<schedule::Launch>> {
    let (uses, counts) = fuse::consumers(p);
    let (ops, words) = schedule::lower(p, &[])?;
    let mut ops = fuse::fuse(&counts, ops);
    fuse::decomposed_norms(p, &uses, &words, &mut ops);
    Ok(ops)
}

#[test]
fn decomposed_norm_needs_private_values_and_exact_broadcasts() -> Result<()> {
    for (batch, tokens, width, entry) in [
        (1, 1, 2, "decomposed_norm_short"),
        (1, 5, 65, "decomposed_norm_short"),
        (2, 3, 384, "decomposed_norm_short"),
        (2, 5, 385, "decomposed_norm_full"),
        (2, 3, 1024, "decomposed_norm_full"),
    ] {
        let ops = lower_decomposition(&decomposition(batch, tokens, width))?;
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].entry, entry);
        assert_eq!(ops[0].buffers, [0, 1, 2, 3]);
        let rows = (batch * tokens) as u32;
        assert_eq!((ops[0].blocks, ops[0].threads), (rows.div_ceil(4), 128));
        assert_eq!(ops[0].params, [rows, width as u32, 1e-5f32.to_bits()]);
        super::abi::verify(&[super::KERNELS], &ops)?;
    }
    let plan = || decomposition(2, 3, 65);
    let unchanged = |p: Plan| -> Result<()> {
        assert!(lower_decomposition(&p)?.len() >= 8);
        Ok(())
    };
    unchanged(decomposition(2, 3, 1025))?;
    for id in 6..=13 {
        let mut p = plan();
        p.outputs.push(id);
        p.output_shapes.push(vec![p.slots[id].size]);
        unchanged(p)?;
    }
    for step in [1, 6] {
        let mut p = plan();
        let Op::Binary { b, .. } = &mut p.steps[step].op else {
            unreachable!()
        };
        *b = vec![1, 2, 0]; // Same number of rows, different batch stride.
        unchanged(p)?;
    }
    let mut p = plan();
    p.slots[4].initial = Some(vec![2.0f32.next_up()]);
    unchanged(p)?;
    let mut p = plan();
    p.steps[6].src[0] = 0;
    unchanged(p)?;
    for dst in [4, 5] {
        let mut p = plan();
        p.slots[dst].initial = None;
        p.steps.insert(
            0,
            Step {
                op: Op::GlobalAveragePool {
                    spatial: p.slots[0].size,
                },
                src: vec![0],
                dst,
                len: 1,
            },
        );
        unchanged(p)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn decomposed_norm_matches_separate_cuda_launches_bitwise() -> Result<()> {
    for (batch, tokens, width) in [
        (1, 1, 31),
        (1, 5, 163),
        (2, 3, 384),
        (2, 5, 481),
        (1, 3, 1024),
    ] {
        let p = decomposition(batch, tokens, width);
        assert_eq!(lower_decomposition(&p)?.len(), 1);
        let mut plain = Cuda.compile(&p)?;
        let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
        let len = batch * tokens * width;
        let output = || Tensor::from_array(([batch, tokens, width], vec![f32::NAN; len]));
        let (mut reference, mut actual) = ([output()?], [output()?]);
        for seed in [11, 37] {
            let mut x: Vec<_> = (0..len)
                .map(|i| ((i * seed + i / 13) % 173) as f32 / 19. - 4.)
                .collect();
            if len >= 3 * width {
                x[..width].fill(-0.);
                x[width..2 * width].fill(3.125);
                x[2 * width] = 33_554_432.;
                x[2 * width + 32] = 1.;
                x[2 * width + 64] = -33_554_432.;
            }
            plain.run(&x, &mut reference)?;
            fused.run(&x, &mut actual)?;
            for (a, b) in actual[0].as_slice().iter().zip(reference[0].as_slice()) {
                assert!(b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits(), "width {width}");
            }
        }
    }
    Ok(())
}

fn rms_pair_plan(width: usize) -> Plan {
    let mut p = residual_at([5, width]);
    // At zero input these two rows distinguish rounding the first square
    // instead of the second, and splitting the final fused multiply-add.
    let skip = p.slots[2].initial.as_mut().unwrap();
    for (row, col) in [(0, 32), (width, width - 32)] {
        skip[row..row + width].fill(0.);
        skip[row] = 0.1;
        skip[row + col] = 0.27;
    }
    p.slots.push(Slot {
        size: width,
        initial: Some((0..width).map(|j| (j % 17) as f32 * 0.125 - 1.).collect()),
    });
    p.slots.push(Slot {
        size: 5 * width,
        initial: None,
    });
    p.steps.push(Step {
        op: Op::RmsNorm {
            width,
            epsilon: 1e-6,
        },
        src: vec![4, 5],
        dst: 6,
        len: 5 * width,
    });
    p.outputs.push(6);
    p.output_shapes.push(vec![5, width]);
    p
}

#[test]
fn rms_pair_preserves_outputs_and_requires_matching_rows() -> Result<()> {
    let split = |ops| super::matrix::split(ops, 7, 32).0;
    for width in [128, 768, 1024] {
        let ops = split(lower(rms_pair_plan(width))?);
        let [op] = ops.as_slice() else {
            panic!("expected one launch")
        };
        assert_eq!(op.entry, "rms_norm_next");
        assert_eq!(op.buffers, [0, 1, 2, 5, 4, 6]);
        assert_eq!(
            op.params,
            [5, width as u32, 1e-5f32.to_bits(), 1e-6f32.to_bits()]
        );
        super::abi::verify(&[super::KERNELS], &ops)?;
    }
    for (arg, slot) in [(0, 0), (1, 4), (2, 1), (2, 4)] {
        let mut bad = lower(rms_pair_plan(768))?;
        bad[1].buffers[arg] = slot;
        assert_eq!(split(bad).len(), 2);
    }
    let mut bad = lower(rms_pair_plan(768))?;
    bad[1].params[..2].copy_from_slice(&[15, 256]);
    assert_eq!(split(bad).len(), 2);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn both_rms_pair_outputs_match_separate_cuda_steps() -> Result<()> {
    for width in [128, 768, 1024] {
        let p = rms_pair_plan(width);
        let mut plain = Cuda.compile(&p)?;
        let mut fused = Cuda.compile_imported(ImportedPlan(p))?;
        let blank = || Tensor::from_array(([5, width], vec![f32::NAN; 5 * width]));
        let mut expected = [blank()?, blank()?];
        let mut actual = [blank()?, blank()?];
        for seed in [11, 37] {
            let mut x: Vec<_> = (0..5 * width)
                .map(|i| ((i * seed + i / 7) % 97) as f32 * 0.031 - 1.)
                .collect();
            x[..2 * width].fill(0.);
            plain.run(&x, &mut expected)?;
            fused.run(&x, &mut actual)?;
            // The unrolled kernels share a reduction helper. Check its
            // operation order independently on the two sparse rows.
            let (a, b) = (0.1f32, 0.27f32);
            for (row, sum) in [a.mul_add(a, b * b), b.mul_add(b, a * a)]
                .into_iter()
                .enumerate()
            {
                let inv = 1. / (sum / width as f32 + 1e-6).sqrt();
                assert_eq!(actual[1].as_slice()[row * width], -a * inv);
            }
            for (reference, result) in expected.iter().zip(&actual) {
                for (&u, &v) in reference.as_slice().iter().zip(result.as_slice()) {
                    assert!(u.is_finite());
                    assert_eq!(u.to_bits(), v.to_bits());
                }
            }
        }
    }
    Ok(())
}
