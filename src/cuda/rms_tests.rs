use super::{Cuda, fuse, schedule, storage};
use crate::{
    Result, Tensor,
    backend::{Backend, Binary, ImportedPlan, Op, Plan, Slot, Step},
};

// Five rows leave the final block with one active warp.
const SHAPE: [usize; 2] = [5, 384];
const LEN: usize = SHAPE[0] * SHAPE[1];

fn residual() -> Plan {
    let width = SHAPE[1];
    let empty = || Slot {
        size: LEN,
        initial: None,
    };
    let constant = |size| Slot {
        size,
        initial: Some((0..size).map(|i| (i % 41) as f32 / 13. - 1.).collect()),
    };
    Plan {
        slots: vec![empty(), constant(width), constant(LEN), empty(), empty()],
        input: 0,
        input_shape: SHAPE.to_vec(),
        outputs: vec![4],
        output_shapes: vec![SHAPE.to_vec()],
        steps: vec![
            Step {
                op: Op::RmsNorm {
                    width,
                    epsilon: 1e-5,
                },
                src: vec![0, 1],
                dst: 3,
                len: LEN,
            },
            Step {
                op: Op::Binary {
                    kind: Binary::Add,
                    shape: SHAPE.to_vec(),
                    a: vec![width, 1],
                    b: vec![width, 1],
                },
                src: vec![2, 3],
                dst: 4,
                len: LEN,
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
        let mut full = super::Program::build(&p, bound.device, ops, words, None)?;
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
