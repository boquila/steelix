use super::{Cuda, KERNELS, abi, schedule};
use crate::{
    Result, Tensor,
    backend::{Backend, ImportedPlan, KvCache, Op, Plan, Slot, Step},
    cpu::Cpu,
};

// Three query heads share each KV head. The only live input is the
// per-sample last index, so replay must replace all previously valid rows.
fn graph(tokens: usize, total: usize, width: usize, window: usize, softcap: f32) -> Plan {
    let (batch, heads, kv) = (3, 6, 2);
    let cache = KvCache {
        tokens,
        total,
        heads: kv,
        width,
    };
    let full = batch * kv * total * width;
    let new = batch * kv * tokens * width;
    let len = batch * heads * tokens * width;
    let empty = |size| Slot {
        size,
        initial: None,
    };
    let data = |size, seed| Slot {
        size,
        initial: Some(
            (0..size)
                .map(|i| ((i * seed + i / 7) % 97) as f32 / 96. - 0.5)
                .collect(),
        ),
    };
    let append = |past, current, dst| Step {
        op: Op::CacheAppend(cache),
        src: vec![past, current, 0],
        dst,
        len: full,
    };
    Plan {
        slots: vec![
            empty(batch),
            data(len, 7),
            data(full - new, 11),
            data(new, 13),
            data(full - new, 17),
            data(new, 19),
            empty(full),
            empty(full),
            empty(len),
        ],
        steps: vec![
            append(2, 3, 6),
            append(4, 5, 7),
            Step {
                op: Op::CausalAttention {
                    cache,
                    heads,
                    scale: 0.25,
                    window,
                    softcap,
                },
                src: vec![1, 6, 7, 0],
                dst: 8,
                len,
            },
        ],
        input: 0,
        input_shape: vec![batch],
        outputs: vec![8, 6, 7],
        output_shapes: vec![
            vec![batch, tokens, heads, width],
            vec![batch, kv, total, width],
            vec![batch, kv, total, width],
        ],
    }
}

#[test]
fn cache_launches_cover_tail_channels_and_pass_the_original_lengths() -> Result<()> {
    let p = graph(3, 263, 37, 258, 0.5);
    let (ops, words) = schedule::lower(&p, &[])?;
    abi::verify(&[KERNELS], &ops)?;
    assert!(words.is_empty());
    assert_eq!(ops.len(), 3);
    assert_eq!(
        (ops[0].entry, ops[0].blocks, ops[0].threads),
        ("cache_append", 229, 256)
    );
    assert_eq!(ops[0].params, [58_386, 3, 263, 2, 37]);
    assert_eq!(ops[1].buffers, [4, 5, 0, 7]);
    assert_eq!(
        (ops[2].entry, ops[2].blocks, ops[2].threads),
        ("causal_attention", 54, 256)
    );
    assert_eq!(ops[2].buffers, [1, 6, 7, 0, 8]);
    assert_eq!(
        ops[2].params,
        [3, 263, 6, 2, 37, 258, 0.25f32.to_bits(), 0.5f32.to_bits()]
    );
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn cached_attention_replays_changing_lengths_against_cpu() -> Result<()> {
    for p in [
        graph(1, 17, 64, 17, 0.),
        graph(3, 263, 37, 258, 0.5),
        graph(3, 8, 259, 2, 1.),
    ] {
        let buffers = || {
            p.output_shapes
                .iter()
                .map(|shape| {
                    Tensor::from_array((shape.clone(), vec![f32::NAN; shape.iter().product()]))
                })
                .collect::<Result<Vec<_>>>()
        };
        let (mut expected, mut actual) = (buffers()?, buffers()?);
        let mut cpu = Cpu { threads: 1 }.compile(&p)?;
        let mut cuda = Cuda.compile_imported(ImportedPlan(p))?;
        for lengths in [[262., 6., 0.], [-1., 1., 4.], [2., 262., 6.]] {
            cpu.run(&lengths, &mut expected)?;
            cuda.run(&lengths, &mut actual)?;
            for (i, (a, b)) in expected.iter().zip(&actual).enumerate() {
                for (&x, &y) in a.as_slice().iter().zip(b.as_slice()) {
                    if i == 0 {
                        assert!((x - y).abs() <= 2e-5 * (1. + x.abs()), "CPU {x}, CUDA {y}");
                    } else {
                        assert_eq!(x.to_bits(), y.to_bits());
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn padded_logits_count_but_padded_values_are_never_read() -> Result<()> {
    let mut p = graph(3, 4, 1, 4, 0.);
    for (id, value) in [(3, 0.), (5, 6.)] {
        for sample in p.slots[id].initial.as_mut().unwrap().as_chunks_mut::<6>().0 {
            sample[..2].fill(value);
            sample[2..].fill(f32::NAN);
        }
    }
    p.outputs.truncate(1);
    p.output_shapes.truncate(1);
    let mut out = [Tensor::from_array(([3, 3, 6, 1], vec![f32::NAN; 54]))?];
    Cuda.compile_imported(ImportedPlan(p))?
        .run(&[0.; 3], &mut out)?;
    for (i, &x) in out[0].as_slice().iter().enumerate() {
        assert_eq!(x, [6., 3., 2.][i / 6 % 3]);
    }
    Ok(())
}
