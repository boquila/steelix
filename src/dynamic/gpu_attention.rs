//! One transfer and one dispatch for a group of unmasked attention heads.
use super::*;
use crate::backend::{Op, Slot, Step};

pub(super) type Cache = Option<([usize; 5], Box<dyn Executable>)>;

pub(super) fn run(
    device: &Accelerator,
    cache: &mut Cache,
    dims @ [groups, m, k, tokens, n]: [usize; 5],
    scale: f32,
    inputs: [&[f32]; 3],
    out: &mut Tensor,
) -> Result<()> {
    let len = size(&[groups, m, n])?;
    ensure!(
        groups > 0
            && m == tokens
            && (256..=1024).contains(&tokens)
            && k == n
            && (16..=32).contains(&n)
            && inputs.iter().all(|x| x.len() == len)
            && out.as_slice().len() == len
            && len * 3 < MAX_ELEMENTS,
        "invalid packed attention dimensions"
    );
    let input_len = 3 * len + 1;
    if cache.as_ref().is_none_or(|(shape, _)| shape != &dims) {
        let slot = |size| Slot {
            size,
            initial: None,
        };
        let runner = (device.compile)(Plan {
            slots: vec![slot(input_len), slot(len)],
            steps: vec![Step {
                op: Op::MultiHeadAttention {
                    batch: groups,
                    tokens,
                    heads: 1,
                    kv_heads: 1,
                    width: n,
                    scale: 1.,
                },
                src: vec![0],
                dst: 1,
                len,
            }],
            input: 0,
            input_shape: vec![input_len],
            outputs: vec![1],
            output_shapes: vec![out.shape().to_vec()],
        })?;
        *cache = Some((dims, runner));
    }
    // Keep scale in the input so changing it does not invalidate the pipeline.
    let [q, kt, v] = inputs;
    cache
        .as_mut()
        .unwrap()
        .1
        .run_parts(&[q, kt, v, &[scale]], std::slice::from_mut(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_attention_is_internal_and_reuses_the_pipeline() -> Result<()> {
        struct Check;
        impl Executable for Check {
            fn run(&mut self, input: &[f32], out: &mut [Tensor]) -> Result<()> {
                let len = out[0].as_slice().len();
                for (i, chunk) in input.chunks_exact(len).enumerate() {
                    assert!(chunk.iter().all(|&x| x == i as f32));
                }
                out[0].as_mut_slice()[0] = input[3 * len];
                Ok(())
            }
        }
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls = count.clone();
        let device = Accelerator {
            name: String::new(),
            compile: Box::new(move |plan| {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                assert!(plan.direct_io().is_err());
                assert_eq!(plan.slots.len(), 2);
                Ok(Box::new(Check))
            }),
        };
        let mut cache = None;
        for (t, scale) in [(289, -0.5), (289, 0.2), (257, 0.125)] {
            let x: [_; 3] = std::array::from_fn(|i| vec![i as f32; t * 19]);
            let mut out = Tensor::from_array(([1, t, 19], vec![0.; t * 19]))?;
            run(
                &device,
                &mut cache,
                [1, t, 19, t, 19],
                scale,
                x.each_ref().map(Vec::as_slice),
                &mut out,
            )?;
            assert_eq!(out.as_slice()[0], scale);
        }
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 2);
        Ok(())
    }

    #[test]
    #[ignore = "requires a WGPU adapter"]
    fn packed_attention_matches_cpu() -> Result<()> {
        use crate::backend::Backend;
        let device = crate::gpu::Wgpu.dynamic_device()?.accelerator.unwrap();
        for (t, width) in [(257, 19), (1024, 18)] {
            let dims = [2, t, width, t, width];
            let len = 2 * t * width;
            let x: [Vec<f32>; 3] = std::array::from_fn(|s| {
                (0..len)
                    .map(|i| ((i * (11 + s) % 97) as f32 - 40.) / 64.)
                    .collect()
            });
            let [q, kt, v] = x.each_ref().map(Vec::as_slice);
            let mut expected = vec![0.; len];
            attention::run(dims, 0.25, q, kt, v, &mut expected)?;
            let mut out = Tensor::from_array(([2, t, width], vec![0.; len]))?;
            run(&device, &mut None, dims, 0.25, [q, kt, v], &mut out)?;
            assert!(
                out.as_slice()
                    .iter()
                    .zip(expected)
                    .all(|(&x, y)| (x - y).abs() < 2e-5)
            );
        }
        Ok(())
    }
}
