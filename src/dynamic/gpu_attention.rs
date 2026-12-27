//! One transfer and one dispatch for a group of unmasked attention heads.
use super::*;
use crate::backend::{Op, Slot, Step};

// All inputs arrive at dispatch, so layers with the same dimensions can
// share one runner. Keep only the four most recently used shapes.
pub(super) type Cache = Vec<([usize; 5], Box<dyn Executable>)>;

pub(super) fn run(
    device: &Accelerator,
    cache: &mut Cache,
    dims @ [groups, m, k, tokens, n]: [usize; 5],
    scale: f32,
    inputs: [&[f32]; 3],
    out: &mut Vec<f32>,
) -> Result<()> {
    let len = size(&[groups, m, n])?;
    ensure!(
        groups > 0
            && m == tokens
            && (256..=1024).contains(&tokens)
            && k == n
            && (16..=32).contains(&n)
            && inputs.iter().all(|x| x.len() == len)
            && len * 3 < MAX_ELEMENTS,
        "invalid packed attention dimensions"
    );
    let input_len = 3 * len + 1;
    if let Some(i) = cache.iter().position(|(shape, _)| shape == &dims) {
        cache[i..].rotate_left(1);
    } else {
        if cache.len() == 4 {
            cache.remove(0);
        }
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
            output_shapes: vec![vec![groups, m, n]],
        })?;
        cache.push((dims, runner));
    }
    // Keep scale in the input so changing it does not invalidate the pipeline.
    let [q, kt, v] = inputs;
    cache
        .last_mut()
        .unwrap()
        .1
        .run_into(&[q, kt, v, &[scale]], out, len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_attention_is_internal_and_reuses_the_pipeline() -> Result<()> {
        struct Check(usize);
        impl Executable for Check {
            fn run(&mut self, input: &[f32], out: &mut [Tensor]) -> Result<()> {
                let len = out[0].as_slice().len();
                assert_eq!(len, self.0);
                for (i, chunk) in input.chunks_exact(len).enumerate() {
                    assert!(chunk.iter().all(|&x| x == input[0] + i as f32));
                }
                out[0].as_mut_slice()[0] = input[0] + input[3 * len];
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
                Ok(Box::new(Check(plan.slots[1].size)))
            }),
        };
        let mut cache = Cache::new();
        for (i, t) in [289, 257, 280, 300, 289, 302, 289, 257]
            .into_iter()
            .enumerate()
        {
            let base = i as f32;
            let scale = base * 0.125 - 0.5;
            let x: [_; 3] = std::array::from_fn(|j| vec![base + j as f32; t * 19]);
            let mut out = Vec::new();
            run(
                &device,
                &mut cache,
                [1, t, 19, t, 19],
                scale,
                x.each_ref().map(Vec::as_slice),
                &mut out,
            )?;
            assert_eq!(out[0], base + scale);
            assert!(cache.len() <= 4);
        }
        // The second 289 refreshes its runner, so 302 evicts 257.
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 6);
        Ok(())
    }

    #[test]
    #[ignore = "requires a WGPU adapter"]
    fn packed_attention_matches_cpu() -> Result<()> {
        use crate::backend::Backend;
        let device = crate::gpu::Wgpu.dynamic_device()?.accelerator.unwrap();
        let mut cache = Cache::new();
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
            attention::run(dims, 0.25, q, kt, v, &mut expected, &mut Scratch::default())?;
            let mut out = Vec::new();
            run(&device, &mut cache, dims, 0.25, [q, kt, v], &mut out)?;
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
