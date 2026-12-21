use super::*;
use crate::backend::attention::interleaved_plan as graph;

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * seed + i / 7) % 137) as f32 * 0.003 - 0.18)
        .collect()
}

fn matched(mut p: Plan) -> bool {
    let mut k = vec![Kernel::Generic; p.steps.len()];
    interleave(&mut p, &mut k);
    matches!(
        k.as_slice(),
        [Kernel::Generic, Kernel::Generic, Kernel::Interleaved(_)]
    ) && p.steps[2].src == [5, 2, 3]
        && p.steps[2].dst == 7
}

#[test]
fn keep_observable_values_and_nonmatching_strides() {
    let p = graph(2, 3, 201, 201, 1.);
    assert!(matched(p.clone()));
    for id in [4, 6] {
        let mut observed = p.clone();
        observed.outputs.push(id);
        assert!(!matched(observed));

        let mut shared = p.clone();
        let size = shared.slots[id].size;
        let dst = shared.slots.len();
        shared.slots.push(Slot {
            size,
            initial: None,
        });
        shared.steps.push(Step {
            op: Op::Map(Map::Abs),
            src: vec![id],
            dst,
            len: size,
        });
        let mut k = vec![Kernel::Generic; shared.steps.len()];
        interleave(&mut shared, &mut k);
        assert!(k.iter().all(|kernel| matches!(kernel, Kernel::Generic)));
    }
    for i in [1, 4] {
        let mut changed = p.clone();
        let Op::Permute { strides, .. } = &mut changed.steps[i].op else {
            unreachable!()
        };
        strides.swap(1, 2);
        assert!(!matched(changed));
    }
    assert!(!matched(graph(2, 3, 201, 1, 1.)));
    let mut k = vec![Kernel::Generic; p.steps.len()];
    k[1] = Kernel::Slice(1);
    let mut p = p;
    interleave(&mut p, &mut k);
    assert_eq!(p.steps.len(), 5);
}

#[test]
fn strided_values_match_explicit_layouts_across_samples_and_tails() -> Result<()> {
    if !is_x86_feature_detected!("avx512f") {
        return Ok(());
    }
    let cpu = Cpu { threads: 4 };
    for (batch, heads, t, q, scale) in [
        (2, 3, 201, 201, 1.),
        (3, 5, 129, 9, -0.125),
        (4, 6, 201, 201, 0.125),
        (1, 8, 320, 8, 0.25),
    ] {
        let p = graph(batch, heads, t, q, scale);
        assert!(matched(p.clone()));
        let mut explicit = cpu.compile(&p)?;
        let mut fused = cpu.compile_imported(ImportedPlan(p))?;
        let out = || {
            Tensor::from_array((
                [batch, q, heads, 64],
                vec![f32::NAN; batch * q * heads * 64],
            ))
        };
        let mut a = [out()?];
        let mut b = [out()?];
        for seed in [29, 37] {
            let input = values(batch * t * heads * 64, seed);
            explicit.run(&input, &mut a)?;
            fused.run(&input, &mut b)?;
            for (&u, &v) in a[0].as_slice().iter().zip(b[0].as_slice()) {
                assert_eq!(u.to_bits(), v.to_bits());
            }
        }
    }
    Ok(())
}
