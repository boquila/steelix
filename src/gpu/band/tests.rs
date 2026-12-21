use super::*;
use crate::backend::Step;

#[test]
fn bounded_intervals_cover_empty_and_end_columns() {
    let (k, n) = (233, 19);
    let mut b = vec![0.; k * n];
    for i in 1..n {
        b[(k - i) * n + i] = i as f32;
        b[(k - i - 3) * n + i] = -(i as f32);
    }
    let packed = columns(k, n, &b).unwrap();
    let width = packed.len() / n - 1;
    assert_eq!(width, 4);
    for col in 0..n {
        let start = packed[col] as usize;
        for t in 0..k {
            let v = if (start..start + width).contains(&t) {
                packed[n * (1 + t - start) + col]
            } else {
                0.
            };
            assert_eq!(v, b[n * t + col]);
        }
    }
    let (s, grid) = shader([65536, k, n, width]);
    assert_eq!(grid, [65535, 2]);
    let m = wgpu::naga::front::wgsl::parse_str(&s).unwrap();
    use wgpu::naga::valid;
    valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
        .validate(&m)
        .unwrap();
    b[1] = -0.0;
    assert!(columns(k, n, &b).is_none());
    b[1] = 0.1;
    assert!(columns(k, n, &b).is_none());
}

const M: usize = 49;
const K: usize = 259;
const N: usize = 35;

fn graph() -> Plan {
    let (m, k, n) = (M, K, N);
    let mut b = vec![0.; k * n];
    for c in 1..n {
        let at = (c * 29) % (k - 11);
        for j in 0..11 {
            b[(at + j) * n + c] = (j as f32 - 5.) / 12.;
        }
    }
    b[0] = 2f32.powi(-100);
    Plan {
        slots: vec![
            Slot {
                size: m * k,
                initial: None,
            },
            Slot {
                size: k * n,
                initial: Some(b),
            },
            Slot {
                size: m * n,
                initial: None,
            },
        ],
        input: 0,
        outputs: vec![2],
        input_shape: vec![m, k],
        output_shapes: vec![vec![m, n]],
        steps: vec![Step {
            op: Op::MatMul { m, k, n },
            src: vec![0, 1],
            dst: 2,
            len: m * n,
        }],
    }
}

#[test]
fn pack_only_full_products_with_private_weights() {
    let p = graph();
    let mut shared = p.clone();
    shared.outputs.push(1);
    shared.output_shapes.push(vec![K, N]);
    let users = shared.uses();
    assert!(pack(&mut shared, &users).is_empty());
    assert_eq!(shared.slots[1].initial, p.slots[1].initial);
    for id in [0, 2] {
        let mut partial = p.clone();
        partial.slots[id].size += 1;
        assert!(pack(&mut partial, &p.uses()).is_empty());
    }
    let mut batched = p.clone();
    batched.steps[0].len *= 2;
    batched.slots[1]
        .initial
        .as_mut()
        .unwrap()
        .extend_from_within(..);
    batched.slots[1].size *= 2;
    assert!(pack(&mut batched, &p.uses()).is_empty());
    let mut optimized = p.clone();
    let users = p.uses();
    assert_eq!(pack(&mut optimized, &users), [0]);
    let mut cmd = Command::new(&optimized.steps[0]);
    bind(&mut cmd, &optimized.slots);
    assert!(matches!(cmd.kernel, Kernel::Banded([M, K, N, 11])));
}

#[test]
#[ignore = "requires a WGPU adapter"]
fn sparse_columns_keep_nonfinite_inputs_and_signed_zeros() -> crate::Result<()> {
    use crate::{
        backend::{Backend, ImportedPlan},
        gpu::Wgpu,
        value::Tensor,
    };
    let (m, k, n) = (M, K, N);
    let p = graph();
    let b = p.slots[1].initial.clone().unwrap();
    let mut exec = Wgpu.compile_imported(ImportedPlan(p))?;
    let mut out = Tensor::from_array(([M, N], vec![0.; M * N]))?;
    for pass in 0..2 {
        let mut x: Vec<_> = (0..m * k)
            .map(|p| ((p * 13) % 79) as f32 / 64. - 0.5)
            .collect();
        x[4 * k..5 * k].fill(1.);
        x[4 * k] = -2f32.powi(-100);
        // The small product may round to -0 in an FMA. Keep the rest
        // of the stored span negative. Only an omitted +0 resets it.
        x[4 * k + 1..4 * k + 11].fill(-1.);
        if pass == 0 {
            x[29] = f32::INFINITY;
            x[k] = f32::NAN;
            x[3 * k - 1] = f32::NEG_INFINITY;
        }
        exec.run(&x, std::slice::from_mut(&mut out))?;
        assert_eq!(out.as_slice()[4 * n].to_bits(), 0);
        for (i, &actual) in out.as_slice().iter().enumerate() {
            let expected = (0..k).fold(0.0, |v, j| x[(i / n) * k + j].mul_add(b[j * n + i % n], v));
            assert!(
                expected == actual
                    || expected.is_nan() && actual.is_nan()
                    || (expected - actual).abs() < 2e-6,
                "index {i}: got {actual}, expected {expected}"
            );
        }
    }
    Ok(())
}
