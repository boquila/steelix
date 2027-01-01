use super::*;
use crate::cuda::{Program, TENSOR, abi, guarded, load, synchronized};

#[test]
fn guarded_panels_reserve_one_trailer_and_four_flags_per_row_tile() -> Result<()> {
    let (m, k, n) = (129, 1024, 1024);
    for shared in [false, true] {
        let mut p = product(m, k, n);
        if shared {
            p.outputs.push(1);
            p.output_shapes.push(vec![k, n]);
        }
        let (mut ops, _) = schedule::lower(&p, &[])?;
        matrix::pack(&p.uses(), &mut p, &mut ops);
        let (mut ops, _) = matrix::split(ops, p.slots.len(), 1);
        let scratch = guarded::prepare(&mut p, &mut ops);
        if shared {
            assert_eq!(scratch, 0);
            assert_eq!(p.slots[1].size, k * n);
            assert!(ops.iter().all(|op| !op.tensor()));
        } else {
            assert_eq!(scratch, 4 * m.div_ceil(16));
            assert_eq!(p.slots[1].size, k * n / 2 + n / 32);
            assert_eq!(ops.len(), 2);
            assert_eq!(ops[0].entry, "panel_error");
            assert_eq!(ops[1].entry, "matmul_panels_checked");
            assert_eq!(ops[0].buffers, [0, p.slots.len()]);
            assert_eq!(ops[1].buffers, [0, 1, 0, 0, p.slots.len(), 2]);
            abi::verify(&[TENSOR], &ops)?;
            assert_eq!(guarded::prepare(&mut p, &mut ops), 0);
            assert_eq!(p.slots[1].size, k * n / 2 + n / 32);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device, compute capability 8.0+"]
fn guarded_upload_keeps_rejected_panels_and_replay_weights_bit_exact() -> Result<()> {
    use crate::backend::Executable;
    let bound = load()?;
    if bound.device.ctx.compute_capability()? < (8, 0) {
        return Ok(());
    }
    let (m, k, n) = (129, 1024, 1024);
    let mut p = product(m, k, n);
    let w = p.slots[1].initial.as_mut().unwrap();
    w.fill(0.);
    for col in [0, 64] {
        w[col] = 1.;
        w[n + col] = -0.;
    }
    // At inverse 2^-15 the first small weight becomes the least FP16
    // subnormal. One extra BF16 bit disqualifies the entire second tile.
    w[(k - 1) * n + 63] = f32::from_bits(0xac00_0000);
    w[(k - 1) * n + 127] = f32::from_bits(0xac01_0000);
    w[128] = -0.;
    let (mut ops, words) = schedule::lower(&p, &[])?;
    matrix::pack(&p.uses(), &mut p, &mut ops);
    let (mut ops, scratch) = matrix::split(ops, p.slots.len(), 1);
    let scratch = scratch.max(guarded::prepare(&mut p, &mut ops));
    assert_eq!(ops[1].entry, "matmul_panels_checked");
    let mut program = Program::upload(&p, bound.device, ops, words, scratch)?;
    let snapshot = |program: &Program| -> Result<Vec<u32>> {
        let mut data = vec![0.; p.slots[1].size];
        synchronized(&program.stream, || {
            program
                .stream
                .memcpy_dtoh(&program.slots.view(1), &mut data)?;
            Ok(())
        })?;
        Ok(data.into_iter().map(f32::to_bits).collect())
    };
    let initial = snapshot(&program)?;
    let base = k * n / 2;
    assert_eq!(initial[0], 0x8000_7800);
    assert_eq!(initial[base - n + 63], 0x8001_0000);
    assert_eq!(initial[64], 0x8000_3f80);
    assert_eq!(initial[base - n + 127], 0xac01_0000);
    assert_eq!(initial[128], 0x0000_8000);
    assert_eq!(initial[base + 1], 2.0_f32.powi(-15).to_bits());
    assert_eq!(&initial[base + 2..base + 4], &[(-1.0f32).to_bits(), 0]);
    let mut output = [Tensor::from_array(([m, n], vec![f32::NAN; m * n]))?];
    let mut input = vec![0.; m * k];
    for x in [1., 65., -0.5] {
        for row in input.chunks_exact_mut(k) {
            row[0] = x;
            row[k - 1] = 1.;
        }
        program.run(&input, &mut output)?;
        for row in output[0].as_slice().chunks_exact(n) {
            assert_eq!((row[0], row[64]), (x, x));
            assert_eq!(row[63].to_bits(), 0xac00_0000);
            assert_eq!(row[127].to_bits(), 0xac01_0000);
        }
    }
    assert_eq!(initial, snapshot(&program)?);
    Ok(())
}

#[test]
fn guarded_products_require_a_small_static_bias_or_no_bias() -> Result<()> {
    let (m, k, n) = (145, 1024, 1152);
    for (bias, change) in [
        (Some(8.), true),
        (Some(-8.1), false),
        (Some(f32::NAN), false),
        (None, false),
    ] {
        let mut p = product(m, k, n);
        p.slots[1].initial.as_mut().unwrap().fill(0.125);
        let (mut launches, _) = schedule::lower(&p, &[])?;
        matrix::pack(&p.uses(), &mut p, &mut launches);
        let (mut launches, _) = matrix::split(launches, p.slots.len(), 2);
        let b = p.slots.len();
        p.slots.push(Slot {
            size: n,
            initial: bias.map(|x| vec![x; n]),
        });
        let op = &mut launches[0];
        assert_eq!(op.entry, "matmul_panels_wide");
        op.params[3] = schedule::GELU;
        op.buffers[2] = b;
        let words = guarded::prepare(&mut p, &mut launches);
        assert_eq!(launches.len(), 1 + usize::from(change));
        if change {
            assert_eq!(words, 4 * m.div_ceil(16));
            assert_eq!(launches[0].entry, "panel_error");
            assert_eq!(launches[1].entry, "matmul_panels_checked");
            assert_eq!(launches[0].buffers[1], launches[1].buffers[4]);
            assert_eq!(p.slots[1].size, k * n / 2 + n / 32);
        } else {
            assert_eq!(words, 0);
            assert_eq!(launches[0].entry, "matmul_panels_wide");
            assert_eq!(p.slots[1].size, k * n / 2);
        }
        abi::verify(&[TENSOR], &launches)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn guarded_projection_rechecks_cancellation_and_nonfinite_values_on_replay() -> Result<()> {
    if load()?.device.ctx.compute_capability()? < (8, 0) {
        return Ok(());
    }
    let (m, k, n) = (1537, 1024, 1536);
    let mut p = product(m, k, n);
    let w = p.slots[1].initial.as_mut().unwrap();
    w.fill(0.);
    for col in 0..n {
        for base in [0, 16] {
            w[base * n + col] = if col % 128 < 64 { 16. } else { 1. / 64. };
            w[(base + 1) * n + col] = 1.;
            w[(base + 2) * n + col] = 1.;
        }
    }
    let mut gpu = Cuda.compile_imported(ImportedPlan(p))?;
    let mut out = [Tensor::from_array(([m, n], vec![0.; m * n]))?];
    for scale in [0., 1., 0.25, 2., f32::INFINITY, 0.] {
        let mut x = vec![0.; m * k];
        for (r, row) in x.chunks_exact_mut(k).enumerate() {
            row[0] = 64. * scale;
            row[16] = -row[0];
            row[1] = (2f32.powi(-6) + 2f32.powi(-14) + 2f32.powi(-28)) * scale;
            row[2] = -2f32.powi(-6) * scale;
            row[17] = -(2f32.powi(-6) + 2f32.powi(-14) + 2f32.powi(-21)) * scale;
            row[18] = -row[2];
            if scale == 0. {
                row[1] = if r % 2 == 0 { 0.25 } else { -0.5 }
            }
        }
        gpu.run(&x, &mut out)?;
        for (i, &v) in out[0].as_slice().iter().enumerate() {
            if scale.is_infinite() {
                assert!(v.is_nan());
            } else if scale == 0. {
                assert_eq!(v, x[i / n * k + 1]);
            } else {
                assert!(v.abs() <= 2e-5, "output[{i}] = {v}");
            }
        }
    }
    Ok(())
}
