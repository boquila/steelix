use super::*;
use crate::{Result, session::SessionBuilder};

#[test]
fn comparison_before_projection_keeps_resident_weights() -> Result<()> {
    let graph = model(
        &[-1, 2],
        vec![
            node("Equal", &["x", "zero"], &["mask"]),
            node("Cast", &["mask"], &["v"]).with_int("to", 1),
            node("MatMul", &["v", "w"], &["y"]),
        ],
        vec![floats("zero", &[], &[0.]), floats("w", &[2, 1], &[3., 5.])],
        &["y"],
    );
    let mut session = Session::builder()
        .with_batch_size(1)
        .commit_from_memory(&graph)?;
    session.set_batch_size(2)?;
    assert_eq!(session.infer(&[0., 2., 5., 0.])?[0].as_slice(), [3., 5.]);
    Ok(())
}

fn projections(builder: SessionBuilder) -> Result<()> {
    // Both projections have the same final dimensions. One can pack pairs of
    // BF16 values exactly. The transposed one requires every FP32 bit.
    let (k, n) = (128, 1024);
    let w: Vec<_> = (0..k * n).map(|i| (i % 251) as f32 - 125.).collect();
    let t: Vec<_> = w.iter().map(|x| x + 1. / 1024.).collect();
    let graph = model(
        &[-1, k as i64],
        vec![
            node("MatMul", &["x", "w"], &["direct"]),
            node("Gemm", &["x", "t"], &["transposed"]).with_int("transB", 1),
        ],
        vec![
            floats("w", &[k as i64, n as i64], &w),
            floats("t", &[n as i64, k as i64], &t),
        ],
        &["direct", "transposed"],
    );
    let mut session = builder.with_batch_size(1).commit_from_memory(&graph)?;
    drop(graph);
    // Changing the row count crosses the CPU and CUDA packing thresholds.
    for batch in [1, 32, 3, 32, 1] {
        session.set_batch_size(batch)?;
        let mut x = vec![0.; batch * k];
        for b in 0..batch {
            x[b * k + b * 3] = 1.;
        }
        let y = session.infer(&x)?;
        for b in 0..batch {
            for j in 0..n {
                assert_eq!(y[0].as_slice()[b * n + j], w[b * 3 * n + j]);
                assert_eq!(y[1].as_slice()[b * n + j], t[j * k + b * 3]);
            }
        }
    }
    Ok(())
}

fn convolution(builder: SessionBuilder) -> Result<()> {
    // A single impulse exposes the nine filter taps in reverse order.
    let mut conv = node("Conv", &["x", "w"], &["y"]);
    conv.attrs.push(Attr {
        name: "pads".into(),
        ints: vec![1; 4],
        ..Default::default()
    });
    let weights: Vec<_> = (0..64 * 64 * 9)
        .map(|i| ((i % 251) as f32 - 125.) / 64.)
        .collect();
    let graph = model(
        &[-1, 64, 7, 7],
        vec![conv],
        vec![floats("w", &[64, 64, 3, 3], &weights)],
        &["y"],
    );
    let mut session = builder.with_batch_size(1).commit_from_memory(&graph)?;
    drop(graph);
    for batch in [1, 4, 1] {
        session.set_batch_size(batch)?;
        let mut x = Array4::zeros((batch, 64, 7, 7));
        let mut expected = Array4::<f32>::zeros(x.dim());
        for b in 0..batch {
            let channel = 17 * b;
            x[[b, channel, 3, 4]] = 1.;
            for output in 0..64 {
                for tap in 0..9 {
                    expected[[b, output, 4 - tap / 3, 5 - tap % 3]] =
                        weights[(output * 64 + channel) * 9 + tap];
                }
            }
        }
        let y = session.infer(x.as_slice().unwrap())?;
        assert_eq!(y[0].try_extract_array::<f32>()?, expected.into_dyn());
    }
    Ok(())
}

fn packed_projection(builder: SessionBuilder) -> Result<()> {
    let mut op = node("MatMulNBits", &["x", "w", "scales"], &["out"])
        .with_int("bits", 4)
        .with_int("block_size", 16)
        .with_int("K", 19)
        .with_int("N", 2);
    op.domain = "com.microsoft".into();
    // Two blocks per output column. The second block has only three valid values.
    let w = Tensor {
        name: "w".into(),
        dims: vec![2, 2, 8],
        dtype: 2,
        raw: [[0x97u8; 8], [0x6b; 8], [0xb6; 8], [0xc9; 8]]
            .concat()
            .into(),
        ..Default::default()
    };
    let scales = floats("scales", &[2, 2], &[0.5, 2., 4., 0.25]);
    let bytes = model(&[-1, 19], vec![op], vec![w, scales], &["out"]);
    let mut graph = Model::decode(&*bytes)?;
    graph.opsets.push(Opset {
        domain: "com.microsoft".into(),
        version: 1,
    });
    let mut session = builder
        .with_batch_size(1)
        .commit_from_memory(&graph.encode_to_vec())?;
    // Select both nibbles of each block, including the final unpaired value.
    let rows = [
        (0, [-0.5, -8.]),
        (1, [0.5, 12.]),
        (18, [6., 0.25]),
        (17, [-4., 1.]),
    ];
    for batch in [1, 4, 8, 1] {
        session.set_batch_size(batch)?;
        let mut x = vec![0.; batch * 19];
        let mut expected = Vec::new();
        for b in 0..batch {
            let (i, weights) = rows[b % rows.len()];
            let value = (b + 1) as f32;
            x[b * 19 + i] = value;
            expected.extend(weights.map(|w| w * value));
        }
        let out = session.infer(&x)?;
        assert_eq!(out[0].shape(), [batch, 2]);
        assert_eq!(out[0].as_slice(), expected);
    }
    Ok(())
}

fn shared_half_table(builder: SessionBuilder) -> Result<()> {
    let nodes = vec![
        node("Gather", &["w", "idx"], &["selected"]),
        node("Transpose", &["w"], &["wt"]),
        node("MatMul", &["selected", "wt"], &["out"]),
    ];
    let mut model = Model::decode(&*feeds::graph(&[("idx", 7, &[-1])], nodes))?;
    let (n, k) = (35, 7);
    let mut table: Vec<_> = (0..n * k).map(|i| (i % 23) as f32 / 8. - 1.).collect();
    table[0] = 1. + 1. / 1024.; // Force FP16 by using its lowest mantissa bit.
    let w = floats("w", &[n as i64, k as i64], &table);
    model.graph.as_mut().unwrap().initializers.push(w.into());
    let bytes = model.encode_to_vec();
    let (plan, _, _) = crate::import::load(&bytes, Some(vec![1]))?;
    assert!(matches!(
        plan.steps.last().unwrap().op,
        crate::backend::Op::HalfProjection { fp16: true, .. }
    ));
    let mut session = builder.with_batch_size(1).commit_from_memory(&bytes)?;
    drop(bytes);
    for batch in [1, 4, 8, 1] {
        session.set_batch_size(batch)?;
        let ids = &[0, 34, 15, 16, 31, 32, 1, 33][..batch];
        let input = TensorRef::from_i64_slice([batch], ids)?;
        let out = session.run(inputs![input])?;
        assert_eq!(out[0].shape(), [batch, n]);
        for (&id, scores) in ids.iter().zip(out[0].as_slice().chunks_exact(n)) {
            let row = &table[id as usize * k..][..k];
            for (&score, other) in scores.iter().zip(table.chunks_exact(k)) {
                assert_eq!(
                    score,
                    row.iter().zip(other).map(|(a, b)| a * b).sum::<f32>()
                );
            }
        }
    }
    Ok(())
}

fn check(builder: impl Fn() -> SessionBuilder) -> Result<()> {
    integer_projection(builder(), 1)?;
    packed_projection(builder())?;
    shared_half_table(builder())?;
    projections(builder())?;
    let graph = model(
        &[-1, 64, 128],
        vec![
            node("MatMul", &["x", "w"], &["scores"]),
            node("ReduceMax", &["scores", "axis"], &["out"]).with_int("keepdims", 0),
        ],
        vec![
            floats("w", &[128, 68], &vec![1.; 128 * 68]),
            integers("axis", &[1]),
        ],
        &["out"],
    );
    let mut session = builder().with_batch_size(1).commit_from_memory(&graph)?;
    for batch in [3, 1] {
        session.set_batch_size(batch)?;
        let mut x = vec![0.; batch * 64 * 128];
        for (i, sample) in x.chunks_mut(64 * 128).enumerate() {
            sample[128] = i as f32 + 1.;
        }
        let out = session.infer(&x)?;
        for (i, sample) in out[0].as_slice().as_chunks::<68>().0.iter().enumerate() {
            assert_eq!(sample, &[i as f32 + 1.; 68]);
        }
    }
    convolution(builder())
}

fn integer_projection(builder: SessionBuilder, pairs: usize) -> Result<()> {
    let byte = |name: &str, dims: &[i64], data: Vec<u8>| Tensor {
        name: name.into(),
        dims: dims.to_vec(),
        dtype: 2,
        raw: data.into(),
        ..Default::default()
    };
    let columns = (2 * pairs) as i64;
    let weights = [[0, 255], [255, 0], [129, 126], [130, 130]]
        .into_iter()
        .flat_map(|row| row.repeat(pairs))
        .collect();
    let graph = model(
        &[-1, 4],
        vec![
            node("DynamicQuantizeLinear", &["x"], &["a", "s", "z"]),
            node("MatMulInteger", &["a", "w", "z", "wz"], &["out"]),
        ],
        vec![
            byte("w", &[4, columns], weights),
            byte("wz", &[columns], vec![128; 2 * pairs]),
        ],
        &["out"],
    );
    let mut session = builder.with_batch_size(1).commit_from_memory(&graph)?;
    drop(graph);
    for batch in [1, 4, 8, 1] {
        session.set_batch_size(batch)?;
        let out = session.infer(&[-3., 0.5, 1.5, 252.].repeat(batch))?;
        assert_eq!(out[0].as_slice(), [890., 119.].repeat(batch * pairs));
    }
    Ok(())
}

#[test]
fn resize_restores_large_byte_weights_when_backend_declines_reuse() -> Result<()> {
    use crate::backend::{BatchFactory, Executable, Plan};

    struct Rebuild;
    impl Backend for Rebuild {
        fixed_only!();

        fn batch_factory(&self) -> Option<BatchFactory> {
            Some(Box::new(|| Session::builder().with_backend(Rebuild)))
        }

        fn compile(&self, plan: &Plan) -> Result<Box<dyn Executable>> {
            Cpu::default().compile(plan)
        }
    }

    // At 64 KiB the importer releases the source bytes as soon as it packs them.
    integer_projection(Session::builder().with_backend(Rebuild), 8192)
}

#[test]
fn resize_keeps_tied_table_for_constant_folding() -> Result<()> {
    let nodes = vec![
        node("Gather", &["w", "idx"], &["selected"]),
        node("Transpose", &["w"], &["wt"]),
        node("MatMul", &["constant", "wt"], &["bias"]),
        node("Add", &["selected", "bias"], &["out"]),
    ];
    let mut model = Model::decode(&*feeds::graph(&[("idx", 7, &[-1])], nodes))?;
    let g = model.graph.as_mut().unwrap();
    g.initializers
        .push(floats("w", &[32, 32], &[1.; 1024]).into());
    g.initializers
        .push(floats("constant", &[1, 32], &[2.; 32]).into());
    let mut s = Session::builder()
        .with_batch_size(1)
        .commit_from_memory(&model.encode_to_vec())?;
    s.set_batch_size(2)?;
    let input = TensorRef::from_i64_slice([2], &[0, 31])?;
    assert_eq!(s.run(inputs![input])?[0].as_slice(), [65.; 64]);
    Ok(())
}

#[test]
fn folded_add_keeps_the_convolution_scale_check_on_resize() -> Result<()> {
    let tiny = 2f32.powi(-100);
    let large = 2f32.powi(100);
    for (x, w) in [(large, tiny), (tiny, large), (0.5, 2.)] {
        // Folding Add is exact. Only the last filter can absorb the scale
        // without underflow or overflow, even though all results fit.
        let graph = model(
            &[-1, 1, 1, 1],
            vec![
                node("Conv", &["x", "w"], &["conv"]),
                node("Add", &["conv", "bias"], &["shifted"]),
                node("Mul", &["shifted", "scale"], &["out"]),
            ],
            vec![
                floats("w", &[2, 1, 1, 1], &[w, w]),
                floats("bias", &[1, 2, 1, 1], &[1., 1.]),
                floats("scale", &[1, 2, 1, 1], &[w, w]),
            ],
            &["out"],
        );
        let mut session = Session::builder()
            .with_batch_size(1)
            .commit_from_memory(&graph)?;
        for batch in [1, 2, 1] {
            session.set_batch_size(batch)?;
            assert_eq!(
                session.infer(&vec![x; batch])?[0].as_slice(),
                vec![2. * w; 2 * batch]
            );
        }
    }
    Ok(())
}

// Four raw fields span a file decoder block. The second raw_data field
// in each initializer replaces the first, and metadata follows both.
const WIDTH: usize = 65_537;

fn coefficient(i: usize) -> f32 {
    match i {
        0 => f32::MIN_POSITIVE,
        WIDTH => f32::MAX,
        _ => (i % 251) as f32 - 125.,
    }
}

fn raw_graph() -> Result<Vec<u8>> {
    let bytes = model(
        &[-1, WIDTH as i64],
        vec![
            node("Mul", &["x", "a"], &["y"]),
            node("Mul", &["x", "b"], &["z"]),
        ],
        vec![],
        &["y", "z"],
    );
    let mut m = Model::decode(&*bytes)?;
    for (i, name) in ["a", "b"].into_iter().enumerate() {
        let mut tensor = floats(name, &[WIDTH as i64], &[]);
        tensor.raw = vec![0; WIDTH * 4].into();
        m.graph.as_mut().unwrap().initializers.push(Initializer {
            tensor,
            raw_floats: (0..WIDTH).map(|j| coefficient(j + i)).collect(),
            ..Default::default()
        });
    }
    m.properties
        .insert("tail".into(), "after the weights".into());
    Ok(m.encode_to_vec())
}

fn check_raw_weights(mut session: Session) -> Result<()> {
    for batch in [1, 2, 1] {
        session.set_batch_size(batch)?;
        assert_eq!(
            session.metadata()?.custom("tail").as_deref(),
            Some("after the weights")
        );
        let outputs = session.infer(&vec![1.; WIDTH * batch])?;
        for i in 0..2 {
            assert_eq!(outputs[i].shape(), [batch, WIDTH]);
            for (j, &v) in outputs[i].as_slice().iter().enumerate() {
                assert_eq!(v, coefficient(j % WIDTH + i), "output {i}, element {j}");
            }
        }
    }
    Ok(())
}

#[test]
fn resize_restores_large_raw_weights_from_memory() -> Result<()> {
    let session = Session::builder()
        .with_batch_size(1)
        .commit_from_memory(&raw_graph()?)?;
    check_raw_weights(session)
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn resize_restores_large_raw_weights_from_file() -> Result<()> {
    use std::{fs, io::Write};
    let path = std::env::temp_dir().join(format!("steelix-raw-{}.onnx", std::process::id()));
    fs::File::create_new(&path)?.write_all(&raw_graph()?)?;
    let session = Session::builder()
        .with_batch_size(1)
        .commit_from_file(&path);
    fs::remove_file(path)?;
    check_raw_weights(session?)
}

#[test]
fn rejected_shape_keeps_fixed_weights_and_outputs() -> Result<()> {
    let graph = model(
        &[2, 1],
        vec![node("Add", &["x", "bias"], &["y"])],
        vec![floats("bias", &[2, 1], &[1., -1.])],
        &["y"],
    );
    let mut session = Session::from_memory(&graph)?;
    for batch in [1, 4] {
        assert!(session.set_batch_size(batch).is_err());
        assert_eq!(session.infer(&[3., 5.])?[0].as_slice(), [4., 4.]);
    }
    Ok(())
}

#[test]
fn resize_packed_weights_on_cpu() -> Result<()> {
    check(Session::builder)
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn resize_packed_weights_on_wgpu() -> Result<()> {
    check(|| Session::builder().with_backend(crate::gpu::Wgpu))
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn resize_gather_across_batch_transposes_on_wgpu() -> Result<()> {
    // At batch one both transposes disappear. Gather can then move before
    // the projection, reducing a packed 128-row product to one FP32 row.
    let transpose = |from: &str, to: &str| {
        let mut n = node("Transpose", &[from], &[to]);
        n.attrs.push(Attr {
            name: "perm".into(),
            ints: vec![1, 0, 2],
            ..Default::default()
        });
        n
    };
    let mut weights = vec![0.; 384 * 384];
    for i in 0..384 {
        weights[i * 384 + (i + 1) % 384] = 2.;
    }
    let graph = model(
        &[-1, 128, 384],
        vec![
            transpose("x", "rows"),
            node("MatMul", &["rows", "w"], &["projected"]),
            node("Add", &["projected", "bias"], &["shifted"]),
            transpose("shifted", "samples"),
            node("Add", &["samples", "x"], &["sum"]),
            node("Gather", &["sum", "index"], &["out"]).with_int("axis", 1),
        ],
        vec![
            floats("w", &[384, 384], &weights),
            floats("bias", &[384], &[3.; 384]),
            integers("index", &[5]),
        ],
        &["out"],
    );
    for sizes in [&[1, 4, 1][..], &[4, 1][..]] {
        let mut session = Session::builder()
            .with_backend(crate::gpu::Wgpu)
            .with_batch_size(sizes[0])
            .commit_from_memory(&graph)?;
        for (call, &batch) in sizes.iter().enumerate() {
            session.set_batch_size(batch)?;
            assert_eq!(session.execution_batch_size(), batch);
            let x: Vec<_> = (0..batch * 128 * 384).map(|i| (i + call) as f32).collect();
            let out = session.infer(&x)?;
            assert_eq!(out[0].shape(), [batch, 1, 384]);
            for (b, sample) in out[0].as_slice().as_chunks::<384>().0.iter().enumerate() {
                let row = &x[(128 * b + 5) * 384..];
                for (j, &value) in sample.iter().enumerate() {
                    assert_eq!(value, row[j] + 2. * row[(j + 383) % 384] + 3.);
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn resize_packed_weights_on_cuda() -> Result<()> {
    check(|| Session::builder().with_backend(crate::cuda::Cuda))
}
