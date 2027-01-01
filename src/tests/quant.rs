use super::*;

fn byte(name: &str, dims: &[i64], data: Vec<u8>) -> Tensor {
    Tensor {
        name: name.into(),
        dims: dims.to_vec(),
        dtype: 2,
        raw: data.into(),
        ..Default::default()
    }
}

fn quantized<B: Backend + 'static>(backend: impl Fn() -> B) {
    shared_table(backend(), 64, false);
    shared_table(backend(), 37, true);
    shared_table(backend(), 59, false);
    byte_rows(backend(), 3);
    byte_rows(backend(), 11);
    for (k, n, bits, asymmetric) in [
        (96, 12, 4, false),
        (37, 5, 4, true),
        (70, 7, 2, false),
        (69, 4, 8, true),
    ] {
        block_projection(backend(), k, n, bits, 32, asymmetric);
    }
    integer_projections(backend);
}

fn integer_projections<B: Backend + 'static>(backend: impl Fn() -> B) {
    // Both rows share a scale. One FP32 step across a tie changes the byte.
    // Nonzero column sums also exercise the packed zero-point correction.
    {
        let bytes = model(
            &[2, 4],
            vec![
                node("DynamicQuantizeLinear", &["x"], &["a", "s", "z"]),
                node("MatMulInteger", &["a", "w", "z", "wz"], &["y"]),
            ],
            vec![
                byte("w", &[4, 2], vec![0, 255, 255, 0, 129, 126, 130, 130]),
                byte("wz", &[2], vec![128, 128]),
            ],
            &["a", "s", "z", "y"],
        );
        let mut session = Session::builder()
            .with_backend(backend())
            .commit_from_memory(&bytes)
            .unwrap();
        let x = [-3., 0.5, 1.5, 252., 127.5, 127.5_f32.next_down(), 0., -0.5];
        let out = session.infer(&x).unwrap();
        assert_eq!(out[0].as_slice(), [0., 3., 5., 255., 131., 130., 3., 3.]);
        assert_eq!(out[1].as_slice(), [1.]);
        assert_eq!(out[2].as_slice(), [3.]);
        assert_eq!(out[3].as_slice(), [890., 119., -255., 0.]);
    }

    // All three results of dynamic quantization are independently observable.
    let bytes = model(
        &[2, 2],
        vec![
            node("DynamicQuantizeLinear", &["x"], &["a", "s", "z"]),
            node("DequantizeLinear", &["a", "s", "z"], &["back"]),
            node("MatMulInteger", &["a", "a", "z", "z"], &["y"]),
        ],
        vec![],
        &["a", "s", "z", "back", "y"],
    );
    let mut session = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&bytes)
        .unwrap();
    let x = TensorRef::from_slice([2, 2], &[-3., 0.5, 1.5, 252.]).unwrap();
    let out = session.run(inputs![x]).unwrap();
    assert_eq!(out[0].as_slice(), [0., 3., 5., 255.]);
    assert_eq!(out[1].as_slice(), [1.]);
    assert_eq!(out[2].as_slice(), [3.]);
    assert_eq!(out[3].as_slice(), [-3., 0., 2., 252.]);
    assert_eq!(out[4].as_slice(), [9., 0., 498., 63504.]);
    let x = TensorRef::from_slice([2, 2], &[0.; 4]).unwrap();
    let out = session.run(inputs![x]).unwrap();
    assert_eq!(out[1].as_slice(), [1.]);
    assert_eq!(out[2].as_slice(), [0.]);
    assert_eq!(out[4].as_slice(), [0.; 4]);
    // At scale 5/255, multiplying by its rounded reciprocal turns the
    // third quotient into a false tie at -127.5.
    let out = session.infer(&[-3., 2., -2.5, 0.5]).unwrap();
    assert_eq!(out[0].as_slice(), [0., 255., 26., 179.]);
    assert_eq!(out[1].as_slice(), [5. / 255.]);
    assert_eq!(out[2].as_slice(), [153.]);

    // Both extremes fit signed weights. Unsigned 255 requires the fallback
    // when the zero point is zero. Exercise both with a partial row tile.
    for signed in [true, false] {
        let mut w = byte("w", &[8, 64], (0..512).map(|i| (i * 17) as u8).collect());
        if signed {
            w.dtype = 3;
        }
        let bytes = model(
            &[6, 8],
            vec![
                node("DynamicQuantizeLinear", &["x"], &["a", "s", "z"]),
                node("MatMulInteger", &["a", "w", "z"], &["y"]),
            ],
            vec![w],
            &["y"],
        );
        let mut session = Session::builder()
            .with_backend(backend())
            .commit_from_memory(&bytes)
            .unwrap();
        let mut x: Vec<_> = (0..48).map(|i| (i * 5 - 80) as f32).collect();
        x[47] = 175.;
        let out = session
            .run(inputs![TensorRef::from_slice([6, 8], &x).unwrap()])
            .unwrap();
        for (i, &v) in out[0].as_slice().iter().enumerate() {
            let expected = (0..8)
                .map(|j| {
                    let v = ((j * 64 + i % 64) * 17) as u8;
                    x[i / 64 * 8 + j]
                        * if signed {
                            f32::from(v as i8)
                        } else {
                            f32::from(v)
                        }
                })
                .sum::<f32>();
            assert_eq!(v, expected);
        }
    }

    let z = Tensor {
        name: "zero".into(),
        dims: vec![3],
        dtype: 3,
        int32_data: vec![-3, 1, 7],
        ..Default::default()
    };
    let bytes = model(
        &[2, 3],
        vec![
            node("QuantizeLinear", &["x", "scale", "zero"], &["q"]),
            node("DequantizeLinear", &["q", "scale", "zero"], &["y"]),
        ],
        vec![floats("scale", &[3], &[1., 2., 0.5]), z],
        &["q", "y"],
    );
    let mut session = Session::builder()
        .with_backend(backend())
        .commit_from_memory(&bytes)
        .unwrap();
    let x = TensorRef::from_slice([2, 3], &[3., 5., -100., -126., 252., 60.]).unwrap();
    let out = session.run(inputs![x]).unwrap();
    assert_eq!(out[0].as_slice(), [0., 3., -128., -128., 127., 127.]);
    assert_eq!(out[1].as_slice(), [3., 4., -67.5, -125., 252., 60.]);
    let out = session
        .infer(&[0., 0., f32::MAX, 0., 0., -f32::MAX])
        .unwrap();
    assert_eq!(out[0].as_slice(), [-3., 1., 127., -3., 1., -128.]);
}

fn lookup(nodes: Vec<Node>, weights: Vec<Tensor>) -> Vec<u8> {
    let mut m = Model::decode(&*feeds::graph(&[("idx", 7, &[2])], nodes)).unwrap();
    m.graph.as_mut().unwrap().initializers = weights.into_iter().map(Initializer::from).collect();
    m.encode_to_vec()
}

fn shared_table(backend: impl Backend + 'static, n: usize, fp16: bool) {
    let k = 47;
    let mut w: Vec<_> = (0..n * k).map(|i| (i % 63) as f32 * 0.125 - 4.).collect();
    if fp16 {
        // The two selected rows expose the smallest signed FP16 subnormals
        // through both the lookup and the projection, including the tail.
        w[0] = 1. + 1. / 1024.;
        w[k] = -1. / 16_777_216.;
        w[3 * k..4 * k].fill(0.);
        w[3 * k] = 1.;
        w[(n - 1) * k..].fill(0.);
        w[(n - 1) * k] = 1. / 16_777_216.;
    }
    let graph = |data: &[f32]| {
        lookup(
            vec![
                node("Gather", &["w", "idx"], &["selected"]),
                node("Transpose", &["w"], &["wt"]),
                node("MatMul", &["selected", "wt"], &["out"]),
            ],
            vec![floats("w", &[n as i64, k as i64], data)],
        )
    };
    let bytes = graph(&w);
    let (plan, _, _) = crate::import::load(&bytes, None).unwrap();
    assert!(matches!(
        plan.steps.last().unwrap().op,
        crate::backend::Op::HalfProjection { fp16: packed, .. } if packed == fp16
    ));
    assert_eq!(
        plan.slots
            .iter()
            .filter(|s| s.initial.is_some())
            .map(|s| s.size)
            .sum::<usize>(),
        n.next_multiple_of(32) * k / 2
    );
    let mut session = Session::builder()
        .with_backend(backend)
        .commit_from_memory(&bytes)
        .unwrap();
    let indices = TensorRef::from_i64_slice([2], &[-1, 3]).unwrap();
    let out = session.run(inputs![indices]).unwrap();
    for (i, &actual) in out[0].as_slice().iter().enumerate() {
        let row = if i < n { n - 1 } else { 3 };
        let expected = (0..k)
            .map(|j| w[row * k + j] * w[i % n * k + j])
            .sum::<f32>();
        assert_eq!(actual, expected);
    }
    // One nonzero low bit anywhere must preserve the FP32 table.
    w[n * k - 1] = f32::from_bits(w[n * k - 1].to_bits() | 1);
    let (plan, _, _) = crate::import::load(&graph(&w), None).unwrap();
    assert!(matches!(
        plan.steps.last().unwrap().op,
        crate::backend::Op::MatMul { .. }
    ));
}

#[test]
fn constant_gather_checks_indices_before_folding() {
    for w in [
        byte("w", &[3, 4], vec![1; 12]),
        floats("w", &[3, 4], &[1.; 12]),
    ] {
        let bytes = model(
            &[1],
            vec![node("Gather", &["w", "idx"], &["out"])],
            vec![w, integers("idx", &[3])],
            &["out"],
        );
        let err = Session::from_memory(&bytes).err().unwrap();
        assert!(
            format!("{err:#}").contains("constant index out of bounds"),
            "{err:#}"
        );
    }
}

fn byte_rows(backend: impl Backend + 'static, rows: u8) {
    let mut w = byte("w", &[i64::from(rows), 4], (122..122 + 4 * rows).collect());
    w.dtype = 3;
    let bytes = lookup(
        vec![
            node("Gather", &["w", "idx"], &["q"]),
            node("DequantizeLinear", &["q", "scale"], &["out"]),
        ],
        vec![w, floats("scale", &[], &[0.5])],
    );
    let loaded = crate::import::load_from(
        Model::decode(&*bytes).unwrap(),
        None,
        None,
        None,
        &Default::default(),
        &mut Default::default(),
    )
    .unwrap();
    assert_eq!(loaded.lookups.len(), usize::from(rows > 8));
    let mut session = Session::builder()
        .with_backend(backend)
        .commit_from_memory(&bytes)
        .unwrap();
    let indices = TensorRef::from_i64_slice([2], &[1, -1]).unwrap();
    let out = session.run(inputs![indices]).unwrap();
    let expected: Vec<_> = [1, rows - 1]
        .into_iter()
        .flat_map(|r| (0..4).map(move |j| f32::from((122 + 4 * r + j) as i8) * 0.5))
        .collect();
    assert_eq!(out[0].as_slice(), expected);
    let invalid = [0, i64::from(rows)];
    let invalid = TensorRef::from_i64_slice([2], &invalid).unwrap();
    assert!(session.run(inputs![invalid]).is_err());
}

fn block_projection(
    backend: impl Backend + 'static,
    k: usize,
    n: usize,
    bits: usize,
    block: usize,
    asymmetric: bool,
) {
    let groups = k.div_ceil(block);
    let mut op = node("MatMulNBits", &["x", "w", "s"], &["out"]);
    op.domain = "com.microsoft".into();
    op.attrs = [("bits", bits), ("block_size", block), ("K", k), ("N", n)]
        .into_iter()
        .map(|(name, v)| Attr {
            name: name.into(),
            i: v as i64,
            ..Default::default()
        })
        .collect();
    let mask = (1 << bits) - 1;
    let packed = 8 / bits;
    let mut bytes = vec![0; n * groups * block / packed];
    let scales: Vec<_> = (0..n * groups).map(|i| (i as f32 - 4.) / 8.).collect();
    let x: Vec<_> = (0..3 * k).map(|i| (i % 11) as f32 - 5.).collect();
    let mut expected = vec![0.; 3 * n];
    for j in 0..n {
        for i in 0..k {
            let q = (i * 5 + j * 3) & mask;
            let offset = j * groups * block + i;
            let z = if asymmetric { 1 } else { 1 << (bits - 1) };
            bytes[offset / packed] |= (q << (offset % packed * bits)) as u8;
            for r in 0..3 {
                expected[r * n + j] +=
                    x[r * k + i] * (q as f32 - z as f32) * scales[offset / block];
            }
        }
    }
    let mut weights = vec![
        byte(
            "w",
            &[n as i64, groups as i64, (block / packed) as i64],
            bytes,
        ),
        floats("s", &[(n * groups) as i64], &scales),
    ];
    if asymmetric {
        op.input.push("z".into());
        let count = n * groups.div_ceil(packed);
        weights.push(byte("z", &[count as i64], vec![(255 / mask) as u8; count]));
    }
    let mut model = Model::decode(&*model(&[3, k as i64], vec![op], weights, &["out"])).unwrap();
    model.opsets.push(Opset {
        domain: "com.microsoft".into(),
        version: 1,
    });
    let mut session = Session::builder()
        .with_backend(backend)
        .commit_from_memory(&model.encode_to_vec())
        .unwrap();
    let out = session
        .run(inputs![TensorRef::from_slice([3, k], &x).unwrap()])
        .unwrap();
    assert_eq!(out[0].as_slice(), expected);
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn packed_projection_blocks_on_cuda() {
    for (k, n, bits, block, asymmetric) in [
        (704, 9, 4, 32, false),
        (37, 5, 4, 32, true),
        (70, 7, 2, 16, false),
        (69, 4, 8, 64, true),
        (132, 3, 4, 128, true),
    ] {
        block_projection(crate::cuda::Cuda, k, n, bits, block, asymmetric);
    }
}

#[test]
fn batched_byte_products_round_only_the_completed_sum() -> crate::Result<()> {
    batched_byte_products(Cpu::default, &[258, 259])
}

fn batched_byte_products<B: Backend + 'static>(
    backend: impl Fn() -> B,
    depths: &[usize],
) -> crate::Result<()> {
    // At depth 259, a sum of the largest byte products first exceeds 2^24.
    for &k in depths {
        let graph = feeds::graph(
            &[("x", 1, &[2, 4, k as i64]), ("y", 1, &[2, k as i64, 16])],
            vec![
                node("DynamicQuantizeLinear", &["x"], &["a", "sa", "za"]),
                node("DynamicQuantizeLinear", &["y"], &["b", "sb", "zb"]),
                node("MatMulInteger", &["a", "b", "za", "zb"], &["out"]),
            ],
        );
        let mut session = Session::builder()
            .with_backend(backend())
            .commit_from_memory(&graph)?;
        let x: Vec<_> = (0..8 * k)
            .map(|i| if i < k { -255. } else { -((i % 256) as f32) })
            .collect();
        let y: Vec<_> = (0..32 * k)
            .map(|i| {
                if i % 16 == 0 {
                    255.
                } else {
                    ((i + 1) % 256) as f32
                }
            })
            .collect();
        let out = session.run(inputs![
            TensorRef::from_slice([2, 4, k], &x)?,
            TensorRef::from_slice([2, k, 16], &y)?
        ])?;
        for (i, &v) in out[0].as_slice().iter().enumerate() {
            let sum = (0..k)
                .map(|p| x[i / 16 * k + p] as i32 * y[(i / 64 * k + p) * 16 + i % 16] as i32)
                .fold(0i32, i32::wrapping_add);
            assert_eq!(v, sum as f32);
        }
    }
    Ok(())
}

#[test]
fn byte_projections() {
    quantized(Cpu::default);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn gpu_byte_projections() {
    quantized(|| crate::gpu::Wgpu);
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn packed_tables_on_cuda() -> crate::Result<()> {
    use crate::cuda::Cuda;
    shared_table(Cuda, 37, true);
    shared_table(Cuda, 59, false);
    shared_table(Cuda, 64, false);
    for signed in [false, true] {
        let mut table = byte("w", &[3, 8], (120..144).collect());
        if signed {
            table.dtype = 3;
        }
        // Compute indices in the graph so the feed bounds check cannot
        // intercept invalid indices before the CUDA kernel sees them.
        let bytes = lookup(
            vec![
                node("Add", &["idx", "one"], &["ids"]),
                node("Gather", &["w", "ids"], &["out"]),
            ],
            vec![table, integers("one", &[1])],
        );
        let mut session = Session::builder()
            .with_backend(Cuda)
            .commit_from_memory(&bytes)?;
        for bad in [[0, 2], [-5, 0]] {
            let indices = TensorRef::from_i64_slice([2], &bad)?;
            let err = session.run(inputs![indices]).err().unwrap();
            assert!(format!("{err:#}").contains("CUDA gather"), "{err:#}");
        }
        // A successful replay must clear both prior index errors.
        let indices = TensorRef::from_i64_slice([2], &[-2, -4])?;
        let out = session.run(inputs![indices])?;
        let expected: Vec<_> = (136u8..144)
            .chain(120..128)
            .map(|b| if signed { b as i8 as f32 } else { b as f32 })
            .collect();
        assert_eq!(out[0].as_slice(), expected);
    }
    Ok(())
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn integer_projection_rounding_on_cuda() -> crate::Result<()> {
    integer_projections(|| crate::cuda::Cuda);
    // At 33,026 terms the first dot also crosses the signed i32 limit.
    batched_byte_products(|| crate::cuda::Cuda, &[258, 259, 33_026])
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn byte_embedding_scales_on_cuda() {
    for rows in [3, 11] {
        byte_rows(crate::cuda::Cuda, rows);
    }
}
