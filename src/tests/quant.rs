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

    // Packed signed weights include both extreme values and a partial row tile.
    let mut w = byte("w", &[8, 64], (0..512).map(|i| (i * 17) as u8).collect());
    w.dtype = 3;
    let bytes = model(
        &[5, 8],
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
    let mut x: Vec<_> = (0..40).map(|i| (i * 5 - 80) as f32).collect();
    x[39] = 175.;
    let out = session
        .run(inputs![TensorRef::from_slice([5, 8], &x).unwrap()])
        .unwrap();
    for (i, &v) in out[0].as_slice().iter().enumerate() {
        let expected = (0..8)
            .map(|j| x[i / 64 * 8 + j] * f32::from(((j * 64 + i % 64) * 17) as i8))
            .sum::<f32>();
        assert_eq!(v, expected);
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
