use super::*;

fn run(backend: impl Backend + 'static) {
    // The centers of the two corner pixels are at (-1,-1) and (1,1)
    // only when aligned. Otherwise each corner contributes one quarter.
    let mut aligned = node("GridSample", &["x", "grid"], &["aligned"]).with_int("align_corners", 1);
    aligned.attrs.push(attribute("mode", b"bilinear"));
    let bytes = feeds::graph(
        &[("x", 1, &[1, 2, 2, 3]), ("grid", 1, &[1, 2, 2, 2])],
        vec![
            node("GridSample", &["x", "grid"], &["half"]),
            aligned,
            node("Concat", &["half", "aligned"], &["out"]).with_int("axis", 1),
        ],
    );
    let mut session = Session::builder()
        .with_backend(backend)
        .with_batch_size(2)
        .commit_from_memory(&bytes)
        .unwrap();
    assert_eq!(session.execution_batch_size(), 2);
    let x = [
        4., 8., 12., 16., 20., 24., -4., -8., -12., -16., -20., -24., 8., 16., 24., 32., 40., 48.,
        -8., -16., -24., -32., -40., -48.,
    ];
    let grid = [
        -1., -1., 1., 1., 0., 0., 0.5, -0.5, -1.5, 0., 1.5, 0., 0., 1.25, 100., -100.,
    ];
    let y = session
        .run(inputs![
            TensorRef::from_slice([2, 2, 2, 3], &x).unwrap(),
            TensorRef::from_slice([2, 2, 2, 2], &grid).unwrap()
        ])
        .unwrap();
    assert_eq!(y[0].shape(), [2, 4, 2, 2]);
    assert_eq!(
        y[0].as_slice(),
        [
            1., 6., 14., 11., -1., -6., -14., -11., 4., 24., 14., 13., -4., -24., -14., -13., 0.,
            0., 10., 0., 0., 0., -10., 0., 10., 18., 35., 0., -10., -18., -35., 0.,
        ]
    );
}

#[test]
fn grid_sample_on_cpu() {
    run(Cpu::default());
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn grid_sample_on_wgpu() {
    run(crate::gpu::Wgpu);
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn grid_sample_on_cuda() {
    run(crate::cuda::Cuda);
}

#[test]
fn grid_sample_single_pixel_and_linear_mode() {
    for align in [0, 1] {
        let mut op = node("GridSample", &["x", "grid"], &["out"]).with_int("align_corners", align);
        op.attrs.push(attribute("mode", b"linear"));
        let bytes = model(
            &[1, 1, 1, 1],
            vec![op],
            vec![floats("grid", &[1, 1, 3, 2], &[0., 0., 1., -1., 1.5, 0.5])],
            &["out"],
        );
        let mut graph = Model::decode(bytes.as_slice()).unwrap();
        graph.opsets[0].version = 20;
        let mut session = Session::builder()
            .commit_from_memory(&graph.encode_to_vec())
            .unwrap();
        let y = session
            .run(inputs![TensorRef::from_slice([1, 1, 1, 1], &[8.]).unwrap()])
            .unwrap();
        assert_eq!(y[0].shape(), [1, 1, 1, 3]);
        assert_eq!(
            y[0].as_slice(),
            if align == 0 { [8., 2., 1.5] } else { [8.; 3] }
        );
    }
}

#[test]
fn grid_sample_rejects_bad_shapes_types_and_unsupported_options() {
    let sample = node("GridSample", &["x", "grid"], &["out"]);
    let reject = |op, x: &[i64], grid: &[i64], dtype| {
        let bytes = feeds::graph(&[("x", 1, x), ("grid", dtype, grid)], vec![op]);
        assert!(Session::builder().commit_from_memory(&bytes).is_err());
    };
    let x = &[2, 1, 2, 3];
    let grid = &[2, 4, 1, 2];
    for attr in [
        attribute("mode", b"nearest"),
        attribute("padding_mode", b"border"),
    ] {
        let mut op = sample.clone();
        op.attrs.push(attr);
        reject(op, x, grid, 1);
    }
    reject(sample.clone().with_int("align_corners", 2), x, grid, 1);
    reject(sample.clone(), x, grid, 7);
    reject(sample.clone(), &[2, 1, 3], grid, 1);
    reject(sample.clone(), x, &[2, 4, 2], 1);
    reject(sample.clone(), x, &[2, 4, 1, 3], 1);
    reject(sample, x, &[1, 4, 1, 2], 1);
}
