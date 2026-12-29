use super::*;

fn versioned(bytes: &[u8], version: i64) -> Vec<u8> {
    let mut m = Model::decode(bytes).unwrap();
    m.opsets[0].version = version;
    m.encode_to_vec()
}

fn list(name: &str, values: &[i64]) -> Attr {
    Attr {
        name: name.into(),
        ints: values.to_vec(),
        ..Default::default()
    }
}

fn attribute_slice(backend: impl Backend + 'static, version: i64) -> crate::Result<()> {
    let mut data = node("Slice", &["x"], &["part"]);
    data.attrs = vec![
        list("axes", &[1]),
        list("starts", &[-2]),
        list("ends", &[100]),
    ];
    let mut count = node("Slice", &["shape"], &["batch"]);
    count.attrs = vec![list("starts", &[0]), list("ends", &[1])];
    let mut concat = node("Concat", &["batch", "infer"], &["target"]);
    concat.attrs.push(Attr {
        name: "axis".into(),
        i: 0,
        ..Default::default()
    });
    let graph = model(
        &[-1, 3, 2],
        vec![
            data,
            node("Shape", &["part"], &["shape"]),
            count,
            concat,
            node("Reshape", &["part", "target"], &["flat"]),
            node("Softmax", &["part"], &["prob"]),
        ],
        vec![integers("infer", &[-1])],
        &["flat", "prob"],
    );
    let mut session = Session::builder()
        .with_backend(backend)
        .with_batch_size(2)
        .commit_from_memory(&versioned(&graph, version))?;
    let x = [9., 8., 0., 0., 0., 0., 8., 9., 1., 1., 1., 1.];
    let out = session.run(inputs![TensorRef::from_slice([2, 3, 2], &x)?])?;
    assert_eq!(out["flat"].shape(), [2, 4]);
    assert_eq!(out["flat"].as_slice(), [0., 0., 0., 0., 1., 1., 1., 1.]);
    // The old default axis 1 normalizes both trailing dimensions together.
    assert_eq!(out["prob"].shape(), [2, 2, 2]);
    assert!(
        out["prob"]
            .as_slice()
            .iter()
            .all(|v| (v - 0.25).abs() < 1e-6)
    );
    Ok(())
}

#[test]
fn legacy_slices() -> crate::Result<()> {
    for version in 7..10 {
        attribute_slice(Cpu::default(), version)?;
    }
    let graph = model(
        &[3],
        vec![node("Slice", &["x", "a", "b"], &["part"])],
        vec![integers("a", &[1]), integers("b", &[3])],
        &["part"],
    );
    let mut session = Session::builder().commit_from_memory(&versioned(&graph, 10))?;
    let out = session.run(inputs![TensorRef::from_slice([3], &[7., 8., 9.])?])?;
    assert_eq!(out[0].as_slice(), [8., 9.]);
    assert!(crate::import::load(&versioned(&graph, 9), None).is_err());
    Ok(())
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn legacy_slices_on_wgpu() -> crate::Result<()> {
    attribute_slice(crate::gpu::Wgpu, 7)
}

#[test]
fn legacy_rejects_mixed_signatures() {
    let invalid = |n, version| {
        let graph = model(&[3], vec![n], vec![], &["out"]);
        assert!(crate::import::load(&versioned(&graph, version), None).is_err());
    };
    let mut slice = node("Slice", &["x"], &["out"]);
    slice.attrs = vec![list("starts", &[0]), list("ends", &[2])];
    for version in [6, 10, 11] {
        invalid(slice.clone(), version);
    }
    slice.attrs.push(list("steps", &[2]));
    invalid(slice.clone(), 7);
    slice.attrs = vec![list("starts", &[0, 1]), list("ends", &[2])];
    invalid(slice, 9);
    for op in ["Clip", "Pad", "TopK", "BatchNormalization", "HardSwish"] {
        invalid(node(op, &["x"], &["out"]), 7);
    }
}

#[test]
fn nearest_resize_integer_scales() -> crate::Result<()> {
    let graph = |input: &str, transform: &str, rounding: &str, h, w| {
        let mut resize = node("Resize", &[input, "roi", "roi", "sizes"], &["out"]);
        for (name, value) in [
            ("coordinate_transformation_mode", transform),
            ("nearest_mode", rounding),
        ] {
            if !value.is_empty() {
                resize.attrs.push(attribute(name, value.as_bytes()));
            }
        }
        versioned(
            &model(
                &[1, 1, 2, 2],
                vec![resize],
                vec![
                    floats("roi", &[0], &[]),
                    floats("empty", &[1, 1, 0, 2], &[]),
                    integers("sizes", &[1, 1, h, w]),
                ],
                &["out"],
            ),
            12,
        )
    };
    for (transform, rounding) in [
        ("tf_half_pixel_for_nn", "floor"),
        ("", ""),
        ("half_pixel", "round_prefer_ceil"),
        ("pytorch_half_pixel", "round_prefer_floor"),
        ("pytorch_half_pixel", "round_prefer_ceil"),
    ] {
        let mut session = Session::from_memory(&graph("x", transform, rounding, 4, 6))?;
        let values = [1., 2., 3., 4.];
        let out = session.infer(&values)?;
        assert_eq!(out[0].shape(), [1, 1, 4, 6]);
        for (i, &v) in out[0].as_slice().iter().enumerate() {
            assert_eq!(v, values[i / 12 * 2 + i % 6 / 3]);
        }
        for (h, w) in [(0, 4), (1, 4), (4, 3)] {
            assert!(crate::import::load(&graph("x", transform, rounding, h, w), None).is_err());
        }
    }
    for (transform, rounding) in [("half_pixel", "floor"), ("tf_half_pixel_for_nn", "ceil")] {
        assert!(crate::import::load(&graph("x", transform, rounding, 4, 4), None).is_err());
    }
    assert!(crate::import::load(&graph("empty", "", "", 0, 4), None).is_err());
    Ok(())
}

#[test]
fn resize_by_size_with_named_empty_scales() -> crate::Result<()> {
    for version in [11, 12, 19] {
        let graph = |scales| {
            let mut resize = node("Resize", &["x", "roi", "scales", "sizes"], &["out"]);
            resize.attrs.push(attribute("mode", b"linear"));
            versioned(
                &model(
                    &[1, 1, 1, 2],
                    vec![resize],
                    vec![
                        floats("roi", &[0], &[]),
                        scales,
                        integers("sizes", &[1, 1, 1, 4]),
                    ],
                    &["out"],
                ),
                version,
            )
        };
        let mut session =
            Session::builder().commit_from_memory(&graph(floats("scales", &[0], &[])))?;
        let out = session.run(inputs![TensorRef::from_slice([1, 1, 1, 2], &[0., 4.])?])?;
        assert_eq!(out[0].as_slice(), [0., 1., 3., 4.]);
        for bad in [floats("scales", &[4], &[1.; 4]), integers("scales", &[])] {
            assert!(crate::import::load(&graph(bad), None).is_err());
        }
    }
    Ok(())
}
