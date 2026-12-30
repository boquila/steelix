use super::*;

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn recurrent_gate_tiles_and_short_rows_match_cpu() -> Result<()> {
    // Both aligned widths and a tail. Both directions see odd, even
    // and empty sequence lengths to check both pages of hidden state.
    for h in [128i64, 256, 259] {
        let weights = |name: &str, dims: &[i64]| {
            let data = (0..dims.iter().product::<i64>())
                .map(|i| ((i * 13 % 37) - 18) as f32 / 1024.)
                .collect();
            real(name, dims, data)
        };
        let mut op = node(
            "LSTM",
            &["x", "w", "r", "b", "lengths", "state", "state"],
            &["y", "hidden", "cell"],
        );
        op.attrs = vec![
            Attr {
                name: "hidden_size".into(),
                i: h,
                ..Default::default()
            },
            Attr {
                name: "direction".into(),
                s: b"bidirectional".to_vec(),
                ..Default::default()
            },
        ];
        let bytes = model(Graph {
            inputs: vec![value("x", 1, &[5, 3, 1])],
            initializers: vec![
                weights("w", &[2, 4 * h, 1]),
                weights("r", &[2, 4 * h, h]),
                weights("b", &[2, 8 * h]),
                weights("state", &[2, 3, h]),
                Tensor {
                    name: "lengths".into(),
                    dtype: 6,
                    dims: vec![3],
                    int32_data: vec![4, 3, 0],
                    ..Default::default()
                }
                .into(),
            ],
            nodes: vec![op],
            outputs: vec![
                value("y", 1, &[5, 2, 3, h]),
                value("hidden", 1, &[2, 3, h]),
                value("cell", 1, &[2, 3, h]),
            ],
            ..Default::default()
        });
        let mut cpu = Session::from_memory(&bytes)?;
        let mut gpu = open_cuda(&bytes)?;
        for sign in [1., -1.] {
            let input = std::array::from_fn::<_, 15, _>(|i| sign * (i as f32 - 4.));
            let expected = cpu.infer(&input)?;
            let got = gpu.infer(&input)?;
            for name in ["y", "hidden", "cell"] {
                assert_eq!(got[name].shape(), expected[name].shape());
                for (&a, &b) in got[name].as_slice().iter().zip(expected[name].as_slice()) {
                    assert!((a - b).abs() <= 2e-6, "{name} {a} vs {b}");
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn dilated_channels_cross_both_signal_tile_sizes() -> Result<()> {
    let mut op = node("Conv", &["signal", "w"], &["y"]);
    op.attrs = vec![
        Attr {
            name: "group".into(),
            i: 2,
            ..Default::default()
        },
        list("dilations", &[3]),
        list("pads", &[8, 10]),
    ];
    let w: Vec<_> = (0..70 * 5 * 7).map(|i| (i % 13) as f32 - 6.).collect();
    let mut session = open(Graph {
        inputs: vec![value("x", 1, &[10300])],
        initializers: vec![
            ints("shape", &[3], &[2, 10, -1]),
            real("w", &[70, 5, 7], w.clone()),
        ],
        nodes: vec![
            node("NonZero", &["x"], &["ids"]),
            node("Gather", &["x", "ids"], &["samples"]),
            node("Reshape", &["samples", "shape"], &["signal"]),
            op,
        ],
        outputs: vec![value("y", 1, &[2, 70, -1])],
        ..Default::default()
    })?;
    for width in [515usize, 17, 69, 257] {
        let mut x = [0.; 10300];
        for (i, dst) in x[..20 * width].iter_mut().enumerate() {
            *dst = (i % 31 + 1) as f32;
        }
        let result = session.infer(&x)?;
        assert_eq!(result["y"].shape(), [2, 70, width]);
        for (r, row) in result["y"].as_slice().chunks_exact(width).enumerate() {
            for (j, &out) in row.iter().enumerate() {
                let mut expected = 0.;
                for channel in 0..5 {
                    for tap in 0..7 {
                        let q = (j + tap * 3).wrapping_sub(8);
                        if q < width {
                            let at = (r / 35 * 5 + channel) * width + q;
                            let filter = (r % 70 * 5 + channel) * 7 + tap;
                            expected += x[at] * w[filter];
                        }
                    }
                }
                assert_eq!(out, expected);
            }
        }
    }
    Ok(())
}
