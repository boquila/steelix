use super::*;

fn ordered_extrema(axis: i64) -> [Node; 4] {
    let arg = |out, last| {
        let mut op = node("ArgMax", &["x"], &[out]);
        for (name, i) in [("axis", axis), ("select_last_index", last)] {
            op.attrs.push(Attr {
                name: name.into(),
                i,
                ..Default::default()
            });
        }
        op
    };
    [
        node("ReduceMin", &["x", "axes"], &["lo"]),
        node("ReduceMax", &["x", "axes"], &["hi"]),
        arg("first", 0),
        arg("last", 1),
    ]
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn dynamic_pointwise_repeats_and_separated_broadcast_axes() -> Result<()> {
    let shape = [2, 3, 5, 7];
    let data = |n: usize| (1..=n).map(|i| (i % 23 + 1) as f32 / 9.).collect();
    let bytes = model(Graph {
        inputs: vec![value("x", 1, &shape)],
        initializers: vec![
            real("two", &[], vec![2.]),
            real("chunk", &[2, 1, 1, 7], data(14)),
            real("holes", &[2, 1, 5, 1], data(10)),
            real("f", &[7], data(7)),
            real("gain", &[7], vec![0.1, -0.5, 1., -1., 0.3, 0.8, 2.]),
            real("rows", &[513, 1, 1, 1, 1], data(513)),
        ],
        nodes: vec![
            node("NonZero", &["x"], &["nz"]),
            node("Mul", &["two", "x"], &["scaled"]),
            node("Sub", &["chunk", "scaled"], &["shift"]),
            node("Div", &["shift", "f"], &["q"]),
            // The two broadcasts in holes are separated by a retained axis.
            node("Add", &["q", "holes"], &["sum"]),
            node("Mul", &["sum", "sum"], &["square"]),
            // Long enough to reach the final partial grid-stride iteration.
            node("Add", &["square", "rows"], &["wide"]),
            node("Mul", &["x", "f"], &["phase"]),
            node("Sin", &["phase"], &["s"]),
            node("Pow", &["s", "two"], &["power"]),
            node("Mul", &["power", "gain"], &["term"]),
            node("Add", &["x", "term"], &["wave"]),
        ],
        outputs: vec![
            value("q", 1, &shape),
            value("wide", 1, &[513, 2, 3, 5, 7]),
            value("wave", 1, &shape),
            value("nz", 7, &[4, -1]),
        ],
        ..Default::default()
    });
    let mut cpu = Session::from_memory(&bytes)?;
    let mut gpu = open_cuda(&bytes)?;
    for seed in [2, 9] {
        let x: Vec<_> = (0..210)
            .map(|i| ((i * 3 + seed) % 17 - 8) as f32 / 8.)
            .collect();
        let expected = cpu.infer(&x)?;
        let actual = gpu.infer(&x)?;
        for key in ["q", "wide", "wave"] {
            assert_eq!(actual[key].shape(), expected[key].shape());
            for (i, (&a, &b)) in actual[key]
                .as_slice()
                .iter()
                .zip(expected[key].as_slice())
                .enumerate()
            {
                if key == "wave" {
                    assert!((a - b).abs() < 5e-6, "wave[{i}] = {a} vs {b}");
                } else {
                    assert_eq!(a.to_bits(), b.to_bits(), "{key}[{i}]");
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn dynamic_extrema_keep_nan_resets_zero_signs_and_argmax_ties() -> Result<()> {
    let mut nodes = vec![node("NonZero", &["x"], &["nz"])];
    nodes.extend(ordered_extrema(1));
    let bytes = model(Graph {
        inputs: vec![value("x", 1, &[5, 257])],
        initializers: vec![ints("axes", &[1], &[1])],
        nodes,
        outputs: vec![
            value("lo", 1, &[5, 1]),
            value("hi", 1, &[5, 1]),
            value("first", 7, &[5, 1]),
            value("last", 7, &[5, 1]),
            value("nz", 7, &[2, -1]),
        ],
        ..Default::default()
    });
    let mut x = [0.0; 5 * 257];
    for (r, row) in x.as_chunks_mut::<257>().0.iter_mut().enumerate() {
        match r {
            0 => row[256] = -0.0,
            1 => {
                row[0] = f32::NAN;
                row[128] = f32::INFINITY;
            }
            2 => {
                row[1] = f32::NEG_INFINITY;
                row[4] = f32::INFINITY;
                row[90] = f32::NAN;
                row[150] = -42.0;
                row[187] = f32::NAN;
                row[226] = 3.0;
            }
            3 => row[256] = f32::NAN,
            _ => {
                row[1] = f32::INFINITY;
                row[256] = f32::INFINITY;
            }
        }
    }
    let mut cpu = Session::from_memory(&bytes)?;
    let mut gpu = open_cuda(&bytes)?;
    for _ in 0..2 {
        let expected = cpu.infer(&x)?;
        let actual = gpu.infer(&x)?;
        for key in ["first", "last"] {
            assert_eq!(actual[key].data(), expected[key].data(), "{key}");
        }
        for key in ["lo", "hi"] {
            for (&a, &b) in actual[key].as_slice().iter().zip(expected[key].as_slice()) {
                assert!(
                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    "{key} {a} vs {b}"
                );
            }
        }
        x.reverse();
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn dynamic_gather_rows_and_strided_i64_extrema_recover_after_bad_index() -> Result<()> {
    use crate::{TensorRef, inputs};
    let mut table = vec![1i64 << 54; 4 * 129 * 2];
    for (r, row) in table
        .as_chunks_mut::<{ 129 * 2 }>()
        .0
        .iter_mut()
        .enumerate()
    {
        // Adjacent integers above 2^53 distinguish exact and rounded comparisons.
        row[2] += 1;
        row[256] += 1;
        row[1] = i64::MIN + r as i64;
        row[5] = i64::MAX - r as i64;
        row[257] = row[5];
    }
    let mut nodes = vec![
        node("NonZero", &["ids"], &["nz"]),
        node("Gather", &["table", "ids"], &["x"]),
    ];
    nodes.extend(ordered_extrema(2));
    let bytes = model(Graph {
        inputs: vec![value("ids", 7, &[2, 2])],
        initializers: vec![
            ints("table", &[4, 129, 2], &table),
            ints("axes", &[1], &[2]),
        ],
        nodes,
        outputs: vec![
            value("x", 7, &[2, 2, 129, 2]),
            value("lo", 7, &[2, 2, 1, 2]),
            value("hi", 7, &[2, 2, 1, 2]),
            value("first", 7, &[2, 2, 1, 2]),
            value("last", 7, &[2, 2, 1, 2]),
            value("nz", 7, &[2, -1]),
        ],
        ..Default::default()
    });
    let mut cpu = Session::from_memory(&bytes)?;
    let mut gpu = open_cuda(&bytes)?;
    for ids in [
        [-4, 3, -1, 1],
        [1, 4, 1, 3],
        [2, 2, 0, -2],
        [0, 0, -5, 1],
        [1, 0, 3, 3],
    ] {
        let feed = || TensorRef::from_i64_slice([2, 2], &ids);
        let expected = cpu.run(inputs![feed()?]);
        let actual = gpu.run(inputs![feed()?]);
        if ids.iter().any(|&i| !(-4..4).contains(&i)) {
            assert!(expected.is_err() && actual.is_err());
            continue;
        }
        let (expected, actual) = (expected?, actual?);
        for key in ["x", "lo", "hi", "first", "last"] {
            assert_eq!(actual[key].shape(), expected[key].shape());
            assert_eq!(actual[key].data(), expected[key].data(), "{key}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn dynamic_layout_replays_uneven_pieces_and_strided_slices() -> Result<()> {
    let shape = [3, 5, 11, 13];
    let mut perm = node("Transpose", &["x"], &["permuted"]);
    perm.attrs.push(list("perm", &[0, 2, 3, 1]));
    let mut split = node("Split", &["permuted", "sizes"], &["left", "right"]);
    let mut join = node("Concat", &["right", "left"], &["both"]);
    for op in [&mut split, &mut join] {
        op.attrs.push(Attr {
            name: "axis".into(),
            i: -2,
            ..Default::default()
        });
    }
    let bytes = model(Graph {
        inputs: vec![value("x", 1, &shape)],
        initializers: vec![
            ints("sizes", &[2], &[6, 7]),
            ints("start", &[1], &[2]),
            ints("end", &[1], &[10]),
            ints("axis", &[1], &[-2]),
            ints("step", &[1], &[2]),
            real("zero", &[], vec![0.]),
            real("other", &[1, 11, 1, 1], (0..11).map(|i| i as f32).collect()),
        ],
        nodes: vec![
            node("NonZero", &["x"], &["nz"]),
            perm,
            split,
            join,
            node("Slice", &["both", "start", "end", "axis"], &["middle"]),
            node(
                "Slice",
                &["both", "start", "end", "axis", "step"],
                &["strided"],
            ),
            node("Greater", &["middle", "zero"], &["mask"]),
            node("Where", &["mask", "other", "middle"], &["selected"]),
        ],
        outputs: vec![
            value("both", 1, &[3, 11, 13, 5]),
            value("strided", 1, &[3, 11, 4, 5]),
            value("selected", 1, &[3, 11, 8, 5]),
            value("nz", 7, &[4, -1]),
        ],
        ..Default::default()
    });
    let mut cpu = Session::from_memory(&bytes)?;
    let mut gpu = open_cuda(&bytes)?;
    for shift in [4, 7] {
        let input: Vec<_> = (0..2145)
            .map(|i| ((i * 13 + shift) % 31 - 17) as f32)
            .collect();
        let wanted = cpu.infer(&input)?;
        let got = gpu.infer(&input)?;
        for name in ["both", "strided", "selected"] {
            assert_eq!(got[name].shape(), wanted[name].shape());
            assert_eq!(got[name].as_slice(), wanted[name].as_slice());
        }
    }
    Ok(())
}
