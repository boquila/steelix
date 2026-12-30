use super::*;

fn replay_graph() -> Graph {
    Graph {
        inputs: vec![value("step", 1, &[])],
        initializers: vec![real("zero", &[], vec![0.]), real("one", &[], vec![1.])],
        nodes: vec![
            node("Range", &["zero", "one", "step"], &["values"]),
            node("NonZero", &["values"], &["ids"]),
            node("Neg", &["values"], &["negative"]),
        ],
        outputs: vec![
            value("values", 1, &[-1]),
            value("ids", 7, &[1, -1]),
            value("negative", 1, &[-1]),
        ],
        ..Default::default()
    }
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn dynamic_growth_and_replay_preserve_context_and_output_storage() -> Result<()> {
    use cudarc::driver::{CudaContext, result::ctx};

    let mut session = open(replay_graph())?;
    std::thread::spawn(move || {
        let owner = CudaContext::new_non_primary(0, 0)?;
        let current = Some(owner.cu_ctx());
        // Start on ordinary host storage, then grow past the pinning threshold.
        assert_eq!(session.infer(&[1.])?["negative"].as_slice(), [0.]);
        // The large result outgrows the initial arena and output slab.
        // Smaller and empty outputs must not discard the warm buffers.
        let mut storage = None;
        for len in [32768usize, 1, 0, 256, 32768] {
            if len == 0 {
                assert!(session.infer(&[0.]).is_err());
                assert_eq!(ctx::get_current()?, current);
                continue;
            }
            let y = session.infer(&[1. / len as f32])?;
            assert_eq!(ctx::get_current()?, current);
            let values = y["values"].as_slice();
            let TensorData::Int64(ids) = y["ids"].data() else {
                panic!("expected INT64 positions");
            };
            assert_eq!(y["values"].shape(), [len]);
            assert_eq!(y["ids"].shape(), [1, len - 1]);
            assert_eq!(values.len(), len);
            assert_eq!(values[len - 1], (len - 1) as f32 / len as f32);
            assert!(ids.iter().copied().eq(1..len as i64));
            let neg = y["negative"].as_slice();
            assert_eq!(y["negative"].shape(), [len]);
            assert!(neg.iter().copied().eq(values.iter().map(|&v| -v)));
            assert!(y["values"].data.is_empty() && y["negative"].data.is_empty());
            // Both FP32 ranges share the slab. The intervening INT64 payload
            // uses two words per element and each output has an 11-word header.
            assert_eq!(
                neg.as_ptr(),
                values.as_ptr().wrapping_add(len + 22 + 2 * ids.len())
            );
            let ptrs = (values.as_ptr(), ids.as_ptr(), y["ids"].as_slice().as_ptr());
            assert_eq!(*storage.get_or_insert(ptrs), ptrs);
        }
        drop(session);
        assert_eq!(ctx::get_current()?, current);
        Ok(())
    })
    .join()
    .unwrap()
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn direct_outputs_survive_borrowed_replay() -> Result<()> {
    use crate::{backend::Backend, cuda::Cuda};

    let graph = Model::decode(model(replay_graph()).as_slice())?;
    let (_, ports, mut exec) =
        crate::dynamic::compile(graph, None, &Default::default(), Cuda.dynamic_device()?)?;
    assert!(exec.lends_outputs());
    let mut owned: Vec<_> = ports.iter().map(crate::Tensor::buffer).collect();
    assert!(exec.run(&[1.], &mut owned[..2]).is_err());
    exec.run(&[0.25], &mut owned)?;
    let y = exec.run_borrowed(&[0.5], &mut [])?;
    assert_eq!(y[2].as_slice(), [0., -0.5]);
    assert_eq!(owned[0].data, [0., 0.25, 0.5, 0.75]);
    assert_eq!(owned[1].data(), TensorData::Int64(&[1, 2, 3]));
    assert_eq!(owned[2].data, [0., -0.25, -0.5, -0.75]);
    exec.run(&[1.], &mut owned)?;
    assert_eq!(owned[1].shape(), [1, 0]);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn prefix_replays_shape_payloads_and_live_aliases_across_growth_and_errors() -> Result<()> {
    let float = |src: &str, dst: &str| {
        let mut op = node("Cast", &[src], &[dst]);
        op.attrs.push(Attr {
            name: "to".into(),
            i: 1,
            ..Default::default()
        });
        op
    };
    let mut nodes = vec![
        cast_indices(),
        // The released Shape storage is reused by later scalar allocations.
        node("Shape", &["x"], &["dims"]),
        float("dims", "width"),
        node("Gather", &["indices", "zero"], &["count"]),
        node("Gather", &["indices", "one"], &["pick"]),
        node("Gather", &["x", "pick"], &["chosen"]),
        node("Add", &["chosen", "width"], &["v0"]),
    ];
    for i in 0..34 {
        nodes.push(node("Neg", &[&format!("v{i}")], &[&format!("v{}", i + 1)]));
    }
    nodes.extend([
        // Range retires v34. Its two views have distinct later releases.
        node("Identity", &["v34"], &["a"]),
        node("Identity", &["v34"], &["b"]),
        node("Range", &["zero", "count", "one"], &["ids"]),
        float("ids", "ramp"),
        node("Add", &["ramp", "a"], &["shifted"]),
        node("Add", &["shifted", "b"], &["y"]),
        node("NonZero", &["x"], &["nz"]),
    ]);
    let mut session = open(Graph {
        inputs: vec![value("x", 1, &[3])],
        initializers: vec![int("zero", 0), int("one", 1)],
        nodes,
        outputs: vec![value("y", 1, &[-1]), value("nz", 7, &[1, -1])],
        ..Default::default()
    })?;
    // Exercise a failed Gather both before and after the cache is populated.
    // The long range grows both the dynamic arena and the readback buffer.
    for (count, pick, payload) in [
        (4usize, 3usize, 5.),
        (9, 2, 4.),
        (3, 0, 7.),
        (2, 4, 8.),
        (20_003, 2, -4.),
        (0, 1, 2.),
        (11, 2, -2.),
        (1, 3, 8.),
        (5, 2, 6.),
    ] {
        let x = [count as f32, pick as f32, payload];
        if pick >= x.len() {
            let err = session.infer(&x).err().unwrap();
            assert!(err.to_string().contains("CUDA Gather"));
            continue;
        }
        let out = session.infer(&x)?;
        assert_eq!(out["y"].shape(), [count]);
        for (i, &v) in out["y"].as_slice().iter().enumerate() {
            assert_eq!(v, i as f32 + 2. * (x[pick] + 3.));
        }
        let nz: Vec<_> = (0..3).filter(|&j| x[j] != 0.).map(|j| j as i64).collect();
        assert_eq!(out["nz"].data(), TensorData::Int64(&nz));
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn cached_index_chain_rechecks_counts_and_releases_views() -> Result<()> {
    // Force repeated arena reuse on both sides of the first count guard.
    fn chain(nodes: &mut Vec<Node>, src: &str, stem: &str) -> String {
        let mut prev = src.to_owned();
        for i in 0..36 {
            let dst = format!("{stem}_{i}");
            let op = if i % 2 == 0 { "Add" } else { "Sub" };
            nodes.push(node(op, &[&prev, "one"], &[&dst]));
            prev = dst;
        }
        prev
    }

    let mut nodes = Vec::new();
    let dense = chain(&mut nodes, "x", "before");
    let mut cast = cast_indices();
    cast.input[0] = "active".into();
    nodes.extend([
        node("NonZero", &[&dense], &["coords"]),
        node("Squeeze", &["coords", "axes"], &["ids"]),
        node("Gather", &[&dense, "ids"], &["active"]),
        cast,
        node("Gather", &["lookup", "indices"], &["mapped"]),
        node("Unique", &["active"], &["distinct", "", "", "counts"]),
    ]);
    let mapped = chain(&mut nodes, "mapped", "after");
    nodes.extend([
        node("CumSum", &[&mapped, "axis"], &["running"]),
        node("Unsqueeze", &["running", "axes"], &["view"]),
        node("Squeeze", &["view", "axes"], &["flat"]),
        node("Shape", &["view"], &["dims"]),
        node("Gather", &["dims", "last"], &["count"]),
        node("ScatterElements", &["zeros", "ids", "flat"], &["full"]),
        node("TopK", &["full", "k"], &["top", "which"]),
        node("Gather", &["x", "axis"], &["first"]),
        // The range length depends on data even with both counts unchanged.
        node("Range", &["zero", "first", "one"], &["range"]),
        node("Add", &["flat", "one"], &["next"]),
    ]);
    let mut session = open(Graph {
        inputs: vec![value("x", 1, &[521])],
        initializers: vec![
            real("zero", &[], vec![0.]),
            real("one", &[], vec![1.]),
            real("zeros", &[521], vec![0.; 521]),
            real(
                "lookup",
                &[17],
                (0..17).map(|i| (2 * i + 1) as f32).collect(),
            ),
            ints("axes", &[1], &[0]),
            int("axis", 0),
            int("last", 1),
            ints("k", &[1], &[5]),
        ],
        nodes,
        outputs: vec![
            value("distinct", 1, &[-1]),
            value("counts", 7, &[-1]),
            value("view", 1, &[1, -1]),
            value("count", 7, &[]),
            value("top", 1, &[5]),
            value("which", 7, &[5]),
            value("range", 1, &[-1]),
            value("next", 1, &[-1]),
        ],
        ..Default::default()
    })?;

    for n in [0usize, 1, 127, 128, 129, 513, 521, 0, 257, 1] {
        // Vary the second count alone, then change values with both counts fixed.
        for (seed, modulus) in [(0, 3), (1, 11), (2, 11), (3, 11)] {
            let mut x = [0.0f32; 521];
            for i in 0..n {
                let j = if i == 0 {
                    0
                } else {
                    1 + (i - 1 + seed * 79) % 520
                };
                x[j] = 1. + ((i + seed) % modulus) as f32;
            }
            if seed == 3 && n != 0 {
                let mut bad = x;
                bad[0] = 17.;
                assert!(session.infer(&bad).is_err());
            }
            let mut distinct = Vec::new();
            let mut prefix = Vec::new();
            let mut total = 0.;
            let mut full = [0.0f32; 521];
            for (j, &v) in x.iter().enumerate() {
                if v != 0. {
                    distinct.push(v);
                    total += 2. * v + 1.;
                    prefix.push(total);
                    full[j] = total;
                }
            }
            distinct.sort_by(f32::total_cmp);
            distinct.dedup();
            let counts: Vec<_> = distinct
                .iter()
                .map(|&v| x.iter().filter(|&&w| w == v).count() as i64)
                .collect();
            let mut order: Vec<_> = (0..521).collect();
            order.sort_by(|&a, &b| full[b].total_cmp(&full[a]));
            let which: Vec<_> = order[..5].iter().map(|&i| i as i64).collect();
            let top: Vec<_> = order[..5].iter().map(|&i| full[i]).collect();
            let range: Vec<_> = (0..x[0] as usize).map(|i| i as f32).collect();
            let next: Vec<_> = prefix.iter().map(|&v| v + 1.).collect();

            let out = session.infer(&x)?;
            assert_eq!(out["distinct"].as_slice(), distinct);
            assert_eq!(out["counts"].data(), TensorData::Int64(&counts));
            assert_eq!(out["view"].shape(), [1, n]);
            assert_eq!(out["view"].as_slice(), prefix);
            assert_eq!(out["count"].data(), TensorData::Int64(&[n as i64]));
            assert_eq!(out["top"].as_slice(), top);
            assert_eq!(out["which"].data(), TensorData::Int64(&which));
            assert_eq!(out["range"].as_slice(), range);
            assert_eq!(out["next"].as_slice(), next);
        }
    }
    Ok(())
}
