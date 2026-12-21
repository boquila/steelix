use super::*;
use crate::backend::Op;

fn transpose(input: &str, output: &str, perm: &[i64]) -> Node {
    let mut step = node("Transpose", &[input], &[output]);
    step.attrs.push(Attr {
        name: "perm".into(),
        ints: perm.to_vec(),
        ..Default::default()
    });
    step
}

fn packed(axes: &[i64], expose: bool) -> Vec<u8> {
    let mut ops = vec![transpose("x", "packed", axes)];
    for (index, out) in [("i", "a"), ("j", "b"), ("k", "c")] {
        ops.push(node("Gather", &["packed", index], &[out]));
    }
    let mut outputs = vec!["q", "k_out", "v"];
    for (input, temp, out) in [("a", "ra", "q"), ("b", "rb", "k_out"), ("c", "rc", "v")] {
        ops.push(node("Reshape", &[input, "dims"], &[temp]));
        ops.push(transpose(temp, out, &[1, 0, 2]));
    }
    if expose {
        outputs.extend(["packed", "b"]);
    }
    model(
        &[1, 5, 2, 3, 8],
        ops,
        vec![
            integers("i", &[1]),
            integers("j", &[-1]),
            integers("k", &[0]),
            integers("dims", &[5, 4, 4]),
        ],
        &outputs,
    )
}

const AXES: &[i64] = &[3, 1, 2, 0, 4];

fn check(backend: impl Backend + 'static, expose: bool) {
    let bytes = packed(AXES, expose);
    let mut session = Session::builder()
        .with_backend(backend)
        .commit_from_memory(&bytes)
        .unwrap();
    let x: Vec<_> = (0..240).map(|i| i as f32).collect();
    let y = session
        .run(inputs![TensorRef::from_slice([1, 5, 2, 3, 8], &x).unwrap()])
        .unwrap();
    for (out, part) in [1, 2, 0].into_iter().enumerate() {
        assert_eq!(y[out].shape(), [4, 5, 4]);
        for head in 0..4 {
            for t in 0..5 {
                let base = ((t * 2 + head / 2) * 3 + part) * 8 + head % 2 * 4;
                let dst = (head * 5 + t) * 4;
                assert_eq!(&y[out].as_slice()[dst..dst + 4], &x[base..base + 4]);
            }
        }
    }
    if expose {
        let expected: Vec<_> = (0..240)
            .map(|i| x[(i % 80 / 8 * 3 + i / 80) * 8 + i % 8])
            .collect();
        assert_eq!(y[3].as_slice(), expected.as_slice());
        assert_eq!(y[4].as_slice(), &expected[160..]);
    }
}

#[test]
fn packed_slices_keep_batch_and_exposed_outputs() {
    let (plan, _, _) = crate::import::load(&packed(AXES, false), None).unwrap();
    assert_eq!(plan.steps.len(), 6);
    assert_eq!(
        plan.steps
            .iter()
            .filter(|s| matches!(
                s.op,
                Op::Copy {
                    rows: 10,
                    width: 8,
                    src_pitch: 24,
                    ..
                }
            ))
            .count(),
        3
    );
    check(Cpu::default(), false);
    check(Cpu::default(), true);
}

#[test]
fn packed_slices_reject_reordered_rows() {
    let (plan, _, _) = crate::import::load(&packed(&[3, 2, 1, 0, 4], false), None).unwrap();
    assert_eq!(
        plan.steps
            .iter()
            .filter(|s| matches!(s.op, Op::Gather { .. }))
            .count(),
        3
    );
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a WGPU adapter"]
fn packed_slices_on_wgpu() {
    check(crate::gpu::Wgpu, false);
    check(crate::gpu::Wgpu, true);
}

#[test]
fn packed_slices_keep_dynamic_bounds_checks() {
    let graph = feeds::graph(
        &[("x", 1, &[1, 5, 2, 3, 8]), ("index", 7, &[1])],
        vec![
            transpose("x", "packed", AXES),
            node("Gather", &["packed", "index"], &["out"]),
        ],
    );
    let mut session = Session::builder().commit_from_memory(&graph).unwrap();
    let x: Vec<_> = (0..240).map(|i| i as f32).collect();
    for index in [-1, 3, 0] {
        let value = [index];
        let result = session.run(inputs![
            TensorRef::from_slice([1, 5, 2, 3, 8], &x).unwrap(),
            TensorRef::from_i64_slice([1], &value).unwrap()
        ]);
        if index == 3 {
            assert!(result.is_err());
        } else {
            let from = if index == 0 { 0 } else { 16 };
            assert_eq!(&result.unwrap()[0].as_slice()[..8], &x[from..from + 8]);
        }
    }
}
