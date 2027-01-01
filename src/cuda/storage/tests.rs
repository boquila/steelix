use super::{ImportedPlan, Packing, prepare};
use crate::{
    Result,
    backend::{Plan, Slot},
    cuda::schedule::Launch,
};

fn plan(sizes: &[usize], outputs: &[usize]) -> Plan {
    Plan {
        slots: sizes
            .iter()
            .map(|&size| Slot {
                size,
                initial: None,
            })
            .collect(),
        steps: vec![],
        input: 0,
        input_shape: vec![sizes[0]],
        outputs: outputs.to_vec(),
        output_shapes: outputs.iter().map(|&id| vec![sizes[id]]).collect(),
    }
}

// Storage depends only on the captured buffer IDs and launch order.
fn launch(buffers: &[usize]) -> Launch {
    Launch {
        entry: "test",
        blocks: 1,
        threads: 1,
        buffers: buffers.to_vec(),
        params: vec![],
        layout: None,
    }
}

fn disjoint(p: &Packing, live: &[usize]) {
    for (i, &id) in live.iter().enumerate() {
        let a = p.ranges[id].as_ref().unwrap();
        assert_eq!(a.start % 64, 0);
        assert!(a.start < a.end && a.end <= p.words);
        for &other in &live[..i] {
            let b = p.ranges[other].as_ref().unwrap();
            assert!(
                a.end <= b.start || b.end <= a.start,
                "{id} {a:?} overlaps {other} {b:?}"
            );
        }
    }
}

#[test]
fn same_launch_stays_disjoint_and_expired_input_splits_in_two() -> Result<()> {
    let graph = plan(&[128, 128, 63, 61, 64], &[4]);
    let ops = [launch(&[0, 1]), launch(&[1, 2, 3]), launch(&[2, 3, 4])];
    let p = Packing::new(&graph, &ops, 0)?;
    for op in &ops {
        disjoint(&p, &op.buffers);
    }
    // Both smaller results fit in the input's former 128 words.
    assert_eq!(p.words, 256);
    for (id, slot) in graph.slots.iter().enumerate() {
        assert_eq!(p.ranges[id].as_ref().unwrap().len(), slot.size);
    }
    Ok(())
}

#[test]
fn reversing_equal_size_ties_closes_a_gap_between_live_results() -> Result<()> {
    // In aligned units the lifetimes are 2 at [0,2], 1 at [1,4],
    // 2 at [2,3], 1 at [3,6] and 3 at [4,5]. The forward order uses
    // six units. Reversing the lifetimes reaches the five-unit peak.
    // Extend the graph to the retry limit with short-lived temporaries.
    // Only metadata is planned, even for the 80 MiB case.
    for (count, unit) in [(5, 64), (1024, 1 << 22)] {
        let mut sizes = vec![2 * unit, unit, 2 * unit, unit, 3 * unit];
        sizes.resize(count, 1);
        let p = plan(&sizes, &[3]);
        let mut ops = vec![
            launch(&[0, 1]),
            launch(&[0, 2]),
            launch(&[2, 3]),
            launch(&[1, 4]),
            launch(&[3, 4]),
        ];
        ops.extend((5..count).map(|id| launch(&[id])));
        let packing = Packing::new(&p, &ops, 0)?;
        assert_eq!(packing.words, 5 * unit);
        disjoint(&packing, &[0, 1, 2]);
        disjoint(&packing, &[1, 2, 3]);
        disjoint(&packing, &[1, 3, 4]);
        for id in 5..count {
            disjoint(&packing, &[3, id]);
        }
    }
    Ok(())
}

#[test]
fn retain_input_and_repeated_outputs_but_skip_unused_storage() -> Result<()> {
    let mut graph = plan(&[64; 8], &[0, 1, 1, 4, 5]);
    for id in [2, 3, 4] {
        graph.slots[id].initial = Some(vec![1.; 64]);
    }
    // Slot 4 is a constant output. Slot 3 and temporary 7 are dead.
    let ops = [launch(&[2, 1]), launch(&[0, 1, 6]), launch(&[6, 5])];
    let p = Packing::new(&graph, &ops, 0)?;
    disjoint(&p, &[0, 1, 6, 5]);
    assert_eq!(p.constants, [2, 4]);
    for id in [2, 3, 4, 7] {
        assert!(p.ranges[id].is_none());
    }
    Ok(())
}

#[test]
fn multipart_output_stays_live_between_writes() -> Result<()> {
    let graph = plan(&[64, 128, 64, 64, 128], &[4]);
    // The first half of slot 1 must survive the computation of its second half.
    let ops = [
        launch(&[0, 1]),
        launch(&[0, 2]),
        launch(&[2, 3]),
        launch(&[3, 1]),
        launch(&[1, 4]),
    ];
    let p = Packing::new(&graph, &ops, 0)?;
    disjoint(&p, &[0, 1, 2]);
    disjoint(&p, &[1, 2, 3]);
    disjoint(&p, &[1, 4]);
    Ok(())
}

#[test]
fn shared_workspace_survives_intervening_launches() -> Result<()> {
    let graph = plan(&[64; 4], &[3]);
    let tmp = graph.slots.len();
    let ops = [
        launch(&[0, tmp]),
        launch(&[0, 1]),
        launch(&[tmp, 1, 2]),
        launch(&[2, tmp]),
        launch(&[tmp, 3]),
    ];
    let p = Packing::new(&graph, &ops, 129)?;
    assert_eq!(p.ranges[tmp].as_ref().unwrap().len(), 129);
    disjoint(&p, &[tmp, 0, 1]);
    disjoint(&p, &[tmp, 1, 2]);
    disjoint(&p, &[tmp, 3]);
    Ok(())
}

#[test]
fn limit_applies_only_to_live_tensors_before_lowering() -> Result<()> {
    use crate::backend::MAX_ELEMENTS;
    let mut p = plan(&[4, MAX_ELEMENTS + 1, 4], &[0]);
    p.slots[2].initial = Some(vec![1.; 4]);
    let mut p = prepare(ImportedPlan(p))?;
    assert!(p.slots[2].initial.is_none());
    p.outputs.push(1);
    assert!(prepare(ImportedPlan(p)).is_err());
    Ok(())
}

#[test]
fn identity_with_empty_and_constant_outputs_needs_only_input_storage() -> Result<()> {
    let mut p = plan(&[64, 0, 3], &[0, 0, 1, 2]);
    p.slots[1].initial = Some(Vec::new());
    p.slots[2].initial = Some(vec![1., 2., 3.]);
    let p = prepare(ImportedPlan(p))?;
    let packing = Packing::new(&p, &[], 0)?;
    assert_eq!(packing.constants, [2]);
    assert_eq!(packing.ranges[0], Some(0..64));
    assert_eq!(packing.words, 64);
    Ok(())
}

#[test]
fn direct_weight_slabs_exclude_padding_and_transformed_filters() {
    let shape = |pairs: &[(usize, usize)]| super::slab_size(pairs.iter().copied());
    let full = 16 * 1024 * 1024 / size_of::<f32>();
    assert_eq!(shape(&[(full, full); 5]), (4, 4 * full));
    assert_eq!(shape(&[(full + 1, full + 1)]), (0, 0));
    assert_eq!(shape(&[(4097, 4097), (65, 65), (16, 9)]), (2, 4160 + 65));
    assert_eq!(shape(&[(16, 9), (4097, 4097)]), (0, 0));
    assert_eq!(shape(&[(0, 0)]), (0, 0));
}

#[test]
fn small_constants_keep_exact_views_and_a_bounded_upload() -> Result<()> {
    let mut sizes = vec![1, 3, 4097, 65];
    sizes.extend([4096; 64]);
    // Two padded ranges occupy 192 words. Fill the remaining 3904 words
    // after 63 full tensors. An oversized tensor and the 64th stay direct.
    sizes.extend([3904, 1]);
    let mut p = plan(&sizes, &(1..sizes.len()).collect::<Vec<_>>());
    for (id, slot) in p.slots.iter_mut().enumerate().skip(1) {
        slot.initial = Some(vec![id as f32; slot.size]);
    }
    let mut ids = Packing::new(&p, &[], 0)?.constants;
    let mut locations = vec![None; sizes.len()];
    let mut staging = Vec::new();
    super::pack_constants(&p, &mut ids, &mut locations, &mut staging);
    assert_eq!(ids, [2, 67, 69]);
    assert_eq!(staging.len() * size_of::<f32>(), 1024 * 1024);
    for (id, slot) in p.slots.iter().enumerate().skip(1) {
        if ids.contains(&id) {
            assert!(locations[id].is_none());
            continue;
        }
        let (buffer, range) = locations[id].as_ref().unwrap();
        assert_eq!((*buffer, range.start % 64), (1, 0));
        assert_eq!(&staging[range.clone()], slot.initial.as_deref().unwrap());
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn packed_constants_are_readable_after_staging_drops() -> Result<()> {
    use crate::{Tensor, backend::Backend, cuda::Cuda};
    let mut p = plan(&[2, 3, 4097, 65, 8193], &[3, 2, 4, 1, 3, 0, 4]);
    for (id, slot) in p.slots.iter_mut().enumerate().skip(1) {
        slot.initial = Some(vec![id as f32; slot.size]);
    }
    let mut exec = Cuda.compile(&p)?;
    let mut outputs = p
        .output_shapes
        .iter()
        .map(|s| Tensor::from_array((s.clone(), vec![0.; s[0]])))
        .collect::<Result<Vec<_>>>()?;
    for input in [[1., -2.], [7., 6.]] {
        exec.run(&input, &mut outputs)?;
        for (&id, out) in p.outputs.iter().zip(&outputs) {
            assert_eq!(
                out.as_slice(),
                p.slots[id].initial.as_deref().unwrap_or(&input)
            );
        }
    }
    Ok(())
}

fn split_plan() -> Plan {
    use crate::backend::{Map, Op, Step};
    let n = 1 << 19;
    let total = 2 * n + 11;
    let copy = |dst, from| Step {
        src: vec![0],
        dst,
        op: Op::Copy {
            rows: 1,
            width: n,
            from,
            to: 0,
            src_pitch: total,
            dst_pitch: n,
        },
        len: n,
    };
    let mut p = plan(&[total, n, n, n], &[2, 3, 2]);
    p.steps = vec![
        copy(1, 5),
        copy(2, n + 11),
        Step {
            src: vec![1],
            dst: 3,
            op: Op::Map(Map::Neg),
            len: n,
        },
    ];
    p
}

#[test]
fn split_input_owns_every_destination_before_replay() -> Result<()> {
    let mut p = split_plan();
    let (mut ops, _) = crate::cuda::schedule::lower(&p, &[])?;
    let n = p.slots[1].size;
    let packing = Packing::new(&p, &ops, 0)?;
    assert_eq!(packing.parts, [(1, 5..5 + n), (2, n + 11..2 * n + 11)]);
    assert!(packing.ranges[0].is_none());
    disjoint(&packing, &[1, 2, 3]);
    assert_eq!(packing.words, 3 * n);
    // Repeated reads are legal, repeated destinations are not.
    ops[1].params[2] = 5;
    assert_eq!(super::input_parts(&p, &ops).len(), 2);
    ops[1].buffers[1] = 1;
    assert!(super::input_parts(&p, &ops).is_empty());
    ops[1].buffers[1] = 2;
    ops[1].params[2] = u32::MAX;
    assert!(super::input_parts(&p, &ops).is_empty());
    ops[1].params[2] = 5;
    ops[2].buffers[0] = 0;
    assert!(super::input_parts(&p, &ops).is_empty());
    ops[2].buffers[0] = 1;
    p.outputs.push(0);
    assert!(super::input_parts(&p, &ops).is_empty());
    Ok(())
}

#[test]
fn borrowed_input_ranges_clip_to_the_destination() -> Result<()> {
    let input = [1., 2., 3., 4., 5., 6., 7., 8., 9.];
    let row = [10., 11., 12.];
    let feeds = [(1, &row[..]), (5, &row[..])];
    let mut dst = [0.; 5];
    super::segments(&input, &feeds, 2..7, |offset, data| {
        dst[offset..offset + data.len()].copy_from_slice(data);
        Ok(())
    })?;
    assert_eq!(dst, [11., 12., 5., 10., 11.]);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn borrowed_inputs_and_packed_inputs_share_a_cuda_graph() -> Result<()> {
    use crate::{backend::Backend, cuda::Cuda};
    let p = split_plan();
    let n = p.slots[1].size;
    let packed = vec![3.; p.slots[0].size];
    let mut exec = Cuda.compile_imported(ImportedPlan(p))?;
    assert!(exec.borrows_feeds());
    let mut row = vec![0.; n];
    let mut other = vec![0.; n];
    for ranges in [
        [(5, &row[..]), (usize::MAX, &other[..])],
        [(5, &row[..]), (n + 4, &other[..])],
        [(n + 11, &other[..]), (5, &row[..])],
    ] {
        assert!(exec.run_feeds(&packed, &ranges, &mut []).is_err());
    }
    for seed in [11., -7.] {
        row.fill(seed);
        other.fill(seed + 2.);
        let out = exec.run_feeds(&packed, &[(5, &row), (n + 11, &other)], &mut [])?;
        for (tensor, expected) in out.iter().zip([seed + 2., -seed, seed + 2.]) {
            assert!(tensor.as_slice().iter().all(|&x| x == expected));
        }
        let out = exec.run_borrowed(&packed, &mut [])?;
        for (tensor, expected) in out.iter().zip([3., -3., 3.]) {
            assert!(tensor.as_slice().iter().all(|&x| x == expected));
        }
    }
    Ok(())
}

#[test]
fn small_winograd_filter_never_shares_its_expansion_space() {
    let pairs = 8 * 16;
    let mut p = plan(&[1, 3, 16 * pairs, 5], &[1, 2, 3]);
    p.slots[1].initial = Some(vec![1.; 3]);
    p.slots[2].initial = Some(vec![2.; 9 * pairs]);
    p.slots[3].initial = Some(vec![3.; 5]);
    let mut ids = vec![1, 2, 3];
    let mut locations = vec![None; 4];
    super::pack_constants(&p, &mut ids, &mut locations, &mut Vec::new());
    assert_eq!(ids, [2]);
    assert!(locations[2].is_none());
}
