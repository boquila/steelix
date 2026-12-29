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
    let p = plan(&[128, 64, 128, 64, 192], &[3]);
    let ops = [
        launch(&[0, 1]),
        launch(&[0, 2]),
        launch(&[2, 3]),
        launch(&[1, 4]),
        launch(&[3, 4]),
    ];
    let packing = Packing::new(&p, &ops, 0)?;
    assert_eq!(packing.words, 5 * 64);
    disjoint(&packing, &[0, 1, 2]);
    disjoint(&packing, &[1, 2, 3]);
    disjoint(&packing, &[1, 3, 4]);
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
