//! Decode decisions separately from the element-by-element error measurements.

use crate::{
    V,
    accuracy::{Tensor, close, cosine},
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
use std::sync::LazyLock;

const THRESHOLD: f32 = 0.001;

pub fn manifest() -> &'static V {
    static MANIFEST: LazyLock<V> = LazyLock::new(|| {
        serde_json::from_slice(include_bytes!("../../study.json")).expect("embedded study manifest")
    });
    &MANIFEST
}

pub fn hub_detector(case: &V) -> Option<&'static V> {
    if case["study"] != "hub" {
        return None;
    }
    manifest()["models"][case["model"].as_str()?].get("detector")
}

pub fn validate_outputs(case: &V, reference: &[Tensor]) -> Result<()> {
    if let Some(spec) = hub_detector(case) {
        let mut shape = vec![case["batch"].as_u64().context("missing batch")? as usize];
        shape.extend(serde_json::from_value::<Vec<usize>>(spec["shape"].clone())?);
        ensure!(
            reference
                .iter()
                .any(|t| t.name == "output0" && t.shape == shape),
            "expected Hub detector output0 with shape {shape:?}"
        );
    }
    if case["study"] == "ultralytics" {
        let batch = case["batch"].as_u64().context("missing batch")? as usize;
        ensure!(
            reference.iter().all(|t| t.shape.first() == Some(&batch)),
            "unexpected Ultralytics batch size"
        );
    }
    Ok(())
}

/// Maximum one-to-one assignment, so a duplicate prediction cannot fill two slots.
pub fn matching(edges: &[Vec<usize>], right_len: usize) -> Vec<Option<usize>> {
    fn assign(
        i: usize,
        edges: &[Vec<usize>],
        owners: &mut [Option<usize>],
        seen: &mut [bool],
    ) -> bool {
        for &j in &edges[i] {
            if seen[j] {
                continue;
            }
            seen[j] = true;
            if let Some(previous) = owners[j]
                && !assign(previous, edges, owners, seen)
            {
                continue;
            }
            owners[j] = Some(i);
            return true;
        }
        false
    }

    let mut order: Vec<_> = (0..edges.len()).collect();
    order.sort_by_key(|&i| edges[i].len());
    let mut owners = vec![None; right_len];
    let mut seen = vec![false; right_len];
    for i in order {
        seen.fill(false);
        assign(i, edges, &mut owners, &mut seen);
    }
    let mut result = vec![None; edges.len()];
    for (j, owner) in owners.into_iter().enumerate() {
        if let Some(i) = owner {
            result[i] = Some(j);
        }
    }
    result
}

#[derive(Default)]
struct Counts {
    score_error: f32,
    outside: usize,
    affected: f32,
    high: usize,
    crossed: usize,
    outside_high: usize,
    changed: usize,
    unmatched: usize,
}

impl Counts {
    fn observe(&mut self, actual: f32, expected: f32, different: bool, class_changed: bool) {
        let score = actual.max(expected);
        let high = score >= THRESHOLD;
        let crossed = (actual >= THRESHOLD) != (expected >= THRESHOLD);
        self.score_error = self.score_error.max((actual - expected).abs());
        if different {
            self.outside += 1;
            self.affected = self.affected.max(score);
        }
        self.high += usize::from(high);
        self.crossed += usize::from(crossed);
        self.outside_high += usize::from(different && high);
        self.changed += usize::from(class_changed && high);
        self.unmatched += usize::from((different || class_changed) && high || crossed);
    }

    fn write(&self, row: &mut V) {
        row["max_score_error"] = json!(self.score_error);
        row["outside_rows"] = json!(self.outside);
        row["highest_affected_score"] = json!(self.affected);
        row["rows_above_0.001"] = json!(self.high);
        row["threshold_crossings"] = json!(self.crossed);
        row["rows_outside_above_0.001"] = json!(self.outside_high);
    }
}

fn rows_close(actual: &[f32], expected: &[f32]) -> bool {
    actual.iter().zip(expected).all(|(&x, &y)| close(x, y))
}

// Each decoded row contains coordinates, confidence, class and optional task-specific values.
fn decoded(actual: &Tensor, expected: &Tensor, row: &mut V) -> Result<()> {
    let width = actual.shape[2];
    ensure!(width >= 6, "invalid detection output");
    let mut counts = Counts::default();
    let (mut missing, mut extra) = (0, 0);
    let per_image = actual.shape[1]
        .checked_mul(width)
        .context("oversized decoded prediction")?;
    for (x, y) in actual
        .data
        .chunks_exact(per_image)
        .zip(expected.data.chunks_exact(per_image))
    {
        let mut got = Vec::new();
        let mut want = Vec::new();
        for (a, b) in x.chunks_exact(width).zip(y.chunks_exact(width)) {
            counts.observe(a[4], b[4], !rows_close(a, b), false);
            if a[4] >= THRESHOLD {
                got.push(a);
            }
            if b[4] >= THRESHOLD {
                want.push(b);
            }
        }
        // Keep aligned raw errors even when the detections only changed order.
        if got.len() == want.len()
            && got
                .iter()
                .zip(&want)
                .all(|(a, b)| a[5] == b[5] && rows_close(a, b))
        {
            continue;
        }
        let edges: Vec<Vec<usize>> = want
            .iter()
            .map(|b| {
                got.iter()
                    .enumerate()
                    .filter_map(|(j, a)| {
                        (a[5] == b[5] && close(a[4], b[4]) && rows_close(a, b)).then_some(j)
                    })
                    .collect()
            })
            .collect();
        let matched = matching(&edges, got.len()).into_iter().flatten().count();
        missing += want.len() - matched;
        extra += got.len() - matched;
    }
    counts.write(row);
    row["missing_above_0_001"] = json!(missing);
    row["extra_above_0_001"] = json!(extra);
    Ok(())
}

// The modern layout is [batch, channels, anchors]. Older objectness heads
// store [batch, anchors, channels] and scale each class by the object score.
fn dense(task: &str, actual: &Tensor, expected: &Tensor, row: &mut V) -> Result<()> {
    let [_, d1, d2] = actual.shape[..] else {
        bail!("expected a 3D detector output")
    };
    let objectness = task == "objectness";
    let (channels, anchors) = if objectness { (d2, d1) } else { (d1, d2) };
    let extras = match task {
        "objectness" | "detect" => 0,
        "pose" => 51,
        "segment" => 32,
        "obb" => 1,
        _ => bail!("unknown dense task {task}"),
    };
    let start = if objectness { 5 } else { 4 };
    ensure!(
        channels > start + extras && channels < anchors,
        "unknown dense {task} layout {:?}",
        actual.shape
    );
    let mut counts = Counts::default();
    let per_image = channels
        .checked_mul(anchors)
        .context("oversized dense prediction")?;
    for (x, y) in actual
        .data
        .chunks_exact(per_image)
        .zip(expected.data.chunks_exact(per_image))
    {
        for i in 0..anchors {
            let mut different = false;
            let mut a = (f32::NEG_INFINITY, 0);
            let mut b = a;
            for c in 0..channels {
                let (u, v) = if objectness {
                    let offset = i * channels;
                    match c {
                        0..4 => (x[offset + c], y[offset + c]),
                        4 => continue,
                        _ => {
                            let u = x[offset + 4] * x[offset + c];
                            let v = y[offset + 4] * y[offset + c];
                            ensure!(u.is_finite() && v.is_finite(), "invalid objectness score");
                            (u, v)
                        }
                    }
                } else {
                    (x[c * anchors + i], y[c * anchors + i])
                };
                different |= !close(u, v);
                if (start..channels - extras).contains(&c) {
                    if u > a.0 {
                        a = (u, c);
                    }
                    if v > b.0 {
                        b = (v, c);
                    }
                }
            }
            counts.observe(a.0, b.0, different, a.1 != b.1);
        }
    }
    counts.write(row);
    row["changed_decisions"] = json!(counts.changed);
    row["unmatched_anchors"] = json!(counts.unmatched);
    Ok(())
}

fn labels(t: &Tensor, last_wins: bool) -> Result<Vec<usize>> {
    let width = *t.shape.last().context("expected class scores")?;
    ensure!(width > 0, "empty class scores");
    Ok(t.data
        .chunks_exact(width)
        .map(|values| {
            (1..width).fold(0, |best, i| {
                if values[i] > values[best] || last_wins && values[i] == values[best] {
                    i
                } else {
                    best
                }
            })
        })
        .collect())
}

// CTC collapses adjacent equal symbols before discarding blanks.
fn decode(seq: &[usize]) -> impl Iterator<Item = usize> + '_ {
    seq.iter()
        .copied()
        .enumerate()
        .filter_map(|(i, v)| (v != 0 && (i == 0 || seq[i - 1] != v)).then_some(v))
}

pub fn augment(case: &V, x: &Tensor, y: &Tensor, row: &mut V) -> Result<()> {
    let task = if case["study"] == "five" && case["model"] == "yolo26n-seg" {
        "segment"
    } else {
        case["task"].as_str().unwrap_or_default()
    };
    if let Some(spec) = hub_detector(case)
        && x.name == "output0"
    {
        dense(
            spec["task"].as_str().context("missing detector task")?,
            x,
            y,
            row,
        )?;
    } else if case["study"] == "hub" && matches!(x.shape.as_slice(), [_, 300, 6]) {
        decoded(x, y, row)?;
    } else {
        match task {
            "detect" | "segment" | "pose" | "obb" if x.shape.len() == 3 => {
                if x.shape[1] == 300 {
                    decoded(x, y, row)?;
                } else {
                    dense(task, x, y, row)?;
                }
            }
            "reid" => {
                let [_, width] = x.shape[..] else {
                    bail!("expected a matrix of embeddings")
                };
                ensure!(width > 0, "empty embedding");
                let mut minimum = 1.0_f64;
                for (u, v) in x.data.chunks_exact(width).zip(y.data.chunks_exact(width)) {
                    minimum = minimum.min(cosine(u, v)?);
                }
                row["min_cosine"] = json!(minimum);
            }
            "semantic" => {
                row["changed_decisions"] =
                    json!(x.data.iter().zip(&y.data).filter(|(a, b)| a != b).count());
            }
            _ => {}
        }
    }
    if matches!(task, "recognition" | "orientation" | "classify")
        || case["model"] == "SpeciesNetv4.0.0a"
        || x.name == "label"
    {
        let a = labels(x, task == "classify")?;
        let b = labels(y, task == "classify")?;
        let changed = a.iter().zip(&b).filter(|(u, v)| u != v).count();
        if task == "recognition" {
            let [_, steps, _] = x.shape[..] else {
                bail!("expected OCR sequences")
            };
            ensure!(steps > 0, "empty OCR sequence");
            row["changed_steps"] = json!(changed);
            row["changed_decisions"] = json!(
                a.chunks_exact(steps)
                    .zip(b.chunks_exact(steps))
                    .filter(|(u, v)| decode(u).ne(decode(v)))
                    .count()
            );
        } else {
            row["changed_decisions"] = json!(changed);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(shape: &[usize]) -> Tensor {
        Tensor {
            name: "output0".into(),
            shape: shape.to_vec(),
            data: vec![0.; shape.iter().product()],
        }
    }

    #[test]
    fn dense_class_changes_and_crossings_survive_element_tolerance() {
        for (model, channels) in [("yolov11n", 84), ("yolo11n-seg", 116)] {
            let case = json!({"study":"hub","model":model,"batch":1});
            let n = 8400;
            let mut reference = tensor(&[1, channels, n]);
            reference.data[4 * n] = 0.00099;
            reference.data[4 * n + 1] = 0.5;
            reference.data[5 * n + 1] = 0.49999;
            if channels == 116 {
                // Mask coefficients must not be interpreted as class probabilities.
                reference.data[84 * n..].fill(0.9);
            }
            let mut actual = reference.clone();
            actual.data[4 * n] = 0.00101;
            actual.data[5 * n + 1] = 0.50001;
            validate_outputs(&case, std::slice::from_ref(&reference)).unwrap();
            assert!(validate_outputs(&case, &[tensor(&[1, channels, 1])]).is_err());
            assert!(validate_outputs(&case, &[]).is_err());
            let mut row = json!({});
            augment(&case, &actual, &reference, &mut row).unwrap();
            assert_eq!(row["outside_rows"], 0);
            assert_eq!(row["changed_decisions"], 1);
            assert_eq!(row["threshold_crossings"], 1);
            assert_eq!(row["unmatched_anchors"], 2);
            assert_eq!(row["rows_above_0.001"], 2);
        }
    }

    #[test]
    fn objectness_scales_each_class_score() {
        let case = json!({"study":"hub","model":"MDv1000-spruce","batch":1});
        let mut y = tensor(&[1, 25_200, 8]);
        y.data[4] = 0.00199;
        y.data[5] = 0.5;
        let mut x = y.clone();
        x.data[4] = 0.00201;
        let mut row = json!({});
        augment(&case, &x, &y, &mut row).unwrap();
        assert_eq!(row["outside_rows"], 0);
        assert_eq!(row["threshold_crossings"], 1);
        assert_eq!(row["unmatched_anchors"], 1);
        assert!(hub_detector(&json!({"study":"local","model":"MDv1000-spruce"})).is_none());
    }

    #[test]
    fn decoded_matches_preserve_raw_order_and_never_reuse_rows() {
        let case = json!({"study":"five","model":"yolo26n-seg","batch":2});
        let mut y = tensor(&[2, 300, 6]);
        y.data[..12].copy_from_slice(&[1., 2., 3., 4., 0.001, 0., 4., 3., 2., 1., 0.001, 0.]);
        let mut x = y.clone();
        x.data[..12].rotate_left(6);
        let mut row = json!({});
        augment(&case, &x, &y, &mut row).unwrap();
        assert_eq!(row["outside_rows"], 2);
        assert_eq!(row["missing_above_0_001"], 0);
        assert_eq!(row["extra_above_0_001"], 0);
        x.data.copy_within(0..6, 6);
        augment(&case, &x, &y, &mut row).unwrap();
        assert_eq!(row["missing_above_0_001"], 1);
        assert_eq!(row["extra_above_0_001"], 1);
        x.data[10] = 0.00099;
        augment(&case, &x, &y, &mut row).unwrap();
        assert_eq!(row["missing_above_0_001"], 1);
        assert_eq!(row["extra_above_0_001"], 0);
        assert_eq!(row["threshold_crossings"], 1);
        assert_eq!(
            matching(&[vec![1, 2], vec![1, 3], vec![1, 3]], 4),
            vec![Some(2), Some(3), Some(1)]
        );
    }

    #[test]
    fn different_tie_rules_and_collapsed_ocr_steps() {
        let mut y = tensor(&[1, 2]);
        y.data.fill(0.5);
        let mut x = y.clone();
        x.data[0] += 0.00001;
        let mut row = json!({});
        for (task, changed) in [("classify", 1), ("orientation", 0)] {
            augment(&json!({"task":task}), &x, &y, &mut row).unwrap();
            assert_eq!(row["changed_decisions"], changed);
        }
        let mut y = tensor(&[1, 3, 2]);
        y.data.copy_from_slice(&[0., 1., 0., 1., 1., 0.]);
        let mut x = y.clone();
        x.data[2..4].reverse();
        let case = json!({"task":"recognition"});
        augment(&case, &x, &y, &mut row).unwrap();
        assert_eq!(row["changed_steps"], 1);
        assert_eq!(row["changed_decisions"], 0);
        x.data[4..].reverse();
        augment(&case, &x, &y, &mut row).unwrap();
        assert_eq!(row["changed_decisions"], 1);
    }

    #[test]
    fn embedding_minimum_and_exact_semantic_labels() {
        let case = json!({"study":"ultralytics","task":"reid","batch":2});
        let mut y = tensor(&[2, 2]);
        y.data.copy_from_slice(&[1., 0., 1., 0.]);
        let mut x = y.clone();
        x.data[2] = -1.;
        let mut row = json!({});
        augment(&case, &x, &y, &mut row).unwrap();
        assert_eq!(row["min_cosine"], -1.0);
        x.data[2] = 0.;
        assert!(augment(&case, &x, &y, &mut row).is_err());
        assert!(validate_outputs(&case, &[tensor(&[1, 2])]).is_err());
        x.data[2] = 1.00001;
        augment(&json!({"task":"semantic"}), &x, &y, &mut row).unwrap();
        assert_eq!(row["changed_decisions"], 1);
    }
}
