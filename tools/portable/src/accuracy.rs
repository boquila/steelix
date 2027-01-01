//! Validate the worker's named FP32 outputs against the ONNX Runtime CPU reference.
use crate::{V, detector};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::HashSet, fs, path::Path};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

fn elements(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .context("Output size overflow")
}

pub fn read(work: &Path) -> Result<Vec<Tensor>> {
    let meta: Vec<(String, Vec<usize>)> =
        serde_json::from_slice(&fs::read(work.join("outputs.json"))?)?;
    ensure!(!meta.is_empty(), "Missing outputs");
    let mut seen = HashSet::new();
    let mut tensors = Vec::with_capacity(meta.len());
    for (i, (name, shape)) in meta.into_iter().enumerate() {
        ensure!(
            !name.is_empty() && seen.insert(name.clone()),
            "Invalid or repeated output name {name}"
        );
        let bytes = fs::read(work.join(format!("out{i}.bin")))?;
        ensure!(
            elements(&shape)?.checked_mul(4) == Some(bytes.len()),
            "Invalid FP32 output size for {name}"
        );
        let data: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "Invalid FP32 output {name}"
        );
        tensors.push(Tensor { name, shape, data });
    }
    Ok(tensors)
}

pub fn close(actual: f32, expected: f32) -> bool {
    (actual - expected).abs() <= 1e-4 + 1e-4 * expected.abs()
}

pub fn cosine<T: Copy + Into<f64>>(x: &[T], y: &[T]) -> Result<f64> {
    ensure!(x.len() == y.len(), "Mismatched vector sizes");
    let (mut xy, mut xx, mut yy) = (0f64, 0f64, 0f64);
    for (&a, &b) in x.iter().zip(y) {
        let (a, b) = (a.into(), b.into());
        xy += a * b;
        xx += a * a;
        yy += b * b;
    }
    let norm = xx.sqrt() * yy.sqrt();
    ensure!(
        norm > 0. && norm.is_finite(),
        "Unexpected empty or invalid vector"
    );
    Ok((xy / norm).clamp(-1., 1.))
}

fn width(t: &Tensor) -> Result<usize> {
    t.shape
        .last()
        .copied()
        .filter(|&n| n > 0 && !t.data.is_empty())
        .with_context(|| format!("Empty vectors in {}", t.name))
}

// Check every embedding, including padding positions, in double precision.
fn vector_errors(x: &Tensor, y: &Tensor, row: &mut V) -> Result<()> {
    let n = width(x)?;
    let mut outside = 0usize;
    let mut min_cosine = 1f64;
    let mut max_error = 0f64;
    let mut max_fraction = 0f64;
    for (a, b) in x.data.chunks_exact(n).zip(y.data.chunks_exact(n)) {
        let mut squared_error = 0.;
        let mut squared_reference = 0.;
        for (&p, &q) in a.iter().zip(b) {
            squared_error += (f64::from(p) - f64::from(q)).powi(2);
            squared_reference += f64::from(q).powi(2);
        }
        let error = (squared_error / n as f64).sqrt();
        let allowance = 1e-4 + 1e-4 * (squared_reference / n as f64).sqrt();
        outside += usize::from(error > allowance);
        max_error = max_error.max(error);
        max_fraction = max_fraction.max(error / allowance);
        min_cosine = min_cosine.min(cosine(a, b)?);
    }
    row["vectors"] = json!(x.data.len() / n);
    row["outside_vector_tolerance"] = json!(outside);
    row["max_vector_rms_error"] = json!(max_error);
    row["max_vector_error_fraction"] = json!(max_fraction);
    row["min_cosine"] = json!(min_cosine);
    Ok(())
}

fn pooled_cosine(case: &V, x: &Tensor, y: &Tensor, work: &Path) -> Result<Option<f64>> {
    let Some((i, feed)) = case["feeds"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .find(|(_, f)| f[0] == "attention_mask")
    else {
        return Ok(None);
    };
    let &[batch, steps, hidden] = x.shape.as_slice() else {
        anyhow::bail!("Expected batched token vectors");
    };
    ensure!(
        feed[1] == "i64" && feed[2] == json!([batch, steps]),
        "Invalid attention mask shape or type"
    );
    let mask = fs::read(work.join(format!("in{i}.bin")))?;
    ensure!(
        (batch * steps).checked_mul(8) == Some(mask.len()),
        "Invalid attention mask length"
    );
    let mut minimum = 1f64;
    for (index, weights) in mask.chunks_exact(steps * 8).enumerate() {
        let pool = |t: &Tensor| {
            let mut pooled = vec![0.; hidden];
            for (j, weight) in weights.as_chunks::<8>().0.iter().enumerate() {
                let weight = i64::from_le_bytes(*weight) as f64;
                let offset = (index * steps + j) * hidden;
                for (sum, &value) in pooled.iter_mut().zip(&t.data[offset..offset + hidden]) {
                    *sum += weight * f64::from(value);
                }
            }
            pooled
        };
        minimum = minimum.min(cosine(&pool(x), &pool(y))?);
    }
    Ok(Some(minimum))
}

fn correlation(x: &Tensor, y: &Tensor) -> Result<f64> {
    let n = width(x)?;
    let center = |data: &[f32]| {
        let mean = data.iter().copied().map(f64::from).sum::<f64>() / n as f64;
        data.iter()
            .map(|&v| f64::from(v) - mean)
            .collect::<Vec<_>>()
    };
    let mut minimum = 1f64;
    for (a, b) in x.data.chunks_exact(n).zip(y.data.chunks_exact(n)) {
        minimum = minimum.min(cosine(&center(a), &center(b))?);
    }
    Ok(minimum)
}

fn profile_errors(
    case: &V,
    x: &Tensor,
    y: &Tensor,
    first: bool,
    work: &Path,
    row: &mut V,
) -> Result<()> {
    let name = x.name.as_str();
    if name == "logits"
        || (case["study"] == "clouds" && matches!(name, "masked_scores" | "unmasked_scores"))
        || (first && matches!(case["model"].as_str(), Some("silero-vad" | "magika")))
    {
        let n = width(x)?;
        let label = |values: &[f32]| {
            if n == 1 {
                return usize::from(values[0] >= 0.5);
            }
            // The first class wins ties.
            (1..n).fold(0, |best, i| if values[i] > values[best] { i } else { best })
        };
        let changed = x
            .data
            .chunks_exact(n)
            .zip(y.data.chunks_exact(n))
            .filter(|(a, b)| label(a) != label(b))
            .count();
        row["changed_decisions"] = json!(changed);
    }
    if name == "last_hidden_state" {
        vector_errors(x, y, row)?;
        if let Some(minimum) = pooled_cosine(case, x, y, work)? {
            row["min_pooled_cosine"] = json!(minimum);
        }
    }
    if name == "waveform" {
        row["correlation"] = json!(correlation(x, y)?);
    }
    Ok(())
}

fn validate_reference(case: &V, reference: &[Tensor]) -> Result<()> {
    match case["study"].as_str() {
        Some("smoke") => {
            ensure!(
                reference.len() == 1
                    && reference[0].name == "y"
                    && reference[0].shape == [1, 3]
                    && reference[0]
                        .data
                        .iter()
                        .zip([10f32, 12., 14.])
                        .all(|(&x, y)| (x - y).abs() <= 1e-7 * y),
                "Unexpected result for the bundled linear model"
            );
        }
        Some("clouds") => {
            let name = case["model"]
                .as_str()
                .context("Missing point cloud model")?;
            let expected = &detector::manifest()["models"][name]["outputs"];
            ensure!(
                expected
                    .as_object()
                    .is_some_and(|o| o.len() == reference.len())
                    && reference
                        .iter()
                        .all(|t| expected[&t.name] == json!(t.shape)),
                "Unexpected point cloud outputs"
            );
        }
        Some("hub" | "five" | "ultralytics") => detector::validate_outputs(case, reference)?,
        _ => {}
    }
    if case.get("external").is_some() {
        ensure!(
            reference.len() == 2
                && reference[0].name == "last_hidden_state"
                && reference[1].name == "sentence_embedding",
            "Unexpected text outputs"
        );
    }
    Ok(())
}

pub fn compare(case: &V, actual: &[Tensor], reference: &[Tensor], work: &Path) -> Result<Vec<V>> {
    ensure!(
        !actual.is_empty() && actual.len() == reference.len(),
        "Missing or unexpected outputs"
    );
    validate_reference(case, reference)?;
    let mut rows = Vec::with_capacity(reference.len());
    let mut seen = HashSet::new();
    for (x, y) in actual.iter().zip(reference) {
        ensure!(
            !x.name.is_empty() && x.name == y.name && seen.insert(&x.name),
            "Output names or order changed"
        );
        ensure!(
            x.shape == y.shape
                && x.data.len() == y.data.len()
                && x.data.len() == elements(&x.shape)?,
            "Invalid output shape for {}",
            x.name
        );
        let exact = case["study"] == "clouds"
            && matches!(x.name.as_str(), "semantic" | "tree_id" | "grid" | "inverse");
        let mut max_abs = 0f32;
        let mut sum = 0f64;
        let mut outside = 0usize;
        for (&a, &b) in x.data.iter().zip(&y.data) {
            let error = (a - b).abs();
            max_abs = max_abs.max(error);
            sum += f64::from(error);
            outside += usize::from(if exact { a != b } else { !close(a, b) });
        }
        ensure!(sum.is_finite(), "Invalid FP32 output for {}", x.name);
        // Empty decoder state is valid. Its mean and maximum errors are zero.
        let mut row = json!({"name":x.name, "shape":x.shape, "max_abs":f64::from(max_abs),
            "mean_abs":sum / x.data.len().max(1) as f64, "outside":outside});
        match case["study"].as_str() {
            Some("clouds" | "other") => {
                profile_errors(case, x, y, rows.is_empty(), work, &mut row)?
            }
            Some("hub" | "five" | "ultralytics") => {
                ensure!(!x.data.is_empty(), "Empty output for {}", x.name);
                if case.get("external").is_some() {
                    vector_errors(x, y, &mut row)?;
                } else if case["study"] == "five"
                    && matches!(x.name.as_str(), "image_embeds" | "embedding")
                {
                    // Report the least similar image or audio embedding in the batch.
                    // The pass criterion for these outputs remains elementwise.
                    let n = width(x)?;
                    let mut minimum = 1f64;
                    for (a, b) in x.data.chunks_exact(n).zip(y.data.chunks_exact(n)) {
                        minimum = minimum.min(cosine(a, b)?);
                    }
                    row["min_cosine"] = json!(minimum);
                }
                detector::augment(case, x, y, &mut row)?;
            }
            // Local output names have no study-specific meaning.
            _ => {}
        }
        rows.push(row);
    }
    Ok(rows)
}

pub fn differs(case: &V, outputs: &[V]) -> bool {
    if case.get("external").is_some() {
        // The intermediate activations are assessed per vector. The final
        // embedding must also meet the tolerance for every scalar.
        return outputs.len() != 2
            || outputs[0]["name"] != "last_hidden_state"
            || outputs[1]["name"] != "sentence_embedding"
            || outputs[1]["outside"] != 0
            || outputs.iter().any(|r| {
                r["outside_vector_tolerance"] != 0
                    || r["min_cosine"].as_f64().is_none_or(|v| v < 0.9999999)
            });
    }
    outputs.is_empty()
        || outputs.iter().any(|row| {
            let decisions = if row.get("unmatched_anchors").is_some() {
                row["unmatched_anchors"] != 0
            } else if row.get("missing_above_0_001").is_some() {
                row["missing_above_0_001"] != 0 || row["extra_above_0_001"] != 0
            } else {
                row.get("changed_decisions").is_some_and(|n| n != 0)
            };
            row["outside"] != 0
                || decisions
                || row.get("threshold_crossings").is_some_and(|n| n != 0)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(name: &str, shape: &[usize], data: &[f32]) -> Tensor {
        Tensor {
            name: name.into(),
            shape: shape.to_vec(),
            data: data.to_vec(),
        }
    }

    #[test]
    fn output_files_must_match_metadata() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let work = dir.path();
        let meta = work.join("outputs.json");
        let raw = work.join("out0.bin");
        fs::write(&meta, r#"[["a",[]],["b",[0,3]]]"#)?;
        fs::write(&raw, 1f32.to_le_bytes())?;
        fs::write(work.join("out1.bin"), [])?;
        let values = read(work)?;
        assert_eq!(values[0].data, [1.]);
        assert!(values[1].data.is_empty());
        fs::write(&raw, f32::NAN.to_le_bytes())?;
        assert!(read(work).is_err());
        fs::write(&raw, [0; 5])?;
        assert!(read(work).is_err());
        fs::write(&raw, [0; 4])?;
        for bad in [
            r#"[["a",[1]],["a",[0]]]"#,
            r#"[["",[]]]"#,
            r#"[["x",[-1]]]"#,
            "[]",
        ] {
            fs::write(&meta, bad)?;
            assert!(read(work).is_err());
        }
        assert!(elements(&[usize::MAX, 2]).is_err());
        Ok(())
    }

    #[test]
    fn preflight_checks_reference_and_reports_worker_differences() -> Result<()> {
        let smoke = json!({"study":"smoke"});
        let reference = [tensor("y", &[1, 3], &[10., 12., 14.])];
        let bad = [tensor("y", &[1, 3], &[10., 12., 15.])];
        assert!(compare(&smoke, &bad, &bad, Path::new(".")).is_err());
        let rows = compare(&smoke, &bad, &reference, Path::new("."))?;
        assert!(differs(&smoke, &rows));
        Ok(())
    }

    #[test]
    fn local_output_names_never_trigger_catalog_checks() -> Result<()> {
        let local = json!({"study":"local","model":"silero-vad"});
        let values = [
            tensor("logits", &[], &[1.]),
            tensor("last_hidden_state", &[1, 0], &[]),
            tensor("waveform", &[1], &[0.]),
        ];
        let rows = compare(&local, &values, &values, Path::new("."))?;
        assert!(!differs(&local, &rows));
        assert!(
            rows.iter()
                .all(|r| r["mean_abs"] == 0. && r.get("changed_decisions").is_none())
        );
        let mut bad = values.clone();
        bad[0].shape = vec![1];
        assert!(compare(&local, &bad, &values, Path::new(".")).is_err());
        bad.swap(0, 1);
        assert!(compare(&local, &bad, &values, Path::new(".")).is_err());
        let x = [tensor("x", &[1, 1], &[0.49999])];
        let y = [tensor("x", &[1, 1], &[0.5])];
        assert!(!differs(&local, &compare(&local, &x, &y, Path::new("."))?));
        let vad = json!({"study":"other","model":"silero-vad"});
        assert!(differs(&vad, &compare(&vad, &x, &y, Path::new("."))?));
        Ok(())
    }

    #[test]
    fn changed_decision_within_tolerance_and_empty_cache() -> Result<()> {
        let case = json!({"study":"other","model":"whisper-decoder"});
        let y = [
            tensor("logits", &[1, 1, 2], &[1., 1.]),
            tensor("cache", &[0, 6, 1, 64], &[]),
        ];
        let mut x = y.clone();
        x[0].data[1] = 1.00001;
        let rows = compare(&case, &x, &y, Path::new("."))?;
        assert_eq!(rows[0]["outside"], 0);
        assert_eq!(rows[0]["changed_decisions"], 1);
        assert_eq!(rows[1]["max_abs"], 0.);
        assert_eq!(rows[1]["mean_abs"], 0.);
        assert!(differs(&case, &rows));
        Ok(())
    }

    #[test]
    fn clouds_require_declared_shapes_and_exact_indices() -> Result<()> {
        let case = json!({"study":"clouds","model":"instance"});
        let y =
            ["semantic", "tree_id", "confidence"].map(|name| tensor(name, &[1154], &[1.; 1154]));
        assert!(compare(&case, &y[..2], &y[..2], Path::new(".")).is_err());
        let mut x = y.clone();
        for t in &mut x {
            t.data[0] += 1e-5;
        }
        let rows = compare(&case, &x, &y, Path::new("."))?;
        assert_eq!(rows[0]["outside"], 1);
        assert_eq!(rows[1]["outside"], 1);
        assert_eq!(rows[2]["outside"], 0);
        Ok(())
    }

    #[test]
    fn five_reports_embedding_cosine_without_changing_accuracy() -> Result<()> {
        for (model, name) in [("dinov3-vits16", "image_embeds"), ("perch-v2", "embedding")] {
            let case = json!({"study":"five","model":model,"batch":2});
            let y = [tensor(name, &[2, 2], &[1., 0., 0., 0.00001])];
            let mut x = y.clone();
            x[0].data[3] = -0.00001;
            let rows = compare(&case, &x, &y, Path::new("."))?;
            assert_eq!(rows[0]["min_cosine"], -1.);
            assert_eq!(rows[0]["outside"], 0);
            assert!(!differs(&case, &rows));
            let mut saved = rows.clone();
            saved[0].as_object_mut().unwrap().remove("min_cosine");
            assert!(!differs(&case, &saved));

            x[0].data[3] = 0.1;
            let rows = compare(&case, &x, &y, Path::new("."))?;
            assert_eq!(rows[0]["min_cosine"], 1.);
            assert!(differs(&case, &rows));
            let hub = json!({"study":"hub","model":model,"batch":2});
            let rows = compare(&hub, &x, &y, Path::new("."))?;
            assert!(rows[0].get("min_cosine").is_none());
        }
        Ok(())
    }

    #[test]
    fn five_perch_preserves_label_decisions_and_skips_non_embedding_outputs() -> Result<()> {
        let case = json!({"study":"five","model":"perch-v2","batch":1});
        let y = [
            tensor("embedding", &[1, 2], &[0., 1.]),
            tensor("spatial_embedding", &[1, 1, 1, 2], &[0., 0.]),
            tensor("spectrogram", &[1, 1, 2], &[0., 0.]),
            tensor("label", &[1, 2], &[1., 1.]),
        ];
        let mut x = y.clone();
        x[3].data[1] = 1.00001;
        let rows = compare(&case, &x, &y, Path::new("."))?;
        assert_eq!(rows[0]["min_cosine"], 1.);
        assert!(rows[1..].iter().all(|r| r.get("min_cosine").is_none()));
        assert_eq!(rows[3]["changed_decisions"], 1);
        assert!(differs(&case, &rows));
        Ok(())
    }

    #[test]
    fn vector_gate_and_masked_pooling() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let work = dir.path();
        let case =
            json!({"study":"other","feeds":[["ids","i64",[1,2]],["attention_mask","i64",[1,2]]]});
        let x = [tensor("last_hidden_state", &[1, 2, 2], &[1., 0., 0., 1.])];
        let y = [tensor("last_hidden_state", &[1, 2, 2], &[1., 0., 0., -1.])];
        fs::write(
            work.join("in1.bin"),
            [1i64.to_le_bytes(), 0i64.to_le_bytes()].concat(),
        )?;
        let rows = compare(&case, &x, &y, work)?;
        assert_eq!(rows[0]["vectors"], 2);
        assert_eq!(rows[0]["outside_vector_tolerance"], 1);
        assert_eq!(rows[0]["min_cosine"], -1.);
        assert_eq!(rows[0]["min_pooled_cosine"], 1.);
        let case = json!({"study":"five","external":"weights"});
        let y = [
            tensor("last_hidden_state", &[1, 1, 4], &[0., 1., 1., 1.]),
            tensor("sentence_embedding", &[1, 4], &[0., 1., 1., 1.]),
        ];
        let mut x = y.clone();
        x[0].data[0] = 0.00015;
        let rows = compare(&case, &x, &y, work)?;
        assert_eq!(rows[0]["outside"], 1);
        assert!(!differs(&case, &rows));
        x[1].data[0] = 0.00015;
        assert!(differs(&case, &compare(&case, &x, &y, work)?));
        x[1].data[0] = 0.;
        x[0].data[0] = 1.;
        assert!(differs(&case, &compare(&case, &x, &y, work)?));
        Ok(())
    }

    #[test]
    fn waveform_similarity_subtracts_the_mean() -> Result<()> {
        let x = tensor("waveform", &[2, 2], &[1., 2., 3., 4.]);
        let y = tensor("waveform", &[2, 2], &[3., 4., 0., -1.]);
        assert!((correlation(&x, &y)? + 1.).abs() < 1e-12);
        assert!(cosine(&[0f32], &[1.]).is_err());
        Ok(())
    }
}
