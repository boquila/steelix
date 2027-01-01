//! Build the offline catalog from the recorded studies. The order also determines
//! which runtime goes first in each trial, so preserve the published order.
use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use serde_json::{Map, Value as V, json};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::Path;

fn read(root: &Path, file: &str) -> Result<Vec<u8>> {
    let path = root.join(file);
    println!("cargo:rerun-if-changed={}", path.display());
    let data = fs::read(&path).with_context(|| format!("Reading {}", path.display()))?;
    if file.ends_with(".gz") {
        let mut bytes = Vec::new();
        GzDecoder::new(data.as_slice())
            .read_to_end(&mut bytes)
            .with_context(|| format!("Decompressing {file}"))?;
        Ok(bytes)
    } else {
        Ok(data)
    }
}

fn document(root: &Path, file: &str) -> Result<V> {
    serde_json::from_slice(&read(root, file)?).with_context(|| format!("Parsing {file}"))
}

fn fixture(root: &Path) -> Result<V> {
    let graph = read(root, "tests/fixtures/linear.onnx")?;
    let input = [1_f32.to_le_bytes(), 2_f32.to_le_bytes()].concat();
    Ok(json!({
        "study": "smoke", "model": "linear", "batch": 1, "shape": [1, 2],
        "graph": format!("{:x}", Sha256::digest(graph)),
        "feed": format!("{:x}", Sha256::digest(input)),
    }))
}

fn object(value: &V) -> Result<&Map<String, V>> {
    value.as_object().context("Expected a catalog object")
}

fn rows<'a>(value: &'a V, key: &str) -> Result<&'a [V]> {
    value[key]
        .as_array()
        .map(Vec::as_slice)
        .with_context(|| format!("Expected an array in {key}"))
}

fn name(row: &V) -> Result<&str> {
    row["model"]
        .as_str()
        .filter(|s| !s.is_empty())
        .context("Missing model name")
}

fn five(cases: &mut Vec<V>, study: &V) -> Result<()> {
    for model in rows(study, "models")? {
        for (batch, source) in object(&model["inputs"])? {
            let mut case = json!({
                "study": "five", "model": name(model)?, "batch": batch.parse::<u64>()?,
                "shape": source["shape"], "graph": source["model_sha256"], "feed": source["input_sha256"],
            });
            if let Some(external) = source.get("external_sha256") {
                case["external"] = external.clone();
            }
            cases.push(case);
        }
    }
    Ok(())
}

fn hub(cases: &mut Vec<V>, study: &V, manifest: &V) -> Result<()> {
    let mut models: Vec<_> = object(study)?.iter().collect();
    // Hub results are published in case-insensitive name order.
    models.sort_by_cached_key(|(name, _)| name.to_ascii_lowercase());
    for (name, result) in models {
        let spec = &manifest["models"][name];
        ensure!(spec["sha256"] == result["sha256"], "{name} graph changed");
        let native = spec["native"]
            .as_bool()
            .with_context(|| format!("Missing batch policy for {name}"))?;
        let shape = rows(spec, "shape")?;
        ensure!(!shape.is_empty(), "Missing input shape for {name}");
        for (batch, feed) in object(&result["input_sha256"])? {
            let batch = batch.parse::<u64>()?;
            let mut shape = shape.to_vec();
            shape[0] = batch.into();
            let mut case = json!({
                "study": "hub", "model": name, "batch": batch, "graph": spec["sha256"],
                "shape": shape, "native": native, "feed": feed,
            });
            if batch == 4
                && let Some(checks) = result.get("photo_checks")
            {
                case["photo_feed"] = checks["steelix"]["cpu"]["input_sha256"].clone();
            }
            cases.push(case);
        }
    }
    Ok(())
}

fn clouds(cases: &mut Vec<V>, study: &V, manifest: &V) -> Result<()> {
    for model in rows(study, "models")? {
        let name = name(model)?;
        let spec = &manifest["models"][name];
        let sample = &manifest["samples"][spec["sample"]
            .as_str()
            .context("Missing point cloud sample")?];
        let source = &model["inputs"]["1"];
        ensure!(
            source["model_sha256"] == spec["sha256"]
                && source["shape"] == sample["shape"]
                && source["input_sha256"] == sample["input_sha256"],
            "{name} point cloud or graph changed"
        );
        cases.push(json!({
            "study": "clouds", "model": name, "batch": 1, "graph": spec["sha256"],
            "shape": sample["shape"], "feed": sample["input_sha256"],
        }));
    }
    Ok(())
}

fn other(cases: &mut Vec<V>, study: &V, manifest: &V) -> Result<()> {
    for model in rows(study, "models")? {
        let name = name(model)?;
        let spec = &manifest["other"]["models"][name];
        let fixed = spec
            .get("fixed")
            .map(|v| v.as_bool().context("Invalid fixed batch policy"))
            .transpose()?
            .unwrap_or(false);
        for (batch, source) in object(&model["inputs"])? {
            ensure!(
                source["model_sha256"] == spec["sha256"],
                "{name} graph changed"
            );
            let feeds = rows(source, "feeds")?;
            ensure!(!feeds.is_empty(), "Missing named inputs for {name}");
            cases.push(json!({
                "study": "other", "model": name, "batch": batch.parse::<u64>()?,
                "graph": spec["sha256"], "native": !fixed, "feeds": feeds, "feed": source["input_sha256"],
            }));
        }
    }
    Ok(())
}

fn key(row: &V) -> Result<(&str, u64)> {
    Ok((
        name(row)?,
        row["batch"]
            .as_u64()
            .filter(|&n| n > 0)
            .context("Invalid batch size")?,
    ))
}

fn ultralytics(cases: &mut Vec<V>, study: &V) -> Result<()> {
    let mut apps = HashMap::new();
    for app in rows(study, "app")? {
        let key = key(app)?;
        ensure!(
            apps.insert(key, &app["graph"]).is_none(),
            "Duplicate application for {key:?}"
        );
    }
    // Trials repeat each case. Keep the first occurrence and verify all repeats.
    let mut positions = HashMap::new();
    for trial in rows(study, "rows")? {
        let row = &trial["case"];
        let key = key(row)?;
        let mut case = json!({
            "study": "ultralytics", "model": key.0, "batch": key.1,
            "task": row["task"].as_str().context("Missing Ultralytics task")?,
            "graph": row["graph"], "feed": row["input"], "shape": row["shape"],
        });
        if let Some(&app) = apps.get(&key) {
            case["app"] = app.clone();
        }
        if let Some(&index) = positions.get(&key) {
            ensure!(
                cases[index] == case,
                "Conflicting graph or input for {key:?}"
            );
        } else {
            positions.insert(key, cases.len());
            cases.push(case);
        }
    }
    ensure!(
        apps.keys().all(|k| positions.contains_key(k)),
        "Unmatched application graph"
    );
    Ok(())
}

fn validate(cases: &[V]) -> Result<()> {
    let mut keys = HashSet::new();
    for case in cases {
        let (name, batch) = key(case)?;
        let study = case["study"].as_str().context("Missing study")?;
        ensure!(
            keys.insert((study, name, batch)),
            "Duplicate {study} case {name} batch {batch}"
        );
        if study != "other" {
            let shape = rows(case, "shape")?;
            ensure!(
                !shape.is_empty() && shape.iter().all(|d| d.as_u64().is_some_and(|d| d > 0)),
                "Invalid shape for {name}"
            );
        }
        for field in ["graph", "feed", "app", "external", "photo_feed"] {
            if case.get(field).is_none() && !matches!(field, "graph" | "feed") {
                continue;
            }
            ensure!(
                case[field].as_str().is_some_and(|hash| hash.len() == 64
                    && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))),
                "Invalid {field} digest for {name}"
            );
        }
    }
    ensure!(
        cases.len() == 536,
        "Incomplete benchmark catalog, expected smoke plus 535 cases"
    );
    Ok(())
}

pub fn catalog(root: &Path) -> Result<Vec<V>> {
    let mut cases = vec![fixture(root)?];
    let manifest = document(root, "tools/study.json")?;
    five(
        &mut cases,
        &document(root, "docs/performance-comparison.json")?,
    )?;
    hub(
        &mut cases,
        &document(root, "docs/hub-results.json")?,
        &manifest,
    )?;
    clouds(
        &mut cases,
        &document(root, "docs/hub-profiles.json")?,
        &manifest,
    )?;
    other(
        &mut cases,
        &document(root, "docs/other.json.gz")?,
        &manifest,
    )?;
    ultralytics(&mut cases, &document(root, "docs/ultralytics.json.gz")?)?;
    validate(&cases)?;
    Ok(cases)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_catalog_and_smoke() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut cases = catalog(&root)?;
        assert_eq!(cases[0]["study"], "smoke");
        assert_eq!(
            cases[0]["graph"],
            "f08c98bf8c74c8c516e14cfa715cef8a6d72fd20565d58e0b189c07f549c1477"
        );
        assert_eq!(
            cases[0]["feed"],
            "b9c80b5adeca450753a16950c3cc655d271f7bef7a485bc83f112b72fef21d37"
        );
        for (study, count) in [
            ("five", 15),
            ("hub", 144),
            ("clouds", 18),
            ("other", 28),
            ("ultralytics", 330),
        ] {
            assert_eq!(cases.iter().filter(|c| c["study"] == study).count(), count);
        }
        for (field, count) in [("app", 276), ("external", 3), ("photo_feed", 2)] {
            assert_eq!(
                cases.iter().filter(|c| c.get(field).is_some()).count(),
                count
            );
        }
        cases[1] = cases[0].clone();
        assert!(
            validate(&cases)
                .unwrap_err()
                .to_string()
                .contains("Duplicate")
        );
        cases[0]["feed"] = json!("A".repeat(64));
        assert!(
            validate(&cases)
                .unwrap_err()
                .to_string()
                .contains("Invalid feed")
        );
        Ok(())
    }

    #[test]
    fn conflicting_trials_are_rejected() {
        let first = json!({"model":"sample","batch":1,"task":"detect","graph":"graph","input":"a","shape":[1,2]});
        let mut second = first.clone();
        second["input"] = json!("b");
        let study = json!({"app":[],"rows":[{"case":first},{"case":second}]});
        let err = ultralytics(&mut Vec::new(), &study).unwrap_err();
        assert!(err.to_string().contains("Conflicting"));
    }
}
