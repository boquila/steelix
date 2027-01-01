//! Plan and snapshot local ONNX graphs with one batched little-endian FP32 input.
use crate::{Args, V, digest};
use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// Reproduce the catalog's NumPy default_rng(42).random(..., dtype=float32).
/// The PCG64 state and increment are the values immediately after seeding.
pub fn generate(out: &mut dyn Write, mut count: usize, audio: bool) -> Result<()> {
    const MULTIPLIER: u128 = 47026247687942121848144207491837523525;
    const INCREMENT: u128 = 332724090758049132448979897138935081983;
    let mut state: u128 = 274674114334540486603088602300644985544;
    let mut buffer = [0u8; 32 * 1024];
    while count > 0 {
        let n = count.min(buffer.len() / 4);
        for pair in buffer[..n * 4].chunks_mut(8) {
            state = state.wrapping_mul(MULTIPLIER).wrapping_add(INCREMENT);
            let mixed = (state >> 64) as u64 ^ state as u64;
            let mut word = mixed.rotate_right((state >> 122) as u32);
            // NumPy consumes the low half first, keeping the top 24 bits of each half.
            for dest in pair.as_chunks_mut::<4>().0 {
                let unit = (word as u32 >> 8) as f32 * (1.0 / 16_777_216.0);
                let sample = if audio { unit * 2.0 - 1.0 } else { unit };
                dest.copy_from_slice(&sample.to_le_bytes());
                word >>= 32;
            }
        }
        out.write_all(&buffer[..n * 4])?;
        count -= n;
    }
    Ok(())
}

fn input_bytes(shape: &[usize]) -> Result<u64> {
    ensure!(
        !shape.is_empty() && !shape.contains(&0),
        "--onnx needs a positive --shape starting with the batch size"
    );
    // The workers hold both the source bytes and decoded floats during loading.
    let required = shape
        .iter()
        .try_fold(8usize, |n, &d| n.checked_mul(d))
        .context("--shape is too large to load the input")? as u64;
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    let available = system.available_memory();
    ensure!(
        required <= available,
        "--shape needs at least {required} bytes to load the input, only {available} bytes of RAM available"
    );
    Ok(required / 2)
}

pub fn cases(args: &Args) -> Result<Vec<V>> {
    plan(&args.onnx, &args.shape, args.input.as_deref())
}

fn plan(paths: &[PathBuf], shape: &[usize], input: Option<&Path>) -> Result<Vec<V>> {
    let size = input_bytes(shape)?;
    let mut graphs = HashMap::new();
    let mut counts = HashMap::new();
    let mut entries = Vec::new();
    for path in paths {
        ensure!(
            path.is_file() && path.metadata()?.len() > 0,
            "--onnx needs a nonempty standalone ONNX file: {}",
            path.display()
        );
        let key = digest(path)?;
        if let Some(previous) = graphs.insert(key.clone(), path) {
            bail!(
                "Duplicate ONNX graph: {} and {}",
                previous.display(),
                path.display()
            );
        }
        let name = path
            .file_stem()
            .context("Missing ONNX file name")?
            .to_string_lossy();
        *counts.entry(name.clone()).or_insert(0) += 1;
        entries.push((key, name));
    }
    let feed = if let Some(source) = input {
        ensure!(
            source.is_file() && source.metadata()?.len() == size,
            "--input must contain {size} bytes of raw little-endian FP32 data for {shape:?}"
        );
        digest(source)?
    } else {
        let mut sha = Sha256::new();
        generate(&mut sha, (size / 4) as usize, false)?;
        hex::encode(sha.finalize())
    };

    // Preserve CLI order for staging. Paths are private and do not enter cache keys.
    Ok(entries.into_iter().map(|(key, name)| {
        let model = if counts[&name] == 1 {
            name.into_owned()
        } else {
            format!("{name}-{}", &key[..8])
        };
        json!({"study":"local", "model":model, "batch":shape[0], "shape":shape, "graph":key, "feed":feed})
    }).collect())
}

/// Copy a bounded snapshot even if a writer appends to the source during staging.
fn snapshot(source: &Path, dest: &Path, size: u64, label: &str) -> Result<()> {
    let mut src = File::open(source)?;
    let mut out = File::create_new(dest)?;
    let copied = io::copy(&mut (&mut src).take(size), &mut out)?;
    ensure!(
        copied == size && src.read(&mut [0])? == 0,
        "{label} changed after planning"
    );
    Ok(())
}

pub fn stage(case: &V, args: &Args, work: &Path, index: usize) -> Result<()> {
    let path = args.onnx.get(index).context("Missing local graph")?;
    stage_graph(case, path, args.input.as_deref(), work)
}

fn stage_graph(case: &V, path: &Path, input: Option<&Path>, work: &Path) -> Result<()> {
    let shape: Vec<usize> = serde_json::from_value(case["shape"].clone())?;
    let size = input_bytes(&shape)?;
    let graph_size = path.metadata()?.len();
    let shape_json = serde_json::to_vec(&shape)?;
    fs::create_dir_all(work)?;
    ensure!(
        fs::read_dir(work)?.next().is_none(),
        "Input directory is not empty"
    );
    let required = graph_size
        .checked_add(size)
        .and_then(|n| n.checked_add(shape_json.len() as u64))
        .context("Local graph and input exceed scratch space")?;
    let free = fs2::available_space(work)?;
    ensure!(
        required <= free,
        "Local graph and input need {required} bytes of scratch space, only {free} bytes available"
    );

    let graph = work.join("model.onnx");
    snapshot(path, &graph, graph_size, "Local ONNX graph")?;
    ensure!(
        digest(&graph)? == case["graph"],
        "Local ONNX graph changed after planning: {}",
        case["model"]
    );
    let data = work.join("input.bin");
    if let Some(source) = input {
        snapshot(source, &data, size, "Local FP32 input")?;
    } else {
        generate(&mut File::create_new(&data)?, (size / 4) as usize, false)?;
    }
    ensure!(
        digest(&data)? == case["feed"],
        "Local FP32 input changed after planning"
    );
    File::create_new(work.join("input-shape.json"))?.write_all(&shape_json)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_inputs_match_all_hub_hashes() -> Result<()> {
        let hub: V = serde_json::from_slice(include_bytes!("../../../docs/hub-results.json"))?;
        let mut hashes = HashMap::new();
        let mut cases = 0;
        for model in hub.as_object().unwrap().values() {
            let shape: Vec<usize> = serde_json::from_value(model["shape"].clone())?;
            let audio = shape.len() == 2;
            for (batch, expected) in model["input_sha256"].as_object().unwrap() {
                let n = batch.parse::<usize>()? * shape[1..].iter().product::<usize>();
                let actual = hashes.entry((n, audio)).or_insert_with(|| {
                    let mut sha = Sha256::new();
                    generate(&mut sha, n, audio).unwrap();
                    hex::encode(sha.finalize())
                });
                assert_eq!(
                    actual.as_str(),
                    expected.as_str().unwrap(),
                    "{shape:?} batch {batch}"
                );
                cases += 1;
            }
        }
        assert_eq!(cases, 144);
        Ok(())
    }

    #[test]
    fn generated_local_input_is_unscaled_and_handles_odd_lengths() -> Result<()> {
        let mut bytes = vec![];
        generate(&mut bytes, 3, false)?;
        let expected = [0.08925092f32, 0.773956, 0.6545715].map(f32::to_le_bytes);
        assert_eq!(bytes, expected.concat());
        Ok(())
    }

    #[test]
    fn local_plan_is_read_only_and_disambiguates_names() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        fs::create_dir(root.join("second"))?;
        let paths = [root.join("a.onnx"), root.join("second/a.onnx")];
        fs::write(&paths[0], b"one")?;
        fs::write(&paths[1], b"two")?;
        let rows = plan(&paths, &[2, 3, 224, 224], None)?;
        assert_ne!(rows[0]["model"], rows[1]["model"]);
        assert_eq!(rows[0]["feed"], rows[1]["feed"]);
        assert_eq!(fs::read_dir(root)?.count(), 2);
        assert!(!serde_json::to_string(&rows)?.contains("second"));
        let work = root.join("work");
        stage_graph(&rows[1], &paths[1], None, &work)?;
        assert_eq!(fs::read(work.join("model.onnx"))?, b"two");
        assert_eq!(fs::read(work.join("input-shape.json"))?, b"[2,3,224,224]");
        assert_eq!(
            fs::metadata(work.join("input.bin"))?.len(),
            2 * 3 * 224 * 224 * 4
        );
        Ok(())
    }

    #[test]
    fn staged_bytes_are_isolated_and_source_changes_are_rejected() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let graph = root.join("a.onnx");
        let raw = root.join("raw");
        fs::write(&graph, b"one")?;
        fs::write(&raw, [1; 8])?;
        let rows = plan(std::slice::from_ref(&graph), &[1, 2], Some(&raw))?;
        let stage = |name| stage_graph(&rows[0], &graph, Some(&raw), &root.join(name));
        stage("original")?;
        fs::write(&raw, [2; 8])?;
        assert!(
            stage("new-input")
                .unwrap_err()
                .to_string()
                .contains("input changed")
        );
        fs::write(&graph, b"two")?;
        assert!(
            stage("new-graph")
                .unwrap_err()
                .to_string()
                .contains("graph changed")
        );
        assert_eq!(fs::read(root.join("original/model.onnx"))?, b"one");
        assert_eq!(fs::read(root.join("original/input.bin"))?, [1; 8]);
        let dest = root.join("snapshot");
        assert!(snapshot(&graph, &dest, 2, "graph").is_err());
        assert_eq!(fs::metadata(dest)?.len(), 2);
        Ok(())
    }

    #[test]
    fn rejects_bad_shapes_duplicate_graphs_and_wrong_input_size() -> Result<()> {
        for shape in [&[][..], &[1, 0], &[usize::MAX, 2]] {
            assert!(input_bytes(shape).is_err());
        }
        let dir = tempfile::tempdir()?;
        let graph = dir.path().join("a.onnx");
        fs::write(&graph, b"one")?;
        assert!(plan(std::slice::from_ref(&graph), &[1], Some(&graph)).is_err());
        assert!(plan(&[graph.clone(), graph], &[1], None).is_err());
        Ok(())
    }
}
