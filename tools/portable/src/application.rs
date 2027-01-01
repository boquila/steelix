//! Check decoded Ultralytics predictions separately from raw network timing.
use crate::{Context, V, detector, fingerprint, hash, passes, worker};
use anyhow::{Context as _, Result, bail, ensure};
use base64::{engine::general_purpose::STANDARD, read::DecoderReader, write::EncoderStringWriter};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::BTreeMap,
    env::consts::EXE_SUFFIX,
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

const API: &str = if cfg!(target_os = "macos") {
    "Metal"
} else {
    "Vulkan"
};

fn sides(selected: &[String]) -> Vec<&'static str> {
    let mut result = Vec::new();
    if selected.iter().any(|s| s == "steelix-cpu") {
        result.push("steelix-cpu");
    }
    let gpu = if cfg!(target_os = "macos") {
        "steelix-metal"
    } else {
        "steelix-vulkan"
    };
    if selected.iter().any(|s| s == gpu) {
        result.push("steelix-wgpu");
    }
    if !result.is_empty() {
        result.insert(0, "cpu");
    }
    result
}

pub fn enabled(selected: &[String]) -> bool {
    !sides(selected).is_empty()
}

#[derive(Deserialize)]
struct Frame {
    path: PathBuf,
    image: V,
    input: V,
    #[serde(flatten)]
    shapes: BTreeMap<String, Vec<usize>>,
}

fn frames(dir: &Path, batch: usize) -> Result<Vec<Frame>> {
    let rows: Vec<Frame> = serde_json::from_slice(&fs::read(dir.join("results.json"))?)?;
    ensure!(rows.len() == batch, "Unexpected application result count");
    Ok(rows)
}

type Fields = BTreeMap<String, Vec<f32>>;
type Errors = BTreeMap<&'static str, f64>;

fn read(dir: &Path, index: usize, frame: &Frame) -> Result<Fields> {
    let mut fields = Fields::new();
    for (name, shape) in &frame.shapes {
        let width = match name.as_str() {
            "semantic_mask" => 2,
            "boxes" | "obb" | "masks" | "keypoints" | "probs" | "depth" => 4,
            _ => bail!("Unverified application output {name}"),
        };
        let size = shape.iter().copied().try_fold(width, usize::checked_mul);
        let bytes = fs::read(dir.join(format!("{index}-{name}.bin")))?;
        ensure!(size == Some(bytes.len()), "Invalid {name} byte count");
        let values: Vec<f32> = if width == 2 {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&p| u16::from_le_bytes(p) as f32)
                .collect()
        } else {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&p| f32::from_le_bytes(p))
                .collect()
        };
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "Nonfinite {name} output"
        );
        fields.insert(name.clone(), values);
    }
    Ok(fields)
}

fn limit(metric: &str) -> f64 {
    match metric {
        "box_px" | "keypoint_px" => 0.01,
        "mask_error" => 0.001,
        "depth_abs" => f64::INFINITY,
        _ => 1e-4,
    }
}

fn track(errors: &mut Errors, metric: &'static str, error: f64) {
    let value = errors.entry(metric).or_default();
    *value = value.max(error);
}

fn mask_error(left: &[f32], right: &[f32]) -> f64 {
    let mut union = 0usize;
    let mut changed = 0usize;
    for (&x, &y) in left.iter().zip(right) {
        union += usize::from(x != 0.0 || y != 0.0);
        changed += usize::from(x != y);
    }
    changed as f64 / union.max(1) as f64
}

fn associated(frame: &Frame, a: &Fields, b: &Fields, n: usize, i: usize, j: usize) -> Errors {
    let mut errors = Errors::new();
    for field in ["masks", "keypoints"] {
        let Some(data) = a.get(field) else { continue };
        let stride = data.len() / n;
        let x = &data[i * stride..(i + 1) * stride];
        let y = &b[field][j * stride..(j + 1) * stride];
        if field == "masks" {
            track(&mut errors, "mask_error", mask_error(x, y));
        } else {
            let width = *frame.shapes[field].last().unwrap();
            for (p, (x, y)) in x.iter().zip(y).enumerate() {
                let key = if p % width < 2 {
                    "keypoint_px"
                } else {
                    "visibility"
                };
                track(&mut errors, key, (x - y).abs() as f64);
            }
        }
    }
    errors
}

fn compare_boxes(frame: &Frame, a: &Fields, b: &Fields, errors: &mut Errors) -> Result<()> {
    ensure!(
        !(a.contains_key("obb") && a.contains_key("boxes")),
        "Ambiguous application box fields"
    );
    let key = if a.contains_key("obb") {
        "obb"
    } else {
        "boxes"
    };
    let width = if key == "obb" { 7 } else { 6 };
    let n = if let Some(shape) = frame.shapes.get(key) {
        ensure!(shape.len() == 2 && shape[1] == width, "Invalid {key} shape");
        shape[0]
    } else {
        0
    };
    for field in ["masks", "keypoints"] {
        if let Some(shape) = frame.shapes.get(field) {
            ensure!(
                shape.first() == Some(&n),
                "Missing corresponding boxes for {field}"
            );
            if field == "keypoints" && n > 0 {
                ensure!(
                    shape.len() >= 2 && shape.last().is_some_and(|&x| x >= 2),
                    "Invalid keypoints shape"
                );
            }
        }
    }
    if !a.contains_key(key) {
        return Ok(());
    }
    let metric = |k| {
        if k < 4 {
            "box_px"
        } else if k == width - 2 {
            "score"
        } else {
            "angle_rad"
        }
    };
    for k in 0..width - 1 {
        track(errors, metric(k), 0.0);
    }
    // A proposed permutation must preserve classes and all associated predictions.
    let mut candidates: Vec<Vec<usize>> = a[key]
        .chunks_exact(width)
        .map(|x| {
            b[key]
                .chunks_exact(width)
                .enumerate()
                .filter_map(|(j, y)| {
                    (x[width - 1] == y[width - 1]
                        && (0..width - 1).all(|k| (x[k] - y[k]).abs() as f64 <= limit(metric(k))))
                    .then_some(j)
                })
                .collect()
        })
        .collect();
    if candidates.iter().any(|ids| ids.len() > 1) {
        for (i, ids) in candidates.iter_mut().enumerate() {
            ids.retain(|&j| {
                associated(frame, a, b, n, i, j)
                    .iter()
                    .all(|(k, v)| *v <= limit(k))
            });
        }
    }
    let assignment = detector::matching(&candidates, n);
    for (i, j) in assignment.into_iter().enumerate() {
        let j = j.context("Unmatched box, score or associated prediction")?;
        for k in 0..width - 1 {
            track(
                errors,
                metric(k),
                (a[key][i * width + k] - b[key][j * width + k]).abs() as f64,
            );
        }
        for (name, value) in associated(frame, a, b, n, i, j) {
            track(errors, name, value);
        }
    }
    Ok(())
}

fn compare(reference: &Path, actual: &Path, batch: usize) -> Result<Errors> {
    let mut errors = Errors::new();
    let mut values = false;
    for (index, (a, b)) in frames(reference, batch)?
        .iter()
        .zip(frames(actual, batch)?)
        .enumerate()
    {
        ensure!(
            a.path.file_name().is_some()
                && a.path.file_name() == b.path.file_name()
                && a.image == b.image
                && a.input == b.input,
            "Application image or input size changed"
        );
        ensure!(
            a.shapes == b.shapes,
            "Application output names or shapes changed"
        );
        let x = read(reference, index, a)?;
        let y = read(actual, index, &b)?;
        compare_boxes(a, &x, &y, &mut errors)?;
        for (key, left) in &x {
            let right = &y[key];
            values |= !left.is_empty();
            match key.as_str() {
                "probs" => {
                    // The image API selects the last maximum on a tie.
                    let winner =
                        |v: &[f32]| (0..v.len()).max_by(|&i, &j| v[i].partial_cmp(&v[j]).unwrap());
                    ensure!(
                        !left.is_empty() && winner(left) == winner(right),
                        "Different winning class"
                    );
                    for (l, r) in left.iter().zip(right) {
                        track(&mut errors, "probability", (l - r).abs() as f64);
                    }
                }
                "semantic_mask" => {
                    ensure!(!left.is_empty(), "Empty semantic mask");
                    let changed = left.iter().zip(right).filter(|(l, r)| l != r).count();
                    track(
                        &mut errors,
                        "changed_labels",
                        changed as f64 / left.len() as f64,
                    );
                }
                "depth" => {
                    for (l, r) in left.iter().zip(right) {
                        let error = (f64::from(*l) - f64::from(*r)).abs();
                        track(&mut errors, "depth_abs", error);
                        track(
                            &mut errors,
                            "depth_error",
                            error / (1.0 + f64::from(l.abs())),
                        );
                    }
                }
                _ => {} // Box-associated fields were checked together.
            }
        }
    }
    ensure!(values, "No predictions to compare in this request");
    Ok(errors)
}

// Keep the stock predictions and their pass receipt in one transaction.
fn save_answers(dir: &Path) -> Result<String> {
    let mut archive =
        tar::Builder::new(zstd::Encoder::new(EncoderStringWriter::new(&STANDARD), 1)?);
    archive.mode(tar::HeaderMode::Deterministic);
    let mut items = fs::read_dir(dir)?.collect::<std::io::Result<Vec<_>>>()?;
    items.sort_by_key(|e| e.file_name());
    for item in items {
        ensure!(item.file_type()?.is_file(), "Unexpected application output");
        archive.append_file(item.file_name(), &mut fs::File::open(item.path())?)?;
    }
    Ok(archive.into_inner()?.finish()?.into_inner())
}

fn restore_answers(row: &mut V, dir: &Path) -> Result<()> {
    let V::String(data) = row["archive"].take() else {
        bail!("Missing application reference")
    };
    ensure!(
        row["answers"] == hash(data.as_bytes()),
        "Damaged application reference"
    );
    let decoder = zstd::Decoder::new(DecoderReader::new(data.as_bytes(), &STANDARD))?;
    tar::Archive::new(decoder).unpack(dir)?;
    row.as_object_mut().unwrap().remove("archive");
    Ok(())
}

fn validate(row: &V, side: &str, batch: usize, cpu_isa: &str) -> Result<()> {
    let provider = row["provider"]
        .as_str()
        .context("Missing application provider")?;
    ensure!(row["batch"] == batch, "Unexpected application batch");
    match side {
        "cpu" => ensure!(
            provider == "CPUExecutionProvider",
            "Unexpected reference provider {provider}"
        ),
        "steelix-cpu" => {
            let isa = row["cpu_isa"]
                .as_str()
                .context("Missing application CPU instructions")?;
            ensure!(
                provider == format!("Steelix CPU (batch {batch})")
                    && matches!(isa, "avx2" | "avx512" | "generic" | "neon")
                    && (cpu_isa != "avx2" || isa == "avx2"),
                "Unexpected application CPU provider or instructions"
            );
        }
        _ => ensure!(
            provider.starts_with("Steelix ")
                && provider.contains(API)
                && provider.ends_with(&format!("(batch {batch})")),
            "Unexpected application provider {provider}"
        ),
    }
    Ok(())
}

pub fn run(ctx: &Context, case: &V, work: &Path) -> Result<V> {
    let mut result = json!({});
    let selected = sides(&ctx.sides);
    if selected.is_empty() {
        return Ok(result);
    }
    let folder = ctx.bundle.join("applications");
    let model = case["model"]
        .as_str()
        .context("Missing application model")?;
    ensure!(
        Path::new(model)
            .file_name()
            .is_some_and(|name| name == model),
        "Invalid application model"
    );
    let batch = case["batch"]
        .as_u64()
        .context("Missing application batch")? as usize;
    let graph = work.join(format!("{model}.onnx"));
    let app = case["app"].as_str().context("Missing application graph")?;
    let source = ctx.args.cache.join(app);
    if fs::hard_link(&source, &graph).is_err() {
        fs::copy(&source, &graph)?;
    }
    let names = if model.ends_with("-obb") {
        ["boats", "zidane", "bus"]
    } else {
        ["bus", "zidane", "boats"]
    };
    let photos: Vec<_> = (0..batch)
        .map(|i| format!("{}.jpg", names[i % 3]))
        .collect();
    let images: Vec<_> = photos
        .iter()
        .map(|name| {
            ctx.build["files_sha256"][format!("applications/{name}")]
                .as_str()
                .context("Missing bundled image digest")
        })
        .collect::<Result<_>>()?;
    for side in selected {
        let binary = if side == "cpu" { "stock" } else { "adapter" };
        let exe = folder.join(format!("{binary}{EXE_SUFFIX}"));
        let binaries = passes::identity(ctx, &exe, side)?;
        let key = fingerprint(
            &json!({"graph":app,"images":images,"side":side,"hardware":ctx.hardware,
            "binaries":binaries,"reference":result["cpu"]["answers"],
            "cpu_isa":(side=="steelix-cpu").then_some(&ctx.args.cpu_isa)}),
        );
        let dir = work.join(side);
        let row = if let Some(mut row) = ctx.store.get(&key)? {
            validate(&row, side, batch, &ctx.args.cpu_isa)?;
            if side == "cpu" {
                restore_answers(&mut row, &dir)?;
            }
            row
        } else {
            let mut cmd = Command::new(&exe);
            cmd.current_dir(work)
                .arg(&graph)
                .arg(side)
                .arg(&dir)
                .arg("fixed")
                .args(photos.iter().map(|p| folder.join(p)));
            worker::child_env(&mut cmd, &folder, side, &ctx.args.cpu_isa)?;
            let output = worker::child_output(&mut cmd, Duration::from_secs(600))?;
            ensure!(
                output.status.success(),
                "Application {side} failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let mut row: V = serde_json::from_str(
                std::str::from_utf8(&output.stdout)?
                    .lines()
                    .last()
                    .context("Missing application report")?,
            )?;
            validate(&row, side, batch, &ctx.args.cpu_isa)?;
            row["source"] = passes::source(ctx, &binaries, &key);
            if side == "cpu" {
                for (i, frame) in frames(&dir, batch)?.iter().enumerate() {
                    read(&dir, i, frame)?;
                }
                let data = save_answers(&dir)?;
                row["answers"] = json!(hash(data.as_bytes()));
                row["archive"] = V::String(data);
            } else {
                ensure!(
                    row["shape"] == result["cpu"]["shape"],
                    "Application input shape changed"
                );
                let errors = compare(&work.join("cpu"), &dir, batch)?;
                row["different"] = json!(errors.iter().any(|(name, value)| *value > limit(name)));
                row["errors"] = json!(errors);
            }
            ctx.store.save(&key, &row)?;
            row.as_object_mut().unwrap().remove("archive");
            row
        };
        result[side] = row;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn app_runs_only_for_selected_adapters() {
        assert!(!enabled(&["steelix-cuda".into(), "ort-cpu".into()]));
        let gpu = format!("steelix-{}", API.to_lowercase());
        assert_eq!(sides(std::slice::from_ref(&gpu)), ["cpu", "steelix-wgpu"]);
        assert_eq!(
            sides(&[gpu, "steelix-cpu".into()]),
            ["cpu", "steelix-cpu", "steelix-wgpu"]
        );
    }

    #[test]
    fn wrong_cpu_instructions_and_provider_are_rejected() {
        let cpu = json!({"batch":4,"provider":"Steelix CPU (batch 4)","cpu_isa":"avx512"});
        assert!(validate(&cpu, "steelix-cpu", 4, "auto").is_ok());
        assert!(validate(&cpu, "steelix-cpu", 4, "avx2").is_err());
        assert!(validate(&cpu, "steelix-wgpu", 4, "auto").is_err());
        assert!(validate(&cpu, "steelix-cpu", 8, "auto").is_err());
    }

    #[test]
    fn rotated_boxes_preserve_class_and_angle() -> Result<()> {
        let frame: Frame = serde_json::from_value(json!({
            "path":"boats.jpg","image":[1,2],"input":[2,2],"obb":[1,7]
        }))?;
        let a = Fields::from([("obb".into(), vec![1., 2., 3., 4., 0.5, 0.9, 1.])]);
        let mut b = a.clone();
        let mut errors = Errors::new();
        b.get_mut("obb").unwrap()[4] += 0.00005;
        compare_boxes(&frame, &a, &b, &mut errors)?;
        assert!(errors["angle_rad"] > 0. && errors["score"] == 0.);
        b.get_mut("obb").unwrap()[4] += 0.001;
        assert!(compare_boxes(&frame, &a, &b, &mut errors).is_err());
        let mut b = a.clone();
        b.get_mut("obb").unwrap()[6] = 2.;
        assert!(compare_boxes(&frame, &a, &b, &mut errors).is_err());
        Ok(())
    }

    fn write(dir: &Path, key: &str, values: &[f32]) -> Result<()> {
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(dir.join(format!("0-{key}.bin")), bytes)?;
        Ok(())
    }

    #[test]
    fn ambiguous_boxes_follow_masks_and_keypoints() -> Result<()> {
        let a = tempdir()?;
        let b = tempdir()?;
        for dir in [a.path(), b.path()] {
            fs::write(
                dir.join("results.json"),
                serde_json::to_vec(&json!([
                    {"path":"bus.jpg","image":[1,2],"input":[2,2],"boxes":[2,6],"masks":[2,1,2],"keypoints":[2,1,3]}
                ]))?,
            )?;
            write(dir, "boxes", &[0., 0., 1., 1., 0.9, 1.].repeat(2))?;
        }
        write(a.path(), "masks", &[1., 0., 0., 1.])?;
        write(b.path(), "masks", &[0., 1., 1., 0.])?;
        write(a.path(), "keypoints", &[0., 1., 0.7, 1., 2., 0.8])?;
        write(b.path(), "keypoints", &[1., 2., 0.8, 0., 1., 0.7])?;
        let errors = compare(a.path(), b.path(), 1)?;
        assert_eq!(errors["visibility"], 0.);
        assert_eq!(errors["mask_error"], 0.);
        write(b.path(), "keypoints", &[1., 2., 0.7, 0., 1., 0.8])?;
        assert!(compare(a.path(), b.path(), 1).is_err());
        Ok(())
    }

    #[test]
    fn stock_answers_round_trip_and_last_maximum_wins() -> Result<()> {
        let a = tempdir()?;
        let b = tempdir()?;
        fs::write(
            a.path().join("results.json"),
            serde_json::to_vec(&json!([
                {"path":"bus.jpg","image":[2,2],"input":[2,2],"probs":[2],"semantic_mask":[2],"depth":[1]}
            ]))?,
        )?;
        write(a.path(), "probs", &[0.5, 0.5])?;
        write(a.path(), "depth", &[100.])?;
        fs::write(a.path().join("0-semantic_mask.bin"), [1, 2, 3, 4])?;
        let data = save_answers(a.path())?;
        let mut row = json!({"answers":hash(data.as_bytes()),"archive":data});
        restore_answers(&mut row, b.path())?;
        assert!(row.get("archive").is_none());
        write(b.path(), "probs", &[0.49999, 0.5])?;
        write(b.path(), "depth", &[100.001])?;
        fs::write(b.path().join("0-semantic_mask.bin"), [1, 2, 3, 5])?;
        let errors = compare(a.path(), b.path(), 1)?;
        assert_eq!(errors["changed_labels"], 0.5);
        assert!(errors["depth_abs"] > 1e-4 && errors["depth_error"] < 1e-4);
        write(b.path(), "probs", &[0.5, 0.49999])?;
        assert!(compare(a.path(), b.path(), 1).is_err());
        write(b.path(), "probs", &[0.5, f32::NAN])?;
        assert!(compare(a.path(), b.path(), 1).is_err());
        Ok(())
    }
}
