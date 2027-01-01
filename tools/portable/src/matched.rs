//! Read the matched study's immutable, per-case checkpoints. The old format
//! keeps hashes of the input description and control instead of the tensors.
//! Follow those links before accepting even a single pass from the old study.
use crate::{Context, V, backends, digest, fingerprint, hash, measure, passes, worker};
use anyhow::{Context as _, Result, ensure};
use flate2::read::GzDecoder;
use serde::Serialize;
use serde_json::json;
use std::{
    fs,
    io::{self, Read, Write},
    path::Path,
};

const SIDE: &str = "steelix-cuda";

// The original checksum uses compact, sorted JSON. Its numeric format switches
// to scientific notation below 1e-4 and pads exponents to at least two digits.
struct MatchedFormat;
impl serde_json::ser::Formatter for MatchedFormat {
    fn write_f64<W: ?Sized + Write>(&mut self, w: &mut W, value: f64) -> io::Result<()> {
        if value == 0.0 || (1e-4..1e16).contains(&value.abs()) {
            return serde_json::ser::CompactFormatter.write_f64(w, value);
        }
        let text = format!("{value:e}");
        let (mantissa, exponent) = text.split_once('e').unwrap();
        write!(w, "{mantissa}e{:+03}", exponent.parse::<i32>().unwrap())
    }

    fn write_string_fragment<W: ?Sized + Write>(
        &mut self,
        w: &mut W,
        text: &str,
    ) -> io::Result<()> {
        for ch in text.encode_utf16() {
            if ch < 127 {
                w.write_all(&[ch as u8])?;
            } else {
                write!(w, "\\u{ch:04x}")?;
            }
        }
        Ok(())
    }
}

fn legacy_hash(value: &V) -> Result<String> {
    let mut out = Vec::new();
    value.serialize(&mut serde_json::Serializer::with_formatter(
        &mut out,
        MatchedFormat,
    ))?;
    Ok(hash(&out))
}

fn read(path: &Path) -> Result<V> {
    let input = GzDecoder::new(fs::File::open(path)?).take(16 << 20);
    let mut row: V = serde_json::from_reader(input)?;
    let checksum = row
        .as_object_mut()
        .and_then(|o| o.remove("checksum"))
        .context("Missing matched record checksum")?;
    ensure!(
        checksum == legacy_hash(&row)?,
        "Damaged matched record {}",
        path.display()
    );
    Ok(row)
}

fn host(saved: &V, hw: &V, threads: usize) -> Result<()> {
    let version = hw["os_version"]
        .as_str()
        .filter(|s| !s.is_empty())
        .context("Missing OS version")?;
    let driver = &saved["display_drivers"][0];
    ensure!(
        hw["os"] == "Windows"
            && saved["platform"]
                .as_str()
                .is_some_and(|s| s.starts_with("Windows-") && s.split('-').nth(2) == Some(version))
            && saved["cpu"].is_string()
            && saved["cpu"] == hw["cpu"]
            && saved["logical_cpus"].is_u64()
            && saved["logical_cpus"] == hw["logical_cpus"]
            && saved["threads"] == threads
            && saved["environment"] == json!({})
            && saved["affinity_disabled"] == false
            && saved["rayon_num_threads"].is_null()
            && saved["rayon_rs_num_cpus"].is_null()
            && driver[0].is_string()
            && driver[0] == saved["steelix_gpu"]
            && driver[0] == hw["cuda"]["name"]
            && driver[1].is_string()
            && hw["display_drivers"]
                .as_array()
                .is_some_and(|drivers| drivers
                    .iter()
                    .any(|d| d["DriverDesc"] == driver[0] && d["DriverVersion"] == driver[1])),
        "Matched measurements require the original CPU, OS, threads, CUDA device and driver"
    );
    Ok(())
}

fn verify_control(case: &V, row: &V, mut control: V, settings: &V) -> Result<()> {
    let cfg = &row["config"];
    let check = &control["check"];
    let inputs = &control["inputs"];
    let method = &control["methodology"];
    let graph = inputs
        .get("sha256")
        .or_else(|| inputs.get("model_sha256"))
        .or_else(|| inputs.get("graph"));
    let feed = inputs.get("input_sha256").or_else(|| inputs.get("input"));
    ensure!(
        cfg["schema"] == 1
            && cfg["backend"] == "cuda"
            && cfg["mode"] == "timing"
            && cfg["study"] == control["study"]
            && row["ort_key"] == control["key"]
            && cfg["model"] == case["model"]
            && cfg["batch"] == case["batch"]
            && check["model"] == case["model"]
            && check["batch"] == case["batch"]
            && check["reference_sha256"] == cfg["reference"]
            && control["device"] == cfg["host"]["steelix_gpu"]
            && cfg["inputs"] == legacy_hash(inputs)?
            && graph == Some(&case["graph"])
            && feed == Some(&case["feed"])
            && inputs["shape"] == case["shape"]
            && inputs["feeds"] == case["feeds"],
        "Matched record has different graph, inputs or ONNX Runtime control"
    );
    for (key, setting) in [
        ("runs", "runs"),
        ("warmup", "warmup"),
        ("repeats", "trials"),
    ] {
        ensure!(
            cfg[key] == method[key] && cfg[key] == settings[setting],
            "Matched {key} changed"
        );
    }
    let outputs = row["check"]["outputs"]
        .as_array()
        .context("Missing saved accuracy check")?;
    let expected = check["outputs"]
        .as_array()
        .context("Missing CPU output signatures")?;
    ensure!(
        row["check"]["outputs_valid"].is_boolean()
            && !outputs.is_empty()
            && outputs.len() == expected.len()
            && outputs
                .iter()
                .zip(expected)
                .all(|(a, b)| a["name"] == b["name"]
                    && a["shape"] == b["shape"]
                    && a["max_abs"].as_f64().is_some_and(|v| v >= 0.0)
                    && (a["outside"].is_u64() || a["outside_tolerance"].is_u64())),
        "Invalid saved accuracy results"
    );
    // The matched writer expanded the protocol's warmup at the top level
    // before recording its link to the original ONNX Runtime measurement.
    control["warmup"] = method["warmup"].clone();
    ensure!(
        row["ort_sha256"] == legacy_hash(&control)?,
        "ONNX Runtime measurement changed"
    );
    Ok(())
}

fn verify_build(root: &Path, ctx: &Context, row: &V, case: &V) -> Result<V> {
    let build: V = serde_json::from_slice(&fs::read(root.join("build.json"))?)?;
    let receipt: V = serde_json::from_slice(&fs::read(root.join("build-receipt.json"))?)?;
    ensure!(
        build["revision"] == row["revision"]
            && receipt["revision"] == row["revision"]
            && row["revision"]
                .as_str()
                .is_some_and(|s| s.len() == 40 && s.bytes().all(|c| c.is_ascii_hexdigit()))
            && receipt["exe_sha256"]
                .as_str()
                .is_some_and(|s| s.len() == 64)
            && row["config"]["binary"] == row["binaries"]["steelix-timing"]
            && build["cases"]
                .as_array()
                .is_some_and(|cases| cases.iter().any(|old| [
                    "study", "model", "batch", "graph", "feed", "native", "shape", "feeds", "task"
                ]
                .iter()
                .all(|&field| old[field] == case[field]))),
        "Unrelated matched build receipt or catalog"
    );
    let mut same = true;
    for mode in ["timing", "allocations", "heap"] {
        let file = format!("runners/steelix-{mode}.exe");
        let worker = root.join(format!("workers/steelix-cuda-{mode}.exe"));
        let sha = &row["binaries"][format!("steelix-{mode}")];
        ensure!(
            sha == &build["files_sha256"][&file] && sha.as_str() == Some(digest(&worker)?.as_str()),
            "Matched {mode} worker changed"
        );
        same &= sha == &ctx.build["files_sha256"][&file];
    }
    if let Some(asan) = &ctx.args.asan {
        ensure!(
            row["binaries"]["msvc-asan"] == digest(asan)?,
            "Different Windows heap collector"
        );
    }
    Ok(
        json!({"build_receipt":receipt,"same_workers":same,"binaries":row["binaries"],
        "created_utc":row["created_utc"],"ort_key":row["ort_key"],"ort_sha256":row["ort_sha256"]}),
    )
}

fn source(row: &V, origin: &V, mode: &str, id: &str) -> Result<V> {
    let origin = if origin.is_null() { row } else { origin };
    let created = origin["created_utc"]
        .as_str()
        .context("Missing measurement date")?;
    chrono::DateTime::parse_from_rfc3339(created)?;
    Ok(
        json!({"pass_id": id, "imported": true, "revision":origin["revision"],
        "created_utc":created, "binary_sha256":row["binaries"][format!("steelix-{mode}")]}),
    )
}

fn counters(row: &V, mode: &str, runs: usize, check: &V, id: &str) -> Result<Option<V>> {
    let old = if mode == "heap" {
        &row["allocations"]
    } else {
        &row[mode]
    };
    if old.is_null() {
        return Ok(None);
    }
    ensure!(
        old["runs"] == runs && old["warmup"] == row["config"]["warmup"],
        "Different matched {mode} settings"
    );
    let mut pass = json!({"device":check["device"], "execution_batch":row["execution_batch"],
        "runs":runs,"warmup":old["warmup"]});
    let mut counts = old["counters"].clone();
    if mode == "memory" {
        ensure!(
            counts["peak_rss_bytes"].as_u64().is_some_and(|n| n > 0)
                && counts["peak_dedicated_vram_bytes"]
                    .as_u64()
                    .is_some_and(|n| n > 0)
                && counts["gpu_samples"].as_u64().is_some_and(|n| n > 0),
            "Incomplete matched memory pass"
        );
        pass["memory"] = counts;
        pass["source"] = source(row, old, "timing", id)?;
    } else if mode == "heap" {
        let Some(heap) = counts.get("heap") else {
            return Ok(None);
        };
        worker::heap_counts(heap, runs)?;
        ensure!(
            heap["runtime_sha256"] == row["binaries"]["msvc-asan"],
            "Different heap collector"
        );
        pass["allocation_counters"] = json!({"heap":heap});
        pass["source"] = source(row, &row["heap_origin"], mode, id)?;
    } else {
        for field in [
            "allocations",
            "reallocations",
            "deallocations",
            "bytes_allocated",
        ] {
            ensure!(counts[field].is_u64(), "Invalid imported counter {field}");
        }
        counts.as_object_mut().unwrap().remove("heap");
        pass["allocation_counters"] = counts;
        pass["source"] = source(row, old, mode, id)?;
    }
    Ok(Some(pass))
}

/// Import only explicitly selected, verified measurements. The old build
/// directory contains the receipt and workers. Its siblings contain the
/// recorded controls, CPU answers and matched Steelix results.
pub fn load(ctx: &Context, case: &V, work: &Path) -> Result<Option<V>> {
    let Some(root) = ctx.args.import_matched.as_deref() else {
        return Ok(None);
    };
    ensure!(
        ctx.sides == [SIDE],
        "--import-matched requires --backend steelix-cuda"
    );
    let study = match case["study"].as_str() {
        Some("clouds" | "hub") => "hub",
        Some("other") => "other",
        Some("ultralytics") => "ultralytics",
        _ => return Ok(None),
    };
    let root = root
        .canonicalize()
        .context("Missing matched build directory")?;
    let data = root.parent().context("Missing study data directory")?;
    let records = data.join("steelix-cuda");
    ensure!(
        records.is_dir()
            && root.join("build-receipt.json").is_file()
            && root.join("build.json").is_file(),
        "Missing matched build receipt or study directory"
    );
    let name = case["model"].as_str().context("Missing model name")?;
    ensure!(
        Path::new(name).file_name().is_some_and(|n| n == name),
        "Invalid model name"
    );
    let batch = case["batch"].as_u64().context("Missing batch")?;
    let file = format!("{batch}.json.gz");
    let path = records.join(study).join(name).join(&file);
    let id = fingerprint(&json!({"matched_checkpoint":1, "case":case,"hardware":ctx.hardware}));
    let saved = ctx.store.get(&id)?;
    if !path.try_exists()? {
        ensure!(
            saved.is_none(),
            "Restore the missing matched result {}",
            path.display()
        );
        return Ok(None);
    }
    let row = read(&path)?;
    ensure!(row["config"]["study"] == study, "Matched study changed");
    host(&row["config"]["host"], ctx.hardware, ctx.args.threads)?;
    let settings = measure::settings(case, ctx.args)?;
    let control = read(
        &data
            .join("iterations")
            .join(study)
            .join(name)
            .join("ort-cuda")
            .join(file),
    )?;
    verify_control(case, &row, control, &settings)?;
    let refs = data.join("quick").join(study);
    let refs = if study == "ultralytics" {
        refs
    } else {
        refs.join(name)
    };
    let reference = refs
        .join(batch.to_string())
        .join(format!("{name}.ort-cpu.npz"));
    ensure!(
        row["config"]["reference"] == digest(&reference)?,
        "Changed CPU reference for {name}"
    );
    let mut imported = verify_build(&root, ctx, &row, case)?;
    let device = format!(
        "{} (CUDA)",
        row["config"]["host"]["steelix_gpu"].as_str().unwrap()
    );
    let adapter = backends::adapter(ctx, &json!({(SIDE):device}))?;
    let mut check = json!({"device":device,"execution_batch":row["execution_batch"],
        "outputs":row["check"]["outputs"],"outputs_valid":row["check"]["outputs_valid"],
        "source":source(&row,&row,"timing",&id)?});
    let count = settings["trials"]
        .as_u64()
        .context("Missing timing count")? as usize;
    let runs = settings["runs"].as_u64().context("Missing timing calls")? as usize;
    let warmup = settings["warmup"]
        .as_u64()
        .context("Missing warm-up calls")? as usize;
    let mut trials = row["trials"]
        .as_array()
        .context("Missing matched trials")?
        .clone();
    ensure!(trials.len() <= count, "Too many matched trials");
    for (i, t) in trials.iter_mut().enumerate() {
        worker::validate(ctx, case, SIDE, "timing", runs, t)?;
        ensure!(
            t["trial"] == i + 1
                && t["mode"] == "timing"
                && t["backend"] == "cuda"
                && t["runtime"] == "steelix"
                && t["model"] == name
                && t["batch"] == batch
                && t["execution_batch"] == row["execution_batch"]
                && t["activity"]["status"] != "possible_conflict"
                && t.get("error").is_none(),
            "Invalid matched timing trial"
        );
        t["source"] = source(&row, &row["timing_origin"], "timing", &id)?;
    }
    let mut measurement = json!({});
    let mut missing = vec![];
    let mut pending = vec![];
    if !ctx.args.timing_only {
        let memory = settings["memory_runs"]
            .as_u64()
            .context("Missing memory calls")? as usize;
        let allocations = settings["allocation_runs"]
            .as_u64()
            .context("Missing allocation calls")? as usize;
        for (mode, n) in [
            ("memory", memory),
            ("allocations", allocations),
            ("heap", allocations),
        ] {
            if let Some(pass) = counters(&row, mode, n, &check, &id)? {
                measurement[mode] = pass;
            } else if mode == "heap" && ctx.args.asan.is_none() {
                missing.push("Windows heap: no matching MSVC AddressSanitizer runtime");
            } else {
                pending.push((mode, n));
            }
        }
    }
    // Keep an immutable copy before resuming the first uncommitted pass. The
    // original record remains untouched, even if the current run is interrupted.
    if let Some(saved) = saved {
        ensure!(saved == row, "Matched record changed since import");
    } else {
        ctx.store.save(&id, &row)?;
    }
    imported["pass_id"] = json!(id);
    imported["timing_trials"] = json!(trials.len());
    // The imported digest identifies an NPZ file. No ordered FP32 bytes or
    // separate CPU output checks were saved in this kind of checkpoint.
    let mut cpu = json!({"device":"CPU","reference_sha256":row["config"]["reference"],
        "version":row["config"]["host"]["reference"],"imported":true});
    let mut policy = json!({});
    let mut different = measure::different(&check)?;
    if (trials.len() < count || !pending.is_empty()) && imported["same_workers"] == false {
        ensure!(
            trials.is_empty() || trials.len() == count,
            "Cannot mix timing trials from different workers"
        );
        // The archived accuracy check only describes the original worker.
        // Validate the new worker before adding measurements from its build.
        imported["check"] = check;
        let mut cpu_policy = if case["native"] == false && batch > 1 {
            json!({"sequential":true})
        } else {
            json!({})
        };
        let (reference, tensors) = passes::run(
            ctx,
            case,
            "ort-cpu",
            "verify",
            1,
            1,
            work,
            &mut cpu_policy,
            false,
            None,
            "verify",
            None,
            None,
        )?;
        cpu = reference;
        check = passes::run(
            ctx,
            case,
            SIDE,
            "verify",
            1,
            1,
            work,
            &mut policy,
            false,
            None,
            "verify",
            None,
            Some(&tensors),
        )?
        .0;
        different |= measure::different(&check)?;
    }
    let mut sample = |mode: &str, n: usize, tag: &str| {
        passes::run(
            ctx,
            case,
            SIDE,
            mode,
            n,
            warmup,
            work,
            &mut policy,
            false,
            None,
            tag,
            Some(&check),
            None,
        )
        .map(|pair| pair.0)
    };
    for i in trials.len()..count {
        trials.push(sample("timing", runs, &format!("timing-{i}"))?);
    }
    for (mode, n) in pending {
        measurement[mode] = sample(mode, n, mode)?;
    }
    measurement["summary"] = measure::summarize(&trials, batch)?;
    measurement["timing"] = V::Array(trials);
    Ok(Some(
        json!({"case":case,"settings":settings,"adapter":adapter,"reference":"ort-cpu",
        "checks":{"ort-cpu":cpu,(SIDE):check},"execution":{(SIDE):policy},"unsupported":{},"failures":{},
        "different":different,"measurements":{(SIDE):measurement},"missing":missing,
        "throughput_ratios":{},"imported":imported}),
    ))
}
