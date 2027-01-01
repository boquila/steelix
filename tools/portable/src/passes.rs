//! Commit each finished worker pass separately. A launcher rebuild, another
//! backend, or a request for more trials must leave matching passes reusable.
use crate::{
    Context, Unsupported, V,
    accuracy::{self, Tensor},
    detector, digest, fingerprint, utc, worker,
};
use anyhow::{Context as _, Result, ensure};
use base64::{engine::general_purpose::STANDARD, read::DecoderReader, write::EncoderStringWriter};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::Path,
};

fn binaries(files: &V, path: &str, side: &str) -> Result<V> {
    let (folder, _) = path.split_once('/').context("Missing worker directory")?;
    let binary = files[path]
        .as_str()
        .with_context(|| format!("Missing worker hash for {path}"))?;
    let mut libraries = json!({});
    for (name, value) in files.as_object().context("Missing bundle hashes")? {
        let Some((parent, file)) = name.split_once('/') else {
            continue;
        };
        let file = file.to_ascii_lowercase();
        if parent != folder
            || !(file.ends_with(".dll") || file.ends_with(".dylib") || file.contains(".so"))
        {
            continue;
        }
        // A shared directory does not make Dawn a CPU or CUDA dependency.
        if file.contains("dawn") && !matches!(side, "ort-metal" | "ort-vulkan" | "ort-d3d12")
            || side.starts_with("steelix-") && file.contains("onnxruntime")
        {
            continue;
        }
        libraries[name] = value.clone();
    }
    Ok(json!({"binary":binary, "libraries":libraries}))
}

pub fn identity(ctx: &Context, exe: &Path, side: &str) -> Result<V> {
    let path = exe
        .strip_prefix(ctx.bundle)?
        .to_string_lossy()
        .replace('\\', "/");
    binaries(&ctx.build["files_sha256"], &path, side)
}

pub fn source(ctx: &Context, binaries: &V, key: &str) -> V {
    json!({"revision":ctx.build["revision"], "created_utc":utc(), "pass_id":key,
           "binary_sha256":binaries["binary"], "dependencies_sha256":fingerprint(&binaries["libraries"])})
}

fn inputs(case: &V, compare: bool) -> Result<V> {
    let mut inputs = case.as_object().context("Invalid case")?.clone();
    inputs.remove("app");
    inputs.remove("photo_feed");
    if case["study"] == "local" {
        inputs.remove("model");
    }
    if compare && let Some(detector) = detector::hub_detector(case) {
        inputs.insert("detector_check".into(), detector.clone());
    }
    Ok(V::Object(inputs))
}

fn validate_execution(data: &V, check: &V, side: &str) -> Result<()> {
    for field in [
        "device",
        "execution_batch",
        "ort_build",
        "cpu_isa",
        "cpu_fallback_allowed",
    ] {
        ensure!(
            data.get(field) == check.get(field),
            "{side}: {field} changed during measurement"
        );
    }
    Ok(())
}

fn shader_bytes(dir: &Path) -> Result<u64> {
    let mut total = 0;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_file() {
            total += entry.metadata()?.len();
        } else if kind.is_dir() {
            total += shader_bytes(&entry.path())?;
        }
    }
    Ok(total)
}

// Keep the CPU reference inside the same checksummed transaction as the
// verification result. Stream binary floats instead of building a JSON number
// per pixel. The comparison key hashes uncompressed bytes, independent of zstd.
fn layout(tensors: &[Tensor]) -> Vec<(&str, &[usize])> {
    tensors
        .iter()
        .map(|t| (t.name.as_str(), t.shape.as_slice()))
        .collect()
}

fn write_values(tensors: &[Tensor], mut writer: impl Write) -> Result<()> {
    let mut bytes = [0u8; 16384];
    for tensor in tensors {
        for chunk in tensor.data.chunks(bytes.len() / 4) {
            for (dst, x) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                *dst = x.to_le_bytes();
            }
            writer.write_all(&bytes[..4 * chunk.len()])?;
        }
    }
    Ok(())
}

fn reference_hash(tensors: &[Tensor]) -> Result<String> {
    let mut hash = Sha256::new();
    serde_json::to_writer(&mut hash, &layout(tensors))?;
    write_values(tensors, &mut hash)?;
    Ok(hex::encode(hash.finalize()))
}

// Derive report fields on both paths without changing the saved pass or its
// key. Only the CPU reference returns tensors. The published FP32 digest
// covers their ordered bytes alone, unlike the layout-aware cache key above.
fn finish(case: &V, mut data: V, tensors: Vec<Tensor>, verify: bool) -> Result<(V, Vec<Tensor>)> {
    if verify {
        let rows = data["outputs"]
            .as_array()
            .context("Missing verified outputs")?;
        ensure!(!rows.is_empty(), "Empty output check");
        data["outputs_valid"] = json!(!accuracy::differs(case, rows));
        if !tensors.is_empty() {
            let mut hash = Sha256::new();
            write_values(&tensors, &mut hash)?;
            data["fp32_sha256"] = json!(hex::encode(hash.finalize()));
        }
    }
    Ok((data, tensors))
}

fn pack(tensors: &[Tensor]) -> Result<V> {
    let mut out = zstd::Encoder::new(EncoderStringWriter::new(&STANDARD), 1)?;
    write_values(tensors, &mut out)?;
    let mut packed = json!({"layout":layout(tensors)});
    packed["fp32_zstd"] = V::String(out.finish()?.into_inner());
    Ok(packed)
}

fn unpack(packed: &V) -> Result<Vec<Tensor>> {
    let layout: Vec<(String, Vec<usize>)> = serde_json::from_value(packed["layout"].clone())?;
    ensure!(!layout.is_empty(), "Missing CPU reference tensors");
    let encoded = packed["fp32_zstd"]
        .as_str()
        .context("Missing CPU reference data")?;
    let mut input = zstd::Decoder::new(DecoderReader::new(encoded.as_bytes(), &STANDARD))?;
    let mut tensors = Vec::new();
    let mut bytes = [0u8; 16384];
    for (name, shape) in layout {
        let count = shape
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .context("Invalid CPU reference shape")?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)?;
        while data.len() < count {
            let n = (count - data.len()).min(bytes.len() / 4);
            input.read_exact(&mut bytes[..4 * n])?;
            data.extend(
                bytes[..4 * n]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes),
            );
        }
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "Non-finite CPU reference"
        );
        tensors.push(Tensor { name, shape, data });
    }
    ensure!(input.read(&mut [0u8])? == 0, "Trailing CPU reference data");
    Ok(tensors)
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    ctx: &Context,
    case: &V,
    side: &str,
    mode: &str,
    runs: usize,
    warmup: usize,
    work: &Path,
    policy: &mut V,
    control: bool,
    shader: Option<&Path>,
    trial: &str,
    verified: Option<&V>,
    reference: Option<&[Tensor]>,
) -> Result<(V, Vec<Tensor>)> {
    let args = ctx.args;
    let verify = mode == "verify";
    let cpu_reference = verify && side == "ort-cpu" && !control;
    ensure!(
        verify == verified.is_none(),
        "Unexpected verification state for {side} {mode}"
    );
    ensure!(
        reference.is_some() == (verify && !cpu_reference),
        "Unexpected reference for {side} {mode}"
    );
    let binaries = identity(ctx, &worker::binary(ctx.bundle, side, mode), side)?;
    let asan = if mode == "heap" {
        Some(digest(
            args.asan.as_deref().context("Missing heap collector")?,
        )?)
    } else {
        None
    };
    let key = fingerprint(&json!({
        "hardware": ctx.hardware, "inputs": inputs(case, reference.is_some())?,
        "side": side, "mode": mode, "trial": if verify {"verify"} else {trial},
        "runs": runs, "warmup": warmup, "threads": args.threads, "control": control,
        "policy": policy, "binaries": binaries, "asan": asan,
        "cpu_isa": (side == "steelix-cpu").then_some(&args.cpu_isa),
        "reference": reference.map(reference_hash).transpose()?,
    }));

    let mut prior = None;
    if !args.check
        && let Some(mut record) = ctx.store.get(&key)?
    {
        let unsupported = record["unsupported"].as_str();
        let origin = if unsupported.is_some() {
            &record["source"]
        } else {
            &record["data"]["source"]
        };
        ensure!(
            origin["pass_id"] == key
                && origin["binary_sha256"] == binaries["binary"]
                && origin["dependencies_sha256"] == fingerprint(&binaries["libraries"])
                && origin["created_utc"].is_string()
                && origin["revision"].is_string(),
            "Invalid saved {side} {mode} source"
        );
        if let Some(reason) = unsupported {
            return Err(Unsupported(reason.to_owned()).into());
        }
        let mut data = record["data"].take();
        ensure!(
            record["policy"].is_object(),
            "Invalid saved {side} {mode} policy"
        );
        worker::validate(ctx, case, side, mode, runs, &data)?;
        if let Some(check) = verified {
            validate_execution(&data, check, side)?;
        }
        *policy = record["policy"].take();
        if verify && trial == "live-probe" {
            // A successful measurement cannot prove the device still starts.
            prior = Some(data);
        } else {
            let tensors = if cpu_reference {
                let tensors =
                    unpack(&record["tensors"]).context("Damaged ONNX Runtime CPU reference")?;
                if case["study"] == "smoke" {
                    data["outputs"] = V::Array(accuracy::compare(case, &tensors, &tensors, work)?);
                }
                tensors
            } else {
                Vec::new()
            };
            if verify {
                let expected = reference.unwrap_or(&tensors);
                let rows = data["outputs"]
                    .as_array()
                    .context("Missing saved output checks")?;
                ensure!(
                    !rows.is_empty()
                        && rows.len() == expected.len()
                        && rows.iter().zip(expected).all(|(row, tensor)| {
                            row["name"] == tensor.name
                                && row["shape"] == json!(tensor.shape)
                                && row["outside"].is_u64()
                                && row["max_abs"].is_number()
                                && row["mean_abs"].is_number()
                        }),
                    "Invalid saved output checks for {side}"
                );
            }
            return finish(case, data, tensors, verify);
        }
    }

    let mut data = match worker::run(
        ctx, case, side, mode, runs, warmup, work, policy, control, shader,
    ) {
        Ok(data) => data,
        Err(error) => {
            // Device startup failures can be transient. Only cache a worker's
            // explicit unsupported-graph answer for a real model.
            if case["study"] != "smoke"
                && !args.check
                && let Some(reason) = error.downcast_ref::<Unsupported>()
            {
                ctx.store.save(
                    &key,
                    &json!({"unsupported":reason.0, "source":source(ctx, &binaries, &key)}),
                )?;
            }
            return Err(error);
        }
    };
    if let Some(check) = verified.or(prior.as_ref()) {
        validate_execution(&data, check, side)?;
    }
    if let Some(shader) = shader {
        data["shader_cache_bytes"] = json!(shader_bytes(shader)?);
    }
    let mut tensors = Vec::new();
    if verify {
        let actual = accuracy::read(work)?;
        data["outputs"] = V::Array(accuracy::compare(
            case,
            &actual,
            reference.unwrap_or(&actual),
            work,
        )?);
        if cpu_reference {
            tensors = actual;
        }
    }
    data["source"] = source(ctx, &binaries, &key);
    if args.check || prior.is_some() {
        data["source"].as_object_mut().unwrap().remove("pass_id");
        data["source"]["live_probe"] = V::Bool(true);
    } else {
        let mut record = json!({"data":data, "policy":policy});
        if cpu_reference {
            record["tensors"] = pack(&tensors)?;
        }
        ctx.store.save(&key, &record)?;
    }
    finish(case, data, tensors, verify)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dependencies_follow_the_worker() -> Result<()> {
        let path = "runners/ort-timing";
        let mut files = json!({(path):"timing", "runners/ort-allocations":"other",
            "runners/libwebgpu_dawn.so.1":"dawn", "runners/libc.dylib":"runtime",
            "cuda/cudnn.dll":"cuda"});
        let cpu = binaries(&files, path, "ort-cpu")?;
        let gpu = binaries(&files, path, "ort-vulkan")?;
        files["cuda/cudnn.dll"] = json!("new");
        files["runners/ort-allocations"] = json!("new");
        assert_eq!(gpu, binaries(&files, path, "ort-vulkan")?);
        files["runners/libwebgpu_dawn.so.1"] = json!("new");
        assert_ne!(gpu, binaries(&files, path, "ort-vulkan")?);
        assert_eq!(cpu, binaries(&files, path, "ort-cpu")?);
        files["runners/libc.dylib"] = json!("new");
        assert_ne!(cpu, binaries(&files, path, "ort-cpu")?);
        Ok(())
    }

    #[test]
    fn windows_provider_and_runtime_libraries_are_part_of_the_key() -> Result<()> {
        let mut files = json!({
            "cuda/ort-timing.exe":"timing", "cuda/onnxruntime_providers_cuda.dll":"provider",
            "cuda/cudnn64_9.dll":"cudnn", "cuda/MSVCP140.DLL":"crt",
            "dawn/webgpu_dawn.dll":"unrelated"
        });
        let dependencies = |files: &V| binaries(files, "cuda/ort-timing.exe", "ort-cuda");
        let original = dependencies(&files)?;
        files["dawn/webgpu_dawn.dll"] = json!("new");
        assert_eq!(dependencies(&files)?, original);
        for name in [
            "cuda/onnxruntime_providers_cuda.dll",
            "cuda/cudnn64_9.dll",
            "cuda/MSVCP140.DLL",
        ] {
            let mut changed = files.clone();
            changed[name] = json!("new");
            assert_ne!(dependencies(&changed)?, original);
        }
        Ok(())
    }

    #[test]
    fn local_renames_do_not_repeat_work() -> Result<()> {
        let mut case = json!({"study":"local", "model":"first", "graph":"graph", "feed":"input"});
        let key = inputs(&case, true)?;
        case["model"] = json!("renamed");
        assert_eq!(key, inputs(&case, true)?);
        case["feed"] = json!("changed");
        assert_ne!(key, inputs(&case, true)?);
        Ok(())
    }

    #[test]
    fn restored_cpu_digest_covers_only_ordered_fp32_bytes() -> Result<()> {
        let case = json!({"study":"local"});
        let tensors = [
            Tensor {
                name: "a".into(),
                shape: vec![2],
                data: vec![1.0, -0.0],
            },
            Tensor {
                name: "b".into(),
                shape: vec![],
                data: vec![-2.0],
            },
        ];
        let saved =
            json!({"outputs":[{"outside":0},{"outside":0}],"source":{"pass_id":"original"}});
        let restored = unpack(&pack(&tensors)?)?;
        let (reference, mut values) = finish(&case, saved.clone(), restored, true)?;
        assert_eq!(
            reference["fp32_sha256"],
            "8eaf3a7a05f8c3b441cdf6998233e29d3f11a71f810db22a18ee42ee6fbce8b2"
        );
        assert_eq!(reference["source"], saved["source"]);
        assert_eq!(reference["outputs_valid"], true);
        values[0].name = "renamed".into();
        let (renamed, mut values) = finish(&case, saved.clone(), values, true)?;
        assert_eq!(renamed["fp32_sha256"], reference["fp32_sha256"]);
        assert_ne!(reference_hash(&values)?, reference_hash(&tensors)?);
        values.reverse();
        let (reordered, _) = finish(&case, saved, values, true)?;
        assert_ne!(reordered["fp32_sha256"], reference["fp32_sha256"]);
        Ok(())
    }

    #[test]
    fn verification_flags_are_local_to_each_check() -> Result<()> {
        let case = json!({"study":"hub"});
        let passing = json!({"outputs":[{"outside":0}]});
        let changed = json!({"outputs":[{"outside":0,"threshold_crossings":1}]});
        let (steelix, _) = finish(&case, passing, vec![], true)?;
        let (control, _) = finish(&case, changed, vec![], true)?;
        assert_eq!(steelix["outputs_valid"], true);
        assert_eq!(control["outputs_valid"], false);
        assert!(steelix.get("fp32_sha256").is_none());
        let raw = json!({"latency_ns":[1,2,3]});
        assert_eq!(finish(&case, raw.clone(), vec![], false)?.0, raw);
        assert!(finish(&case, json!({"outputs":[]}), vec![], true).is_err());
        Ok(())
    }

    #[test]
    fn reference_preserves_shapes_order_and_float_bits() -> Result<()> {
        let tensors = [
            Tensor {
                name: "empty".into(),
                shape: vec![0, 2],
                data: vec![],
            },
            Tensor {
                name: "scalar".into(),
                shape: vec![],
                data: vec![-0.0],
            },
            Tensor {
                name: "scores".into(),
                shape: vec![5000],
                data: (0..5000).map(|n| n as f32).collect(),
            },
        ];
        let mut packed = pack(&tensors)?;
        let mut read = unpack(&packed)?;
        assert_eq!(reference_hash(&read)?, reference_hash(&tensors)?);
        read[1].data[0] = 0.0;
        assert_ne!(reference_hash(&read)?, reference_hash(&tensors)?);
        packed["layout"][2][1][0] = json!(4999);
        assert!(unpack(&packed).is_err());
        packed["layout"][2][1][0] = json!(5001);
        assert!(unpack(&packed).is_err());
        Ok(())
    }

    #[test]
    fn mismatched_placement_cannot_be_replayed() {
        let check = json!({"device":"d", "execution_batch":4, "ort_build":"v1"});
        for field in [
            "device",
            "execution_batch",
            "ort_build",
            "cpu_isa",
            "cpu_fallback_allowed",
        ] {
            let mut current = check.clone();
            current[field] = json!("changed");
            assert!(validate_execution(&current, &check, "ort-cuda").is_err());
        }
    }
}
