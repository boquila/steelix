//! Select timed workers independently from the mandatory CPU reference.
use crate::{Args, Context, V};
use anyhow::{Context as _, Result, bail, ensure};
use serde_json::json;
use std::fmt;

const METAL: bool = cfg!(target_os = "macos");
const API: &str = if METAL { "Metal" } else { "Vulkan" };
const CPU: [&str; 2] = ["ort-cpu", "steelix-cpu"];
const CUDA: [&str; 2] = ["steelix-cuda", "ort-cuda"];
const VULKAN: [&str; 2] = ["steelix-vulkan", "ort-vulkan"];
const APPLE: [&str; 2] = ["steelix-metal", "ort-metal"];
const GRAPHICS: [&str; 2] = if METAL { APPLE } else { VULKAN };

fn cpu(side: &str) -> bool {
    side.ends_with("-cpu")
}

/// Keep every explicitly requested worker in the report, including ones this
/// package lacks. Deduplication preserves the order for trial rotation.
pub fn requested(args: &Args, _compact: bool) -> Result<Vec<String>> {
    ensure!(!args.backend.is_empty(), "Select at least one backend");
    ensure!(
        !(args.d3d12 && args.vulkan_only),
        "--d3d12 conflicts with --vulkan-only"
    );
    ensure!(!args.d3d12 || cfg!(windows), "--d3d12 requires Windows");
    ensure!(
        !args.vulkan_only || !METAL,
        "Vulkan is unavailable on macOS"
    );
    if args.backend.iter().any(|name| name == "auto") {
        ensure!(args.backend.len() == 1, "--backend auto must be used alone");
        return Ok(args.backend.clone());
    }

    let mut expanded = Vec::new();
    for name in &args.backend {
        match name.as_str() {
            "cpu" => expanded.extend(CPU),
            "gpu" => expanded.extend(GRAPHICS),
            "cuda" => expanded.extend(CUDA),
            "vulkan" => expanded.extend(VULKAN),
            "metal" => expanded.extend(APPLE),
            "both" | "all" => {
                expanded.extend(CPU);
                expanded.extend(GRAPHICS);
                if name == "all" && !METAL {
                    expanded.extend(CUDA);
                }
            }
            s if CPU.contains(&s)
                || VULKAN.contains(&s)
                || APPLE.contains(&s)
                || CUDA.contains(&s)
                || s == "ort-d3d12" =>
            {
                expanded.push(s)
            }
            _ => bail!("Unknown backend {name:?}. Use --help for valid backends."),
        }
    }
    if args.d3d12 {
        ensure!(
            expanded.iter().any(|s| VULKAN.contains(s)),
            "--d3d12 requires Windows and Vulkan measurements"
        );
        expanded.push("ort-d3d12");
    }
    ensure!(
        !args.vulkan_only || expanded.iter().all(|s| cpu(s) || VULKAN.contains(s)),
        "--vulkan-only conflicts with the selected backends"
    );
    ensure!(
        args.cpu_isa != "avx2" || expanded.contains(&"steelix-cpu"),
        "--cpu-isa avx2 requires Steelix CPU measurements"
    );
    ensure!(
        args.expect_gpu.is_none() || expanded.iter().any(|s| !cpu(s)),
        "--expect-gpu requires GPU measurements"
    );
    let mut seen = std::collections::HashSet::new();
    Ok(expanded
        .into_iter()
        .filter(|s| seen.insert(*s))
        .map(str::to_owned)
        .collect())
}

fn package_issue(side: &str, compact: bool) -> Option<&'static str> {
    if side.ends_with("-metal") && !METAL {
        Some("Metal requires macOS on Apple Silicon")
    } else if METAL && (side.ends_with("-cuda") || side.ends_with("-vulkan")) {
        Some("CUDA and Vulkan workers are available on Windows and Linux only")
    } else if side == "ort-d3d12" && !cfg!(windows) {
        Some("Direct3D 12 requires Windows")
    } else if compact && (side == "ort-cuda" || (side == "ort-vulkan" && cfg!(windows))) {
        Some(
            "This worker requires the full download. The compact build includes the Steelix worker",
        )
    } else {
        None
    }
}

fn software(device: &V) -> bool {
    let name = device["name"].as_str().unwrap_or_default().to_lowercase();
    device["type"] == "cpu"
        || ["swiftshader", "llvmpipe", "lavapipe", "basic render"]
            .iter()
            .any(|&label| name.contains(label))
}

fn warning<'a>(hw: &'a V, api: &str, fallback: &'a str) -> &'a str {
    let prefix = format!("{api} unavailable:");
    hw["warnings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(V::as_str)
        .find(|message| message.starts_with(&prefix))
        .unwrap_or(fallback)
}

fn device_issue(args: &Args, hw: &V, side: &str) -> Option<String> {
    if side.ends_with("-cuda") {
        let gpu = &hw["cuda"];
        if gpu.is_null() {
            return Some(format!(
                "No CUDA device 0. {}",
                warning(
                    hw,
                    "CUDA",
                    "Check the NVIDIA driver and CUDA_VISIBLE_DEVICES"
                )
            ));
        }
        let required = if side == "ort-cuda" { 13 } else { 12 };
        let driver = gpu["driver_api"].as_u64().unwrap_or_default();
        let cc = &gpu["compute_capability"];
        let major = cc[0].as_u64().unwrap_or_default();
        let minor = cc[1].as_u64().unwrap_or_default();
        if driver < required * 1000 || (major, minor) < (7, 5) {
            return Some(format!(
                "Requires a CUDA {required} driver and compute capability 7.5 or newer (found driver API {driver}, compute capability {major}.{minor})"
            ));
        }
    } else if !cpu(side)
        && !hw["adapters"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|a| args.allow_software || !software(a))
    {
        if side == "ort-d3d12" {
            return Some(
                "The Direct3D 12 control requires a matching Vulkan adapter for verification"
                    .into(),
            );
        }
        return Some(format!(
            "No {API} GPU. {}",
            warning(hw, API, "Check the graphics driver or use --backend cpu")
        ));
    }
    None
}

fn probe_error<'a>(hw: &'a V, side: &str) -> Option<&'a str> {
    if cpu(side) {
        return None;
    }
    let key = if side.ends_with("-cuda") {
        "cuda"
    } else if METAL {
        "metal"
    } else {
        "vulkan"
    };
    hw["probe_errors"][key].as_str()
}

/// A failed inventory check cannot prove the device is absent. Leave the
/// affected workers in the request so their errors survive in the report.
pub fn automatic(args: &Args, compact: bool, hardware: &V) -> Vec<String> {
    let available = |side: &&str| {
        package_issue(side, compact).is_none()
            && (probe_error(hardware, side).is_some()
                || device_issue(args, hardware, side).is_none())
    };
    let mut sides = CPU.to_vec();
    sides.extend(GRAPHICS.into_iter().filter(available));
    if args.d3d12 {
        sides.push("ort-d3d12");
    }
    if !METAL && !args.vulkan_only {
        let cuda: Vec<_> = CUDA.into_iter().filter(available).collect();
        if compact || args.skip_unavailable || cuda.len() == 2 {
            sides.extend(cuda);
        }
    }
    sides.into_iter().map(str::to_owned).collect()
}

#[derive(Debug)]
pub struct SelectionError {
    pub sides: Vec<String>,
    pub skipped: V,
    pub errors: V,
    reason: String,
}

impl fmt::Display for SelectionError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(&self.reason)
    }
}
impl std::error::Error for SelectionError {}

/// Apply inventory or worker startup exclusions without adding any workers.
/// Inconclusive probes are real errors even when the remaining workers run.
pub fn exclude(
    args: &Args,
    sides: &mut Vec<String>,
    skipped: &mut V,
    errors: &mut V,
    unavailable: &V,
    failures: &V,
) -> Result<()> {
    let mut problems = Vec::new();
    for side in sides.iter() {
        if let Some(reason) = failures.get(side).or_else(|| unavailable.get(side)) {
            let skip = args.skip_unavailable && failures.get(side).is_none();
            if skip {
                skipped[side] = reason.clone();
            } else {
                errors[side] = reason.clone();
            }
            let detail = format!("{side}: {}", reason.as_str().unwrap_or("unavailable"));
            if args.skip_unavailable {
                let action = if skip { "Skipping" } else { "Failed to check" };
                eprintln!("{action} {detail}");
            }
            problems.push(detail);
        }
    }
    ensure!(
        args.skip_unavailable || problems.is_empty(),
        "{}. Use --skip-unavailable to run other requested backends.",
        problems.join(" | ")
    );
    sides.retain(|s| unavailable.get(s).is_none() && failures.get(s).is_none());
    ensure!(
        !sides.is_empty(),
        "No requested backend is available. Include cpu in --backend to allow CPU timing."
    );
    ensure!(
        args.expect_gpu.is_none() || sides.iter().any(|s| !cpu(s)),
        "No matching GPU remains for --expect-gpu."
    );
    Ok(())
}

/// A null inventory means an offline plan, which checks package contents only.
pub fn resolve_detailed(
    args: &Args,
    requested: &[String],
    compact: bool,
    hardware: &V,
) -> Result<(Vec<String>, V, V)> {
    let mut sides = if requested == ["auto"] && !hardware.is_null() {
        automatic(args, compact, hardware)
    } else {
        requested.to_vec()
    };
    let (mut absent, mut failed) = (json!({}), json!({}));
    for side in &sides {
        if let Some(reason) = package_issue(side, compact) {
            absent[side] = reason.into();
        } else if !hardware.is_null() {
            if let Some(reason) = probe_error(hardware, side) {
                failed[side] = reason.into();
            } else if let Some(reason) = device_issue(args, hardware, side) {
                absent[side] = reason.into();
            }
        }
    }
    let (mut skipped, mut errors) = (json!({}), json!({}));
    if let Err(error) = exclude(
        args,
        &mut sides,
        &mut skipped,
        &mut errors,
        &absent,
        &failed,
    ) {
        return Err(SelectionError {
            sides,
            skipped,
            errors,
            reason: error.to_string(),
        }
        .into());
    }
    Ok((sides, skipped, errors))
}

fn canonical(name: &str) -> String {
    let name = [" (Vulkan)", " (Vulkan HAL)", " (Metal)", " (CUDA)"]
        .iter()
        .find_map(|&suffix| name.strip_suffix(suffix))
        .unwrap_or(name);
    name.to_lowercase()
        .replace("(r)", "")
        .replace("(tm)", "")
        .replace(['®', '™'], "")
        .replace(char::is_whitespace, "")
}

pub fn adapter(ctx: &Context<'_>, devices: &V) -> Result<V> {
    match_adapter(ctx.args, ctx.hardware, devices)
}

fn match_adapter(args: &Args, hw: &V, devices: &V) -> Result<V> {
    let mut name = None;
    let mut graphics = false;
    for (side, value) in devices
        .as_object()
        .context("Expected worker device names")?
    {
        if cpu(side) {
            continue;
        }
        graphics |= !side.ends_with("-cuda");
        let reported = if side == "ort-cuda" {
            ensure!(
                value == "CUDA device 0",
                "ONNX Runtime did not use CUDA device 0"
            );
            &hw["cuda"]["name"]
        } else {
            value
        };
        let current = canonical(reported.as_str().context("Missing adapter name")?);
        ensure!(!current.is_empty(), "Empty adapter name");
        ensure!(
            name.as_ref().is_none_or(|n| *n == current),
            "Different GPU adapters: {devices}"
        );
        name = Some(current);
    }
    let Some(name) = name else { return Ok(V::Null) };
    let inventory = if graphics {
        hw["adapters"]
            .as_array()
            .context("Missing graphics inventory")?
            .as_slice()
    } else {
        std::slice::from_ref(&hw["cuda"])
    };
    let mut matches = inventory
        .iter()
        .filter(|a| a["name"].as_str().is_some_and(|s| canonical(s) == name));
    let api = if graphics { API } else { "CUDA" };
    let gpu = matches
        .next()
        .filter(|_| matches.next().is_none())
        .with_context(|| format!("Cannot uniquely match the GPU to {api} inventory: {devices}"))?;
    if let Some(expected) = &args.expect_gpu {
        let found = gpu["name"].as_str().context("Missing GPU name")?;
        ensure!(
            found.to_lowercase().contains(&expected.to_lowercase()),
            "Expected {expected}, got {found}"
        );
    }
    ensure!(
        args.allow_software || !software(gpu),
        "Software {api} device rejected. Use --allow-software only for testing."
    );
    Ok(gpu.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(names: &[&str]) -> Args {
        let mut args = crate::args::parse_from(&["--plan", "--backend", "cpu"]).unwrap();
        args.backend = names.iter().map(|s| s.to_string()).collect();
        args
    }

    fn inventory() -> V {
        json!({
            "adapters": [{"type":"discrete","name":"Test GPU"}],
            "cuda":{"name":"Test GPU","type":"discrete","driver_api":13000,
                    "compute_capability":[7,5]}
        })
    }

    fn select(args: &Args, compact: bool, hw: &V) -> Result<(Vec<String>, V, V)> {
        resolve_detailed(args, &requested(args, compact)?, compact, hw)
    }

    #[test]
    fn aliases_are_ordered_and_deduplicated() {
        let args = options(&["ort-cuda", "cuda", "steelix-cpu", "cpu", "ort-cuda"]);
        assert_eq!(
            requested(&args, false).unwrap(),
            ["ort-cuda", "steelix-cuda", "steelix-cpu", "ort-cpu"]
        );
        let all = requested(&options(&["all"]), false).unwrap();
        assert_eq!(&all[..2], CPU);
        assert_eq!(&all[2..4], GRAPHICS);
        if METAL {
            assert_eq!(all.len(), 4);
        } else {
            assert_eq!(&all[4..], CUDA);
        }
        assert_eq!(requested(&options(&["vulkan"]), false).unwrap(), VULKAN);
        assert_eq!(requested(&options(&["metal"]), false).unwrap(), APPLE);
    }

    #[test]
    fn invalid_options_do_not_become_skips() {
        for names in [&["cpu", "steelix-cdua"], &["auto", "cpu"]] {
            let mut args = options(names);
            args.skip_unavailable = true;
            assert!(select(&args, true, &V::Null).is_err());
        }
        let mut args = options(&["ort-cpu"]);
        args.cpu_isa = "avx2".to_owned();
        assert!(requested(&args, false).is_err());
        let mut args = options(&["cuda"]);
        args.vulkan_only = true;
        assert!(requested(&args, false).is_err());
    }

    #[test]
    fn an_offline_plan_only_checks_packaging() {
        let mut args = options(&["cpu", "cuda"]);
        assert!(select(&args, true, &V::Null).is_err());
        args.skip_unavailable = true;
        let (selected, skipped, errors) = select(&args, true, &V::Null).unwrap();
        assert!(skipped["ort-cuda"].is_string());
        assert_eq!(selected.len(), if METAL { 2 } else { 3 });
        assert_eq!(errors, json!({}));
        let (selected, skipped, _) = select(&args, true, &json!({})).unwrap();
        assert_eq!(selected, CPU);
        assert!(skipped["steelix-cuda"].is_string());
        args.expect_gpu = Some("Test".to_owned());
        assert!(select(&args, true, &json!({})).is_err());
    }

    #[test]
    fn a_missing_gpu_never_enables_cpu_timing() {
        let mut args = options(&["gpu"]);
        args.skip_unavailable = true;
        let err = select(&args, false, &json!({"adapters":[]})).unwrap_err();
        let err = err.downcast_ref::<SelectionError>().unwrap();
        assert!(err.sides.is_empty());
        assert!(GRAPHICS.iter().all(|side| err.skipped[*side].is_string()));
    }

    #[test]
    fn inconclusive_probe_is_always_an_error_for_requested_workers() {
        let api = API.to_lowercase();
        let mut hw = json!({"adapters":[]});
        hw["probe_errors"][api] = "probe timed out".into();
        let mut args = options(&["auto"]);
        assert!(select(&args, false, &hw).is_err());
        args.skip_unavailable = true;
        let (selected, skipped, errors) = select(&args, false, &hw).unwrap();
        assert_eq!(selected, CPU);
        assert_eq!(skipped, json!({}));
        assert!(
            GRAPHICS
                .iter()
                .all(|side| errors[*side] == "probe timed out")
        );
        let (_, _, errors) = select(&options(&["cpu"]), false, &hw).unwrap();
        assert_eq!(errors, json!({}));
    }

    #[test]
    fn preflight_retains_probe_failures_separately() {
        let mut args = options(&["steelix-cpu", "gpu"]);
        args.skip_unavailable = true;
        let mut sides = requested(&args, false).unwrap();
        let (mut skipped, mut errors) = (json!({}), json!({}));
        exclude(
            &args,
            &mut sides,
            &mut skipped,
            &mut errors,
            &json!({(GRAPHICS[0]): "no adapter"}),
            &json!({(GRAPHICS[1]): "timeout"}),
        )
        .unwrap();
        assert_eq!(sides, ["steelix-cpu"]);
        assert_eq!(skipped, json!({(GRAPHICS[0]): "no adapter"}));
        assert_eq!(errors, json!({(GRAPHICS[1]): "timeout"}));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_12_supports_only_the_steelix_worker() {
        let mut args = options(&["cuda"]);
        let mut hw = inventory();
        hw["cuda"]["driver_api"] = json!(12000);
        assert!(
            select(&args, false, &hw)
                .unwrap_err()
                .to_string()
                .contains("CUDA 13")
        );
        args.skip_unavailable = true;
        let (sides, skipped, _) = select(&args, false, &hw).unwrap();
        assert_eq!(sides, ["steelix-cuda"]);
        assert!(skipped["ort-cuda"].is_string());
        let auto = options(&["auto"]);
        assert!(
            !automatic(&auto, false, &hw)
                .iter()
                .any(|s| s.ends_with("-cuda"))
        );
        assert!(
            automatic(&auto, true, &hw)
                .iter()
                .any(|s| s == "steelix-cuda")
        );
        hw["cuda"]["compute_capability"] = json!([7, 0]);
        assert!(select(&args, false, &hw).is_err());
    }

    #[test]
    fn mixed_gpu_runs_require_one_unique_inventory_match() {
        let devices = json!({
            "ort-cpu": "CPU", "steelix-cuda": "Test GPU (CUDA)",
            "ort-cuda": "CUDA device 0", "steelix-vulkan": "Test(R) GPU™ (Vulkan HAL)"
        });
        let args = options(&["all"]);
        let mut hw = inventory();
        assert_eq!(
            match_adapter(&args, &hw, &devices).unwrap(),
            hw["adapters"][0]
        );
        assert_eq!(
            match_adapter(&args, &hw, &json!({"ort-cuda":"CUDA device 0"})).unwrap(),
            hw["cuda"]
        );
        assert!(match_adapter(&args, &hw, &json!({"ort-cuda":"CUDA device 1"})).is_err());
        hw["cuda"]["name"] = "Other GPU".into();
        assert!(match_adapter(&args, &hw, &devices).is_err());
        let mut hw = inventory();
        hw["adapters"] = json!([hw["adapters"][0], hw["adapters"][0]]);
        assert!(match_adapter(&args, &hw, &devices).is_err());
    }

    #[test]
    fn software_adapters_need_opt_in_and_matching_name() {
        let mut args = options(&["gpu"]);
        let hw = json!({"adapters":[{"name":"llvmpipe","type":"other"}]});
        let devices = json!({(GRAPHICS[0]): "llvmpipe"});
        assert!(select(&args, false, &hw).is_err());
        assert!(match_adapter(&args, &hw, &devices).is_err());
        args.allow_software = true;
        assert!(match_adapter(&args, &hw, &devices).is_ok());
        args.expect_gpu = Some("Discrete".into());
        assert!(match_adapter(&args, &hw, &devices).is_err());
    }
}
