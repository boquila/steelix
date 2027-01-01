//! Verify ONNX Runtime placement from the untimed output check. A transfer to
//! the GPU is not evidence that any operator ran there.

use crate::{Unsupported, V};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::BufReader;
use std::path::Path;

const CPU: &str = "CPUExecutionProvider";
const CUDA: &str = "CUDAExecutionProvider";
const WEBGPU: &str = "WebGpuExecutionProvider";

fn provider(side: &str) -> Result<(&'static str, &'static str)> {
    match side {
        "ort-cuda" => Ok((CUDA, "CUDA")),
        "ort-d3d12" | "ort-metal" | "ort-vulkan" => Ok((WEBGPU, "WebGPU")),
        _ => anyhow::bail!("Unexpected provider trace for {side}"),
    }
}

// Ignore the per-thread scheduler records, which can dominate a long trace.
#[derive(Deserialize, Default)]
#[serde(default)]
struct Event {
    cat: String,
    name: String,
    args: Option<Node>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Node {
    provider: String,
    op_name: String,
    node_index: V,
}

pub fn consume(path: &Path, data: &mut V, side: &str) -> Result<()> {
    let (gpu, label) = provider(side)?;
    let events: Vec<Event> = serde_json::from_reader(BufReader::new(File::open(path)?))
        .with_context(|| format!("Cannot read {side} profile"))?;
    let mut nodes = HashMap::new();
    for event in events {
        if event.cat != "Node" {
            continue;
        }
        ensure!(!event.name.is_empty(), "Missing profile node name");
        if !event.name.ends_with("_kernel_time") {
            continue;
        }
        let node = event.args.context("Missing profile node arguments")?;
        ensure!(
            !node.provider.is_empty() && !node.op_name.is_empty(),
            "Missing operator or execution provider"
        );
        // The profiler emits the same optimized graph on every inference.
        let key = (node.provider, node.node_index, event.name);
        if let Some(previous) = nodes.get(&key) {
            ensure!(previous == &node.op_name, "Conflicting profile node names");
        } else {
            nodes.insert(key, node.op_name);
        }
    }
    let mut compute = BTreeMap::new();
    let mut transfers = BTreeMap::new();
    let mut cpu = BTreeMap::new();
    for ((ep, _, _), op) in nodes {
        if op.starts_with("Memcpy") {
            *transfers.entry(ep).or_insert(0_u64) += 1;
        } else {
            if ep == CPU {
                *cpu.entry(op).or_insert(0_u64) += 1;
            }
            *compute.entry(ep).or_insert(0_u64) += 1;
        }
    }
    if !compute.contains_key(gpu) {
        return Err(Unsupported(format!("Trace has no {label} computation")).into());
    }
    data["provider_nodes"] = json!(compute);
    data["transfer_nodes"] = json!(transfers);
    data["cpu_ops"] = json!(cpu);
    validate(data, side)?;
    fs::remove_file(path)?;
    Ok(())
}

/// Check the same placement invariants on cache hits and fresh profiles.
pub fn validate(data: &V, side: &str) -> Result<()> {
    let (gpu, label) = provider(side)?;
    let counts = |field: &str| -> Result<_> {
        let entries = data[field]
            .as_object()
            .with_context(|| format!("Missing {side} {field}"))?;
        ensure!(
            entries.iter().all(|(name, n)| {
                !name.is_empty()
                    && n.as_u64().is_some_and(|count| count > 0)
                    && (field == "cpu_ops" || name == CPU || name == gpu)
            }),
            "Invalid {label} compute trace for {side} ({field})"
        );
        Ok(entries)
    };
    let compute = counts("provider_nodes")?;
    counts("transfer_nodes")?;
    let cpu = counts("cpu_ops")?;
    let cpu_total = cpu
        .values()
        .try_fold(0_u64, |sum, n| sum.checked_add(n.as_u64()?));
    ensure!(
        compute.contains_key(gpu)
            && cpu_total == Some(compute.get(CPU).and_then(V::as_u64).unwrap_or(0))
            && (cpu.is_empty() || data["cpu_fallback_allowed"] == true)
            && data.get("error").is_none()
            && !data["device"]
                .as_str()
                .is_some_and(|d| d.ends_with(" + CPU")),
        "Invalid {label} compute trace for {side}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(provider: &str, op: &str, index: usize) -> V {
        json!({"cat":"Node", "name":format!("{op}_kernel_time"),
            "args":{"provider":provider, "op_name":op, "node_index":index}})
    }

    #[test]
    fn repeated_calls_count_once_and_transfers_are_separate() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let path = folder.path().join("trace.json");
        let events = [
            json!({"cat":"Session","name":"model_run"}),
            json!({"cat":"Node","name":"Conv_fence_before"}),
            event(WEBGPU, "MemcpyFromHost", 1),
            event(WEBGPU, "Conv", 2),
            event(WEBGPU, "Conv", 3),
            event(CPU, "Shape", 4),
        ];
        let trace: Vec<_> = events.iter().chain(&events).collect();
        fs::write(&path, serde_json::to_vec(&trace)?)?;
        let mut data = json!({"device":"test", "cpu_fallback_allowed":true});
        consume(&path, &mut data, "ort-vulkan")?;
        assert!(!path.exists());
        assert_eq!(data["provider_nodes"], json!({WEBGPU:2, CPU:1}));
        assert_eq!(data["transfer_nodes"], json!({WEBGPU:1}));
        assert_eq!(data["cpu_ops"], json!({"Shape":1}));
        validate(&data, "ort-metal")?;
        validate(&data, "ort-d3d12")?;
        assert!(validate(&data, "ort-cuda").is_err());
        data["cpu_ops"]["Shape"] = json!(2);
        assert!(validate(&data, "ort-vulkan").is_err());
        data["cpu_ops"]["Shape"] = json!(1);
        data["cpu_fallback_allowed"] = json!(false);
        assert!(validate(&data, "ort-vulkan").is_err());
        Ok(())
    }

    #[test]
    fn distinguish_no_compute_from_broken_profile() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let path = folder.path().join("trace.json");
        let mut data = json!({"cpu_fallback_allowed":true});
        let events = [event(CPU, "Add", 0), event(CUDA, "MemcpyToHost", 1)];
        fs::write(&path, serde_json::to_vec(&events)?)?;
        let error = consume(&path, &mut data, "ort-cuda").unwrap_err();
        assert!(error.is::<Unsupported>());
        fs::write(&path, serde_json::to_vec(&[event("", "Add", 0)])?)?;
        let error = consume(&path, &mut data, "ort-cuda").unwrap_err();
        assert!(!error.is::<Unsupported>());
        Ok(())
    }

    #[test]
    fn require_positive_integer_node_counts() -> Result<()> {
        let mut data = json!({"provider_nodes":{CUDA:1}, "transfer_nodes":{}, "cpu_ops":{}});
        validate(&data, "ort-cuda")?;
        for bad in [json!(false), json!(1.5), json!(0), json!(-1), V::Null] {
            data["provider_nodes"][CUDA] = bad;
            assert!(validate(&data, "ort-cuda").is_err());
        }
        Ok(())
    }
}
