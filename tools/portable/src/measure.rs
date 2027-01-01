//! Verify each selected backend against the same CPU outputs, then run one
//! worker at a time. Every pass goes through the durable store, including the
//! verification, memory and allocation workers.
use crate::{Args, Context, Unavailable, Unsupported, V, backends, passes};
use anyhow::{Context as _, Result, bail, ensure};
use serde_json::json;
use std::{collections::BTreeMap, path::Path};

const REFERENCE: &str = "ort-cpu";

#[derive(Debug, PartialEq)]
struct Protocol {
    trials: usize,
    runs: usize,
    warmup: usize,
    memory: usize,
    allocations: usize,
}

fn defaults(study: &str) -> Result<Protocol> {
    // Processes, timed calls, warm-up calls, memory samples, allocation samples.
    let (trials, runs, warmup, memory, allocations) = match study {
        "smoke" => (1, 3, 1, 2, 2),
        "local" => (1, 10, 2, 5, 5),
        "five" | "other" => (3, 100, 10, 40, 100),
        "clouds" => (3, 10, 2, 5, 5),
        "hub" => (5, 5, 2, 10, 10),
        "ultralytics" => (5, 20, 3, 10, 10),
        _ => bail!("Unknown study {study}"),
    };
    Ok(Protocol {
        trials,
        runs,
        warmup,
        memory,
        allocations,
    })
}

fn protocol(case: &V, args: &Args) -> Result<Protocol> {
    let mut profile = defaults(case["study"].as_str().context("Missing study")?)?;
    profile.trials = args.trials.unwrap_or(profile.trials);
    profile.runs = args.runs.unwrap_or(profile.runs);
    profile.warmup = args.warmup.unwrap_or(profile.warmup);
    if args.import_matched.is_some() && case["study"] == "hub" {
        // Continue a matched study with the same counter pass lengths used in
        // the archive. The ordinary portable Hub profile still uses ten calls.
        profile.memory = 5;
        profile.allocations = 5;
    }
    Ok(profile)
}

pub(crate) fn settings(case: &V, args: &Args) -> Result<V> {
    let p = protocol(case, args)?;
    Ok(json!({
        "trials": p.trials, "runs": p.runs, "warmup": p.warmup,
        "threads": args.threads,
        "memory_runs": if args.timing_only { 0 } else { p.memory },
        "allocation_runs": if args.timing_only { 0 } else { p.allocations },
    }))
}

fn order<'a>(sides: &[&'a str], index: usize) -> Vec<&'a str> {
    let (mut cpu, mut gpu): (Vec<_>, Vec<_>) =
        sides.iter().copied().partition(|s| s.ends_with("-cpu"));
    if index % 2 == 1 {
        cpu.reverse();
    }
    if !gpu.is_empty() {
        let start = index % gpu.len();
        gpu.rotate_left(start);
    }
    cpu.extend(gpu);
    cpu
}

fn median_sorted(values: &[f64]) -> f64 {
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        values[mid - 1].midpoint(values[mid])
    }
}

pub(crate) fn summarize(trials: &[V], batch: u64) -> Result<V> {
    ensure!(!trials.is_empty() && batch > 0, "Empty timing series");
    let mut metrics = [const { Vec::new() }; 7];
    let mut pooled = Vec::new();
    let percentile = |sorted: &[f64], p: usize| sorted[(sorted.len() * p).div_ceil(100) - 1];
    for row in trials {
        let mut ns = row["latency_ns"]
            .as_array()
            .context("Missing latency samples")?
            .iter()
            .map(|x| x.as_f64().context("Invalid latency sample"))
            .collect::<Result<Vec<_>>>()?;
        ensure!(!ns.is_empty(), "No latency samples");
        ns.sort_unstable_by(f64::total_cmp);
        let elapsed = row["elapsed_ns"]
            .as_f64()
            .context("Missing trial duration")?;
        ensure!(elapsed > 0.0, "Invalid trial duration");
        let load = row["load_ns"].as_f64().context("Missing model load time")?;
        let first = row["load_first_ns"]
            .as_f64()
            .context("Missing first result")?;
        // The standard comparison takes medians of per-trial metrics. Use
        // the recorded call latencies for the mean, excluding loop overhead.
        metrics[0].push(batch as f64 * ns.len() as f64 * 1e9 / elapsed);
        metrics[1].push(load);
        metrics[2].push(first);
        metrics[3].push(median_sorted(&ns));
        metrics[4].push(percentile(&ns, 95));
        metrics[5].push(percentile(&ns, 99));
        metrics[6].push(ns.iter().sum::<f64>() / ns.len() as f64);
        pooled.extend(ns);
    }
    let [rate, load, first, warm, p95, p99, mean] = metrics.map(|mut values| {
        values.sort_unstable_by(f64::total_cmp);
        median_sorted(&values)
    });
    // Ultralytics uses nearest ranks over all calls from all trials.
    pooled.sort_unstable_by(f64::total_cmp);
    Ok(json!({
        "inputs_per_second": rate,
        "load_ms": load / 1e6,
        "first_including_load_ms": first / 1e6,
        "warm_median_ms": warm / 1e6,
        "mean_ms": mean / 1e6,
        "p95_ms": p95 / 1e6,
        "p99_ms": p99 / 1e6,
        "pooled_p95_ms": percentile(&pooled, 95) / 1e6,
        "pooled_p99_ms": percentile(&pooled, 99) / 1e6,
    }))
}

fn ratios(measurements: &V, checks: &V) -> V {
    let mut out = json!({});
    let rate = |side: &str| {
        // A provider trace with CPU computation is a mixed-device run.
        if checks[side]["cpu_ops"]
            .as_object()
            .is_some_and(|ops| !ops.is_empty())
        {
            return None;
        }
        measurements[side]["summary"]["inputs_per_second"]
            .as_f64()
            .filter(|v| *v > 0.0)
    };
    for api in ["cpu", "vulkan", "metal", "cuda", "d3d12"] {
        let steelix = format!("steelix-{}", if api == "d3d12" { "vulkan" } else { api });
        let ort = format!("ort-{api}");
        if let (Some(a), Some(b)) = (rate(&steelix), rate(&ort)) {
            out[format!("{steelix}/{ort}")] = json!(a / b);
        }
    }
    if let (Some(vk), Some(dx)) = (
        out["steelix-vulkan/ort-vulkan"].as_f64(),
        out["steelix-vulkan/ort-d3d12"].as_f64(),
    ) {
        out["steelix-vulkan/faster-ort-gpu"] = json!(vk.min(dx));
    }
    out
}

pub(crate) fn different(check: &V) -> Result<bool> {
    Ok(!check["outputs_valid"]
        .as_bool()
        .context("Missing output verdict")?)
}

// Keep failures separate from confirmed device absence. Only the latter
// qualifies for a successful --skip-unavailable result.
fn verification_error(
    report: &mut V,
    side: &str,
    error: anyhow::Error,
    smoke: bool,
    preflight: bool,
    skip: bool,
) -> Result<()> {
    let probe = preflight && !side.ends_with("-cpu");
    let category = if probe && error.is::<Unavailable>() {
        "unavailable"
    } else if probe && skip {
        "failures"
    } else if smoke || side == REFERENCE {
        return Err(error.context(format!("{side} verification failed")));
    } else if error.is::<Unsupported>() {
        "unsupported"
    } else {
        "failures"
    };
    report[category][side] = json!(format!("{error:#}"));
    Ok(())
}

fn validate(ctx: &Context<'_>, case: &V, work: &Path, preflight: bool) -> Result<V> {
    ensure!(
        !ctx.sides.is_empty(),
        "Select at least one benchmark backend"
    );
    let mut report = json!({
        "reference": REFERENCE, "checks": {}, "execution": {},
        "unsupported": {}, "failures": {}, "different": false,
    });
    if preflight {
        report["unavailable"] = json!({});
    }
    let mut devices = json!({});
    let mut reference = None;
    let mut cpu_policy = json!({});
    let mut diff = false;
    let sequential = case["batch"].as_u64().unwrap_or(1) > 1 && case["native"] == false;
    let selected = ctx
        .sides
        .iter()
        .map(String::as_str)
        .filter(|s| *s != REFERENCE);
    for side in std::iter::once(REFERENCE).chain(selected) {
        let mut policy = if sequential && side.starts_with("ort-") {
            json!({"sequential":true})
        } else {
            json!({})
        };
        let live = preflight && ctx.args.skip_unavailable && !side.ends_with("-cpu");
        let result = passes::run(
            ctx,
            case,
            side,
            "verify",
            1,
            1,
            work,
            &mut policy,
            false,
            None,
            if live { "live-probe" } else { "verify" },
            None,
            reference.as_deref(),
        );
        if side != REFERENCE || ctx.sides.iter().any(|s| s == REFERENCE) {
            report["execution"][side] = policy.clone();
        }
        let (mut data, outputs) = match result {
            Ok(data) => data,
            Err(error) => {
                verification_error(
                    &mut report,
                    side,
                    error,
                    case["study"] == "smoke",
                    preflight,
                    ctx.args.skip_unavailable,
                )?;
                continue;
            }
        };
        if side == REFERENCE {
            ensure!(!outputs.is_empty(), "Missing CPU reference tensors");
            reference = Some(outputs);
            cpu_policy = policy;
        }
        diff |= different(&data)?;
        devices[side] = data["device"].clone();
        let check = data
            .as_object_mut()
            .context("Invalid verification record")?;
        for field in [
            "elapsed_ns",
            "load_ns",
            "load_first_ns",
            "latency_ns",
            "memory",
            "allocation_counters",
        ] {
            check.remove(field);
        }
        report["checks"][side] = data;
    }
    report["adapter"] = backends::adapter(ctx, &devices)?;
    if diff || case["study"] == "five" || case["study"] == "hub" {
        let (control, _) = passes::run(
            ctx,
            case,
            REFERENCE,
            "verify",
            1,
            1,
            work,
            &mut cpu_policy,
            true,
            None,
            "verify",
            None,
            reference.as_deref(),
        )?;
        let changed = different(&control)?;
        report["checks"]["ort-cpu-unoptimized"] = json!({
            "source": control["source"], "outputs": control["outputs"],
            "outputs_valid": !changed, "different": changed,
        });
        diff |= changed;
    }
    report["different"] = json!(diff);
    Ok(report)
}

pub fn measure(
    ctx: &Context<'_>,
    case: &V,
    work: &Path,
    index: usize,
    verify_only: bool,
    preflight: bool,
) -> Result<V> {
    let mut report = validate(ctx, case, work, preflight)?;
    if verify_only {
        return Ok(report);
    }
    let args = ctx.args;
    let protocol = protocol(case, args)?;
    let batch = case["batch"].as_u64().context("Missing batch")?;
    report["settings"] = settings(case, args)?;
    let mut missing = Vec::new();
    let mut measurements = json!({});
    let mut failures = report["failures"].take();
    let mut policies = report["execution"].take();
    let checks = &report["checks"];
    let mut sides = ctx
        .sides
        .iter()
        .map(String::as_str)
        .filter(|s| checks.get(*s).is_some())
        .collect::<Vec<_>>();
    let mut timing = BTreeMap::new();
    for &side in &sides {
        timing.insert(side, Vec::new());
    }

    // Each successful call has already committed its own checkpoint when it
    // returns. A failed side does not prevent independent workers from running.
    let mut sample = |side: &str, mode: &str, n: usize, trial: &str, shader: Option<&Path>| {
        if failures.get(side).is_some() {
            return None;
        }
        let warmup = match (shader, mode) {
            (None, _) => protocol.warmup,
            (Some(_), "timing") => 1,
            (Some(_), _) => 3,
        };
        match passes::run(
            ctx,
            case,
            side,
            mode,
            n,
            warmup,
            work,
            &mut policies[side],
            false,
            shader,
            trial,
            Some(&checks[side]),
            None,
        ) {
            Ok((data, _)) => Some(data),
            Err(error) => {
                failures[side] = json!(format!("{error:#}"));
                None
            }
        }
    };
    for i in 0..protocol.trials {
        let trial = format!("timing-{i}");
        for side in order(&sides, index + i) {
            if let Some(data) = sample(side, "timing", protocol.runs, &trial, None) {
                timing.entry(side).or_default().push(data);
            }
        }
    }
    let mut partial = json!({});
    for (side, trials) in timing {
        if trials.len() < protocol.trials {
            partial[side] = V::Array(trials);
            continue;
        }
        measurements[side]["summary"] = summarize(&trials, batch)?;
        measurements[side]["timing"] = V::Array(trials);
    }
    if !args.timing_only {
        sides.retain(|s| measurements.get(*s).is_some());
        let diagnostic_order = order(&sides, index);
        for (mode, count) in [
            ("memory", protocol.memory),
            ("allocations", protocol.allocations),
            ("heap", protocol.allocations),
        ] {
            if mode == "heap" && args.asan.is_none() {
                missing.push("Windows heap: no matching MSVC AddressSanitizer runtime".into());
                continue;
            }
            for &side in &diagnostic_order {
                if let Some(data) = sample(side, mode, count, mode, None) {
                    if mode == "memory" {
                        if data["memory"]["peak_rss_bytes"].as_u64().unwrap_or(0) == 0 {
                            missing.push(format!("{side} peak RAM"));
                        }
                        if !side.ends_with("-cpu")
                            && data["memory"]["peak_dedicated_vram_bytes"]
                                .as_u64()
                                .unwrap_or(0)
                                == 0
                        {
                            missing.push(format!("{side} peak VRAM"));
                        }
                    }
                    measurements[side][mode] = data;
                }
            }
        }
        if case["study"] == "ultralytics" {
            if sides.iter().any(|s| s.ends_with("-metal")) {
                missing.push("Metal cold shader cache: no isolated driver cache".into());
            }
            for side in sides.iter().copied().filter(|s| s.ends_with("-vulkan")) {
                let mut cold = Vec::new();
                for i in 0..4 {
                    let shader = tempfile::tempdir_in(work)?;
                    let (mode, n) = if i == 3 {
                        ("memory", 10)
                    } else {
                        ("timing", 1)
                    };
                    let Some(data) =
                        sample(side, mode, n, &format!("cold-{i}"), Some(shader.path()))
                    else {
                        break;
                    };
                    if data["shader_cache_bytes"].as_u64().unwrap_or(0) == 0 {
                        missing.push(format!("{side} empty shader cache: no verified writes"));
                        break;
                    }
                    cold.push(data);
                }
                if cold.len() == 4 {
                    measurements[side]["cold"] = V::Array(cold);
                }
            }
        }
    }
    report["throughput_ratios"] = ratios(&measurements, checks);
    report["measurements"] = measurements;
    report["execution"] = policies;
    report["failures"] = failures;
    report["missing"] = json!(missing);
    if partial != json!({}) {
        report["partial_trials"] = partial;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternating_cpu_order_and_rotating_gpu_order() {
        let sides = [
            "ort-cpu",
            "steelix-cpu",
            "steelix-vulkan",
            "ort-vulkan",
            "ort-d3d12",
        ];
        assert_eq!(order(&sides, 0), sides);
        assert_eq!(
            order(&sides, 1),
            [
                "steelix-cpu",
                "ort-cpu",
                "ort-vulkan",
                "ort-d3d12",
                "steelix-vulkan"
            ]
        );
        assert_eq!(order(&sides, 2)[2], "ort-d3d12");
        assert_eq!(order(&["steelix-cpu"], 1), ["steelix-cpu"]);
        assert!(order(&[], 3).is_empty());
    }

    #[test]
    fn per_trial_latency_tails_and_batch_rates() {
        let trial = |values: Vec<u64>, elapsed: u64| {
            json!({
                "load_ns": 2000000, "load_first_ns": 3000000, "elapsed_ns": elapsed,
                "latency_ns": values.into_iter().map(|x| x * 1000000).collect::<Vec<_>>(),
            })
        };
        let rows = [trial(vec![1, 3], 4000000), trial(vec![15, 5], 20000000)];
        assert_eq!(
            summarize(&rows, 2).unwrap(),
            json!({
                "inputs_per_second": 600.0, "load_ms": 2.0, "first_including_load_ms": 3.0,
                "warm_median_ms": 6.0, "mean_ms": 6.0, "p95_ms": 9.0, "p99_ms": 9.0,
                "pooled_p95_ms": 15.0, "pooled_p99_ms": 15.0
            })
        );
        let trials = (0..5)
            .map(|i| trial((1 + i * 20..=20 + i * 20).collect(), 2_000_000_000))
            .collect::<Vec<_>>();
        let summary = summarize(&trials, 1).unwrap();
        assert_eq!(summary["p95_ms"], 59.0);
        assert_eq!(summary["p99_ms"], 60.0);
        assert_eq!(summary["pooled_p95_ms"], 95.0);
        assert_eq!(summary["pooled_p99_ms"], 99.0);
        let skewed = [7, 10, 100].map(|n| trial(vec![1, 1, n], 200_000_000));
        let summary = summarize(&skewed, 1).unwrap();
        assert_eq!(summary["mean_ms"], 4.0);
        assert_eq!(summary["warm_median_ms"], 1.0);
        let row = trial((1..=100).rev().collect(), 6_000_000_000);
        let summary = summarize(&[row], 1).unwrap();
        assert_eq!(summary["p95_ms"], 95.0);
        assert_eq!(summary["p99_ms"], 99.0);
        assert!(summarize(&[], 1).is_err());
        assert!(summarize(&[trial(vec![], 1)], 1).is_err());
    }

    #[test]
    fn ratios_exclude_mixed_or_missing_backends() {
        let data = |rate| json!({"summary":{"inputs_per_second":rate}});
        let measurements = json!({
            "steelix-cuda":data(100), "ort-cuda":data(25),
            "steelix-vulkan":data(40), "ort-vulkan":data(20), "ort-d3d12":data(80),
            "steelix-cpu":data(1)
        });
        let checks = json!({"ort-cuda":{"cpu_ops":{"Shape":1}}});
        assert_eq!(
            ratios(&measurements, &checks),
            json!({
                "steelix-vulkan/ort-vulkan":2.0, "steelix-vulkan/ort-d3d12":0.5,
                "steelix-vulkan/faster-ort-gpu":0.5
            })
        );
        assert_eq!(
            ratios(&measurements, &json!({}))["steelix-cuda/ort-cuda"],
            4.0
        );
    }

    #[test]
    fn verified_absence_is_distinct_from_unknown_failure() {
        let mut report = json!({});
        let side = "steelix-cuda";
        verification_error(
            &mut report,
            side,
            Unavailable("absent".into()).into(),
            true,
            true,
            true,
        )
        .unwrap();
        assert!(
            report["unavailable"][side]
                .as_str()
                .unwrap()
                .contains("absent")
        );
        verification_error(
            &mut report,
            side,
            Unsupported("problem".into()).into(),
            true,
            true,
            true,
        )
        .unwrap();
        assert!(
            report["failures"][side]
                .as_str()
                .unwrap()
                .contains("problem")
        );
        verification_error(
            &mut report,
            side,
            Unsupported("operation".into()).into(),
            false,
            false,
            true,
        )
        .unwrap();
        assert!(
            report["unsupported"][side]
                .as_str()
                .unwrap()
                .contains("operation")
        );
        assert!(
            verification_error(
                &mut report,
                REFERENCE,
                anyhow::anyhow!("bad output"),
                false,
                false,
                true
            )
            .is_err()
        );
    }

    #[test]
    fn published_studies_have_separate_profiles() {
        let full = defaults("five").unwrap();
        assert_eq!(full, defaults("other").unwrap());
        assert_eq!(
            (
                full.trials,
                full.runs,
                full.warmup,
                full.memory,
                full.allocations
            ),
            (3, 100, 10, 40, 100)
        );
        let hub = defaults("hub").unwrap();
        assert_eq!((hub.trials, hub.runs, hub.memory), (5, 5, 10));
        assert_eq!(defaults("clouds").unwrap().trials, 3);
        assert_eq!(defaults("ultralytics").unwrap().runs, 20);
        assert!(defaults("missing").is_err());
    }

    #[test]
    fn matched_hub_uses_original_counter_lengths_across_restarts() {
        use clap::Parser;
        let hub = json!({"study":"hub"});
        let mut args =
            Args::try_parse_from(["steelix-bench", "--backend", "steelix-cuda"]).unwrap();
        let standard = protocol(&hub, &args).unwrap();
        assert_eq!((standard.memory, standard.allocations), (10, 10));
        let settings_hub = settings(&hub, &args).unwrap();
        assert_eq!(settings_hub["memory_runs"], 10);
        assert_eq!(settings_hub["allocation_runs"], 10);
        let other = json!({"study":"other"});
        let full = settings(&other, &args).unwrap();
        assert_eq!(full["memory_runs"], 40);
        assert_eq!(full["allocation_runs"], 100);
        args.timing_only = true;
        let timing = settings(&other, &args).unwrap();
        assert_eq!(timing["memory_runs"], 0);
        assert_eq!(timing["allocation_runs"], 0);
        args.timing_only = false;
        args.import_matched = Some("previous".into());
        let resumed = protocol(&hub, &args).unwrap();
        assert_eq!((resumed.memory, resumed.allocations), (5, 5));
        let recorded = settings(&hub, &args).unwrap();
        assert_eq!(recorded["memory_runs"], 5);
        assert_eq!(recorded["allocation_runs"], 5);
        assert_eq!(recorded["runs"], standard.runs);
        assert_eq!(recorded["trials"], standard.trials);
        assert_eq!(
            protocol(&json!({"study":"ultralytics"}), &args).unwrap(),
            defaults("ultralytics").unwrap()
        );
    }
}
