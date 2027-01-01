"""Read the standalone CUDA report for the offline study. Never write runner caches."""
import re

import iteration_cache as cache
from tools.ultralytics.accuracy import decision_changes


SCHEMA = "steelix-bench/v4"
SIDE = "steelix-cuda"


class Case(dict):
    """A published native result, distinct from a resumable local worker record."""


def _origin(row):
    return {k: row["source"][k] for k in ("revision", "created_utc")}


def _case(result, build, binaries, host, control):
    case, settings = result["case"], result["settings"]
    suite, model, batch = case["study"], case["model"], case["batch"]
    inputs, method = control["inputs"], control["methodology"]
    graph = inputs.get("graph") or inputs.get("sha256") or inputs["model_sha256"]
    feed = inputs.get("input") or inputs["input_sha256"]
    cpu, check = result["checks"]["ort-cpu"], result["checks"][SIDE]
    audit = result["cpu_comparison"]
    if (case["graph"] != graph or case["feed"] != feed
            or any(case.get(k) != inputs.get(k) for k in ("feeds", "shape", "task"))
            or settings["trials"] != method["repeats"] or settings["threads"] != host["threads"]
            or any(settings[k] != method[k] for k in ("runs", "warmup"))
            or result["adapter"]["name"] != host["ort_gpu"] or result["reference"] != "ort-cpu"
            or audit["reference_sha256"] != control["check"]["reference_sha256"]
            or result.get("error") or result.get("unsupported") or result.get("failures") or result.get("missing")):
        raise ValueError(f"Different or incomplete native CUDA case for {model} batch {batch}")
    imported = result.get("imported", {})
    if imported:
        if (cpu["version"] != host["reference"] or cpu["reference_sha256"] != audit["reference_sha256"]
                or audit["original_fp32_sha256"] != audit["native_fp32_sha256"]
                or imported["binaries"] != binaries or not imported["same_workers"]
                or imported["ort_sha256"] != cache.key(dict(control, warmup=method["warmup"]))):
            raise ValueError(f"Different imported CUDA control for {model}")
        version = cpu["version"]
    else:
        # These answers came from the bundled CPU worker, not the earlier NPZ files.
        match = re.search(r"git-branch=rel-([\d.]+),", cpu["ort_build"])
        if (not match or cpu["source"]["binary_sha256"] != build["files_sha256"]["runners/ort-timing.exe"]
                or cpu["source"]["revision"] != build["revision"]):
            raise ValueError(f"Unknown native CPU reference for {model}")
        version = match[1]

    measurement = result["measurements"][SIDE]
    execution = check["execution_batch"]
    warmup = settings["warmup"]

    def verify_pass(row, worker):
        source = row["source"]
        revision = imported["build_receipt"]["revision"] if source.get("imported") else build["revision"]
        if (source["binary_sha256"] != binaries[worker] or source["revision"] != revision
                or row["device"] != host["ort_gpu"] + " (CUDA)" or row["execution_batch"] != execution
                or "error" in row or row.get("cpu_fallback_allowed") or row.get("warmup", warmup) != warmup):
            raise ValueError(f"Unexpected {worker} pass for {model}")

    verify_pass(check, "steelix-timing")
    trials = []
    for i, t in enumerate(measurement["timing"], 1):
        verify_pass(t, "steelix-timing")
        # Run-level activity samples cannot establish quiet conditions for a specific trial.
        trial = dict(model=model, batch=batch, mode="timing", backend="cuda", runtime="steelix",
                     trial=i, activity=dict(status="unmonitored", attempts=[]))
        trial.update(t)
        trials.append(trial)
    if (len(trials) != settings["trials"] or
            sum(bool(t["source"].get("imported")) for t in trials) != imported.get("timing_trials", 0)):
        raise ValueError(f"Missing native CUDA trials for {model}")

    def resource(mode, counters, worker):
        row = measurement[mode]
        verify_pass(row, worker)
        runs = row["runs"] if "runs" in row else len(row["latency_ns"])
        count = "memory_runs" if mode == "memory" else "allocation_runs"
        if settings.get(count, runs) != runs or ("latency_ns" in row and len(row["latency_ns"]) != runs):
            raise ValueError(f"Inconsistent {mode} pass length for {model}")
        return dict(runs=runs, warmup=warmup, counters=row[counters], **_origin(row))

    memory = resource("memory", "memory", "steelix-timing")
    alloc = resource("allocations", "allocation_counters", "steelix-allocations")
    heap = resource("heap", "allocation_counters", "steelix-heap")
    if heap["runs"] != alloc["runs"] or "heap" in alloc["counters"]:
        raise ValueError(f"Different heap protocol for {model}")
    alloc["counters"] = dict(alloc["counters"], heap=heap["counters"]["heap"])
    outputs = [dict(o) for o in check["outputs"]]
    if suite in ("other", "clouds"):
        for out in outputs:
            out["outside_tolerance"] = out["outside"]
            if "changed_decisions" in out:
                out["changed_labels"] = out["changed_decisions"]
    # The launcher's overall flag also includes an optional second CPU check.
    different = any(o["outside"] or o.get("threshold_crossings") or decision_changes(o) for o in outputs)
    cpu_control = result["checks"].get("ort-cpu-unoptimized", {})
    passed = not different
    overall = different or cpu_control.get("different", False)
    if check.get("outputs_valid", passed) is not passed or result["different"] is not overall:
        raise ValueError(f"Conflicting native accuracy flag for {model}")
    config = dict(model=model, batch=batch, study=control["study"], backend="cuda", mode="timing",
                  binary=binaries["steelix-timing"], repeats=len(trials), runs=settings["runs"], warmup=warmup)
    return Case(config=config, binaries=binaries, execution_batch=execution, suite=suite, trials=trials,
                cpu_reference=version, cpu_comparison=audit, original_record=imported.get("record_sha256"),
                check=dict(outputs_valid=passed, outputs=outputs), cpu_control=cpu_control,
                memory=memory, allocations=alloc, heap_origin=_origin(measurement["heap"]),
                ort_key=control["key"], **_origin(trials[0]))


def index(report, controls_path):
    """Bind the complete native run to its original control archive before plotting."""
    meta = report["publication"]
    controls = cache.read(controls_path)
    if not controls:
        raise ValueError("Missing ONNX Runtime CUDA archive")
    host, machine, build = controls["host"], report["hardware"], report["build"]
    drivers = [[d["DriverDesc"], d["DriverVersion"]] for d in machine["display_drivers"]]
    if (any(host[k] != machine[k] for k in ("cpu", "logical_cpus"))
            or machine["cuda"]["name"] != host["ort_gpu"] or drivers != host["display_drivers"]
            or f'-{machine["os_version"]}-' not in host["platform"]
            or report["settings"]["threads"] != host["threads"]):
        raise ValueError("Different native CUDA host, driver or thread count")
    if (report["backends"] != [SIDE] or report["status"] not in ("complete", "differences")
            or report["failed_cases"] or report["unsupported_cases"] or report["backend_errors"]
            or report["completed_cases"] != report["total_cases"] or len(report["results"]) != report["total_cases"]
            or report["different_cases"] != sum(r["different"] for r in report["results"])
            or build["revision"] != meta["build_receipt"]["revision"]):
        raise ValueError("Incomplete native Steelix CUDA report")
    binaries = {"steelix-" + k: build["files_sha256"][f"runners/steelix-{k}.exe"]
                for k in ("timing", "allocations", "heap")}
    binaries["msvc-asan"] = report["settings"]["asan_sha256"]
    if len(set(binaries.values())) != 4 or any(not re.fullmatch("[a-f0-9]{64}", s) for s in binaries.values()):
        raise ValueError("Invalid native CUDA worker digests")

    def key(c):
        return ("hub" if c["study"] == "clouds" else c["study"], c["model"], c["batch"])

    # Later controls may be appended, but all published cases and the original
    # host, runtime and settings must still have their original checksum.
    selected = {key(c) for c in report["selected"]}
    remaining = {(r["study"], r["check"]["model"], r["check"]["batch"]): r for r in controls["cases"]}
    subset = [r for k, r in remaining.items() if k in selected]
    if (len(selected) != len(report["results"]) or len(remaining) != len(controls["cases"])
            or cache.key(dict(controls, cases=subset)) != meta["control_checksum"]):
        raise ValueError("ONNX Runtime CUDA measurements changed since the native study")
    rows = {}
    for result in report["results"]:
        k = key(result["case"])
        control = remaining.pop(k, None)
        if k not in selected or not control or control["allocations"]["asan_runtime_sha256"] != binaries["msvc-asan"]:
            raise ValueError(f"Missing or incompatible CUDA control at {k}")
        rows[k] = _case(result, build, binaries, host, control)
    return rows
