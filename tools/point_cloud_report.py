"""Publish the BoquilaHub point cloud comparison without running inference."""

import csv
import math
import re
from collections import Counter

import performance_gate
import performance_report as report
import webgpu_trace
from benchmark_io import write_csv
from study import BACKENDS, MANIFEST, ROOT, RUNTIMES, THREADS
from study_report import hardware_name

STEM = "hub-profiles"
DOCS = ROOT / "docs"
DATA = DOCS / f"{STEM}.json"


def check_inputs(data, manifest):
    name = data["model"]
    graph = manifest["models"][name]
    sample = manifest["samples"][graph["sample"]]
    inputs = data["inputs"]
    if (
        set(inputs) != {"1"}
        or inputs["1"]["model_sha256"] != graph["sha256"]
        or inputs["1"]["shape"] != sample["shape"]
        or inputs["1"]["input_sha256"] != sample["input_sha256"]
        or inputs["1"]["samples"] != [sample["file"]]
    ):
        raise ValueError(f"{name} graph or cloud differs from study.json")
    return graph["outputs"]


def check_outputs(check, expected):
    if "error" in check:
        return "missing"
    outputs = check["outputs"]
    if len(outputs) != len(expected) or {o["name"]: o["shape"] for o in outputs} != expected:
        raise ValueError("Unexpected point cloud output names or shapes")
    for out in outputs:
        n = math.prod(out["shape"])
        scored = out["name"] in ("logits", "masked_scores", "unmasked_scores")
        if (
            not all(math.isfinite(out[k]) and out[k] >= 0 for k in ("max_abs", "mean_abs"))
            or type(out["outside_tolerance"]) is not int
            or not 0 <= out["outside_tolerance"] <= n
            or scored
            and (
                "changed_labels" not in out
                or type(out["changed_labels"]) is not int
                or not 0 <= out["changed_labels"] <= n // out["shape"][-1]
            )
        ):
            raise ValueError("Invalid point cloud output errors")
    if any(o["outside_tolerance"] or o.get("changed_labels") for o in outputs):
        return "different"
    return "matched"


def measurements(data, route, check, trials, rows):
    """Keep failed device runs visible and avoid reducing partial timing sets."""
    host, method = data["host"], data["methodology"]
    backend, runtime = check["backend"], check["runtime"]
    key = data["model"], backend, runtime
    api = ("d3d12" if route == "windows" else "vulkan") if (runtime, backend) == ("ort", "wgpu") else None
    device = "CPU" if backend == "cpu" else host.get(runtime + "_gpu", "")
    runs = [t for t in trials if (t["backend"], t["runtime"]) == (backend, runtime)]
    fallback = check.get("cpu_fallback_allowed", False)
    if fallback and (backend, runtime) != ("wgpu", "ort"):
        raise ValueError(f"Incorrect CPU fallback label for {key}")
    if "error" in check and runs:
        raise ValueError(f"Unexpected measurements after a failed check for {key}")
    if backend == "wgpu" and runtime == "ort" and "error" not in check:
        webgpu_trace.validate(check, key)
    for t in [check, *runs]:
        if t["batch"] != 1 or t.get("model", key[0]) != key[0]:
            raise ValueError(f"Unexpected model or batch for {key}")
        if "error" not in t and (t["device"] != device or t["cpu_fallback_allowed"] != fallback):
            raise ValueError(f"Device or fallback changed for {key}")
        if (
            "error" not in t
            and backend == "wgpu"
            and (not device or t.get("webgpu_api") != api or runtime == "steelix" and "Vulkan" not in device)
        ):
            raise ValueError(f"Missing graphics API for {key}")
        if t.get("execution_batch", 1) != 1:
            raise ValueError("An input must be a single cloud")
    scheduled = [("timing", i + 1) for i in range(method["repeats"])]
    scheduled.extend([("memory", 1), ("allocations", 1)])
    if "error" not in check and Counter((t["mode"], t["trial"]) for t in runs) != Counter(scheduled):
        raise ValueError(f"Incomplete or duplicate trials for {key}")
    label = report.backend_name(runtime, backend, device.removesuffix(" + CPU"))
    if fallback or device.endswith(" + CPU"):
        label += " + CPU"
    passed = {}
    for trial in runs:
        mode = trial["mode"]
        if "error" in trial:
            rows.append(
                {
                    "model": key[0],
                    "backend": label,
                    "runtime": runtime,
                    "webgpu_api": api,
                    "measurement": mode,
                    "trial": trial["trial"],
                    "error": trial["error"],
                }
            )
            continue
        row = report.trial_row(trial)
        row["backend"] = label
        if row["calls"] != method["runs" if mode == "timing" else "samples"]:
            raise ValueError(f"Unexpected call count for {key}")
        if "asan_requests_per_call" in row:
            heap = trial["allocation_counters"]["heap"]
            if heap["runtime_sha256"] != data["binaries"]["msvc-asan"] or data["binaries"][
                runtime + "-heap"
            ] in {data["binaries"][runtime + "-allocations"], data["binaries"][runtime + "-timing"]}:
                raise ValueError("Unverified Windows heap collector")
        passed.setdefault(mode, []).append(row)
        rows.append(row)
    timing = passed.get("timing", [])
    result = report.metrics(
        timing if len(timing) == method["repeats"] else [],
        passed.get("memory", [{}])[0],
        passed.get("allocations", [{}])[0],
    )
    result["backend"] = label
    if "error" not in check:
        result.update(
            outside=sum(o["outside_tolerance"] for o in check["outputs"]),
            changed=sum(o.get("changed_labels", 0) for o in check["outputs"])
            if any("changed_labels" in o for o in check["outputs"])
            else None,
            tree_ids=next((o["outside_tolerance"] for o in check["outputs"] if o["name"] == "tree_id"), None),
            max_abs=max(o["max_abs"] for o in check["outputs"]),
        )
    return result


def collect(raw, manifest=None):
    if manifest is None:
        manifest = MANIFEST["point_clouds"]
    models = raw["models"]
    if (
        raw["schema"] != "steelix-point-clouds-v1"
        or not models
        or sorted(m["model"] for m in models) != sorted(manifest["models"])
    ):
        raise ValueError("Expected one result per standalone point cloud model")
    first = models[0]
    method = first["methodology"]
    if first["host"].get("platform", "").startswith("Windows") and not method.get("windows_control"):
        raise ValueError("Publishing Windows results requires --windows-control for Direct3D 12")
    if (
        method["batch_sizes"] != [1]
        or method["threads"] != THREADS
        or method["precision"] != "FP32"
        or method["repeats"] < (3 if method["windows_control"] else 2)
        or min(method["runs"], method["warmup"], method["samples"]) < 1
        or first["host"].get("ort_webgpu") != "Vulkan"
        or first["host"]["threads"] != THREADS
    ):
        raise ValueError("Incomplete point cloud protocol")
    expected = {(backend, runtime) for backend in BACKENDS for runtime in RUNTIMES}
    results, rows = [], []
    devices = {
        hardware_name(m["host"]["steelix_gpu"].removesuffix(" + CPU"))
        for m in models
        if m["host"].get("steelix_gpu")
    }
    devices.update(m["host"]["ort_gpu"] for m in models if m["host"].get("ort_gpu"))
    if len(devices) > 1:
        raise ValueError("Different point cloud adapters")

    def platform(data):
        return {k: v for k, v in data["host"].items() if k not in ("steelix_gpu", "ort_gpu")}

    required = {f"{rt}-{mode}" for rt in RUNTIMES for mode in ("timing", "allocations")}
    for data in models:
        if (
            any(data[k] != first[k] for k in ("revision", "binaries", "ort_build", "methodology"))
            or platform(data) != platform(first)
            or not required <= data["binaries"].keys()
            or data["revision"] is not None
            and not re.fullmatch("[a-f0-9]{40}", data["revision"])
            or not all(re.fullmatch("[a-f0-9]{64}", h) for h in data["binaries"].values())
            or ("windows_webgpu" in data) != method["windows_control"]
        ):
            raise ValueError("Mixed or unsupported point cloud builds, hosts or settings")
        outputs = check_inputs(data, manifest)
        checks = {(c["backend"], c["runtime"]): c for c in data["checks"]}
        if (
            len(checks) != len(data["checks"])
            or set(checks) != expected
            or any((t["backend"], t["runtime"]) not in expected for t in data["trials"])
        ):
            raise ValueError("Missing or repeated point cloud route")
        if method["windows_control"]:
            win = data["windows_webgpu"]
            dll = "webgpu_dawn.dll"
            stock = win["libraries"].get(dll, "")
            vk = data["host"]["libraries"].get(dll, "")
            if (
                win["api"] != "D3D12"
                or stock == vk
                or win["libraries"] != first["windows_webgpu"]["libraries"]
                or not all(re.fullmatch("[a-f0-9]{64}", s) for s in (stock, vk))
                or len(win["checks"]) != 1
                or any(
                    (x["backend"], x["runtime"], x["webgpu_api"]) != ("wgpu", "ort", "d3d12")
                    for x in win["trials"] + win["checks"]
                )
            ):
                raise ValueError("Different or missing Direct3D 12 control")
            checks["wgpu", "windows"] = win["checks"][0]
        if check_outputs(checks["cpu", "ort"], outputs) != "matched":
            raise ValueError("Missing or invalid ONNX Runtime CPU reference")
        groups = []
        for backend in BACKENDS:
            pair = {}
            for (device, route), check in checks.items():
                if device != backend:
                    continue
                trials = (data["windows_webgpu"] if route == "windows" else data)["trials"]
                status = check_outputs(check, outputs)
                item = measurements(data, route, check, trials, rows)
                item["status"] = status
                for out in check.get("outputs", [{}]):
                    nodes = check.get("provider_nodes", {})
                    rows.append(
                        dict(
                            model=data["model"],
                            runtime=check["runtime"],
                            backend=item["backend"],
                            measurement="check",
                            status=status,
                            webgpu_api=check.get("webgpu_api"),
                            cpu_nodes=nodes.get("CPUExecutionProvider"),
                            webgpu_nodes=nodes.get("WebGpuExecutionProvider"),
                            **out,
                        )
                    )
                pair[route] = item
            groups.append((report.DEVICES[backend], 1, pair))
        traced = any(c.get("cpu_ops") for c in checks.values())
        results.append((dict(data, traced=traced), groups))
    names = {
        pair["steelix"]["backend"]
        for _, groups in results
        for device, _, pair in groups
        if device == "GPU" and pair["steelix"]["status"] != "missing"
    }
    if len(names) > 1:
        raise ValueError("Steelix GPU backend changed across models")
    if names:
        for _, groups in results:
            for device, _, pair in groups:
                if device == "GPU" and pair["steelix"]["status"] == "missing":
                    pair["steelix"]["backend"] = next(iter(names))
    return results, rows


def backend_label(route, device, row):
    name = "Steelix" if route == "steelix" else "ONNX Runtime"
    api = "D3D12" if route == "windows" else "Vulkan"
    backend = row["backend"].replace("WebGPU", f"WebGPU/{api}") if device != "CPU" else "CPU"
    return f"{name} {backend}"


def audit(results):
    """Use the same loss, tie and missing-counter rules as the README audit."""
    scores = iter(performance_gate.matrix(results))
    for _, groups in results:
        for device, _, pair in performance_gate.comparisons(groups):
            name, _, _, metrics = next(scores)
            steelix = backend_label("steelix", device, pair["steelix"])
            ort = backend_label("windows" if device == "D3D12" else "ort", device, pair["ort"])
            case = f"{name} {steelix} vs {ort}"
            for runtime, row in pair.items():
                if row["status"] != "matched":
                    yield case, f"{report.RUNTIMES[runtime]} outputs", row["status"]
            for field, outcome in metrics.items():
                if outcome != "steelix":
                    zero = outcome == "tie" and pair["steelix"]["alloc"].get(field) == 0
                    yield case, field, "both zero" if zero else outcome


def plots(results, assets):
    labels = {m["model"]: (m["model"],) for m, _ in results}

    def draw(suffix, columns, title, caption):
        report.chart(results, columns, title, caption, assets / f"{STEM}-{suffix}.png", models=labels)

    draw(
        "speed",
        [
            ("samples_per_second", "Clouds/s ↑", ",.2f"),
            ("load_ms", "Load · ms ↓", ",.2f"),
            ("load_first_ms", "First · ms ↓", ",.2f"),
            ("median_ms", "Warm · ms ↓", ",.2f"),
        ],
        "One point cloud per call   ·   Higher rate and lower time are better",
        "First includes loading. Warm is the median after warm-up. Each column has its own scale. A dash means unavailable.",
    )
    draw(
        "latency",
        [
            ("mean_ms", "Mean", ",.2f"),
            ("median_ms", "Median", ",.2f"),
            ("p95_ms", "p95", ",.2f"),
            ("p99_ms", "p99", ",.2f"),
        ],
        "Time per cloud after warm-up   ·   Milliseconds ↓   Lower is better",
        "Each column shows the median across trials. p95 and p99 describe slower calls. A dash means unavailable.",
    )
    draw(
        "memory",
        [("ram", "RAM · MiB", ",.1f"), ("vram", "Sampled VRAM · MiB", ",.1f")],
        "Peak memory including startup ↓   Lower is better",
        "MiB = 1,048,576 bytes. A dash means unavailable or inapplicable.",
    )
    draw(
        "errors",
        [
            ("max_abs", "Largest absolute error", ".3g"),
            ("outside", "Outside tolerance", ",d"),
            ("tree_ids", "Changed tree IDs", ",d"),
            ("changed", "Top class changes", ",d"),
        ],
        "Output differences from ONNX Runtime CPU ↓   Lower is better",
        "Tree ID changes are included in outside tolerance. Top class includes prototype decisions. Dash = unavailable or inapplicable.",
    )
    draw(
        "allocations",
        [
            ("rust_allocations_per_call", "Allocations", ",.2f"),
            ("rust_reallocations_per_call", "Resizes", ",.2f"),
            ("rust_deallocations_per_call", "Frees", ",.2f"),
            ("rust_bytes_allocated_per_call", "Bytes allocated", ",.2f"),
        ],
        "Rust heap activity per cloud ↓   Lower is better",
        "Only the Rust wrapper is counted for ONNX Runtime. Native code and driver allocations are excluded.",
    )
    if any(
        "asan_requests_per_call" in row["alloc"]
        for _, groups in results
        for _, _, pair in groups
        for row in pair.values()
    ):
        draw(
            "heap",
            [
                ("asan_requests_per_call", "Requests", ",.2f"),
                ("asan_frees_per_call", "Frees", ",.2f"),
                ("asan_requested_bytes_per_call", "Bytes requested", ",.2f"),
            ],
            "Windows heap activity per cloud ↓   Lower is better",
            "AddressSanitizer counts Rust and native requests. These overlap with the Rust allocation counts.",
        )


def notes(results):
    exceptions = {}
    for model, groups in results:
        for device, _, pair in groups:
            for route, row in pair.items():
                if row["status"] != "matched" or "samples_per_second" not in row:
                    issue = "output differences" if row["status"] == "different" else "unavailable"
                    key = (backend_label(route, device, row), issue)
                    exceptions.setdefault(key, []).append(model["model"])
            if not all("samples_per_second" in row for row in pair.values()):
                continue
            status = performance_gate.outcome(
                pair["steelix"]["samples_per_second"], report.latency_plot.best_ort_rate(pair), higher=True
            )
            if status != "steelix":
                key = (device, "rate tied" if status == "tie" else "ONNX Runtime faster")
                exceptions.setdefault(key, []).append(model["model"])
    grouped = {}
    for (backend, issue), names in exceptions.items():
        grouped.setdefault((issue, tuple(names)), []).append(backend)
    lines = [
        f"**{' and '.join(backends)} {issue}** on {', '.join(names)}."
        for (issue, names), backends in grouped.items()
    ]
    costs = {
        "ram": "system RAM",
        "vram": "graphics memory",
        "asan_requested_bytes_per_call": "heap bytes per call",
    }
    higher = {metric for _, metric, winner in audit(results) if winner == "ort"}
    tradeoffs = [label for key, label in costs.items() if key in higher]
    if tradeoffs:
        detail = " and ".join([", ".join(tradeoffs[:-1]), tradeoffs[-1]]) if len(tradeoffs) > 1 else tradeoffs[0]
        lines.append(f"Steelix used more {detail} in some [memory comparisons](#memory-and-allocations).")
    return "\n\n".join(lines)


def summary(results):
    first = results[0][0]
    method = first["methodology"]
    build = (first["revision"] or first["binaries"]["steelix-timing"])[:12]
    version = first["ort_build"].split("git-branch=")[-1].split(",")[0]
    heap = (
        "![Windows heap counts per call](assets/hub-profiles-heap.png)"
        if any("asan_requests_per_call" in row["alloc"]
               for _, groups in results for _, _, pair in groups for row in pair.values())
        else "Windows heap counts were unavailable."
    )
    tails = " With fewer than 20 calls, both show the slowest call in each trial." if method["runs"] < 20 else ""
    return f"""## Startup and warm performance

[Raw profiles](hub-profiles.json) · [Measurements](hub-profiles.csv) · [Losses, ties and missing values](hub-profiles-audit.csv)

The first result includes loading. Warm time is the median after warm-up. The plots below include all available startup and memory measurements.

![Throughput, load, first and warm result](assets/hub-profiles-speed.png)

The p95 and p99 columns show when 95% and 99% of calls finished.{tails}

![Mean, median, p95 and p99 time after warm-up](assets/hub-profiles-latency.png)

<details>
<summary>Output checks and measurement settings</summary>

![Output differences from ONNX Runtime CPU](assets/hub-profiles-errors.png)

Steelix `{build}` and ONNX Runtime {version} took turns going first in {method["repeats"]} trials of {method["runs"]} calls after {method["warmup"]} warm-ups. Each bar shows the median across trials. Graphics profiles include CPU work. When both WebGPU paths are available, the faster ONNX Runtime median sets the throughput target.

Each 3D scan is one input. Splitting its points would change the result. The species sample also appeared in training. The checks measure agreement with ONNX Runtime CPU on the same input. They do not measure prediction quality.

</details>

## Memory and allocations

Separate passes recorded peak memory and allocation counts over {method["samples"]} calls each. A runtime can request the same memory many times. Rust and Windows heap counts overlap. ONNX Runtime pool requests in the CSV can reuse storage.

![Peak system and graphics memory](assets/hub-profiles-memory.png)

![Rust allocations per call](assets/hub-profiles-allocations.png)

{heap}"""


def render(results, rows, directory):
    assets = directory / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    plots(results, assets)
    with (directory / f"{STEM}.csv").open("w", newline="", encoding="utf-8") as out:
        write_csv(out, rows)
    with (directory / f"{STEM}-audit.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["comparison", "metric", "outcome"])
        writer.writerows(audit(results))
    return summary(results)
