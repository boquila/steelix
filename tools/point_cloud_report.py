"""Render BoquilaHub performance profiles from recorded measurements."""

import csv
import hashlib
import json
import math
import re
from collections import Counter

import performance_gate
import performance_report as report
import webgpu_trace
from benchmark_io import write_csv
from study import BACKENDS, MANIFEST, PROFILE_MODELS, ROOT, RUNTIMES, THREADS, hardware_name

STEM = "hub-profiles"
DOCS = ROOT / "docs"
DATA = DOCS / f"{STEM}.json"


def check_inputs(data, graph):
    name = data["model"]
    sample = MANIFEST["samples"][graph["sample"]]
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


def measurements(data, route, check, trials, rows, *, partial=False):
    """Keep failed device runs visible and avoid reducing partial timing sets."""
    host, method = data["host"], data["methodology"]
    backend, runtime = check["backend"], check["runtime"]
    key = data["model"], backend, runtime
    api = ("d3d12" if route == "windows" else "vulkan") if (runtime, backend) == ("ort", "wgpu") else None
    device = "CPU" if backend == "cpu" else host.get(runtime + "_gpu", "")
    runs = [t for t in trials if (t["backend"], t["runtime"]) == (backend, runtime)]
    if "error" in check and runs:
        raise ValueError(f"Unexpected measurements after a failed check for {key}")
    if backend == "wgpu" and runtime == "ort" and not webgpu_trace.unavailable(check):
        webgpu_trace.validate(check, key)
    for t in [check, *runs]:
        if t["batch"] != 1 or t.get("model", key[0]) != key[0]:
            raise ValueError(f"Unexpected model or batch for {key}")
        if "error" not in t and t["device"] != device:
            raise ValueError(f"Device changed for {key}")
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
    seen = Counter((t["mode"], t["trial"]) for t in runs)
    if "error" not in check and (not seen <= Counter(scheduled) or not partial and len(runs) != len(scheduled)):
        raise ValueError(f"Incomplete or duplicate trials for {key}")
    label = report.backend_name(runtime, backend, device.removesuffix(" + CPU"))
    if webgpu_trace.unavailable(check) or any(
        webgpu_trace.unavailable(t, check) for t in runs if "error" not in t
    ):
        return dict(backend=label, alloc={}, status="missing")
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
        if "revision" in trial:
            row.update(revision=trial["revision"], created_utc=trial["created_utc"])
        if row["calls"] != method["runs" if mode == "timing" else "samples"]:
            raise ValueError(f"Unexpected call count for {key}")
        if "asan_requests_per_call" in row:
            heap = trial["allocation_counters"]["heap"]
            binaries = (data.get("ort_webgpu_control", data) if api else data)["binaries"]
            if (heap["runtime_sha256"] != binaries["msvc-asan"] or binaries[runtime + "-heap"]
                    in {binaries[runtime + "-allocations"], binaries[runtime + "-timing"]}):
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
    result.update(
        outside=sum(o["outside_tolerance"] for o in check["outputs"]),
        changed=sum(o.get("changed_labels", 0) for o in check["outputs"])
        if any("changed_labels" in o for o in check["outputs"])
        else None,
        tree_ids=next((o["outside_tolerance"] for o in check["outputs"] if o["name"] == "tree_id"), None),
        max_abs=max(o["max_abs"] for o in check["outputs"]),
    )
    return result


def collect(raw, models=PROFILE_MODELS):
    records = raw["models"]
    if (
        raw["schema"] != "steelix-point-clouds-v1"
        or not records
        or sorted(m["model"] for m in records) != sorted(models)
    ):
        raise ValueError("Expected one result per standalone point cloud model")
    first = records[0]
    reused = any("ort_webgpu_control" in model for model in records)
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
        for m in records
        if m["host"].get("steelix_gpu")
    }
    devices.update(m["host"]["ort_gpu"] for m in records if m["host"].get("ort_gpu"))
    if len(devices) > 1:
        raise ValueError("Different point cloud adapters")

    def platform(data):
        return {k: v for k, v in data["host"].items() if k not in ("steelix_gpu", "ort_gpu")}

    required = {f"{rt}-{mode}" for rt in RUNTIMES for mode in ("timing", "allocations")}
    for data in sorted(records, key=lambda row: row["model"]):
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
        outputs = check_inputs(data, models[data["model"]])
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
                start = len(rows)
                item = measurements(data, route, check, trials, rows)
                status = item.setdefault("status", check_outputs(check, outputs))
                for out in check["outputs"] if status != "missing" else [{}]:
                    rows.append(
                        dict(
                            model=data["model"],
                            runtime=check["runtime"],
                            backend=item["backend"],
                            measurement="check",
                            status=status,
                            webgpu_api=check.get("webgpu_api"),
                            webgpu_nodes=check.get("provider_nodes", {}).get("WebGpuExecutionProvider")
                            if status != "missing" else None,
                            **out,
                        )
                    )
                if reused:
                    source = data.get("ort_webgpu_control", data) if check.get("webgpu_api") else data
                    for row in rows[start:]:
                        if row["measurement"] == "check" and "revision" in check:
                            source = check
                        row.setdefault("revision", source["revision"])
                        row.setdefault("created_utc", source["created_utc"])
                pair[route] = item
            groups.append((report.DEVICES[backend], 1, pair))
        results.append((data, groups))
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
    for model, groups in results:
        for device, _, pair in performance_gate.comparisons(groups):
            steelix = backend_label("steelix", device, pair["steelix"])
            ort = backend_label("windows" if device == "D3D12" else "ort", device, pair["ort"])
            case = f"{model['model']} {steelix} vs {ort}"
            for runtime, row in pair.items():
                if row["status"] != "matched":
                    yield case, f"{report.RUNTIMES[runtime]} outputs", row["status"]
            yield from performance_gate.exceptions(case, device, pair)


def published_clouds(results):
    """Match the 18 CPU and Vulkan records verified against the CUDA trials."""
    models = [model for model, _ in results]
    if len(models) != len(PROFILE_MODELS):
        return False
    encoded = json.dumps(models, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest() == "9f784e110cfa57f4d9136364fc092ad7381b516eddf4bb1ae754e9ddb2cae4b6"


def plots(results, assets):
    if published_clouds(results):
        import cuda_plots

        results = cuda_plots.augment(results, "clouds")
    labels = {m["model"]: (m["model"],) for m, _ in results}

    def draw(suffix, columns, title, caption):
        report.chart(results, columns, title, caption, assets / f"{STEM}-{suffix}.png", models=labels)

    draw(
        "speed",
        [
            ("samples_per_second", "Inputs/s ↑", ",.2f"),
            ("load_ms", "Load · ms ↓", ",.2f"),
            ("load_first_ms", "First · ms ↓", ",.2f"),
            ("median_ms", "Warm · ms ↓", ",.2f"),
        ],
        "One input per call   ·   Higher rate and lower time are better",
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
        "Time per input after warm-up   ·   Milliseconds ↓   Lower is better",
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
        "Rust heap activity per input ↓   Lower is better",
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
            "Windows heap activity per input ↓   Lower is better",
            "AddressSanitizer counts Rust and native requests. These overlap with the Rust allocation counts.",
        )


def notes(results):
    exceptions = {}
    for model, groups in results:
        for device, _, pair in groups:
            for route, row in pair.items():
                if row["status"] != "matched" or "samples_per_second" not in row:
                    issue = "unavailable in GPU-only runs" if device == "GPU" else "unavailable"
                    if row["status"] == "different":
                        issue = "output differences"
                    key = (backend_label(route, device, row), issue)
                    exceptions.setdefault(key, []).append(model["model"])
            rates = {r: v["samples_per_second"] for r, v in pair.items()
                     if r != "steelix" and "samples_per_second" in v}
            if not rates or "samples_per_second" not in pair["steelix"]:
                continue
            route = max(rates, key=rates.get)
            best = pair[route]
            status = performance_gate.outcome(
                pair["steelix"]["samples_per_second"], best["samples_per_second"], higher=True
            )
            if status != "steelix":
                key = (backend_label(route, device, best), "tied" if status == "tie" else "faster")
                exceptions.setdefault(key, []).append(model["model"])
    grouped = {}
    for (backend, issue), names in exceptions.items():
        grouped.setdefault((issue, tuple(names)), []).append(backend)
    lines = [
        f"**{' and '.join(backends)} {issue}** "
        + (f"on {len(names)} models." if issue.startswith("unavailable") and len(names) == len(results)
           else f"on {', '.join(names)}.")
        for (issue, names), backends in grouped.items()
    ]
    costs = {
        "ram": "system RAM",
        "vram": "graphics memory",
        "asan_requested_bytes_per_call": "heap bytes per call",
    }
    losses = {}
    for model, groups in results:
        for device, _, pair in performance_gate.comparisons(groups):
            route = "windows" if device == "D3D12" else "ort"
            for metric, label in costs.items():
                a, b = (r.get(metric, r["alloc"].get(metric)) for r in pair.values())
                if performance_gate.outcome(a, b) == "ort":
                    key = label, backend_label(route, device, pair["ort"])
                    losses.setdefault(key, []).append(model["model"])
    for (metric, backend), names in losses.items():
        lines.append(f"Steelix used more {metric} than {backend} on {', '.join(names)}.")
    return "\n".join(f"- {line}" for line in lines)


def summary(results):
    first = results[0][0]
    method = first["methodology"]
    build = (first["revision"] or first["binaries"]["steelix-timing"])[:12]
    reused = [m["ort_webgpu_control"] for m, _ in results if "ort_webgpu_control" in m]
    origin = ""
    if reused:
        sources = sorted({f'{c["created_utc"][:10]} (`{(c["revision"] or c["binaries"]["ort-timing"])[:12]}`)'
                          for c in reused})
        origin = (f"\n\nONNX Runtime WebGPU checks or measurements for {len(reused)} of {len(results)} models "
                  f"come from earlier runs on {', '.join(sources)}.")
    heap = (
        "![Windows heap counts](assets/hub-profiles-heap.png)"
        if any("asan_requests_per_call" in row["alloc"]
               for _, groups in results for _, _, pair in groups for row in pair.values())
        else "Windows heap counts unavailable."
    )
    tails = (
        "p95 and p99 both measure each trial’s slowest call."
        if method["runs"] < 20
        else "p95 and p99 show when 95% and 99% of calls finished."
    )
    cuda = ""
    if published_clouds(results):
        import cuda_plots

        pairs = [cuda_plots.get("clouds", model["model"], 1) for model, _ in results]
        steelix = sum(p["cuda"]["outputs_valid"] is False for p in pairs)
        ort = sum(p["ort_cuda"]["outputs_valid"] is False for p in pairs)
        cpu = sum(bool(p["ort_cuda"].get("cpu_nodes")) for p in pairs)
        cuda = (
            f"\n\n**Point cloud output differences** · Steelix CUDA {steelix}/{len(pairs)} "
            f"· ONNX Runtime CUDA {ort}/{len(pairs)}. ONNX Runtime CUDA used CPU operations "
            f"on {cpu} models. [Separate CUDA measurements](cuda-measurements.csv.gz)."
        )
    return f"""## Point clouds · startup and latency{cuda}

![Throughput, load, first and warm times](assets/hub-profiles-speed.png){origin}

<details>
<summary>Earlier comparison · both runtimes used GPU and CPU</summary>

[Steelix `86f8975` and ONNX Runtime](https://github.com/boquila/steelix/blob/d2ca60ba5d9a9ca6df548e213b376f69458c44be/docs/hub.md) · WebGPU outputs differed on three models. Steelix used more RAM on three.

![Earlier paired timings](https://raw.githubusercontent.com/boquila/steelix/d2ca60ba5d9a9ca6df548e213b376f69458c44be/docs/assets/hub-profiles-speed.png)

</details>

{tails}

![Warm latency](assets/hub-profiles-latency.png)

## Point clouds · memory and allocations

Separate {method["samples"]}-call passes. Rust and Windows heap counts overlap. Pool requests can reuse storage.

![Peak RAM and graphics memory](assets/hub-profiles-memory.png)

![Rust allocations](assets/hub-profiles-allocations.png)

{heap}

<details>
<summary>Output checks and profiles</summary>

![Differences from ONNX Runtime CPU](assets/hub-profiles-errors.png)

CPU, Steelix WGPU and ONNX Runtime WebGPU · [Trials](hub-profiles.json) · [Measurements](hub-profiles.csv) · [Losses, ties and gaps](hub-profiles-audit.csv)

Steelix CPU and WGPU `{build}` · {method["repeats"]} trials × {method["runs"]} calls after {method["warmup"]} warm-ups{"" if reused else ", rotating order"}.

</details>"""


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
