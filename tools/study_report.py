"""Publish measured ONNX coverage and latency. Rendering needs only the JSON file."""

import argparse
import json
import statistics
from pathlib import Path

import batch_scaling
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from performance_report import backend_name
from study import (
    BACKENDS,
    BATCHES,
    CACHE,
    MODELS,
    PHOTO_MODELS,
    PROTOCOL,
    REPEATS,
    RUNTIMES,
    THREADS,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DATA = DOCS / "hub-results.json"


def validate_coverage(records, urls):
    expected = {Path(u).stem for u in urls}
    if set(records) != expected or not expected:
        raise ValueError(
            f"Study coverage mismatch: missing {expected - set(records)}, extra {set(records) - expected}"
        )

    first = next(iter(records.values()))
    host = first["host"]
    if (
        host["threads"] != THREADS
        or not host["reference"]
        or not host["cpu"]
        or not first["ort_build"]
    ):
        raise ValueError("Missing benchmark host or runtime details")
    devices = {}
    for name in expected:
        item = records[name]
        if name in MODELS and (
            item.get("sha256") != MODELS[name]["sha256"]
            or item.get("shape") != MODELS[name]["shape"]
        ):
            raise ValueError(f"{name} differs from study.json")
        if (
            item.get("protocol") != PROTOCOL
            or item.get("host") != host
            or item.get("ort_build") != first["ort_build"]
        ):
            raise ValueError(
                "Study measurements use different hosts, builds or protocols"
            )
        for batch in BATCHES:
            for backend in BACKENDS:
                for runtime in RUNTIMES:
                    label = f"{runtime}-{backend}-{batch}"
                    row = item.get(label)
                    if not row:
                        raise ValueError(f"Missing {name} {label}")
                    if "error" in row:
                        if runtime == "steelix":
                            raise ValueError(f"{name} failed on {backend}")
                        continue
                    device = row["device"]
                    if (
                        not device
                        or devices.setdefault((runtime, backend), device) != device
                    ):
                        raise ValueError(f"Device changed for {name} {label}")
                    trials = row["trials"]
                    sequential = row.get("execution_batch") == 1 and batch != 1
                    if (
                        row.get("warmup") != 2
                        or len(trials) != REPEATS
                        or row.get("execution_batch") not in (1, batch)
                        or row.get("cpu_fallback_allowed")
                        and (runtime, backend) != ("ort", "wgpu")
                        or runtime == "ort"
                        and batch > 1
                        and (
                            sequential
                            != (not item["native"] or bool(row.get("native_error")))
                        )
                        or any(
                            len(t["latency_ns"]) != 5
                            or any(
                                type(v) is not int or v <= 0 for v in t["latency_ns"]
                            )
                            or type(t["elapsed_ns"]) is not int
                            or t["elapsed_ns"] < sum(t["latency_ns"])
                            or not 0 < t["load_ns"] <= t["load_first_ns"]
                            for t in trials
                        )
                    ):
                        raise ValueError(
                            f"Incomplete or inconsistent trials for {name} {label}"
                        )

    adapter = devices.get(("steelix", "wgpu"), "")
    baseline = devices.get(("ort", "wgpu"))
    if (
        baseline
        and adapter != baseline
        and not (adapter.startswith(baseline + " (") and adapter.endswith(")"))
    ):
        raise ValueError("Steelix and ONNX Runtime used different adapters")


def collect():
    records = {}
    binaries = {}
    for batch in BATCHES:
        for backend in BACKENDS:
            for runtime in RUNTIMES:
                label = f"{runtime}-{backend}-{batch}"
                for path in sorted((CACHE / label).glob("*.json")):
                    if path.stem in ("outputs", "input-shape"):
                        continue
                    data = json.loads(path.read_bytes())
                    name = data["model"]
                    if (
                        data.get("protocol") != PROTOCOL
                        or data["sha256"] != MODELS[name]["sha256"]
                    ):
                        raise ValueError(
                            f"{name} requires a new standalone ONNX measurement"
                        )
                    if (
                        data["runtime"] != runtime
                        or data["backend"] != backend
                        or data["warmup"] != 2
                        or data["runs"] != 5
                        or data.get("repeats") != REPEATS
                    ):
                        raise ValueError(f"{name} must use the standard study workload")
                    if "error" not in data and not data.get("outputs"):
                        raise ValueError(
                            f"{name} has no reference comparison on {backend}"
                        )
                    item = records.setdefault(
                        name,
                        {
                            k: data[k]
                            for k in (
                                "sha256",
                                "shape",
                                "ops",
                                "native",
                                "host",
                                "protocol",
                            )
                        },
                    )
                    if not (
                        data["sha256"] == item["sha256"]
                        and data["host"] == item["host"]
                        and data["native"] == item["native"]
                        and path.stem == name
                        and data["shape"] == [batch, *item["shape"][1:]]
                    ):
                        raise ValueError(
                            f"{name} has inconsistent model versions or input shapes"
                        )
                    if (
                        runtime == "ort"
                        and "error" not in data
                        and item.setdefault("ort_build", data["ort_build"])
                        != data["ort_build"]
                    ):
                        raise ValueError(f"ONNX Runtime build changed on {name}")
                    binary = data["binary_sha256"]
                    if binaries.setdefault(runtime, binary) != binary:
                        raise ValueError(f"{runtime} executable changed between trials")
                    item.setdefault("binaries", {})[runtime] = binary
                    hashes = item.setdefault("input_sha256", {})
                    if (
                        hashes.setdefault(str(batch), data["input_sha256"])
                        != data["input_sha256"]
                    ):
                        raise ValueError(f"{name} has inconsistent inputs")
                    item[label] = {
                        k: data[k]
                        for k in (
                            "device",
                            "cpu_fallback_allowed",
                            "warmup",
                            "trials",
                            "execution_batch",
                            "native_error",
                            "outputs",
                        )
                        if k in data
                    }
                    if "error" in data:
                        if runtime == "steelix":
                            raise ValueError(f"{name} failed on {backend}")
                        item[label]["error"] = (
                            "CPU fallback required"
                            if "fallback to CPU" in data["error"]
                            else "runtime error"
                        )
    for model in sorted(PHOTO_MODELS):
        item = records[model]
        photos = item["photo_checks"] = {}
        hashes = set()
        for runtime in RUNTIMES:
            photos[runtime] = {}
            for backend in BACKENDS:
                path = CACHE / f"{runtime}-{backend}-4-photos" / f"{model}.json"
                photo = json.loads(path.read_bytes())
                if (
                    photo.get("protocol") != PROTOCOL
                    or photo["sha256"] != item["sha256"]
                    or photo["host"] != item["host"]
                    or photo["device"] != item[f"{runtime}-{backend}-1"]["device"]
                    or photo["model"] != model
                    or photo["shape"] != [4, *item["shape"][1:]]
                    or photo["backend"] != backend
                    or photo["runtime"] != runtime
                    or photo["binary_sha256"] != binaries[runtime]
                    or runtime == "ort"
                    and photo.get("ort_build") != item["ort_build"]
                    or "error" in photo
                ):
                    raise ValueError(
                        f"Inconsistent photo check for {model} {runtime} {backend}"
                    )
                hashes.add(photo["input_sha256"])
                photos[runtime][backend] = {
                    k: photo[k]
                    for k in (
                        "input_sha256",
                        "outputs",
                        "execution_batch",
                        "cpu_fallback_allowed",
                    )
                }
        if len(hashes) != 1:
            raise ValueError(f"Photo inputs differ for {model}")
    validate_coverage(records, [f"{name}.onnx" for name in MODELS])
    return records


def latency(row):
    if not row or "error" in row:
        return None
    return statistics.median(trial_times(row)) / 1e6


def trial_times(row):
    return [statistics.median(t["latency_ns"]) for t in row["trials"]]


def clear_lead(a, b):
    """Report a practical margin only when every matched trial agrees."""
    if not a or not b or "error" in a or "error" in b:
        return False
    x, y = trial_times(a), trial_times(b)
    return (
        len(x) == len(y) == REPEATS
        and 11 * statistics.median(x) <= 10 * statistics.median(y)
        and all(left < right for left, right in zip(x, y, strict=True))
    )


def matches(item, runtime="steelix"):
    signature = None
    for backend in BACKENDS:
        for b in BATCHES:
            run = item.get(f"{runtime}-{backend}-{b}", {})
            outputs = run.get("outputs")
            if (
                "error" in run
                or not outputs
                or any(
                    o.get("outside") != 0
                    or o.get("threshold_crossings", 0) != 0
                    or not o.get("name")
                    or o.get("shape", [])[:1] != [b]
                    for o in outputs
                )
            ):
                return False
            current = [(o["name"], o["shape"][1:]) for o in outputs]
            if signature is not None and current != signature:
                return False
            signature = current
    return True


def low_score_only(name, item, runtime="steelix"):
    """Require independent photo and graph-optimization checks for flagged detectors."""
    if name not in PHOTO_MODELS:
        return False

    def close(stats, photos):
        return (
            0 <= stats.get("max_score_error", 1) <= 1e-4
            and 0 <= stats.get("highest_affected_score", 1) < 0.001
            and stats.get("rows_outside_above_0.001") == 0
            and stats.get("threshold_crossings") == 0
            and stats.get("rows_above_0.001", -1) >= int(photos)
        )

    hashes = set()
    for device in BACKENDS:
        photo = item.get("photo_checks", {}).get(runtime, {}).get(device, {})
        digest = photo.get("input_sha256", "")
        if len(digest) != 64:
            return False
        hashes.add(digest)
        for b in (*BATCHES, 4):
            run = photo if b == 4 else item.get(f"{runtime}-{device}-{b}", {})
            outputs = run.get("outputs", [])
            if "error" in run or len(outputs) != 1:
                return False
            out = outputs[0]
            if (
                out.get("name") != "output0"
                or out.get("shape") != [b, 300, 6]
                or not close(out, b == 4)
                or out.get("outside", -1) < 0
                or not (
                    0
                    <= out.get("outside_rows", -1)
                    <= out["outside"]
                    <= 6 * out["outside_rows"]
                )
            ):
                return False
            if b == 4 and device == "cpu":
                control = out.get("ort_cpu_control", {})
                if (
                    control.get("graph_optimizations") != "disabled"
                    or not control.get("version")
                    or control.get("outside_rows", 0) <= 0
                    or not close(control, True)
                ):
                    return False
    return len(hashes) == 1


def output_status(name, row, runtime="steelix"):
    if name in PHOTO_MODELS:
        if not low_score_only(name, row, runtime):
            return "failed"
        photos = row["photo_checks"][runtime]
        if not matches(row, runtime) or any(
            photos[d]["outputs"][0]["outside"] for d in BACKENDS
        ):
            return "low scores only"
    return "matched" if matches(row, runtime) else "failed"


def win_count(records, backend, batch):
    wins = compared = 0
    for name, row in records.items():
        a, b = (row.get(f"{rt}-{backend}-{batch}") for rt in RUNTIMES)
        if latency(a) is None or latency(b) is None:
            continue
        compared += 1
        if clear_lead(a, b) and all(
            output_status(name, row, rt) != "failed" for rt in RUNTIMES
        ):
            wins += 1
    return wins, compared


def hub_api(records):
    (api,) = {
        backend_name("steelix", "wgpu", row[f"steelix-wgpu-{batch}"]["device"])
        for row in records.values()
        for batch in BATCHES
    }
    return api


def chart(records, batch, path):
    ink = "#182734"
    muted = "#506478"
    fig, ax = plt.subplots(figsize=(13, 2.1 + 0.53 * len(records)), dpi=140)
    ax.set_xlim(0, 100)
    ax.set_ylim(len(records) + 0.9, -4.5)
    ax.axis("off")

    def label(x, y, t, size=9, color=ink, weight="normal", align="center"):
        ax.text(
            x, y, t, fontsize=size, ha=align, va="center", color=color, weight=weight
        )

    label(
        0,
        -3.95,
        f"ONNX case study   ·   Batch {batch}   ·   Milliseconds per batch   ↓",
        17,
        weight="bold",
        align="left",
    )
    label(
        0,
        -2.8,
        "Shorter is faster   ·   Each pair is scaled to its slower runtime   ·   Dash = unavailable",
        10,
        muted,
        align="left",
    )
    colors = ("#33DA72", "#5754A5")
    for x, name, color in zip(
        (68, 80), ("Steelix", "ONNX Runtime"), colors, strict=True
    ):
        ax.add_patch(Rectangle((x, -3.02), 2, 0.42, color=color, lw=0))
        label(x + 2.7, -2.8, name, 9, weight="bold", align="left")
    label(0, -1.00, "Model", 10, weight="bold", align="left")
    for backend, x, title in (("cpu", 45, "CPU"), ("wgpu", 81, "WGPU vs WebGPU")):
        wins, compared = win_count(records, backend, batch)
        label(
            x,
            -1.9,
            f"{title}   ·   Clear leads {wins}/{compared}",
            10,
            weight="bold",
        )
    for x, head in [
        (27, "CPU time"),
        (56, "Speedup"),
        (63, f"{hub_api(records)} vs ORT WebGPU"),
        (92, "Speedup"),
    ]:
        label(x, -0.95, head, 8.5, muted, weight="bold", align="left")
    for i, (name, record) in enumerate(
        sorted(records.items(), key=lambda x: x[0].lower())
    ):
        y = i + 0.2
        if i % 2 == 0:
            ax.add_patch(Rectangle((0, y - 0.48), 100, 0.96, color="#f1f5f8", lw=0))
        title = MODELS.get(name, {}).get("label", name)
        if not matches(record):
            title += " *"
        if not matches(record, "ort"):
            title += " °"
        label(0.4, y, title, 9, align="left")
        for backend, x in zip(BACKENDS, (27, 63), strict=True):
            s, o = (
                latency(record.get(f"{runtime}-{backend}-{batch}"))
                for runtime in RUNTIMES
            )
            hybrid = record.get(f"ort-{backend}-{batch}", {}).get(
                "cpu_fallback_allowed", False
            )
            for value, dy, color in zip((s, o), (-0.19, 0.19), colors, strict=True):
                key = f"{'ort' if dy > 0 else 'steelix'}-{backend}-{batch}"
                suffix = " ‡" if dy > 0 and hybrid else ""
                if record[key].get("execution_batch", batch) != batch:
                    suffix += " †"
                if o is None:
                    label(
                        x,
                        y + dy,
                        "—" if value is None else f"{value:,.2f} ms{suffix}",
                        8,
                        muted,
                        align="left",
                    )
                    continue
                width = 19 * value / max(s, o)
                ax.add_patch(Rectangle((x, y + dy - 0.14), width, 0.28, fc=color, lw=0))
                label(
                    x + width + 0.6, y + dy, f"{value:,.2f}{suffix}", 8.3, align="left"
                )
            factor = "—" if o is None else f"{o / s:.2f}×"
            if (
                o
                and s < o
                and not clear_lead(
                    record[f"steelix-{backend}-{batch}"],
                    record[f"ort-{backend}-{batch}"],
                )
            ):
                factor += " ~"
            label(x + 32, y, factor, weight="bold")
    caption = "Raw mismatch or missing result on * Steelix or ° ORT.    ‡ WebGPU + CPU.    ~ Small or variable lead."
    if batch > 1:
        caption += "    † Two single calls using one loaded session."
    label(0, len(records) + 0.45, caption, 8.5, muted, align="left")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def render(records, directory):
    assets = directory / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for batch in BATCHES:
        chart(records, batch, assets / f"hub-batch-{batch}.png")
    batch_scaling.chart(
        batch_scaling.hub_scaling(records),
        2,
        hub_api(records),
        assets / "hub-batching.png",
    )
    first = next(iter(records.values()))
    host = first["host"]
    version = first["ort_build"].split("git-branch=")[-1].split(",")[0]
    adapter = first["steelix-wgpu-1"]["device"]
    passed = sum(matches(row) for row in records.values())
    total = len(records)
    native = sum(
        row["steelix-cpu-2"]["execution_batch"]
        == row["steelix-wgpu-2"]["execution_batch"]
        == 2
        for row in records.values()
    )
    different = [name for name, row in records.items() if not matches(row)]

    def titles(names):
        return ", ".join(MODELS.get(n, {}).get("label", n) for n in names)

    photo_failures = sorted(
        n
        for n in PHOTO_MODELS.intersection(records)
        if any(not low_score_only(n, records[n], rt) for rt in RUNTIMES)
    )
    ort_different = sorted(n for n, r in records.items() if not matches(r, "ort"))
    caveat = ""
    if different:
        caveat = f"**Steelix raw outputs outside tolerance** · {titles(different)}."
    if ort_different:
        if set(ort_different) == set(different) and not photo_failures:
            caveat += " ONNX Runtime also differed on those models."
        else:
            caveat += (
                f" **ORT raw mismatch or missing outputs** · {titles(ort_different)}."
            )
    if photo_failures:
        caveat += f" **Photo or low-score checks failed** · {titles(photo_failures)}."
    elif set(different) == PHOTO_MODELS:
        caveat += " Only boxes below 0.001 differed on these detectors. Both runtimes on both backends matched all detections scoring at least 0.001 on four photos. Changing ONNX Runtime CPU graph optimizations also moved low-scoring boxes."
    rejected = sorted(
        {
            n
            for n, item in records.items()
            for device in BACKENDS
            if item.get(f"ort-{device}-2", {}).get("native_error")
        }
    )
    fallback = (
        "ONNX Runtime rejected a joint batch on " + ", ".join(rejected) + ". "
        if rejected
        else ""
    )
    summary = f"""# Case study · Switching ONNX runtimes

**{total}/{total} ONNX models ran on Steelix CPU and {hub_api(records)}. {passed}/{total} matched all raw outputs within tolerance at both batch sizes.**

Each pair uses the same ONNX file and inputs. Shorter bars mean less time waiting for results. A speedup above 1× favors Steelix. A ~ marks a small or inconsistent lead.

[Model source](https://boquila.org/hub) · [Study inputs](../tools/study.json) · [Raw timings and errors](hub-results.json) · [YOLO26n-seg, DINOv3 and Perch v2 benchmarks](performance-comparison.md)

![Median latency and speedup for one sample on Steelix and ONNX Runtime](assets/hub-batch-1.png)

{caveat}

## Two samples

**Steelix processes both samples together on {native}/{total} models.** {fallback}A † marks two calls to the same session.

![Throughput gain from batching on models with a variable batch size](assets/hub-batching.png)

![Median latency and speedup for two samples on Steelix and ONNX Runtime](assets/hub-batch-2.png)

<details>
<summary>How to read the results</summary>

| Measure | Method |
| --- | --- |
| Throughput gain | Inputs per second at batch 2 divided by the same runtime’s rate at batch 1. Rates use the median across trials. Only variable-batch exports appear. |
| Speedup | ONNX Runtime (ORT) median time divided by Steelix median time. Above 1× favors Steelix. |
| Timing | Five pairs of fresh processes, alternating runtime order. Each uses two warm-ups and five timed batches. Bars show the median of trial medians. Comparisons use unrounded times. |
| Clear leads | Steelix is at least 1.10× faster, wins all five pairs and both runtimes pass output checks, allowing verified low-score changes. A ~ marks a smaller or inconsistent lead. |
| Hardware | {host["cpu"]} · {host["threads"]} threads · {host["platform"]} · {adapter} |
| Devices | Steelix {hub_api(records)} and ORT {version} WebGPU with CPU fallback disabled first. ‡ marks a retry with WebGPU + CPU. A dash means no comparable timing. |
| Inputs | FP32, seeded random values. HerdNet uses 512 × 512 pixels. AudioBirds uses 469 time steps. |
| Reference | Each sample separately in Python ONNX Runtime {host["reference"]} CPU. Check names, shapes and every float against `0.0001 + 0.0001 × abs(reference)`. Integer labels and boolean masks must match exactly. |
| Batches | Fixed batch-1 exports use two ORT calls. If a dynamic batch fails, the JSON retains the failure under `native_error` and reports the separate calls. |
| Scope | Preloaded input through host-readable outputs. Excludes model load and preprocessing. |

</details>

## Reproduce

Install the [benchmark dependencies](performance-comparison.md#reproduce). Stage the [pinned graphs](../tools/study.json) once. The sweep tests both backends and batch sizes, then checks the two detectors on photos.

```sh
python tools/study.py
cargo build --release --locked --bins --manifest-path tools/benchmark/Cargo.toml --target-dir target/benchmark
python tools/benchmark_models.py study
```

| Task | Command or option |
| --- | --- |
| Compare your own graphs | `python tools/benchmark_models.py pair cpu --models DIRECTORY --batch 1` |
| One model | Add `--only dinov3-vits16` |
| Detector photos | Included in the study. Add `--photos DIRECTORY` to `pair cpu` or `pair wgpu` to check your own photos. |
| Publish | `python tools/study_report.py` |
| Redraw saved results | `python tools/study_report.py --render` |

Execution failures and raw mismatches return a nonzero exit code after the sweep.
"""
    (directory / "hub.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.render:
        records = json.loads(DATA.read_bytes())
        validate_coverage(records, [f"{name}.onnx" for name in MODELS])
    else:
        records = collect()
        DATA.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    render(records, DOCS)
