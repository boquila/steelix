"""Publish measured Hub coverage and latency. Rendering needs only the JSON file."""

import argparse
import json
import statistics
from pathlib import Path

import batch_scaling
from hub import catalog_urls
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from performance_report import backend_name

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "target/hub"
DOCS = ROOT / "docs"
DATA = DOCS / "hub-results.json"
BACKENDS = ("cpu", "wgpu")
RUNTIMES = ("steelix", "ort")
BATCHES = (1, 2)
CAI = {"cai_uk_mammals_yolo10x_v1.0.0", "cai_uk_mammals_yolo26x_v1.0.0"}


def validate_coverage(records, urls):
    expected = {Path(u).stem for u in urls}
    if set(records) != expected or not expected:
        raise ValueError(
            f"Hub coverage mismatch: missing {expected - set(records)}, extra {set(records) - expected}"
        )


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
                        data["runtime"] != runtime
                        or data["backend"] != backend
                        or data["warmup"] != 2
                        or data["runs"] != 5
                        or len(data.get("latency_ns", [0] * 5)) != 5
                    ):
                        raise ValueError(f"{name} must use the standard Hub workload")
                    if runtime == "steelix" and not data.get("outputs"):
                        raise ValueError(
                            f"{name} has no reference comparison on {backend}"
                        )
                    item = records.setdefault(
                        name, {k: data[k] for k in ("sha256", "shape", "ops", "native")}
                    )
                    if not (
                        data["sha256"] == item["sha256"]
                        and data["shape"] == [batch, *item["shape"][1:]]
                    ):
                        raise ValueError(
                            f"{name} has inconsistent model versions or input shapes"
                        )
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
                    if "error" in data:
                        if runtime == "steelix":
                            raise ValueError(f"{name} failed on {backend}")
                        reason = (
                            "CPU fallback required"
                            if "fallback to CPU" in data["error"]
                            else "runtime error"
                        )
                        item[label] = {"error": reason}
                    else:
                        item[label] = {
                            k: data[k]
                            for k in (
                                "device",
                                "cpu_fallback_allowed",
                                "warmup",
                                "latency_ns",
                                "elapsed_ns",
                                "load_ns",
                                "execution_batch",
                                "outputs",
                            )
                            if k in data
                        }
    for name, item in records.items():
        for b in BATCHES:
            for backend in BACKENDS:
                for r in RUNTIMES:
                    if r == "ort" and b > 1 and not item["native"]:
                        continue
                    if f"{r}-{backend}-{b}" not in item:
                        raise ValueError(f"Missing {name} {r} {backend} batch {b}")
    for backend in BACKENDS:
        for path in (CACHE / f"steelix-{backend}-4-photos").glob("cai*.json"):
            photo = json.loads(path.read_bytes())
            item = records[path.stem]
            if (
                photo["sha256"] != item["sha256"]
                or photo["shape"] != [4, *item["shape"][1:]]
                or photo["backend"] != backend
                or photo["runtime"] != "steelix"
                or photo["binary_sha256"] != binaries["steelix"]
            ):
                raise ValueError(f"Inconsistent photo check for {path.stem}")
            item.setdefault("photo_checks", {})[backend] = {
                k: photo[k] for k in ("input_sha256", "outputs")
            }
    validate_coverage(records, catalog_urls())
    return records


def latency(row):
    if not row or "error" in row:
        return None
    return statistics.median(row["latency_ns"]) / 1e6


def matches(item):
    return all(
        not out["outside"]
        for backend in BACKENDS
        for b in BATCHES
        for out in item[f"steelix-{backend}-{b}"]["outputs"]
    )


def low_score_only(name, item):
    """Require independent photo and graph-optimization checks for the two CAI exports."""
    if name not in CAI:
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
        photo = item.get("photo_checks", {}).get(device, {})
        digest = photo.get("input_sha256", "")
        if len(digest) != 64:
            return False
        hashes.add(digest)
        for b in (*BATCHES, 4):
            run = photo if b == 4 else item.get(f"steelix-{device}-{b}", {})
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


def win_count(records, backend, batch):
    cases = [
        (
            latency(r.get(f"steelix-{backend}-{batch}")),
            latency(r.get(f"ort-{backend}-{batch}")),
        )
        for r in records.values()
    ]
    comparable = [(s, o) for s, o in cases if s and o]
    return sum(s < o for s, o in comparable), len(comparable)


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
        f"Boquila Hub   ·   Batch {batch}   ·   Milliseconds per call   ↓",
        17,
        weight="bold",
        align="left",
    )
    label(
        0,
        -2.8,
        "Shorter is faster   ·   Each pair is scaled to its slower call   ·   Dash = unavailable",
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
    for backend, x, title in (("cpu", 45, "CPU"), ("wgpu", 81, "RTX 5080")):
        wins, compared = win_count(records, backend, batch)
        label(
            x,
            -1.9,
            f"{title}   ·   Steelix faster in {wins}/{compared}",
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
        title = name.replace("cai_uk_mammals_yolo", "CAI UK YOLO").replace(
            "_v1.0.0", ""
        )
        if not matches(record):
            title += " *"
        if record[f"steelix-cpu-{batch}"]["execution_batch"] != batch:
            title += " †"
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
                if o is None:
                    label(
                        x,
                        y + dy,
                        "—" if value is None else f"{value:,.2f} ms",
                        8,
                        muted,
                        align="left",
                    )
                    continue
                width = 19 * value / max(s, o)
                ax.add_patch(Rectangle((x, y + dy - 0.14), width, 0.28, fc=color, lw=0))
                suffix = " ‡" if dy > 0 and hybrid else ""
                label(
                    x + width + 0.6, y + dy, f"{value:,.2f}{suffix}", 8.3, align="left"
                )
            label(x + 32, y, "—" if o is None else f"{o / s:.2f}×", weight="bold")
    caption = "* Raw mismatch.     ‡ ORT WebGPU + CPU."
    if batch > 1:
        caption += "    † Steelix runs samples separately. Fixed batch-1 exports have no ORT batch-2 timing."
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
    passed = sum(matches(row) for row in records.values())
    total = len(records)
    native = sum(
        row["steelix-cpu-2"]["execution_batch"]
        == row["steelix-wgpu-2"]["execution_batch"]
        == 2
        for row in records.values()
    )
    different = [name for name, row in records.items() if not matches(row)]
    caveat = ""
    if set(different) == CAI:
        caveat = "**CAI UK YOLO10x and YOLO26x** return different box rows for nearly tied scores. Both count as raw-output failures."
        if all(low_score_only(name, records[name]) for name in different):
            caveat += " On four photos, both Steelix backends matched every detection scoring at least 0.001. Changing only ONNX Runtime CPU graph optimizations also moved lower-scoring boxes."
    elif different:
        caveat = "**Raw-output failures** include " + ", ".join(different) + "."
    summary = f"""# Boquila Hub

**{total}/{total} models ran on Steelix CPU and {hub_api(records)}. {passed}/{total} matched within tolerance at both batch sizes.**

[Catalog](https://boquila.org/hub) · [Raw timings and errors](hub-results.json) · [YOLO26n-seg, DINOv3 and Perch v2 benchmarks](performance-comparison.md)

![Median latency and speedup for one sample on Steelix and ONNX Runtime](assets/hub-batch-1.png)

{caveat}

## Two samples

**{native}/{total} models process both samples together.** The others reuse a single-sample session. Call `session.execution_batch_size()` to check.

![Throughput gain from batching on models with a variable batch size](assets/hub-batching.png)

![Median latency and speedup for two samples on Steelix and ONNX Runtime](assets/hub-batch-2.png)

<details>
<summary>How to read the results</summary>

| Measure | Method |
| --- | --- |
| Throughput gain | Inputs per second at batch 2 divided by the same runtime’s rate at batch 1. Only variable-batch exports appear. |
| Speedup | ONNX Runtime (ORT) median time divided by Steelix median time. Above 1× favors Steelix. |
| Timing | Two warm-ups, five measured calls, one process per case. The win count uses unrounded medians. Small differences may be noise. |
| Hardware | Ryzen 9 9950X3D, 8 threads, Windows, RTX 5080 |
| Devices | Steelix {hub_api(records)} and ORT 1.31 WebGPU with CPU fallback disabled first. ‡ marks a retry with WebGPU + CPU like BoquilaHub. A dash means no comparable timing. |
| Inputs | FP32, seeded random values. HerdNet uses 512 × 512 pixels. AudioBirds uses 469 time steps. |
| Reference | Each sample separately in Python ONNX Runtime 1.27 CPU. Check names, shapes and every value against `0.0001 + 0.0001 × abs(reference)`. |
| Batches | Original Hub exports. Only dynamic-batch exports are timed with ORT at batch 2. |
| Scope | Preloaded input through host-readable outputs. Excludes model load and preprocessing. |

</details>

## Reproduce

Install the [benchmark dependencies](performance-comparison.md#reproduce). The runner uses local BoquilaHub models and downloads missing files into `target/hub`.

```sh
cargo build --release --locked --bins --manifest-path tools/benchmark/Cargo.toml --target-dir target/benchmark
python tools/hub.py steelix cpu --batch 1
```

| Task | Command or option |
| --- | --- |
| Full sweep | Run each combination of `steelix` or `ort`, `cpu` or `wgpu`, and `--batch 1` or `--batch 2`. |
| One model | Add `--only dinov3-vits16` |
| CAI photos | Run both Steelix backends with `--photos ../boquilahub/tests/assets --warmup 1 --runs 1` |
| Publish | `python tools/hub_report.py` |
| Redraw saved results | `python tools/hub_report.py --render` |

Execution failures and raw mismatches return a nonzero exit code after the sweep.
"""
    (directory / "hub.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.render:
        records = json.loads(DATA.read_bytes())
    else:
        records = collect()
        DATA.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    render(records, DOCS)
