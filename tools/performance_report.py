"""Render the comparison from raw records without running model inference."""

import csv
import json
from math import ceil
from statistics import median

import batch_scaling
import latency_plot
import performance_gate

RUNTIMES = {"steelix": "Steelix", "ort": "ONNX Runtime"}
DEVICES = {"cpu": "CPU", "wgpu": "GPU"}
MODELS = {
    "yolo26n-seg": (
        "YOLO26n-seg",
        "Image segmentation",
        "640 × 640 pixels",
        "Images",
        "inference",
    ),
    "dinov3-vits16": (
        "DINOv3 ViT-S/16",
        "Image embeddings",
        "224 × 224 pixels",
        "Images",
        "dinov3-vits16",
    ),
    "perch-v2": ("Perch v2", "Bird audio", "5 seconds at 32 kHz", "Clips", "perch-v2"),
}
STEM = "performance-comparison"
DASH = "—"


def backend_name(runtime, backend, device):
    if backend == "cpu":
        return "CPU"
    if backend != "wgpu":
        raise ValueError(f"Unknown benchmark backend {backend}")
    # The paired CLI mode selects different implementations in the two runners.
    if runtime == "ort":
        return "WebGPU"
    _, sep, api = device.rpartition(" (")
    return f"WGPU ({api[:-1]})" if sep and api.endswith(")") else "WGPU"


def percentile(values, p):
    return sorted(values)[ceil(len(values) * p / 100) - 1]


def trial_row(record):
    r = record
    samples = r["latency_ns"]
    count = len(samples)
    row = {
        "model": r["model"],
        "device": DEVICES[r["backend"]],
        "backend": backend_name(r["runtime"], r["backend"], r["device"])
        + (" + CPU" if r["cpu_fallback_allowed"] else ""),
        "batch": r["batch"],
        "runtime": r["runtime"],
        "measurement": r["mode"],
        "trial": r["trial"],
        "predictions": count,
    }
    if r["mode"] == "timing":
        row.update(
            load_ms=r["load_ns"] / 1e6,
            load_first_ms=r["load_first_ns"] / 1e6,
            samples_per_second=count * r["batch"] * 1e9 / r["elapsed_ns"],
            mean_ms=sum(samples) / count / 1e6,
            median_ms=median(samples) / 1e6,
            p95_ms=percentile(samples, 95) / 1e6,
            p99_ms=percentile(samples, 99) / 1e6,
        )
    if r["mode"] == "memory":
        row.update(r["memory"] or {})
    if r["mode"] == "allocations":
        a = r["allocation_counters"]
        for key in ["allocations", "reallocations", "deallocations", "bytes_allocated"]:
            row[f"rust_{key}_per_call"] = a[key] / count
        if a.get("total_allocations") is not None:
            row["total_allocations_per_call"] = a["total_allocations"] / count
        for flavor in ["cpu", "webgpu"]:
            before = (a["native_before"] or {}).get(flavor) or {}
            after = (a["native_after"] or {}).get(flavor) or {}
            for field in ("NumAllocs", "NumArenaExtensions"):
                if field in before and field in after:
                    row[f"ort_{flavor}_{field}_per_call"] = (
                        int(after[field]) - int(before[field])
                    ) / count
    return row


def summarize(data, rows):
    groups = []
    m = data["methodology"]
    for device_name in DEVICES.values():
        for batch in m["batch_sizes"]:
            pair = {}
            for runtime in RUNTIMES:
                selected = [
                    r
                    for r in rows
                    if (r["runtime"], r["device"], r["batch"])
                    == (runtime, device_name, batch)
                ]
                timing = [r for r in selected if r["measurement"] == "timing"]
                (memory,) = [r for r in selected if r["measurement"] == "memory"]
                (alloc,) = [r for r in selected if r["measurement"] == "allocations"]
                if len(timing) != m["repeats"] or any(
                    t["predictions"] != m["runs"] for t in timing
                ):
                    raise ValueError("Incomplete timing trials")
                s = {
                    k: median(t[k] for t in timing)
                    for k in (
                        "samples_per_second",
                        "median_ms",
                        "mean_ms",
                        "p95_ms",
                        "p99_ms",
                        "load_ms",
                        "load_first_ms",
                    )
                }
                s["range"] = [
                    min(t["samples_per_second"] for t in timing),
                    max(t["samples_per_second"] for t in timing),
                ]
                for k, field in [
                    ("ram", "peak_rss_bytes"),
                    ("vram", "peak_dedicated_vram_bytes"),
                ]:
                    s[k] = (
                        memory[field] / 2**20 if memory.get(field) is not None else None
                    )
                (s["backend"],) = {r["backend"] for r in selected}
                s["alloc"] = alloc
                pair[runtime] = s
            groups.append((device_name, batch, pair))
    return groups


def chart(
    results,
    columns,
    title,
    caption,
    path,
    *,
    runtimes=("steelix", "ort"),
    startup=False,
):
    """Align the same model, backend and batch across every detail chart."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import blended_transform_factory

    ink, muted, colors = latency_plot.INK, latency_plot.MUTED, latency_plot.COLORS
    # One common zero is easier to read than a column of identical labels.
    # A missing counter stays visible as a dash and cannot collapse the column.
    zeros = [
        col
        for col in columns
        if all(
            row.get(col[0], row["alloc"].get(col[0])) == 0
            for _, groups in results
            for _, _, pair in groups
            for row in (pair[rt] for rt in runtimes)
        )
    ]
    if len(zeros) == len(columns):
        zeros = []
    columns = [c for c in columns if c not in zeros]
    count = sum(len(groups) for _, groups in results)
    height = 2.45 + count * (0.54 if len(runtimes) == 2 else 0.34)
    fig, grid = plt.subplots(1, len(columns), figsize=(14, height), squeeze=False)
    axes = grid[0]
    fig.subplots_adjust(
        left=0.255,
        right=0.985,
        top=1 - 1.48 / height,
        bottom=0.83 / height,
        wspace=0.16,
    )
    fig.text(
        0.014, 1 - 0.10 / height, title, size=18, weight="bold", va="top", color=ink
    )
    fig.text(0.014, 1 - 0.54 / height, caption, size=11, va="top", color=muted)
    fig.legend(
        handles=[Patch(color=colors[k], label=RUNTIMES[k]) for k in runtimes],
        loc="upper right",
        ncol=len(runtimes),
        frameon=False,
        bbox_to_anchor=(0.995, 1),
        fontsize=11,
    )
    api = backend_name("steelix", "wgpu", results[0][0]["host"]["steelix_gpu"])
    gpu_label = "WGPU*" if len(runtimes) == 2 else "WebGPU*"
    for ax, (field, heading, fmt) in zip(axes, columns, strict=True):
        ax.set_title(heading, loc="left", weight="bold", size=12, pad=10, color=ink)
        if field == "median_ms":
            ax.set_facecolor("#f3f7fa")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=9.5, colors=muted, pad=6)
        ax.set_ylim(count - 0.5, -0.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.ticklabel_format(axis="x", style="plain")
        largest = 0
        pos = 0
        for data, groups in results:
            if ax is axes[0]:
                ax.text(
                    0.014,
                    pos + (len(groups) - 1) / 2,
                    MODELS[data["model"]][0],
                    transform=blended_transform_factory(fig.transFigure, ax.transData),
                    va="center",
                    size=11.5,
                    color=ink,
                    weight="bold",
                )
            for idx, (backend, batch, pair) in enumerate(groups):
                if pos:
                    ax.axhline(
                        pos - 0.5,
                        color="#e5ebef" if idx else "#bdcbd5",
                        lw=0.7 if idx else 1.1,
                    )
                if ax is axes[0]:
                    ax.text(
                        -0.04,
                        pos,
                        f"{'CPU' if backend == 'CPU' else gpu_label}   ·   B{batch}",
                        ha="right",
                        va="center",
                        transform=ax.get_yaxis_transform(),
                        size=10.5,
                        color=muted,
                    )
                for j, runtime in enumerate(runtimes):
                    y = pos + (j - (len(runtimes) - 1) / 2) * 0.41
                    row = pair[runtime]
                    value = row.get(field, row["alloc"].get(field))
                    label = DASH if value is None else format(value, fmt)
                    if fmt == ",.2f" and value is not None:
                        label = label.rstrip("0").rstrip(".")
                    if value is not None:
                        ax.barh(
                            y,
                            value,
                            height=0.32 if len(runtimes) == 2 else 0.56,
                            color=colors[runtime],
                        )
                        largest = max(largest, value)
                    ax.annotate(
                        label,
                        (value or 0, y),
                        (4, 0),
                        textcoords="offset points",
                        va="center",
                        size=10,
                        color=ink,
                    )
                pos += 1
        if largest:
            ax.set_xlim(0, largest * (1.24 if len(columns) == 2 else 1.48))
            ax.grid(axis="x", color="#e2e8eb", lw=0.7)
            if largest < 0.01:
                ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        else:
            ax.set_xticks([])
    if startup:
        # Keep load and first result directly comparable.
        limit = max(ax.get_xlim()[1] for ax in axes[:2])
        for ax in axes[:2]:
            ax.set_xlim(0, limit)
    provider = (
        f"Steelix {api} vs ONNX Runtime WebGPU"
        if len(runtimes) == 2
        else "ONNX Runtime WebGPU"
    )
    fig.text(
        0.014,
        0.10 / height,
        f"B = batch size    ·    * {provider} (+ CPU for DINOv3)"
        + "".join(f"    ·    0 {label.lower()} in every case" for _, label, _ in zeros),
        size=10.5,
        color=muted,
        va="bottom",
    )
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def plots(results, assets):
    for data, groups in results:
        checks = {
            (DEVICES[c["backend"]], c["batch"], c["runtime"]): c["outputs"]
            for c in data["checks"]
        }
        for device, batch, pair in groups:
            for runtime, metrics in pair.items():
                errors = checks[device, batch, runtime]
                metrics.update(
                    max_error=max(out["max_abs"] for out in errors),
                    max_mean=max(out["mean_abs"] for out in errors),
                    outside=sum(out["outside_tolerance"] for out in errors),
                )
    chart(
        results,
        [("ram", "System RAM · MiB", ".1f"), ("vram", "Video memory · MiB", ".1f")],
        "Peak memory  ↓  Lower is better",
        "Includes startup    ·    A dash means unavailable or inapplicable",
        assets / "performance-memory.png",
    )
    chart(
        results,
        [
            (f"rust_{key}_per_call", label, ",.2f")
            for key, label in [
                ("allocations", "Allocations"),
                ("reallocations", "Resizes"),
                ("deallocations", "Frees"),
                ("bytes_allocated", "Bytes allocated"),
            ]
        ],
        "Rust heap activity per call  ↓  Lower is better",
        "100 calls    ·    Only the Rust wrapper is counted for ONNX Runtime. Native code and driver allocations are excluded.",
        assets / "performance-allocations.png",
    )
    chart(
        results,
        [
            ("ort_cpu_NumAllocs_per_call", "Requests", ",.2f"),
            ("ort_cpu_NumArenaExtensions_per_call", "Expansions", ",.2f"),
        ],
        "ONNX Runtime CPU memory pool per call  ↓  Lower is better",
        "Requests can reuse memory. Expansions grow the pool. WebGPU device counters are unavailable.",
        assets / "performance-arena.png",
        runtimes=("ort",),
    )
    chart(
        results,
        [
            ("max_error", "Largest absolute error", ".3g"),
            ("max_mean", "Largest mean absolute error", ".3g"),
            ("outside", "Values outside tolerance", ",d"),
        ],
        "Output errors  ↓  Lower is better",
        "Reference   ·   The original ONNX file running one input at a time in ONNX Runtime CPU",
        assets / "performance-accuracy.png",
    )


def overview(results, path, *, startup=False):
    if not startup:
        return latency_plot.paired(results, MODELS, path, throughput=True)
    chart(
        results,
        [
            ("load_ms", "Load time · ms", ",.2f"),
            ("load_first_ms", "First result · ms", ",.2f"),
            ("median_ms", "Warm result · ms", ",.2f"),
        ],
        "Time to a result  ↓  Lower is better",
        "First result includes loading and device setup. Warm result is the median after warm-up and uses a separate scale.",
        path,
        startup=True,
    )


def document(results):
    data = results[0][0]
    host, rev, m = data["host"], data["revision"], data["methodology"]
    version = data["ort_build"].split("git-branch=")[-1].split(",")[0]
    checked = [c["outputs"] for item, _ in results for c in item["checks"]]
    passed = sum(
        bool(outputs) and all(o["outside_tolerance"] == 0 for o in outputs)
        for outputs in checked
    )
    comparisons = [pair for _, groups in results for _, _, pair in groups]
    wins = sum(
        pair["steelix"]["samples_per_second"] > pair["ort"]["samples_per_second"]
        for pair in comparisons
    )
    return f"""# Switching from ONNX Runtime to Steelix

**Steelix processed more inputs per second in {wins} of {len(comparisons)} comparisons.** {passed}/{len(checked)} output checks passed.

Each pair used the same ONNX file and inputs on the same PC. A batch groups 1, 4 or 8 inputs into one call. DINOv3 compares Steelix {backend_name("steelix", "wgpu", host["steelix_gpu"])} with ONNX Runtime WebGPU + CPU.

![Inputs per second, trial ranges and percentage change from ONNX Runtime](assets/performance-overview.png)

[Startup](#model-load-times) · [Latency](#warm-latency) · [Batching](#batching) · [Memory](#memory) · [All metrics](#all-metrics) · [ONNX case study](hub.md)

## Model load times

![Load, first result including loading and median warm result in milliseconds](assets/performance-load-times.png)

## Warm latency

![Mean, median, p95 and p99 milliseconds per batch after warm-up](assets/performance-latency.png)

## Batching

![Throughput at batches 4 and 8 relative to each runtime’s own batch 1](assets/performance-batching.png)

## Memory

![Peak system RAM and video memory in MiB](assets/performance-memory.png)

## All metrics

**Allocation counts cover different scopes.** The Rust counters miss ONNX Runtime’s native code and both runtimes’ driver activity. Total allocation counts remain unknown.

![Which runtime leads in each case, including ties and missing data](assets/performance-by-metric.png)

[Trials (CSV)](performance-comparison.csv) · [Raw timings, counters and output errors (JSON)](performance-comparison.json) · [Reproduce](#reproduce)

<details>
<summary>Allocations and memory reuse</summary>

![Rust heap requests, resizes, frees and bytes per call](assets/performance-allocations.png)

![ONNX Runtime native CPU pool requests and expansions per call](assets/performance-arena.png)

</details>

<details>
<summary>Output accuracy</summary>

![Maximum and mean absolute errors and values outside tolerance](assets/performance-accuracy.png)

</details>

<details>
<summary>Hardware, inputs and measurement method · {data["created_utc"][:10]}</summary>

| Setting | Details |
| --- | --- |
| System | {host["cpu"]} · {m["threads"]} threads · {host["platform"]} |
| Steelix [`{rev[:7]}`](https://github.com/boquila/steelix/commit/{rev}) | WGPU · {host["steelix_gpu"]} |
| ONNX Runtime `{version}` | WebGPU · {host["ort_gpu"]} · graphics API unreported. CPU fallback allowed only for DINOv3. |
| Batch setup | Steelix fixes input dimensions at load time. ONNX Runtime uses the original dynamic dimensions for DINOv3 and Perch. |
| YOLO26n-seg | 640 × 640 RGB. Dense detections and mask prototypes, before ranking. Batches 4 and 8 use temporary copies with updated batch dimensions, reshape and resize constants. |
| DINOv3 ViT-S/16 | 224 × 224 RGB, ImageNet normalization. Produces 384 numbers describing each image. |
| Perch v2 | Five-second mono clips at 32 kHz. Three from `bird.mp3`, four from `audio.mp3` and one from `combined.mp3`. |
| Images | `img.jpg`, then `embed/2.jpg`, `embed/3.jpg`, `embed/4.jpg` for batch 4. Batch 8 adds horizontal flips of those four. |
| Accuracy | Each input separately on the original ONNX graph with Python ONNX Runtime {data["reference"]} CPU. Check names, shapes and every value. |
| Tolerance | Absolute error ≤ `0.0001 + 0.0001 × abs(reference)`. Mean error shows the largest mean absolute error across outputs. |
| Timing | {m["repeats"]} fresh processes per case, alternating runtime order. {m["warmup"]} warm-ups then {m["runs"]} calls each. Other apps were running. |
| Scope | Preloaded 32-bit input through raw outputs in system memory, including transfers. Excludes media decoding, preprocessing and mask reconstruction. |
| Statistics | Median across trials. Throughput divides inputs by loop time. p95 and p99 use nearest rank within each trial. |
| Startup | Model read, session and device setup. Both runtimes use the same isolated NVIDIA shader cache, primed by accuracy runs. Warm result is the median after {m["warmup"]} warm-up calls. |
| RAM | Windows peak working set including startup. Separate pass with 40 calls after warm-up. |
| VRAM | Process-local video memory across adapters via DXGI. Sampling every 5 ms can miss short peaks. |
| Rust allocations | Separate build, all threads. 0.01 means one request in 100 calls. Steelix WGPU replays recorded Vulkan commands. |
| ONNX Runtime pool | Requests can reuse memory. Native CPU counters via `AllocatorGetStats`. WebGPU device counters unavailable. |

</details>

## Reproduce

| Required | Source |
| --- | --- |
| Tools | Rust, Python 3.11+, FFmpeg and ONNX Runtime with WebGPU |
| ONNX files, photos and audio | `tools/study.py` prepares DINOv3 and Perch v2 in `target/study/models` and inputs in `target/study/assets`. |
| YOLO26n-seg | [Weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) in `target/suite/`. Export with Ultralytics 8.4.90 and ONNX Slim 0.1.94. |

```sh
python -m pip install numpy onnx onnxruntime pillow matplotlib ultralytics==8.4.90 onnxslim==0.1.94
python tools/study.py --only dinov3-vits16 perch-v2
python -c "from ultralytics import YOLO; YOLO('target/suite/yolo26n-seg.pt').export(format='onnx',opset=19,imgsz=640,device='cpu',batch=1,simplify=True,end2end=False)"
python tools/benchmark_performance.py
```

| Check | Command |
| --- | --- |
| Check outputs only | `python tools/benchmark_performance.py --probe` |
| Redraw with Matplotlib | `python tools/benchmark_performance.py --render docs/performance-comparison.json` |
| Audit comparisons | `python tools/performance_gate.py` flags losses, nonzero ties and missing measurements. It reports zero allocation ties and verified low-score detector differences separately. |
"""


def publish(data, docs):
    results = []
    rows = []
    assets = docs / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    if [m["model"] for m in data["models"]] != list(MODELS):
        raise ValueError("Unexpected comparison suite")
    for model in data["models"]:
        trials = [trial_row(t) for t in model["trials"]]
        groups = summarize(model, trials)
        results.append((model, groups))
        rows.extend(trials)
    plots(results, assets)
    performance_gate.chart(results, MODELS, assets / "performance-by-metric.png")
    overview(results, assets / "performance-overview.png")
    api = backend_name("steelix", "wgpu", results[0][0]["host"]["steelix_gpu"])
    batch_scaling.suite_chart(results, MODELS, api, assets / "performance-batching.png")
    overview(results, assets / "performance-load-times.png", startup=True)
    latency_plot.chart(results, MODELS, assets / "performance-latency.png")
    with (docs / f"{STEM}.csv").open("w", encoding="utf-8", newline="") as file:
        fields = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(file, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (docs / f"{STEM}.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (docs / f"{STEM}.md").write_text(document(results), encoding="utf-8", newline="\n")
