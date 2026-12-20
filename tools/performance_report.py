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


def chart(groups, columns, title, caption, path, *, runtimes=("steelix", "ort")):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    colors = {"steelix": "#33DA72", "ort": "#5754A5"}
    ink = "#172633"
    muted = "#435568"
    speed = columns[0][0] == "samples_per_second"
    fig, grid = plt.subplots(
        1, len(columns), figsize=(13, 6.0 if speed else 5.7), squeeze=False
    )
    axes = grid[0]
    fig.subplots_adjust(left=0.28, right=0.985, top=0.75, bottom=0.10, wspace=0.25)
    fig.text(0.017, 0.95, title, size=17, weight="bold", va="top", color=ink)
    fig.text(0.017, 0.83, caption, size=10.5, va="top", color=muted)
    fig.legend(
        handles=[Patch(color=colors[k], label=RUNTIMES[k]) for k in runtimes],
        loc="upper right",
        ncol=len(runtimes),
        frameon=False,
        bbox_to_anchor=(0.99, 0.98),
    )

    for ax, (field, heading, fmt) in zip(axes, columns):
        ax.set_title(heading, loc="left", weight="bold", size=11, pad=9, color=ink)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_ylim(len(groups) - 0.5, -0.5)
        ax.tick_params(length=0, labelsize=9, colors=muted)
        ax.set_yticks([])
        largest = 0
        for i, (_, batch, pair) in enumerate(groups):
            if i:
                ax.axhline(i - 0.5, color="#E2E8EB", lw=0.8)
            for j, runtime in enumerate(runtimes):
                y = i + (j - (len(runtimes) - 1) / 2) * 0.39
                metrics = pair[runtime]
                if ax is axes[0]:
                    runtime_label = "Steelix" if runtime == "steelix" else "ORT"
                    ax.text(
                        -0.025,
                        y,
                        f"{runtime_label} {metrics['backend']} · batch {batch}",
                        transform=ax.get_yaxis_transform(),
                        va="center",
                        ha="right",
                        color=muted,
                        size=10,
                    )
                value = metrics.get(field)
                label = DASH if value is None else format(value, fmt)
                if fmt == ",.2f" and value is not None:
                    label = label.rstrip("0").rstrip(".")
                if value is not None:
                    ax.barh(y, value, height=0.31, color=colors[runtime])
                    largest = max(value, largest)
                anchor = value or 0
                if speed:
                    low, high = metrics["range"]
                    ax.errorbar(
                        value,
                        y,
                        xerr=[[value - low], [high - value]],
                        fmt="none",
                        ecolor=ink,
                        capsize=3,
                        lw=1,
                    )
                    anchor = high
                    largest = max(largest, high)
                    label += f"  ({low:.1f}–{high:.1f})"
                    if runtime == "steelix":
                        change = value / pair["ort"][field] - 1
                        label += f"   {change:+.1%}"
                ax.annotate(
                    label,
                    (anchor, y),
                    (5, 0),
                    textcoords="offset points",
                    va="center",
                    size=10 if speed else 9,
                    color=ink,
                    weight="bold" if speed else "normal",
                )
        if largest:
            ax.set_xlim(
                0, largest * (1.95 if len(columns) >= 3 else 1.55 if speed else 1.32)
            )
            ax.grid(axis="x", color="#E2E8EB", lw=0.7)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        else:
            ax.set_xticks([])
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def plots(data, groups, assets):
    checks = {
        (c["backend"], c["batch"], c["runtime"]): c["outputs"] for c in data["checks"]
    }
    for device, batch, pair in groups:
        for runtime, metrics in pair.items():
            metrics.update(metrics["alloc"])
            key = "cpu" if device == "CPU" else "wgpu"
            errors = checks[key, batch, runtime]
            metrics.update(
                max_error=max(out["max_abs"] for out in errors),
                max_mean=max(out["mean_abs"] for out in errors),
                outside=sum(out["outside_tolerance"] for out in errors),
            )

    model, _, shape, unit, stem = MODELS[data["model"]]

    def draw(name, title, caption, columns, **options):
        chart(
            groups,
            columns,
            title,
            f"{model}   ·   {caption}" if name != "throughput" else caption,
            assets / f"{stem}-{name}.png",
            **options,
        )

    host = data["host"]
    gpu = host["steelix_gpu"].rsplit(" (", 1)[0]
    draw(
        "throughput",
        f"{model}  ·  {unit} per second  ↑",
        f"{host['cpu']}  ·  {gpu}  ·  {shape}",
        [
            (
                "samples_per_second",
                "Higher is better   ·   Median (range)   ·   % change vs ONNX Runtime",
                ".1f",
            )
        ],
    )
    draw(
        "latency",
        "Time per batch  ↓  Lower is better",
        "Includes transfers  ·  Median across trials of each trial’s 95th and 99th percentile times",
        [
            ("median_ms", "Median · ms", ".2f"),
            ("p95_ms", "p95 · ms", ".2f"),
            ("p99_ms", "p99 · ms", ".2f"),
        ],
    )
    draw(
        "startup",
        "Startup and average time  ↓  Lower is better",
        "Load includes device setup  ·  First result includes loading  ·  Mean excludes warm-up calls",
        [
            ("load_ms", "Load only · ms", ".2f"),
            ("load_first_ms", "First result · ms", ".2f"),
            ("mean_ms", "Mean per call · ms", ".2f"),
        ],
    )
    draw(
        "memory",
        "Peak memory  ↓  Lower is better",
        "Separate measurement including startup  ·  A dash means unavailable or inapplicable",
        [("ram", "System RAM · MiB", ".1f"), ("vram", "GPU memory · MiB", ".1f")],
    )
    draw(
        "allocations",
        "Rust heap activity per call  ↓  Lower is better",
        "100 calls  ·  ONNX Runtime binding only  ·  Excludes native and driver allocations",
        [
            (f"rust_{key}_per_call", label, ",.2f")
            for key, label in [
                ("allocations", "Allocations"),
                ("reallocations", "Resizes"),
                ("deallocations", "Frees"),
                ("bytes_allocated", "Bytes allocated"),
            ]
        ],
    )
    draw(
        "arena",
        "ONNX Runtime CPU memory pool  ↓",
        "Per call  ·  Requests can reuse memory  ·  WebGPU device counters unavailable",
        [
            ("ort_cpu_NumAllocs_per_call", "Requests", ",.2f"),
            ("ort_cpu_NumArenaExtensions_per_call", "Expansions", ",.2f"),
        ],
        runtimes=("ort",),
    )
    draw(
        "accuracy",
        "Output errors  ↓  Lower is better",
        "Compared with the original model running one input at a time in ONNX Runtime CPU",
        [
            ("max_error", "Largest absolute error", ".3g"),
            ("max_mean", "Worst output mean error", ".3g"),
            ("outside", "Values outside tolerance", ",d"),
        ],
    )


def overview(results, path, *, startup=False):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import blended_transform_factory

    ink, muted = "#172633", "#435568"
    colors = {"steelix": "#33DA72", "ort": "#5754A5"}
    host = results[0][0]["host"]
    api = backend_name("steelix", "wgpu", host["steelix_gpu"])
    gpu = host["steelix_gpu"].rsplit(" (", 1)[0]
    devices = f"Steelix {api} and ONNX Runtime WebGPU"
    if startup:
        title = "Model load, first result and warm result"
        subtitle = "↓  Lower is better     ·     Load and first result share a scale. Warm result uses a separate scale."
        columns = [
            ("Load time · ms", "load_ms", None),
            ("First result · ms", "load_first_ms", None),
            ("Warm result · ms", "median_ms", None),
        ]
    else:
        title = "Steelix vs ONNX Runtime"
        subtitle = "Images or five-second clips per second   ↑   Higher is better     ·     Batch = inputs processed together"
        columns = [
            ("CPU", "samples_per_second", "CPU"),
            (f"{api} vs WebGPU*", "samples_per_second", "GPU"),
        ]

    height = 2.5 + 0.68 * sum(len(groups) for _, groups in results) if startup else 8.6
    fig, axes = plt.subplots(1, len(columns), figsize=(13, height))
    fig.subplots_adjust(
        left=0.30 if startup else 0.235,
        right=0.99,
        top=1 - (1.69 if startup else 1.42) / height,
        bottom=0.87 / height,
        wspace=0.115,
    )
    fig.text(
        0.014, 1 - 0.10 / height, title, size=19, weight="bold", va="top", color=ink
    )
    fig.text(0.014, 1 - 0.56 / height, subtitle, size=11, va="top", color=muted)
    fig.legend(
        handles=[Patch(color=colors[k], label=v) for k, v in RUNTIMES.items()],
        loc="upper right",
        bbox_to_anchor=(0.995, 1),
        ncol=2,
        frameon=False,
        fontsize=11,
    )

    for ax, (heading, field, device) in zip(axes, columns, strict=True):
        ax.set_title(
            heading,
            loc="left",
            weight="bold",
            size=13,
            pad=24 if startup else 10,
            color=ink,
        )
        if startup:
            detail = {
                "load_ms": "Includes device setup",
                "load_first_ms": "Includes load time",
                "median_ms": "Median after warm-up",
            }[field]
            ax.annotate(
                detail,
                (0, 1),
                xycoords="axes fraction",
                xytext=(0, 6),
                textcoords="offset points",
                color=muted,
                size=11,
            )
            if field == "median_ms":
                ax.set_facecolor("#f3f7fa")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=9, colors=muted, pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4 if startup else 5, integer=True))
        ax.grid(axis="x", color="#e2e8eb", lw=0.8)
        ax.axvline(0, color="#b8c5cb", lw=1)
        pos = 0
        largest = 0
        for data, groups in results:
            selected = [g for g in groups if device is None or g[0] == device]
            model, task, *_ = MODELS[data["model"]]
            if pos:
                ax.axhline(pos - 0.5, color="#c8d3db", lw=1)
            if ax is axes[0]:
                center = pos + (len(selected) - 1) / 2
                for text, dy, size, color, weight in [
                    (model, -0.17, 11.5, ink, "bold"),
                    (task, 0.20, 9.5, muted, "normal"),
                ]:
                    ax.text(
                        0.014,
                        center + dy,
                        text,
                        transform=blended_transform_factory(
                            fig.transFigure, ax.transData
                        ),
                        va="center",
                        size=size,
                        color=color,
                        weight=weight,
                    )
            for backend, batch, pair in selected:
                if ax is axes[0]:
                    if startup:
                        label = "CPU" if backend == "CPU" else "WGPU*"
                        ax.text(
                            -0.33,
                            pos,
                            label,
                            ha="right",
                            va="center",
                            transform=ax.get_yaxis_transform(),
                            size=11,
                            color=ink,
                            weight="bold",
                        )
                    ax.text(
                        -0.04,
                        pos,
                        f"Batch {batch}",
                        ha="right",
                        va="center",
                        transform=ax.get_yaxis_transform(),
                        size=11 if startup else 10,
                        color=muted,
                    )
                for runtime, dy in (("steelix", -0.185), ("ort", 0.185)):
                    val = pair[runtime][field]
                    largest = max(largest, val)
                    ax.barh(pos + dy, val, height=0.31, color=colors[runtime])
                    ax.annotate(
                        f"{val:,.2f}" if field == "median_ms" else f"{val:,.1f}",
                        (val, pos + dy),
                        xytext=(5, 0),
                        textcoords="offset points",
                        va="center",
                        size=11 if startup else 10,
                        weight="bold",
                        color=ink,
                    )
                pos += 1
        ax.set_ylim(pos - 0.5, -0.5)
        ax.set_xlim(0, largest * (1.35 if startup else 1.17))
    if startup:
        # Warm calls are much shorter than startup and have their own axis.
        limit = max(ax.get_xlim()[1] for ax in axes[:2])
        for ax in axes[:2]:
            ax.set_xlim(0, limit)
    footer = (
        f"* {devices} (+ CPU for DINOv3)   ·   New process after a test run"
        if startup
        else f"{host['cpu']}   ·   {gpu}   ·   *DINOv3 uses ONNX Runtime WebGPU + CPU"
    )
    fig.text(0.014, 0.10 / height, footer, size=10, color=muted, va="bottom")
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def section(data, groups):
    title, task, _, unit, stem = MODELS[data["model"]]
    description = " · ".join(
        f"Batch {b} Steelix {pair['steelix']['backend']} {pair['steelix']['samples_per_second']:.1f} vs ONNX Runtime {pair['ort']['backend']} {pair['ort']['samples_per_second']:.1f} {unit.lower()}/s"
        for _, b, pair in groups
    )
    return f"""## {title} · {task}

![{description}](assets/{stem}-throughput.png)

<details>
<summary>Latency · p95 · p99 · RAM · VRAM · startup</summary>

![Time per batch in milliseconds](assets/{stem}-latency.png)

![Peak system RAM and video memory in MiB](assets/{stem}-memory.png)

![Model load, time to first result and mean time per call](assets/{stem}-startup.png)

</details>

<details>
<summary>Allocations · memory pool · accuracy</summary>

**Rust heap only.** ONNX Runtime's native code and graphics drivers use separate allocators. Total allocations cannot be ranked from these counts.

![Rust heap requests, resizes, frees and bytes per call](assets/{stem}-allocations.png)

![ONNX Runtime native CPU pool requests and expansions](assets/{stem}-arena.png)

![Maximum and mean absolute errors and values outside tolerance](assets/{stem}-accuracy.png)

</details>"""


def document(results):
    data = results[0][0]
    host, rev, m = data["host"], data["revision"], data["methodology"]
    version = data["ort_build"].split("git-branch=")[-1].split(",")[0]
    sections = "\n\n".join(section(*result) for result in results)
    checked = sum(len(item["checks"]) for item, _ in results)
    passed = sum(
        not any(out["outside_tolerance"] for out in c["outputs"])
        for item, _ in results
        for c in item["checks"]
    )
    return f"""# Steelix vs ONNX Runtime

![Throughput by model, execution backend and batch size](assets/performance-overview.png)

**{passed}/{checked} output checks passed.** DINOv3 pairs ONNX Runtime (ORT) WebGPU + CPU with Steelix {backend_name("steelix", "wgpu", host["steelix_gpu"])}.

[Load and warm result](#model-load-times) · [p95 and p99](#warm-latency) · [Batching](#batching) · [All metrics](#all-metrics) · [Perch v2](#perch-v2--bird-audio)

[Hub models](hub.md) · [Trials (CSV)](performance-comparison.csv) · [Raw samples (JSON)](performance-comparison.json) · [Reproduce](#reproduce)

## Model load times

![Load, first result including loading and median warm result in milliseconds. Lower is better.](assets/performance-load-times.png)

## Warm latency

![Median, p95 and p99 milliseconds per batch after warm-up](assets/performance-latency.png)

## Batching

Each bar compares a runtime to its own batch 1. [Top chart](#steelix-vs-onnx-runtime) shows absolute speed.

![Throughput gain at batch 4](assets/performance-batching.png)

![Throughput gain at batch 8](assets/performance-batching-8.png)

## All metrics

![Which runtime leads in each case, including ties and missing data](assets/performance-by-metric.png)

**Rust allocations cover different scopes.** ONNX Runtime’s native allocations and driver activity are outside these counters. Total allocations remain unverified.

{sections}

<details>
<summary>Hardware, inputs and measurement method · {data["created_utc"][:10]}</summary>

| Setting | Details |
| --- | --- |
| System | {host["cpu"]} · {m["threads"]} threads · {host["platform"]} |
| Steelix [`{rev[:7]}`](https://github.com/boquila/steelix/commit/{rev}) | WGPU · {host["steelix_gpu"]} |
| ONNX Runtime `{version}` | WebGPU · {host["ort_gpu"]} · graphics API unreported. CPU fallback allowed only for DINOv3. |
| Batch setup | Steelix fixes input dimensions at load time. ONNX Runtime uses the original dynamic dimensions for DINOv3 and Perch. |
| YOLO26n-seg | 640 × 640 RGB. Dense detections and mask prototypes, before ranking. Batches 4 and 8 use temporary copies with updated batch dimensions, reshape and resize constants. |
| DINOv3 ViT-S/16 | 224 × 224 RGB, ImageNet normalization. Original Hub model produces 384 numbers describing each image. |
| Perch v2 | Original Hub model. Five-second mono clips at 32 kHz. Three from `bird.mp3`, four from `audio.mp3` and one from `combined.mp3`. |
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
| Photos and audio | [BoquilaHub test assets](https://github.com/boquila/boquilahub/tree/main/tests/assets) in `../boquilahub/tests/assets` |
| Hub models | [DINOv3](https://huggingface.co/boquila/dino/resolve/main/dinov3-vits16.bq) and [Perch v2](https://huggingface.co/boquila/perch/resolve/main/perch-v2.bq) in `../boquilahub/models` |
| YOLO26n-seg | [Weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) in `target/suite/`. Export with Ultralytics 8.4.90 and ONNX Slim 0.1.94. |

```sh
python -m pip install numpy onnx onnxruntime pillow matplotlib ultralytics==8.4.90 onnxslim==0.1.94
python -c "from ultralytics import YOLO; YOLO('target/suite/yolo26n-seg.pt').export(format='onnx',opset=19,imgsz=640,device='cpu',batch=1,simplify=True,end2end=False)"
python tools/benchmark_performance.py
```

| Check | Command |
| --- | --- |
| Check outputs only | `python tools/benchmark_performance.py --probe` |
| Redraw with Matplotlib | `python tools/benchmark_performance.py --render docs/performance-comparison.json` |
| Check the live Hub model list, then list losses, ties and unresolved comparisons | `python tools/performance_gate.py` blocks on losses, ties above zero and missing measurements. It reports zero allocation ties and verified low-score CAI differences separately. |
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
        plots(model, groups, assets)
        rows.extend(trials)
    performance_gate.chart(results, MODELS, assets / "performance-by-metric.png")
    overview(results, assets / "performance-overview.png")
    api = backend_name("steelix", "wgpu", results[0][0]["host"]["steelix_gpu"])
    for batch, suffix in [(4, ""), (8, "-8")]:
        batch_scaling.chart(
            batch_scaling.suite_scaling(results, MODELS, batch),
            batch,
            api,
            assets / f"performance-batching{suffix}.png",
        )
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
