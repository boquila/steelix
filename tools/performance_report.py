"""Render the comparison from raw records without running model inference."""

import csv
import json
from math import ceil
from statistics import median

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
        1, len(columns), figsize=(12, 4.5 if speed else 4.1), squeeze=False
    )
    axes = grid[0]
    fig.subplots_adjust(left=0.25, right=0.985, top=0.69, bottom=0.10, wspace=0.25)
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
    from matplotlib.patches import FancyBboxPatch

    ink, muted = "#172633", "#435568"
    fig, ax = plt.subplots(figsize=(12, 4.5))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.97)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def label(x, y, t, size=10, color=ink, bold=False, left=False):
        ax.text(
            x,
            y,
            t,
            ha="left" if left else "center",
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
        )

    host = results[0][0]["host"]
    api = backend_name("steelix", "wgpu", host["steelix_gpu"])
    gpu = host["steelix_gpu"].rsplit(" (", 1)[0]
    title = "Model load and first result" if startup else "Steelix vs ONNX Runtime"
    measure = (
        "Steelix vs ONNX Runtime   ·   Milliseconds ↓"
        if startup
        else "Throughput ↑   ·   Images or 5-second clips per second"
    )
    label(0, 39.6, title, 17, bold=True, left=True)
    label(76, 39.6, measure, 11, muted)
    label(
        0,
        35.6,
        "Load includes device setup   ·   First result includes loading   ·   New process after a test run   ·   Lower is better"
        if startup
        else f"{host['cpu']}   ·   {gpu}   ·   Batch = inputs processed together",
        10,
        muted,
        left=True,
    )
    label(41, 31.4, "CPU", 12, bold=True)
    label(80, 31.4, f"{api} vs WebGPU*", 12, bold=True)
    for j in range(4):
        label(31.25 + 19.5 * j, 28.6, f"Batch {results[0][1][j][1]}", 10, muted)
    for i, (data, groups) in enumerate(results):
        title, task, _, _, _ = MODELS[data["model"]]
        y = 23.2 - 7.7 * i
        if startup:
            label(0.2, y + 2.55, title, 11, bold=True, left=True)
            label(0.2, y + 0.15, "Load", 10, muted, left=True)
            label(0.2, y - 2.25, "First result", 10, muted, left=True)
        else:
            label(0.2, y + 1.25, title, 12, bold=True, left=True)
            label(0.2, y - 1.25, task, 10, muted, left=True)
        for j, (_, _, pair) in enumerate(groups):
            x = 31.25 + 19.5 * j
            fields = (
                [("load_ms", y + 0.15), ("load_first_ms", y - 2.25)]
                if startup
                else [("samples_per_second", y)]
            )
            for field, cy in fields:
                a, b = (pair[key][field] for key in RUNTIMES)
                faster = a < b if startup else a > b
                color, fg = ("#d7f9e3", "#126239") if faster else ("#eae8ff", "#443888")
                height = 2.05 if startup else 6.7
                ax.add_patch(
                    FancyBboxPatch(
                        (x - 9.15, cy - height / 2),
                        18.3,
                        height,
                        boxstyle="round,pad=0.07,rounding_size=0.5",
                        fc=color,
                        ec="none",
                    )
                )
                label(
                    x,
                    cy if startup else cy + 1.2,
                    f"{a:.1f}  vs  {b:.1f}",
                    10 if startup else 11,
                    bold=True,
                )
                if not startup:
                    label(x, y - 1.35, f"Steelix {a / b - 1:+.1%}", 10, fg)
    label(
        0,
        1.5,
        "Green = Steelix faster    ·    Purple = ONNX Runtime faster    ·    *DINOv3 uses ONNX Runtime WebGPU + CPU",
        10,
        muted,
        left=True,
    )
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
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

**{passed}/{checked} output checks passed.** DINOv3 uses ONNX Runtime (ORT) WebGPU + CPU like BoquilaHub. Steelix runs it on WGPU alone.

[Hub models](hub.md) · [Trials (CSV)](performance-comparison.csv) · [Raw samples (JSON)](performance-comparison.json) · [Reproduce](#reproduce)

## Model load times

![Median time in milliseconds to load each model and get its first prediction. Lower is better.](assets/performance-load-times.png)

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
| YOLO26n-seg | 640 × 640 RGB. Dense detections and mask prototypes, before ranking. Batch 4 changes batch dimensions and reshape and resize constants in a temporary copy. |
| DINOv3 ViT-S/16 | 224 × 224 RGB, ImageNet normalization. Original Hub model produces 384 numbers describing each image. |
| Perch v2 | Original Hub model. Five-second mono clips at 32 kHz. Three clips from `bird.mp3` and one from `audio.mp3`. |
| Images | `img.jpg`, then `embed/2.jpg`, `embed/3.jpg`, `embed/4.jpg` for batch 4. |
| Accuracy | Each input separately on the original ONNX graph with Python ONNX Runtime {data["reference"]} CPU. Check names, shapes and every value. |
| Tolerance | Absolute error ≤ `0.0001 + 0.0001 × abs(reference)`. Mean error shows the largest mean absolute error across outputs. |
| Timing | {m["repeats"]} fresh processes per case, alternating runtime order. {m["warmup"]} warm-ups then {m["runs"]} calls each. Other apps were running. |
| Scope | Preloaded 32-bit input through raw outputs in system memory, including transfers. Excludes media decoding, preprocessing and mask reconstruction. |
| Statistics | Median across trials. Throughput divides inputs by loop time. p95 and p99 use nearest rank within each trial. |
| Startup | Model read, session and device setup. Accuracy runs prime driver caches. |
| RAM | Windows peak working set including startup. Separate pass with 40 calls after warm-up. |
| VRAM | Process-local video memory across adapters via DXGI. Sampling every 5 ms can miss short peaks. |
| Rust allocations | Separate build, all threads. 0.01 means one request in 100 calls. Steelix WGPU includes command recording. |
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
| Check the live Hub model list, then list losses, ties and unresolved comparisons | `python tools/performance_gate.py` exits nonzero until every applicable metric is better and the Hub checks pass. |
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
    overview(results, assets / "performance-load-times.png", startup=True)
    with (docs / f"{STEM}.csv").open("w", encoding="utf-8", newline="") as file:
        fields = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(file, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (docs / f"{STEM}.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (docs / f"{STEM}.md").write_text(document(results), encoding="utf-8", newline="\n")
