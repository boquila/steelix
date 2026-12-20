"""Render the comparison from raw records without running model inference."""

import csv
import json
from math import ceil
from statistics import median

RUNTIMES = {"steelix": "Steelix", "ort": "ONNX Runtime"}
DEVICES = {"cpu": "CPU", "wgpu": "GPU"}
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
        "model": "yolo11n-seg",
        "device": DEVICES[r["backend"]],
        "backend": backend_name(r["runtime"], r["backend"], r["device"]),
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
            images_per_second=count * r["batch"] * 1e9 / r["elapsed_ns"],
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
                        "images_per_second",
                        "median_ms",
                        "mean_ms",
                        "p95_ms",
                        "p99_ms",
                        "load_ms",
                        "load_first_ms",
                    )
                }
                s["range"] = [
                    min(t["images_per_second"] for t in timing),
                    max(t["images_per_second"] for t in timing),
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
    speed = columns[0][0] == "images_per_second"
    fig, grid = plt.subplots(
        1, len(columns), figsize=(12, 4.5 if speed else 4.1), squeeze=False
    )
    axes = grid[0]
    fig.subplots_adjust(left=0.215, right=0.985, top=0.69, bottom=0.10, wspace=0.25)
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
                    ax.text(
                        -0.025,
                        y,
                        f"{metrics['backend']} · batch {batch}",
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
            ax.set_xlim(0, largest * (1.55 if len(columns) >= 3 or speed else 1.32))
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
            boxes, masks = checks[key, batch, runtime]
            metrics.update(
                box_error=boxes["max_abs"],
                mask_error=masks["max_abs"],
                outside=boxes["outside_tolerance"] + masks["outside_tolerance"],
            )

    def draw(name, title, caption, columns, **options):
        chart(
            groups, columns, title, caption, assets / f"inference-{name}.png", **options
        )

    host = data["host"]
    gpu = host["steelix_gpu"].rsplit(" (", 1)[0]
    draw(
        "throughput",
        "YOLO11n-seg  ·  Images per second  ↑",
        f"{host['cpu']}  ·  {gpu}  ·  640 × 640 pixels",
        [
            (
                "images_per_second",
                "Higher is better   ·   Median (range)   ·   % change vs ONNX Runtime",
                ".1f",
            )
        ],
    )
    draw(
        "latency",
        "Time per batch  ↓  Lower is better",
        "Includes transfers  ·  95% of calls finished within the p95 time and 99% within the p99 time",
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
        "Rust heap activity per call",
        "Average over 100 calls  ·  ONNX Runtime counts cover the Rust binding only  ·  Native and driver allocations excluded",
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
        "ONNX Runtime memory pool",
        "Native CPU pool activity per call  ·  Requests can reuse existing space  ·  WebGPU device counters unavailable",
        [
            ("ort_cpu_NumAllocs_per_call", "Requests", ",.2f"),
            ("ort_cpu_NumArenaExtensions_per_call", "Expansions", ",.2f"),
        ],
        runtimes=("ort",),
    )
    draw(
        "accuracy",
        "Output errors  ↓  Lower is better",
        "Compared with the original model running one image at a time in Python ONNX Runtime on CPU",
        [
            ("box_error", "Max abs · detections", ".6g"),
            ("mask_error", "Max abs · mask prototypes", ".6g"),
            ("outside", "Values outside tolerance", ",d"),
        ],
    )


def speed_plot(groups):
    descriptions = []
    for _, batch, pair in groups:
        a, b = pair.values()
        descriptions.append(
            f"Batch {batch}: Steelix {a['backend']} {a['images_per_second']:.1f} vs ONNX Runtime {b['backend']} {b['images_per_second']:.1f} images/s"
        )
    return f"![{'. '.join(descriptions)}](assets/inference-throughput.png)"


def document(data, groups):
    host, rev, m = data["host"], data["revision"], data["methodology"]
    version = data["ort_build"].split("git-branch=")[-1].split(",")[0]
    return f"""# Steelix vs ONNX Runtime

**YOLO11n-seg · 640 × 640 · {data["created_utc"][:10]}**

{speed_plot(groups)}

![Median, p95 and p99 per batch in milliseconds.](assets/inference-latency.png)

![Peak system RAM and GPU memory in MiB.](assets/inference-memory.png)

![Load time, time to first result and average prediction time.](assets/inference-startup.png)

## Allocations

**Rust counts only.** ONNX Runtime's native code and GPU drivers use separate allocators. These counts cannot rank total allocations.

![Rust heap allocations, resizes, frees and bytes per call.](assets/inference-allocations.png)

<details>
<summary>How to read allocations · ONNX Runtime native counters</summary>

| Counter | What it counts |
| --- | --- |
| New allocations | Heap requests averaged over 100 calls. 0.01 means one request in 100 calls. |
| Steelix WGPU | Includes command recording. Image and model buffers are reused. |
| ONNX Runtime Rust | Covers the Rust binding only. |
| ONNX Runtime arena | Requests to the native memory pool. It can reuse existing space. |

![Native CPU pool requests and expansions for ONNX Runtime CPU and WebGPU.](assets/inference-arena.png)

</details>

## Accuracy

![Maximum absolute errors and number of output values outside tolerance.](assets/inference-accuracy.png)

<details>
<summary>Hardware and methodology</summary>

| Setting | Details |
| --- | --- |
| System | {host["cpu"]} · {m["threads"]} threads · {host["platform"]} |
| Steelix [`{rev[:7]}`](https://github.com/boquila/steelix/commit/{rev}) | WGPU · {host["steelix_gpu"]} |
| ONNX Runtime `{version}` | WebGPU execution provider · {host["ort_gpu"]} · CPU fallback disabled · underlying graphics API unreported |
| Model | BoquilaHub YOLO11n-seg · opset 19 · 32-bit floats |
| 1 image | Original model and `img.jpg` |
| 4 images | Adds `embed/2.jpg`, `embed/3.jpg`, `embed/4.jpg`. A temporary copy changes only batch dimensions and reshape constants. |
| Reference | Each photo separately on the original model with Python ORT {data["reference"]} CPU. Check names, shapes and every output value. |
| Tolerance | Absolute error ≤ `0.0001 + 0.0001 × abs(reference)` |
| Timing | {m["repeats"]} fresh processes per runtime and workload, alternating order. {m["warmup"]} warm-ups then {m["runs"]} calls per process. Other apps were running. |
| Scope | Preloaded RGB images through raw outputs in system memory, including GPU transfers. Excludes image processing and mask reconstruction. |
| Statistics | Median across trials. Typical time is the median within each trial. p95 and p99 use nearest rank. Throughput divides images by total loop time. |
| Startup | Model file read, session creation and device setup. Output checks prime driver caches before timing. |
| RAM | Windows peak process working set, including startup. Separate pass with 40 calls after warm-up. |
| GPU memory | DXGI local usage for the process across adapters, sampled every 5 ms at best. Short peaks may be missed. |
| Allocations | Separate build with Rust heap counters across all threads. Native ORT pool counters use `AllocatorGetStats`. |

</details>

## Reproduce

[Trial data (CSV)](performance-comparison.csv) · [Raw samples (JSON)](performance-comparison.json) · [Benchmark code](../tools/benchmark)

Use Python 3.11+, Rust, a WebGPU-capable ORT build and the BoquilaHub test assets.

```sh
python -m pip install numpy onnx onnxruntime pillow matplotlib
python tools/benchmark_performance.py --assets ../boquilahub/tests/assets
```

Rebuild the report from saved samples with `python tools/benchmark_performance.py --render docs/performance-comparison.json`.
"""


def publish(data, docs):
    rows = [trial_row(t) for t in data["trials"]]
    groups = summarize(data, rows)
    assets = docs / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    plots(data, groups, assets)
    with (docs / f"{STEM}.csv").open("w", encoding="utf-8", newline="") as file:
        fields = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(file, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (docs / f"{STEM}.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (docs / f"{STEM}.md").write_text(
        document(data, groups), encoding="utf-8", newline="\n"
    )
