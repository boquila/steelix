"""Render the comparison from raw records without running model inference."""

import csv
import json
from math import ceil
from statistics import median

RUNTIMES = {"steelix": "Steelix", "ort": "ONNX Runtime"}
DEVICES = {"cpu": "CPU", "wgpu": "GPU"}
STEM = "performance-comparison"
DASH = "—"


def percentile(values, p):
    return sorted(values)[ceil(len(values) * p / 100) - 1]


def trial_row(record):
    r = record
    samples = r["latency_ns"]
    count = len(samples)
    row = {
        "model": "yolo11n-seg",
        "backend": r["backend"],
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
    for backend, device_name in DEVICES.items():
        for batch in m["batch_sizes"]:
            pair = {}
            for runtime in RUNTIMES:
                selected = [
                    r
                    for r in rows
                    if (r["runtime"], r["backend"], r["batch"])
                    == (runtime, backend, batch)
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
                s["alloc"] = alloc
                pair[runtime] = s
            groups.append((device_name, batch, pair))
    return groups


def chart(groups, columns, title, caption, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    colors = {"steelix": "#33DA72", "ort": "#5754a5"}
    fig, axes = plt.subplots(1, len(columns), figsize=(11.2, 3.8))
    fig.subplots_adjust(left=0.16, right=0.99, top=0.69, bottom=0.10, wspace=0.18)
    fig.text(0.017, 0.95, title, size=16, weight="bold", va="top", color="#172633")
    fig.text(0.017, 0.825, caption, size=10.5, va="top", color="#354659")
    fig.legend(
        handles=[Patch(color=c, label=RUNTIMES[k]) for k, c in colors.items()],
        loc="upper right",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.99, 0.98),
    )
    for ax, (field, heading) in zip(axes, columns):
        ax.set_title(heading, loc="left", weight="bold", size=10, pad=9)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_ylim(len(groups) - 0.5, -0.5)
        ax.grid(axis="x", color="#e2e8eb", lw=0.7)
        ax.tick_params(length=0, labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_yticks([])
        largest = 0
        for i, (device, batch, pair) in enumerate(groups):
            if ax is axes[0]:
                ax.text(
                    -0.04,
                    i,
                    f"{device} · batch {batch}",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="right",
                    color="#354659",
                    size=10,
                )
            for runtime, offset in zip(RUNTIMES, (-0.18, 0.18)):
                y = i + offset
                v = pair[runtime][field]
                if v is not None:
                    ax.barh(y, v, height=0.30, color=colors[runtime])
                    largest = max(v, largest)
                label = DASH if v is None else f"{v:.2f}"
                ax.annotate(
                    label,
                    (v or 0, y),
                    (3, 0),
                    textcoords="offset points",
                    va="center",
                    size=8,
                )
        ax.set_xlim(0, max(1, largest) * 1.32)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def document(data, groups):
    host = data["host"]
    rev = data["revision"]
    method = data["methodology"]
    version = data["ort_build"].split("git-branch=")[-1].split(",")[0]
    trials = method["repeats"]
    runs = method["runs"]
    warmup = method["warmup"]
    threads = method["threads"]
    lines = [
        f"""# Steelix vs ONNX Runtime

We compared [Steelix `{rev[:7]}`](https://github.com/boquila/steelix/commit/{rev}) and ONNX Runtime `{version}` on {data["created_utc"][:10]}. The [benchmark](../tools/benchmark) ran FP32 inference on {host["cpu"]} under {host["platform"]}. Steelix selected {host["steelix_gpu"]}. ORT reported {host["ort_gpu"]} for WebGPU. Other processes were active on this workstation. Their load was unmeasured.

[Inference](#inference) · [Latency](#latency-by-batch-size) · [Memory](#peak-memory) · [Allocations](#allocations-per-inference) · [Reference checks](#reference-checks) · [Trial data (CSV)](performance-comparison.csv) · [Raw measurements (JSON)](performance-comparison.json) · [Reproduce](#reproduce-the-comparison)

## Inference

### YOLO11n-seg throughput by batch size

Both runtimes used the same predecoded 640 × 640 RGB tensors and returned detections and mask prototypes to CPU memory. GPU runs used Steelix WGPU and the ORT WebGPU execution provider with CPU fallback disabled. CPU runs used {threads} threads. Each runtime processed one batch at a time.

Each cell shows median throughput across {trials} trials and the minimum–maximum range. Change compares Steelix with ONNX Runtime. Higher throughput is better.

| Device | Batch | Task · model | Steelix img/s | ONNX Runtime img/s | Change |
| --- | ---: | --- | ---: | ---: | ---: |"""
    ]
    for dev, b, pair in groups:
        a, o = pair.values()

        def rate(v):
            lo, hi = v["range"]
            return f"{v['images_per_second']:.1f}<br>({lo:.1f}–{hi:.1f})"

        diff = a["images_per_second"] / o["images_per_second"] - 1
        lines.append(
            f"| {dev} | {b} | Instance segmentation · `yolo11n-seg` | {rate(a)} | {rate(o)} | {diff:+.1%} |"
        )
    lines.append(f"""
### Latency by batch size

Each trial used a fresh process, {warmup} warm-ups and {runs} synchronous predictions. Framework order alternated between trials. Each column reports the median of the trial results. p95 and p99 use the nearest rank within a trial. Latency is per batch, including GPU transfers. Lower is better.

| Device | Batch | Framework | Median | Mean | p95 | p99 | Load | Load + first |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |""")
    for dev, b, pair in groups:
        for k, r in pair.items():
            cells = " | ".join(
                f"{r[f]:.2f} ms"
                for f in (
                    "median_ms",
                    "mean_ms",
                    "p95_ms",
                    "p99_ms",
                    "load_ms",
                    "load_first_ms",
                )
            )
            lines.append(f"| {dev} | {b} | {RUNTIMES[k]} | {cells} |")
    lines.append("""
![Median, p95 and p99 latency per batch in milliseconds.](assets/inference-latency.png)

Load includes session creation, model file I/O, graph preparation and device setup. Load + first ends when both first outputs are available on the host. A parity run primes driver caches before the trials. Throughput divides images by elapsed time for the whole measured loop. Image decoding, resizing, NMS and mask reconstruction are excluded.

### Peak memory

Each runtime ran a separate memory pass including startup and 40 measured calls. RAM is the Windows process peak working set. VRAM is the sampled peak of DXGI process-local GPU memory summed across adapters, with a 5 ms target polling interval. Brief spikes between samples may be missed. A dash indicates a CPU-only run or an unavailable counter.

| Device | Batch | Steelix RAM | ONNX Runtime RAM | Steelix VRAM | ONNX Runtime VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |""")
    for dev, b, pair in groups:
        cells = " | ".join(
            f"{s[k]:.1f} MiB" if s[k] is not None else DASH
            for k in ("ram", "vram")
            for s in pair.values()
        )
        lines.append(f"| {dev} | {b} | {cells} |")
    lines.append("""
![Peak process RAM and local GPU memory in MiB.](assets/inference-memory.png)

### Allocations per inference

A separate instrumented build counted Rust heap activity across all threads over 100 warm calls. Each row gives the average per batch. These counts cover Steelix and WGPU's Rust code, or the Rust ORT binding. Native ORT, Dawn and driver heap activity is outside the Rust allocator. The columns have different coverage across frameworks.

| Device | Batch | Framework | Rust allocs | Reallocs | Frees | Bytes allocated | ORT CPU arena requests | Arena extensions |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |""")
    for dev, b, pair in groups:
        for k, r in pair.items():
            a = r["alloc"]
            fields = [
                "rust_allocations",
                "rust_reallocations",
                "rust_deallocations",
                "rust_bytes_allocated",
                "ort_cpu_NumAllocs",
                "ort_cpu_NumArenaExtensions",
            ]
            cells = " | ".join(
                f"{a[f + '_per_call']:,.2f}" if f + "_per_call" in a else DASH
                for f in fields
            )
            lines.append(f"| {dev} | {b} | {RUNTIMES[k]} | {cells} |")
    lines.append(f"""
ORT arena requests and extensions come from changes in native `AllocatorGetStats` counters. An arena request can reuse storage. The WebGPU allocator supplied no per-request counts. A dash denotes an unavailable or inapplicable metric. Steelix preallocates tensors and staging buffers. WGPU still allocates command metadata per call.

### Reference checks

Batch 1 used the original BoquilaHub opset 19 export and `img.jpg`. Batch 4 added `embed/2.jpg`, `embed/3.jpg` and `embed/4.jpg`. The benchmark adjusts the batch dimensions of the FP32 tensors and constant reshape targets in a temporary copy. It compares every image against an independent batch-1 prediction using the original model and Python ORT {data["reference"]} CPU. The allowed absolute error is `1e-4 + 1e-4 × abs(reference)`.

| Device | Batch | Framework | Max abs · detections | Max abs · prototypes | Outside tolerance |
| --- | ---: | --- | ---: | ---: | ---: |""")
    for c in data["checks"]:
        d, p = c["outputs"]
        lines.append(
            f"| {DEVICES[c['backend']]} | {c['batch']} | {RUNTIMES[c['runtime']]} | {d['max_abs']:.6g} | {p['max_abs']:.6g} | {d['outside_tolerance'] + p['outside_tolerance']} |"
        )
    lines.append("""
## Reproduce the comparison

Run from the Steelix root on a machine with a WebGPU-capable ORT build. Supply the BoquilaHub test assets directory containing the model and photos. The JSON records binary, model and input digests, individual timings and counter snapshots.

```sh
python -m pip install numpy onnx onnxruntime pillow matplotlib
python tools/benchmark_performance.py --assets ../boquilahub/tests/assets
```

To regenerate the Markdown, CSV and charts from saved trials alone, run `python tools/benchmark_performance.py --render docs/performance-comparison.json`. The benchmark tools live in their own Cargo package. Only the allocation build installs a counting allocator.
""")
    return "\n".join(lines)


def publish(data, docs):
    rows = [trial_row(t) for t in data["trials"]]
    groups = summarize(data, rows)
    assets = docs / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    chart(
        groups,
        [("median_ms", "Median · ms"), ("p95_ms", "p95 · ms"), ("p99_ms", "p99 · ms")],
        "Inference latency",
        "YOLO11n-seg · 640 px · FP32 · host inputs and outputs",
        assets / "inference-latency.png",
    )
    chart(
        groups,
        [("ram", "Peak RAM · MiB"), ("vram", "Peak local GPU memory · MiB")],
        "Inference memory",
        "YOLO11n-seg · 640 px · separate memory pass including startup",
        assets / "inference-memory.png",
    )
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
