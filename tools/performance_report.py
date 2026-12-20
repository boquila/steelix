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


def chart(groups, columns, title, caption, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    colors = {"steelix": "#33DA72", "ort": "#5754a5"}
    fig, axes = plt.subplots(1, len(columns), figsize=(11.2, 3.8))
    fig.subplots_adjust(left=0.21, right=0.99, top=0.69, bottom=0.10, wspace=0.18)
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
        for i, (_, batch, pair) in enumerate(groups):
            for runtime, offset in zip(RUNTIMES, (-0.18, 0.18)):
                y = i + offset
                if ax is axes[0]:
                    ax.text(
                        -0.04,
                        y,
                        f"{pair[runtime]['backend']} · batch {batch}",
                        transform=ax.get_yaxis_transform(),
                        va="center",
                        ha="right",
                        color="#354659",
                        size=9,
                    )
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


def winners(a, b, fmt, unit="", higher=False):
    """Bold the better displayed value. Leave ties and missing data unranked."""
    cells = [DASH if v is None else f"{v:{fmt}}{unit}" for v in (a, b)]
    if None not in (a, b) and cells[0] != cells[1]:
        i = 0 if (a > b) == higher else 1
        cells[i] = f"**{cells[i]}**"
    return cells


def row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def overview(groups):
    lines = [
        "| Images at once | Steelix backend | Images/s ↑ | ONNX Runtime backend | Images/s ↑ | Steelix change |",
        "| ---: | --- | ---: | --- | ---: | ---: |",
    ]
    for _, batch, pair in groups:
        a, b = [v["images_per_second"] for v in pair.values()]
        left, right = winners(a, b, ".1f", higher=True)
        lines.append(
            row(
                batch,
                pair["steelix"]["backend"],
                left,
                pair["ort"]["backend"],
                right,
                f"{a / b - 1:+.1%}",
            )
        )
    return "\n".join(lines)


def scorecard(groups, batch):
    pairs = [p for _, n, p in groups if n == batch]
    lines = [
        f"## {batch} image{'s' if batch > 1 else ''} per call",
        "",
        row(
            "Lower is better ↓",
            *(
                f"{name} {s['backend']}"
                for pair in pairs
                for name, s in zip(("Steelix", "ORT"), pair.values())
            ),
        ),
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label, fmt, unit in [
        ("median_ms", "Typical time", ".2f", " ms"),
        ("p95_ms", "95% finish within (p95)", ".2f", " ms"),
        ("p99_ms", "99% finish within (p99)", ".2f", " ms"),
        ("load_first_ms", "Startup to first result", ".2f", " ms"),
        ("ram", "Peak RAM", ".1f", " MiB"),
        ("vram", "Peak GPU memory", ".1f", " MiB"),
    ]:
        cells = []
        for pair in pairs:
            cells.extend(winners(pair["steelix"][key], pair["ort"][key], fmt, unit))
        lines.append(row(label, *cells))
    return "\n".join(lines)


def document(data, groups):
    host, rev, m = data["host"], data["revision"], data["methodology"]
    version = data["ort_build"].split("git-branch=")[-1].split(",")[0]
    lines = [
        f"""# Steelix vs ONNX Runtime

**YOLO11n-seg · 640 × 640 · {data["created_utc"][:10]}**

Bold wins within each device. ORT means ONNX Runtime.

{overview(groups)}

{scorecard(groups, 1)}

{scorecard(groups, 4)}

## Memory allocations per call

**Rust counts only.** ORT's native code and GPU drivers use separate allocators, so these counts cannot rank total allocations.

| Backend | Images | Runtime | New allocations | Resizes | Frees | Bytes allocated |
| --- | ---: | --- | ---: | ---: | ---: | ---: |"""
    ]
    for _, batch, pair in groups:
        for name, metrics in pair.items():
            a = metrics["alloc"]
            cells = [
                f"{a[f'rust_{key}_per_call']:,.2f}".rstrip("0").rstrip(".")
                for key in (
                    "allocations",
                    "reallocations",
                    "deallocations",
                    "bytes_allocated",
                )
            ]
            lines.append(row(metrics["backend"], batch, RUNTIMES[name], *cells))
    lines.append("""
<details>
<summary>How to read allocations · ORT native counters</summary>

| Counter | What it counts |
| --- | --- |
| New allocations | Requests for heap memory, averaged over 100 calls. 0.01 means one request in 100 calls. |
| Steelix WGPU | Includes command recording. Image and model buffers are reused. |
| ORT Rust | Covers the Rust binding only. |
| ORT arena | Requests to the native memory pool. It can reuse existing space. |
| — | Unavailable or inapplicable. ORT WebGPU supplied no native allocation counts. |

| ORT backend | Images | CPU pool requests per call | Pool expansions per call |
| --- | ---: | ---: | ---: |""")
    for _, batch, pair in groups:
        a = pair["ort"]["alloc"]
        lines.append(
            row(
                pair["ort"]["backend"],
                batch,
                a.get("ort_cpu_NumAllocs_per_call", DASH),
                a.get("ort_cpu_NumArenaExtensions_per_call", DASH),
            )
        )
    lines.append("""
</details>

## Charts

![Typical time, p95 and p99 in milliseconds.](assets/inference-latency.png)
![Peak RAM and GPU memory in MiB.](assets/inference-memory.png)

<details>
<summary>Timing ranges and model loading</summary>

| Backend | Images | Runtime | Images/s, min–max ↑ | Mean time ↓ | Load only ↓ |
| --- | ---: | --- | ---: | ---: | ---: |""")
    for _, batch, pair in groups:
        for name, metrics in pair.items():
            lo, hi = metrics["range"]
            lines.append(
                row(
                    metrics["backend"],
                    batch,
                    RUNTIMES[name],
                    f"{lo:.1f}–{hi:.1f}",
                    f"{metrics['mean_ms']:.2f} ms",
                    f"{metrics['load_ms']:.2f} ms",
                )
            )
    lines.append("""
</details>

<details>
<summary>Output accuracy · all values checked</summary>

| Backend | Images | Runtime | Largest box output error ↓ | Largest mask output error ↓ | Values outside tolerance ↓ |
| --- | ---: | --- | ---: | ---: | ---: |""")
    for c in data["checks"]:
        d, p = c["outputs"]
        lines.append(
            row(
                backend_name(c["runtime"], c["backend"], host[c["runtime"] + "_gpu"]),
                c["batch"],
                RUNTIMES[c["runtime"]],
                f"{d['max_abs']:.6g}",
                f"{p['max_abs']:.6g}",
                d["outside_tolerance"] + p["outside_tolerance"],
            )
        )
    lines.append(f"""
</details>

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

    readme = docs.parent / "README.md"
    if readme.exists():
        before, start, body = readme.read_text(encoding="utf-8-sig").partition(
            "<!-- speed:start -->"
        )
        _, end, after = body.partition("<!-- speed:end -->")
        if start and end:
            host = data["host"]
            hardware = (
                f"{host['cpu']} · {host['steelix_gpu'].rsplit(' (', 1)[0]} · 640 × 640"
            )
            readme.write_text(
                f"{before}{start}\n{hardware}\n\n{overview(groups)}\n\n{end}{after}",
                encoding="utf-8",
                newline="\n",
            )
