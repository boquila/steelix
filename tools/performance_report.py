"""Render the comparison from raw records without running model inference."""

import csv
import json
from math import ceil
from statistics import median

import batch_scaling
import heap_counts
import latency_plot
import performance_gate
from study import SPECIESNET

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
    SPECIESNET: ("SpeciesNet v4.0.0a", "Animal classification", "480 × 480 pixels", "Images", SPECIESNET),
    "dinov3-vits16": (
        "DINOv3 ViT-S/16",
        "Image embeddings",
        "224 × 224 pixels",
        "Images",
        "dinov3-vits16",
    ),
    "perch-v2": ("Perch v2", "5 s of bird audio", "5 seconds at 32 kHz", "Clips", "perch-v2"),
    "embeddinggemma-300m": (
        "EmbeddingGemma 300M",
        "128 tokens",
        "128 tokens",
        "Passages",
        "embeddinggemma-300m",
    ),
}
STEM = "performance-comparison"
DASH = "—"


def cpu_setup(host):
    note = "The thread count applies to inference. Setup can use additional workers."
    if host["platform"].startswith("Windows") and not host.get("affinity_disabled"):
        note += (
            " Steelix prefers separate cores sharing one cache."
            " ONNX Runtime uses its default placement."
        )
    return note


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
    if (
        not count
        or any(type(t) is not int or t <= 0 for t in samples)
        or type(r["elapsed_ns"]) is not int
        or r["elapsed_ns"] < sum(samples)
        or not 0 < r["load_ns"] <= r["load_first_ns"]
    ):
        raise ValueError("Invalid benchmark timings")
    row = {
        "model": r["model"],
        "device": DEVICES[r["backend"]],
        "backend": backend_name(r["runtime"], r["backend"], r["device"])
        + (" + CPU" if r["cpu_fallback_allowed"] else ""),
        "batch": r["batch"],
        "runtime": r["runtime"],
        "measurement": r["mode"],
        "trial": r["trial"],
        "calls": count,
        "inputs_processed": count * r["batch"],
    }
    if "webgpu_api" in r:
        row["webgpu_api"] = r["webgpu_api"]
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
        row.update(heap_counts.counts(a.get("heap"), count))
        if a.get("total_allocations") is not None:
            # Neither the Rust allocator nor ORT arena statistics cover all
            # native code. An unverified total cannot stand in for a collector.
            raise ValueError("Unverified process allocation count")
        # WebGPU NumAllocs drops on Free. The raw snapshots are useful for
        # live buffers, but only CPU arena counters give cumulative requests.
        before = (a["native_before"] or {}).get("cpu") or {}
        after = (a["native_after"] or {}).get("cpu") or {}
        deltas = {}
        for field in (
            "NumAllocs",
            "NumArenaExtensions",
            "NumArenaShrinkages",
            "NumReserves",
        ):
            if field in before and field in after:
                deltas[field] = int(after[field]) - int(before[field])
                row[f"ort_cpu_{field}_per_call"] = deltas[field] / count
        if len(deltas) == 4:
            # BFCArena::ShrinkMemory frees regions and decrements NumArenaExtensions.
            # Reserve allocates directly. Neither counter covers other native heaps.
            grows = deltas["NumArenaExtensions"] + deltas["NumArenaShrinkages"]
            if (
                min(
                    grows,
                    deltas["NumReserves"],
                    deltas["NumArenaShrinkages"],
                    deltas["NumAllocs"],
                )
                < 0
            ):
                raise ValueError("Invalid ONNX Runtime arena deltas")
            row["ort_cpu_backing_allocations_per_call"] = (
                grows + deltas["NumReserves"]
            ) / count
    return row


def summarize(data, rows):
    groups = []
    m = data["methodology"]
    trials = data["trials"]
    if len(trials) != len(rows) or len(rows) != len(DEVICES) * len(RUNTIMES) * len(
        m["batch_sizes"]
    ) * (m["repeats"] + 2):
        raise ValueError("Unexpected number of benchmark trials")
    windows = data.get("windows_webgpu")
    if windows is not None:
        performance_gate.validate_webgpu(data)
        trials = trials + windows["trials"]
        rows = rows + [trial_row(t) for t in windows["trials"]]
    for trial in trials:
        backend = trial["backend"]
        device = "CPU" if backend == "cpu" else data["host"][trial["runtime"] + "_gpu"]
        if (trial["allocation_counters"] or {}).get("heap") is not None:
            hashes = data.get("binaries", {})
            keys = ("msvc-asan", trial["runtime"] + "-heap")
            if (
                trial["mode"] != "allocations"
                or trial["allocation_counters"]["heap"].get("runtime_sha256")
                != hashes.get("msvc-asan")
                or any(
                    len(hashes.get(key, "")) != 64
                    or any(c not in "0123456789abcdef" for c in hashes[key])
                    for key in keys
                )
                or hashes.get(trial["runtime"] + "-heap")
                in {
                    hashes.get(trial["runtime"] + "-" + k)
                    for k in ("timing", "allocations")
                }
            ):
                raise ValueError("Missing or invalid Windows heap build")
        if trial["model"] != data["model"] or trial["device"] != device:
            raise ValueError("Trial model or device changed")
        if trial["cpu_fallback_allowed"] and (trial["runtime"], backend) != (
            "ort",
            "wgpu",
        ):
            raise ValueError("Invalid fallback label")
    for device_name in DEVICES.values():
        for batch in m["batch_sizes"]:
            pair = {}
            series = list(RUNTIMES)
            if device_name == "GPU" and windows:
                series.append("windows")
            for runtime in series:
                selected = [
                    r for r in rows
                    if r["device"] == device_name and r["batch"] == batch
                    and ("windows" if r.get("webgpu_api") == "d3d12" else r["runtime"]) == runtime
                ]
                timing = [r for r in selected if r["measurement"] == "timing"]
                (memory,) = [r for r in selected if r["measurement"] == "memory"]
                (alloc,) = [r for r in selected if r["measurement"] == "allocations"]
                if (
                    sorted(t["trial"] for t in timing)
                    != list(range(1, m["repeats"] + 1))
                    or any(t["calls"] != m["runs"] for t in timing)
                    or memory["trial"] != 1
                    or alloc["trial"] != 1
                    or memory["calls"] != 40
                    or alloc["calls"] != 100
                ):
                    raise ValueError("Incomplete or duplicate benchmark trials")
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
    models=MODELS,
):
    """Align the same model, backend and batch across every detail chart."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import blended_transform_factory

    ink, muted, colors = latency_plot.INK, latency_plot.MUTED, latency_plot.COLORS
    windows = latency_plot.has_windows(results)
    legends = latency_plot.legend_labels(windows)
    if windows:
        runtimes = (*runtimes, "windows")
    # One common zero is easier to read than a column of identical labels.
    # A missing counter stays visible as a dash and cannot collapse the column.
    zeros = [
        col
        for col in columns
        if all(
            row.get(col[0], row["alloc"].get(col[0])) == 0
            for _, groups in results
            for _, _, pair in groups
            for row in (pair[rt] for rt in runtimes if rt in pair)
        )
    ]
    if len(zeros) == len(columns):
        zeros = []
    columns = [c for c in columns if c not in zeros]
    count = sum(len(groups) for _, groups in results)
    api, baseline, fallback = latency_plot.gpu_backends(results, models)
    bottom = 1.03 if fallback else 0.83
    height = 1.62 + bottom + count * (0.14 + 0.2 * len(runtimes))
    fig, grid = plt.subplots(1, len(columns), figsize=(14.8, height), squeeze=False)
    axes = grid[0]
    fig.subplots_adjust(
        left=0.277,
        right=0.985,
        top=1 - 1.48 / height,
        bottom=bottom / height,
        wspace=0.16,
    )
    fig.text(
        0.014, 1 - 0.10 / height, title, size=18, weight="bold", va="top", color=ink
    )
    fig.text(0.014, 1 - 0.54 / height, caption, size=11, va="top", color=muted)
    fig.legend(
        handles=[Patch(color=colors[k], label=legends[k]) for k in runtimes],
        loc="upper right",
        ncol=len(runtimes),
        frameon=False,
        bbox_to_anchor=(0.995, 1),
        fontsize=11,
    )
    both = "steelix" in runtimes
    gpu_label = "WGPU*" if both else "WebGPU*"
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
                    data.get("plot_name", models[data["model"]][0]),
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
                        0.264,
                        pos,
                        f"{'CPU' if backend == 'CPU' else gpu_label}   ·   B{batch}",
                        ha="right",
                        va="center",
                        transform=blended_transform_factory(
                            fig.transFigure, ax.transData
                        ),
                        size=10.5,
                        color=muted,
                    )
                order = [rt for rt in runtimes if rt in pair]
                offsets, width = latency_plot.geometry(len(order))
                for runtime, offset in zip(order, offsets, strict=True):
                    y = pos + offset
                    row = pair[runtime]
                    value = row.get(field, row["alloc"].get(field))
                    label = DASH if value is None else format(value, fmt)
                    if fmt == ",.2f" and value is not None:
                        label = label.rstrip("0").rstrip(".")
                    if value is not None:
                        ax.barh(
                            y,
                            value,
                            height=width,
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
    if windows:
        baseline = "WebGPU/Vulkan and WebGPU/D3D12"
        api = "WGPU/Vulkan"
    provider = (f"Steelix {api} vs " if both else "") + f"ONNX Runtime {baseline}"
    fig.text(
        0.014,
        0.10 / height,
        f"B = batch size    ·    * {provider}"
        + "".join(f"    ·    0 {label.lower()} in every case" for _, label, _ in zeros)
        + (f"\n{fallback}" if fallback else ""),
        size=10.5,
        color=muted,
        va="bottom",
    )
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def accuracy_rows(results):
    """Show token and sentence errors separately, including all padded tokens."""
    for data, groups in results:
        checks = {
            (DEVICES[c["backend"]], c["batch"], c["runtime"]): c["outputs"]
            for c in data["checks"]
        }
        for check in data.get("windows_webgpu", {}).get("checks", []):
            checks["GPU", check["batch"], "windows"] = check["outputs"]
        parts = [(None, MODELS[data["model"]][0])]
        if data["model"] == "embeddinggemma-300m":
            parts = [
                ("last_hidden_state", "EmbeddingGemma\ntokens"),
                ("sentence_embedding", "EmbeddingGemma\nsentences"),
            ]
        for output, label in parts:
            rows = []
            for device, batch, pair in groups:
                errors = {}
                for runtime, metrics in pair.items():
                    outputs = [
                        o
                        for o in checks[device, batch, runtime]
                        if output is None or o["name"] == output
                    ]
                    errors[runtime] = dict(
                        metrics,
                        max_error=max(out["max_abs"] for out in outputs),
                        max_mean=max(out["mean_abs"] for out in outputs),
                        outside=sum(out["outside_tolerance"] for out in outputs),
                    )
                rows.append((device, batch, errors))
            yield dict(data, plot_name=label), rows


def plots(results, assets):
    chart(
        results,
        [("ram", "System RAM · MiB", ".1f"), ("vram", "Highest sampled VRAM · MiB", ".1f")],
        "Peak memory  ↓  Lower is better",
        "Includes startup    ·    A dash means unavailable or inapplicable",
        assets / "performance-memory.png",
    )
    chart(
        results,
        [
            ("asan_requests_per_call", "Requests including resizes", ",.2f"),
            ("asan_frees_per_call", "Frees", ",.2f"),
            ("asan_requested_bytes_per_call", "Bytes requested", ",.2f"),
        ],
        "Heap events seen by ASan per call  ↓  Lower is better",
        "Rust and native calls observed by Microsoft AddressSanitizer    ·    "
        "Excludes kernel and device memory    ·    Upper row = Steelix    ·    — unavailable",
        assets / "performance-heap.png",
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
            ("ort_cpu_backing_allocations_per_call", "New backing allocations", ",.2f"),
        ],
        "ONNX Runtime CPU memory pool per call  ↓  Lower is better",
        "Requests can reuse memory. Backing allocations request new memory. WebGPU device counters are unavailable.",
        assets / "performance-arena.png",
        runtimes=("ort",),
    )
    chart(
        list(accuracy_rows(results)),
        [
            ("max_error", "Largest absolute error", ".3g"),
            ("max_mean", "Largest mean absolute error", ".3g"),
            ("outside", "Values outside tolerance", ",d"),
        ],
        "Output errors  ↓  Lower is better",
        "Reference   ·   ONNX Runtime CPU · individual images and clips, matched batches for text",
        assets / "performance-accuracy.png",
    )


def overview(results, path, *, startup=False, models=MODELS, aggregate=False):
    if not startup:
        return latency_plot.paired(results, models, path, throughput=True)
    chart(
        results,
        [
            ("load_ms", "Load time · ms", ",.2f"),
            ("load_first_ms", "First result · ms", ",.2f"),
            ("median_ms", "Warm result · ms", ",.2f"),
        ],
        "Time to a result  ↓  Lower is better",
        ("WGPU vs WebGPU on Vulkan   ·   Shared or empty shader cache   ·   First includes load. Warm uses a separate scale. Dash = no test."
         if aggregate else
         "First result includes loading and device setup. Warm result is the median after warm-up and uses a separate scale."),
        path,
        startup=True,
        models=models,
    )


def document(results):
    data = results[0][0]
    methods = data.get("graph_validation", {})
    export_check = ""
    if methods:
        batches = [
            b for b, method in methods.items() if method == "graph_sha256_ir_opsets"
        ]
        if batches:
            export_check = (
                f" At batch sizes {', '.join(batches)}, file hashes differed. "
                "The serialized ONNX graph, IR version and opsets matched the pinned export."
            )
        elif set(methods.values()) == {"file_sha256"}:
            export_check = " All three ONNX files matched their pinned SHA-256 hashes."
    host, rev, m = data["host"], data["revision"], data["methodology"]
    api, baseline, fallback = latency_plot.gpu_backends(results, MODELS)
    vulkan = host.get("ort_webgpu") == "Vulkan"
    dawn = " --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll" if vulkan else ""
    replay = (
        " Steelix WGPU replays recorded Vulkan commands."
        if api == "WGPU (Vulkan HAL)"
        else ""
    )
    version = data["ort_build"].split("git-branch=")[-1].split(",")[0]
    windows = latency_plot.has_windows(results)

    def checks(item):
        return item["checks"] + item.get("windows_webgpu", {}).get("checks", [])

    checked = [c["outputs"] for item, _ in results for c in checks(item)]
    passed = sum(
        bool(outputs) and all(o["outside_tolerance"] == 0 for o in outputs)
        for outputs in checked
    )
    text = [
        c
        for data, _ in results
        if data["model"] == "embeddinggemma-300m"
        for c in checks(data)
    ]
    note = ""
    misses = {c["runtime"] for c in text if c["outputs"][0]["outside_tolerance"]}
    if misses:
        who = "both runtimes" if len(misses) == 2 else RUNTIMES[next(iter(misses))]
        note = f" Some EmbeddingGemma token values exceeded tolerance in {who}."
        if all(not c["outputs"][1]["outside_tolerance"] for c in text):
            note += " Every sentence embedding passed."
    comparisons = [pair for _, groups in results for _, _, pair in groups]
    coverage = sum(
        "asan_requests_per_call" in p["alloc"]
        for pair in comparisons
        for p in pair.values()
    )
    heap_note = (
        "AddressSanitizer (ASan) observes Rust and native Windows heap requests. "
        "Zero means no events observed in 100 calls. Custom allocators, driver activity and device memory may be outside its scope."
        if coverage
        else "Windows heap counts are unavailable for this run."
    )
    wins = sum(
        pair["steelix"]["samples_per_second"] > latency_plot.best_ort_rate(pair)
        for pair in comparisons
    )
    gains = performance_gate.batch_gains(results, MODELS)
    ort_gains = sum(value == "ort" for value in gains.values())
    scaling = (
        f" ONNX Runtime gained more from [batching](#batching) in {ort_gains}/{len(gains)} comparisons."
        if ort_gains
        else ""
    )
    accuracy = (
        f"{passed}/{len(checked)} runs passed the per-value check on all outputs."
    )
    if misses and all(
        not o["outside_tolerance"]
        for outputs in checked
        for o in outputs
        if o["name"] != "last_hidden_state"
    ):
        accuracy = "All image, audio and sentence outputs passed the per-value check."
        note = note.removesuffix(" Every sentence embedding passed.")
    if misses and all(
        performance_gate.valid_outputs("embeddinggemma-300m", c["batch"], c["outputs"])
        for c in text
    ):
        note += " Every token vector passed the error and similarity checks."
    graphics = (f"Both runtimes ran on CPU. The second comparison pairs Steelix {api} "
                f"with ONNX Runtime {baseline}." + (f" {fallback}" if fallback else ""))
    if windows:
        graphics = (
            "**CPU** compares eight threads on each runtime. **Graphics** compares Steelix WGPU/Vulkan "
            "with ONNX Runtime WebGPU on Direct3D 12 (Windows package) and Vulkan. "
            "**Gain** uses the faster ONNX Runtime bar for each model and batch. "
            "Batch scaling scores each WebGPU path separately."
            "\n\nBoth WebGPU paths use [Dawn](../tools/ultralytics/README.md#match-the-graphics-api). "
            f"{fallback}"
        )
    splits = ""
    if windows:
        dino = next(item for item, _ in results if item["model"] == "dinov3-vits16")
        gpu = [c for c in checks(dino) if c["runtime"] == "ort" and c["backend"] == "wgpu"]
        if gpu and all(c.get("cpu_ops", {}).get("SplitToSequence") for c in gpu):
            splits = (
                " Both ONNX Runtime WebGPU paths move data to the CPU for `SplitToSequence`. "
                "Steelix [resolves these splits at import](../src/import/ops.rs)."
            )
    return f"""# Switching from ONNX Runtime to Steelix

**Steelix had higher median throughput in {wins}/{len(comparisons)} comparisons.** {accuracy}{note}

Both runtimes used the same files, inputs and PC. Throughput counts each image, clip or passage once. A batch of four returns four results per call.{scaling}

{graphics}

**EmbeddingGemma** uses short passages. Padding fills about half the space across all eight passages at 128 tokens each. Longer text can scale differently.

![Inputs per second, trial ranges and percentage change from ONNX Runtime](assets/performance-overview.png)

[Startup](#model-load-times) · [Latency](#warm-latency) · [Batching](#batching) · [Memory](#memory) · [All metrics](#all-metrics) · [ONNX case study](hub.md) · [Ultralytics](ultralytics.md)

## Model load times

![Load, first result including loading and median warm result in milliseconds](assets/performance-load-times.png)

## Warm latency

![Mean, median, p95 and p99 milliseconds per batch after warm-up](assets/performance-latency.png)

## Batching

![Throughput at batches 4 and 8 relative to each runtime’s own batch 1](assets/performance-batching.png)

## Memory

![Peak system RAM and highest sampled VRAM in MiB](assets/performance-memory.png)

## All metrics

{heap_note} Rust and ASan counts overlap.

![Which runtime leads in each case, including ties and missing data](assets/performance-by-metric.png)

[Trials (CSV)](performance-comparison.csv) · [Raw timings, counters and output errors (JSON)](performance-comparison.json) · [Reproduce](#reproduce)

<details>
<summary>Heap allocations and memory reuse</summary>

![Windows heap requests, including resizes, frees and requested bytes per call](assets/performance-heap.png)

![Rust heap requests, resizes, frees and bytes per call](assets/performance-allocations.png)

![ONNX Runtime native CPU pool requests and new backing allocations per call](assets/performance-arena.png)

</details>

<details>
<summary>Output accuracy · {passed}/{len(checked)} checks passed every value within tolerance</summary>

![Maximum and mean absolute errors and values outside tolerance, with separate token and sentence results](assets/performance-accuracy.png)

</details>

<details>
<summary>Hardware, inputs and measurement method · {data["created_utc"][:10]}</summary>

| Setting | Details |
| --- | --- |
| System | {host["cpu"]} · {m["threads"]} CPU inference threads · {host["platform"]} |
| CPU setup | {cpu_setup(host)} |
| Steelix [`{rev[:7]}`](https://github.com/boquila/steelix/commit/{rev}) | WGPU · {host["steelix_gpu"]} |
| ONNX Runtime `{version}` | {"WebGPU/Vulkan and WebGPU/Direct3D 12" if windows else baseline} · {host["ort_gpu"]}{" · [Vulkan build](../tools/ultralytics/README.md#match-the-graphics-api)" if vulkan else " · graphics API unreported."} |
| Batch setup | Steelix fixes input dimensions at load time. ONNX Runtime uses the original dynamic dimensions for SpeciesNet, DINOv3, Perch and EmbeddingGemma. |
| YOLO26n-seg | 640 × 640 RGB. Dense detections and mask prototypes, before ranking. Batches 4 and 8 use temporary copies with updated batch dimensions, reshape and resize constants.{export_check} |
| SpeciesNet v4.0.0a | 480 × 480 RGB, channels last. We check all 2,498 scores and the top class per image. |
| DINOv3 ViT-S/16 | 224 × 224 RGB, ImageNet normalization. Produces 384 numbers describing each image.{splits} |
| Perch v2 | Five-second mono clips at 32 kHz. Three from `bird.mp3`, four from `audio.mp3` and one from `combined.mp3`. |
| EmbeddingGemma 300M | Eight [passages](../tools/passages.json) for text search. The tokenizer pads each passage to 128 tokens before timing. Steelix can reuse work for identical rows, including padding. Steelix reads selected embedding rows on the CPU, including for WGPU. We check all 768 numbers per token (`last_hidden_state`) and per passage (`sentence_embedding`). |
| Images | `img.jpg`, then `embed/2.jpg`, `embed/3.jpg`, `embed/4.jpg` for batch 4. Batch 8 adds horizontal flips of those four. |
| Accuracy | Python ONNX Runtime {data["reference"]} CPU on the original graph. Check each image and clip separately. Text uses the same batch because the graph sums the padding mask across passages. |
| Tolerance | The chart counts every value outside `0.0001 + 0.0001 × abs(reference)`. All task outputs, including sentence embeddings, must meet that limit. |
| Token vectors | Each token, including padding, must pass the same formula on the root mean square of its 768 values. Every vector must also have cosine similarity ≥ 0.9999999. The [raw data](performance-comparison.json) includes the worst token and sentence errors. |
| Timing | {m["repeats"]} fresh processes per case, {"rotating the three graphics paths and alternating CPU order" if windows else "alternating runtime order"}. {m["warmup"]} warm-ups then {m["runs"]} calls each. Other apps were running. |
| Scope | Preloaded inputs through raw outputs in system memory, including transfers. Images and audio use FP32. Text uses INT64 `input_ids` and `attention_mask`. Excludes decoding, preprocessing and mask reconstruction. |
| Statistics | Median across trials. Throughput divides inputs by loop time. p95 and p99 use nearest rank within each trial. |
| Startup | Fresh sessions include model reads and device setup. Process launch and input preparation are excluded. Accuracy runs come first, so caches may be warm. Warm result is the median after {m["warmup"]} warm-up calls. |
| Shader cache | {"All" if windows else "Both"} processes receive the same NVIDIA cache path. Cache hits were not measured. |
| RAM | Windows peak working set including startup. Separate pass with 40 calls after warm-up. |
| VRAM | Process-local video memory across adapters via DXGI. Sampling every 5 ms can miss short peaks. |
| Windows heap | Separate [MSVC AddressSanitizer](https://learn.microsoft.com/en-us/cpp/sanitizers/asan-runtime) build, all threads. Each resize counts as a request and a free. Controls check Rust, C, process and private heaps before each run. |
| Rust allocations | Separate build, all threads. 0.01 means one request in 100 calls.{replay} |
| ONNX Runtime pool | `AllocatorGetStats` counts CPU pool requests. [New backing allocations](https://github.com/microsoft/onnxruntime/blob/402979a/onnxruntime/core/framework/bfc_arena.cc) sum changes in reserves, extensions and shrinkages. [WebGPU counts live buffers](https://github.com/microsoft/onnxruntime/blob/402979a/onnxruntime/core/providers/webgpu/allocator.cc#L47-L72). Pool requests can reuse storage. Growing the pool may allocate more memory. |

</details>

## Reproduce

| Required | Source |
| --- | --- |
| Tools | Rust, Python 3.11+, FFmpeg and ONNX Runtime with WebGPU |
| Windows heap counts | Install the MSVC AddressSanitizer component for x64. Without it the report shows missing values. |
| Suite assets | `tools/study.py --suite` verifies SpeciesNet v4.0.0a, DINOv3, Perch v2 and media in `target/study/`, plus EmbeddingGemma and YOLO26n-seg weights in `target/suite/`. |
| [EmbeddingGemma 300M](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX) | Pinned FP32 graph `onnx/model.onnx`, external weights `onnx/model.onnx_data` and tokenizer. |
| YOLO26n-seg | [Weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) for the dense ONNX export. Use PyTorch 2.12.1, Ultralytics 8.4.90 and ONNX Slim 0.1.94. |

```sh
python -m pip install numpy onnx==1.22.0 onnxruntime==1.27.0 pillow matplotlib tokenizers==0.23.3 torch==2.12.1 ultralytics==8.4.90 onnxslim==0.1.94
python tools/study.py --suite
yolo export model=target/suite/yolo26n-seg.pt format=onnx opset=19 imgsz=640 device=cpu batch=1 simplify=True end2end=False
{"python tools/ultralytics/dawn.py" + chr(10) if vulkan else ""}python tools/benchmark_performance.py{dawn}{" --windows-control" if windows else ""}
```

| Check | Command |
| --- | --- |
{("| Compare on Vulkan while developing | Omit `--windows-control`. The local plots go to `target/benchmark/report/`. Only the final run needs both WebGPU paths. |" + chr(10)) if windows else ""}| Try one change locally | `python tools/quick.py SpeciesNetv4.0.0a --batch 1` uses an isolated incremental build. It checks outputs against ONNX Runtime CPU and leaves this report untouched. |
| Check outputs only | `python tools/benchmark_performance.py --probe{dawn}` |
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
    performance_gate.validate_series(data)
    for model in data["models"]:
        if not performance_gate.valid_checks(model):
            raise ValueError(f"{model['model']} has missing or failed output checks")
        trials = [trial_row(t) for t in model["trials"]]
        groups = summarize(model, trials)
        results.append((model, groups))
        rows.extend(trials)
        rows.extend(trial_row(t) for t in model.get("windows_webgpu", {}).get("trials", []))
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
