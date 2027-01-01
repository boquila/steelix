"""Render the comparison from raw records without running model inference."""

from math import ceil
from statistics import median

import batch_scaling
import heap_counts
import latency_plot
import performance_gate
from benchmark_io import save_bytes, save_csv, save_study, valid_timing
from study import MANIFEST, SPECIESNET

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
    if host["platform"].startswith("Windows") and not host.get("affinity_disabled"):
        return "Steelix prefers separate cores sharing a cache. ONNX Runtime uses default thread placement."
    return "Setup can use extra threads."


def backend_name(runtime, backend, device):
    if backend == "cpu":
        return "CPU"
    if backend == "cuda" and runtime in ("steelix", "ort"):
        return "CUDA"
    if backend != "wgpu":
        raise ValueError(f"Unknown benchmark backend {backend}")
    # The paired CLI mode selects different implementations in the two runners.
    if runtime == "ort":
        return "WebGPU"
    _, sep, api = device.rpartition(" (")
    return f"WGPU ({api[:-1]})" if sep and api.endswith(")") else "WGPU"


def percentile(values, p):
    return sorted(values)[ceil(len(values) * p / 100) - 1]


def provenance(model, key):
    """Keep the original benchmark revision and date for each runtime."""
    fields = {"ort": "ort_control", "windows": "ort_control", "steelix": "steelix_control"}
    source = model.get(fields.get(key, key), {})
    if "revision" not in source:
        source = model
    return dict(revision=source["revision"], created_utc=source["created_utc"])


def trial_row(record, *, model=None):
    if not valid_timing(record):
        raise ValueError("Invalid benchmark timings")
    r = record
    samples = r["latency_ns"]
    count = len(samples)
    row = {
        "model": r["model"],
        "device": "GPU" if r["backend"] == "cuda" else DEVICES[r["backend"]],
        "backend": backend_name(r["runtime"], r["backend"], r["device"]),
        "batch": r["batch"],
        "runtime": r["runtime"],
        "measurement": r["mode"],
        "trial": r["trial"],
        "calls": count,
        "inputs_processed": count * r["batch"],
    }
    if "webgpu_api" in r:
        row["webgpu_api"] = r["webgpu_api"]
    if model is not None:
        key = r["runtime"]
        if r["backend"] == "cuda":
            key = "ort_cuda" if key == "ort" else "cuda"
        row.update(provenance(model, key))
    if r["model"] in MANIFEST["other"]["models"]:
        row["execution_batch"] = r["execution_batch"]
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


def metrics(timing, memory, alloc):
    """Keep the per-trial reduction and units identical across studies."""
    result = {}
    if timing:
        for key in ("samples_per_second", "median_ms", "mean_ms", "p95_ms",
                    "p99_ms", "load_ms", "load_first_ms"):
            result[key] = median(t[key] for t in timing)
        rates = [t["samples_per_second"] for t in timing]
        result["range"] = [min(rates), max(rates)]
    for key, field in (("ram", "peak_rss_bytes"), ("vram", "peak_dedicated_vram_bytes")):
        result[key] = memory[field] / 2**20 if memory.get(field) is not None else None
    result["alloc"] = alloc
    return result


def summarize(data, rows):
    groups = []
    m = data["methodology"]
    trials = data["trials"]
    expected = len(DEVICES) * len(RUNTIMES) * len(m["batch_sizes"])
    expected -= sum("error" in check for check in data["checks"])
    if len(trials) != len(rows) or len(rows) != expected * (m["repeats"] + 2):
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
    missing = {
        (c["batch"], rt if c["runtime"] == "ort" else "steelix")
        for group, rt in ((data, "ort"), (windows or {}, "windows"))
        for c in group.get("checks", [])
        if "error" in c
    }
    for device_name in DEVICES.values():
        for batch in m["batch_sizes"]:
            pair = {}
            series = list(RUNTIMES)
            if device_name == "GPU" and windows:
                series.append("windows")
            for runtime in series:
                if device_name == "GPU" and (batch, runtime) in missing:
                    label = backend_name(runtime, "wgpu", data["host"]["steelix_gpu"])
                    pair[runtime] = dict(backend="WebGPU" if runtime == "windows" else label,
                                         alloc={}, status="missing")
                    continue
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
                s = metrics(timing, memory, alloc)
                (s["backend"],) = {r["backend"] for r in selected}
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
    per_model=False,
    models=MODELS,
):
    """Align the same model, backend and batch across every detail chart."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import blended_transform_factory

    ink, muted = latency_plot.INK, latency_plot.MUTED
    # Apply the runtime filter to every backend, including the ORT-only CPU pool.
    present = {rt for _, groups in results for device, _, pair in groups if device == "GPU" for rt in pair}
    windows = "ort" in runtimes and "windows" in present
    cuda = "steelix" in runtimes and "cuda" in present
    ort_cuda = "ort" in runtimes and "ort_cuda" in present
    api, baseline = latency_plot.gpu_backends(results)
    keys = latency_plot.bar_keys(api, baseline, windows, cuda=cuda, ort_cuda=ort_cuda)
    for panel in keys.values():
        for runtime in RUNTIMES:
            if runtime not in runtimes:
                panel.pop(runtime, None)
    # Use legend order for every panel. Only Vulkan has empty shader cache rows.
    results = [
        (data, [(device, batch, {rt: pair[rt] for rt in keys[device] if rt in pair})
                for device, batch, pair in groups])
        for data, groups in results
    ]
    # One common zero is easier to read than a column of identical labels.
    # A missing counter stays visible as a dash and cannot collapse the column.
    zeros = [
        col
        for col in columns
        if all(
            row.get(col[0], row["alloc"].get(col[0])) == 0
            for _, groups in results
            for _, _, pair in groups
            for row in pair.values()
        )
    ]
    if len(zeros) == len(columns):
        zeros = []
    columns = [c for c in columns if c not in zeros]

    def row_height(pair):
        # Five GPU bars need more room than the two CPU bars or the Vulkan-only checks.
        return 0.14 + 0.2 * (len(pair) if cuda or ort_cuda else len(keys["GPU"]))

    legend = [Patch(color=color, label=label) for panel in keys.values() for label, color in panel.values()]
    two_lines = len(legend) > 5
    top = 2.12 if two_lines else 1.85
    bottom = 0.83
    body = sum(row_height(pair) for _, groups in results for _, _, pair in groups)
    height = top + 0.14 + bottom + body
    fig, grid = plt.subplots(1, len(columns), figsize=(14.8, height), squeeze=False)
    axes = grid[0]
    fig.subplots_adjust(
        left=0.277,
        right=0.985,
        top=1 - top / height,
        bottom=bottom / height,
        wspace=0.16,
    )
    fig.text(
        0.014, 1 - 0.10 / height, title, size=18, weight="bold", va="top", color=ink
    )
    fig.text(0.014, 1 - 0.54 / height, caption, size=11, va="top", color=muted)
    fig.legend(
        handles=legend, loc="upper left", ncol=ceil(len(legend) / 2) if two_lines else len(legend),
        frameon=False, borderpad=0, borderaxespad=0, handlelength=1.3,
        bbox_to_anchor=(.014, 1 - .97 / height), fontsize=10.4,
    )
    for ax, (field, heading, fmt) in zip(axes, columns, strict=True):
        ax.set_title(heading, loc="left", weight="bold", size=12, pad=10, color=ink)
        if field == "median_ms":
            ax.set_facecolor("#f3f7fa")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=9.5, colors=muted, pad=6)
        ax.set_ylim(body, 0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.ticklabel_format(axis="x", style="plain")
        largest = 0
        pos = 0
        for data, groups in results:
            scale = 1
            if per_model:
                scale = max(row.get(field) or 0 for _, _, pair in groups for row in pair.values()) or 1
            if ax is axes[0]:
                ax.text(
                    0.014,
                    pos + sum(row_height(pair) for _, _, pair in groups) / 2,
                    data.get("plot_name", models[data["model"]][0]),
                    transform=blended_transform_factory(fig.transFigure, ax.transData),
                    va="center",
                    size=11.5,
                    color=ink,
                    weight="bold",
                )
            for idx, (backend, batch, pair) in enumerate(groups):
                step = row_height(pair)
                center = pos + step / 2
                if pos:
                    ax.axhline(
                        pos,
                        color="#e5ebef" if idx else "#bdcbd5",
                        lw=0.7 if idx else 1.1,
                    )
                if ax is axes[0]:
                    ax.text(
                        0.264,
                        center,
                        f"{'CPU' if backend == 'CPU' else 'Graphics'}   ·   B{batch}",
                        ha="right",
                        va="center",
                        transform=blended_transform_factory(
                            fig.transFigure, ax.transData
                        ),
                        size=10.5,
                        color=muted,
                    )
                offsets, width = latency_plot.geometry(len(pair))
                for (runtime, row), offset in zip(pair.items(), offsets, strict=True):
                    y = center + offset * step
                    color = keys[backend][runtime][1]
                    if ax is axes[0]:
                        # Identify rows even when the value is zero or missing.
                        ax.plot(0.2705, y, "s", color=color, ms=4, clip_on=False,
                                transform=blended_transform_factory(fig.transFigure, ax.transData))
                    value = row.get(field, row["alloc"].get(field))
                    label = DASH
                    if value is not None:
                        label = latency_plot.milliseconds(value) if field.endswith("_ms") else format(value, fmt)
                        if fmt == ",.2f":
                            label = label.rstrip("0").rstrip(".")
                        value /= scale
                        ax.barh(y, value, height=width * step, color=color)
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
                pos += step
        if largest:
            margin = 1.24 if len(columns) == 2 else 1.48
            if len(columns) >= 4 and (cuda or ort_cuda):
                margin = 1.85  # Leave room for byte counts in narrow columns.
            ax.set_xlim(0, largest * margin)
        if largest and not per_model:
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
    fig.text(
        0.014,
        0.10 / height,
        "B = batch size"
        + ("    ·    D3D12 = Direct3D 12 (Windows package)" if windows else "")
        + "".join(f"    ·    0 {label.lower()} in every case" for _, label, _ in zeros),
        size=10.5,
        color=muted,
        va="bottom",
    )
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def accuracy_rows(results, models=MODELS):
    """Show token and sentence errors separately, including all padded tokens."""
    for data, groups in results:
        checks = {
            (DEVICES[c["backend"]], c["batch"], c["runtime"]): c["outputs"]
            for c in data["checks"] if "outputs" in c
        }
        for source, runtime in (("windows_webgpu", "windows"), ("cuda", "cuda"), ("ort_cuda", "ort_cuda")):
            for check in data.get(source, {}).get("checks", []):
                if "outputs" in check:
                    checks["GPU", check["batch"], runtime] = check["outputs"]
        parts = [(None, models[data["model"]][0])]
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
                    # Preserve recorded CUDA totals, including unavailable mean errors.
                    # EmbeddingGemma still needs its two separate output checks.
                    if metrics.get("status") == "missing" or (output is None and "max_error" in metrics):
                        errors[runtime] = metrics
                        continue
                    recorded = metrics.get("outputs") or checks[device, batch, runtime]
                    outputs = [
                        o
                        for o in recorded
                        if output is None or o["name"] == output
                    ]
                    means = [out.get("mean_abs") for out in outputs]
                    errors[runtime] = dict(
                        metrics,
                        max_error=max(out["max_abs"] for out in outputs),
                        max_mean=None if None in means else max(means),
                        outside=sum(out["outside_tolerance"] if "outside_tolerance" in out else out["outside"]
                                    for out in outputs),
                    )
                rows.append((device, batch, errors))
            yield dict(data, plot_name=label), rows


def plots(results, assets, *, models=MODELS, prefix="performance"):
    from functools import partial

    plot = partial(chart, models=models)
    cuda = any("cuda" in pair or "ort_cuda" in pair for _, groups in results for _, _, pair in groups)
    plot(
        results,
        [("ram", "System RAM · MiB", ".1f"), ("vram", "Highest sampled VRAM · MiB", ".1f")],
        "Peak memory  ↓  Lower is better",
        "Includes startup    ·    A dash means unavailable or inapplicable",
        assets / f"{prefix}-memory.png",
    )
    plot(
        results,
        [
            ("asan_requests_per_call", "Requests including resizes", ",.2f"),
            ("asan_frees_per_call", "Frees", ",.2f"),
            ("asan_requested_bytes_per_call", "Bytes requested", ",.2f"),
        ],
        "Heap events seen by ASan per call  ↓  Lower is better",
        "Rust and native calls observed by Microsoft AddressSanitizer    ·    "
        "Excludes kernel and device memory    ·    A dash means unavailable",
        assets / f"{prefix}-heap.png",
    )
    balanced = all(
        row["alloc"].get("rust_allocations_per_call") == row["alloc"].get("rust_deallocations_per_call")
        for _, groups in results for _, _, pair in groups for row in pair.values()
    )
    plot(
        results,
        [
            (f"rust_{key}_per_call", label, ",.2f")
            for key, label in [
                ("allocations", "Allocations = frees" if balanced else "Allocations"),
                ("reallocations", "Resizes"),
                ("deallocations", "Frees"),
                ("bytes_allocated", "Bytes allocated"),
            ] if not balanced or key != "deallocations"
        ],
        "Rust heap activity per call  ↓  Lower is better",
        "Only the Rust wrapper is counted for ONNX Runtime. Native code and driver allocations are excluded. A dash means unavailable.",
        assets / f"{prefix}-allocations.png",
    )
    plot(
        results,
        [
            ("ort_cpu_NumAllocs_per_call", "Requests", ",.2f"),
            ("ort_cpu_backing_allocations_per_call", "New backing allocations", ",.2f"),
        ],
        "ONNX Runtime CPU memory pool per call  ↓  Lower is better",
        "Requests can reuse memory. Backing allocations request new memory. A dash means unavailable.",
        assets / f"{prefix}-arena.png",
        runtimes=("ort",),
    )
    reference = "ONNX Runtime CPU" if cuda else f"ONNX Runtime {results[0][0]['reference']} CPU"
    plot(
        list(accuracy_rows(results, models)),
        [
            ("max_error", "Largest absolute error", ".3g"),
            ("max_mean", "Largest mean absolute error", ".3g"),
            ("outside", "Values outside tolerance", ",d"),
        ],
        "Output errors  ↓  Lower is better",
        f"Reference · {reference} · Scale per model and column · " + (
            "Single images and clips, matched text batches" if models is MODELS
            else "All outputs including caches · A dash means unavailable"
        ),
        assets / f"{prefix}-accuracy.png",
        per_model=True,
    )


def throughput_rows(results):
    """Use saved chart rows as-is, or read the embedded five-model CUDA trials."""
    if any("cuda" in pair or "ort_cuda" in pair for _, groups in results for _, _, pair in groups):
        return results
    supplemental = any("ort_cuda" in data for data, _ in results)
    if not supplemental and not any("cuda" in data for data, _ in results):
        return results
    import cuda_report

    if not all("cuda" in data for data, _ in results):
        raise ValueError("Expected CUDA results for the complete five-model suite")
    if supplemental:
        import benchmark_ort_cuda

        benchmark_ort_cuda.validate([data for data, _ in results])
    rows = []
    for data, groups in results:
        extra = {b: {"cuda": row} for b, row in cuda_report.cuda_metrics(data).items()}
        if supplemental:
            series = data["ort_cuda"]
            for check in series["checks"]:
                b = check["batch"]
                times = [trial_row(t) for t in series["trials"] if t["batch"] == b]
                extra[b]["ort_cuda"] = dict(metrics(times, {}, {}), outputs_valid=check["outputs_valid"])
        rows.append((data, [
            (device, batch, dict(pair, **extra[batch]) if device == "GPU" else pair)
            for device, batch, pair in groups
        ]))
    return rows


def compare_models(data, names, batches, output):
    """Print a selection from the README overview and save the underlying metrics."""
    models, results = collect(data, pinned=True)
    results = throughput_rows(results)
    api, baseline = latency_plot.gpu_backends(results)
    first = data["models"][0]
    legend = latency_plot.bar_keys(api, baseline, latency_plot.has_windows(results),
                                   cuda="cuda" in first, ort_cuda="ort_cuda" in first)
    results = [(model, groups) for model, groups in results if model["model"] in names]
    if note := control_note([model for model, _ in results], terminal=True):
        print(note)
    rows = []
    for model, groups in results:
        name = model["model"]
        for panel, batch, pair in groups:
            if batch not in batches:
                continue
            print(f"{models[name][0]} | batch {batch} | {panel} | inputs/s (higher is better)")
            peak = max(r.get("samples_per_second", 0) for r in pair.values())
            for key, (label, _) in legend[panel].items():
                values = pair[key].copy()
                row = dict(model=name, batch=batch, device=panel, backend=label, **provenance(model, key))
                if "samples_per_second" not in values:
                    print(f"{label:29} unavailable")
                    rows.append(dict(row, status="missing", outputs_passed=None))
                    continue
                valid = values.pop("outputs_valid", True)
                rate = values["samples_per_second"]
                bar = "#" * max(1, round(28 * rate / peak))
                print(f"{label:29} {bar:28} {rate:8.1f}" + ("" if valid else " | DIFF"))
                low, high = values.pop("range")
                allocation = values.pop("alloc", {})
                values.pop("backend", None)
                rows.append(dict(row, outputs_passed=valid, low_inputs_s=low, high_inputs_s=high,
                                 rust_allocations_per_call=allocation.get("rust_allocations_per_call"), **values))
    if any(row["outputs_passed"] is False for row in rows):
        print("DIFF | output exceeded the ONNX Runtime CPU reference limits")
    print(save_csv(output, rows))


def overview(results, path, *, startup=False, models=MODELS, aggregate=False, study=None):
    if not startup:
        return latency_plot.paired(throughput_rows(results), models, path, throughput=True, study=study)
    chart(
        results,
        [
            ("load_ms", "Load time · ms", ",.2f"),
            ("load_first_ms", "First result · ms", ",.2f"),
            ("median_ms", "Warm result · ms", ",.2f"),
        ],
        "Time to a result  ↓  Lower is better",
        ("Empty shader cache applies only to Vulkan. First includes load. Warm uses a separate scale. A dash means unavailable."
         if aggregate else
         "First result includes loading and device setup. Warm result is the median after warm-up and uses a separate scale."),
        path,
        startup=True,
        models=models,
    )


def throughput_notes(results, models):
    """Keep absolute speed and gains from larger batches beside their own charts."""
    rows = [(device, pair) for _, groups in throughput_rows(results) for device, _, pair in groups]

    def score(device=None, key="steelix"):
        wins = [
            pair[key]["samples_per_second"] > best
            for panel, pair in rows
            if (device is None or device == panel) and "samples_per_second" in pair[key]
            and (best := latency_plot.best_ort_rate(pair, ort_cuda=True))
        ]
        return f"{sum(wins)}/{len(wins)}"

    cuda = any("cuda" in pair for _, pair in rows)
    if cuda:
        text = (f"**Steelix processed more inputs per second than ONNX Runtime in {score('CPU')} CPU cases, "
                f"{score('GPU')} WGPU cases and {score('GPU', 'cuda')} CUDA cases.**")
    else:
        text = f"**Steelix led {score()} median throughput comparisons.**"
    batching = ""
    gains = [v for v in performance_gate.batch_gains(results, models).values() if v != "missing"]
    if losses := gains.count("ort"):
        scope = " CPU and WGPU comparisons" if cuda else ""
        batching = f"ONNX Runtime gained more from batching in {losses}/{len(gains)}{scope}."
    if any("ort_cuda" in pair for _, pair in rows):
        gpu = [pair for panel, pair in rows if panel == "GPU"]
        best = sum(pair["ort_cuda"]["samples_per_second"] == latency_plot.best_ort_rate(pair, ort_cuda=True)
                   for pair in gpu)
        text += (" Each Steelix GPU result is compared with the fastest ONNX Runtime GPU backend "
                 f"for that model and batch. ONNX Runtime CUDA was its fastest option in {best}/{len(gpu)} cases.")
    elif latency_plot.has_windows(results):
        text += " GPU speed uses the faster WebGPU median. Batching scores both APIs."
    if missing := sum(r.get("status") == "missing" for _, p in rows for r in p.values()):
        text += f" {missing} WebGPU runs unavailable."
    return text, batching


def throughput_summary(results, models):
    return " ".join(filter(None, throughput_notes(results, models)))


def ort_cuda_details(models):
    """Explain what the default ONNX Runtime CUDA differences mean for model outputs."""
    outputs = {}
    for model in models:
        for check in model["ort_cuda"]["checks"]:
            for output in check["outputs"]:
                outputs.setdefault(output["name"], []).append(output)

    def total(name, field):
        return sum(o[field] for o in outputs[name])

    def share(part, count):
        return f"all {count:,}" if part == count and count else f"{part:,} of {count:,}"

    def labels(name):
        count = sum(o["shape"][0] for o in outputs[name])
        return share(count - total(name, "changed_labels"), count)

    candidates = total("output0", "rows_above_0.001")
    affected = total("output0", "rows_outside_above_0.001")
    crossed = total("output0", "threshold_crossings")
    changed = total("output0", "changed_decisions")
    vectors = ("image_embeds", "embedding", "sentence_embedding")
    similarity = min(o["min_cosine"] for key in vectors for o in outputs[key])
    tokens = total("last_hidden_state", "vectors")
    missed = total("last_hidden_state", "outside_vector_tolerance")
    return (
        "**ONNX Runtime CUDA vs the CPU reference** · Each batch counts separately.\n\n"
        f"- **YOLO26n-seg** · {crossed} boxes crossed the 0.001 score cutoff and {changed} changed top class. "
        f"These counts can overlap. At least one raw value exceeded tolerance for {share(affected, candidates)} "
        "boxes that reached the cutoff on either backend.\n"
        f"- **Classification** · Top labels matched for {labels('Identity:0')} SpeciesNet and "
        f"{labels('label')} Perch predictions.\n"
        f"- **Embeddings** · The lowest cosine similarity for DINOv3 images, Perch audio and EmbeddingGemma sentences "
        f"was {similarity:.7f} (1 means identical direction). For individual tokens, {share(missed, tokens)} vectors "
        "exceeded the error limit, including padding."
        "\n\n"
    )


def ort_cuda_note(models):
    checks = [check for m in models for check in m["ort_cuda"]["checks"]]
    failed = sum(not c["outputs_valid"] for c in checks)
    return (
        "**ONNX Runtime CUDA** used [default settings](https://onnxruntime.ai/docs/execution-providers/"
        "CUDA-ExecutionProvider.html#use_tf32), which allow faster, lower-precision TF32 arithmetic. "
        f"{failed}/{len(checks)} cases exceeded the CPU reference limits. "
        "All Steelix CUDA cases passed. [See the output differences](#output-differences).\n\n"
    )


def measurement_sources(model, *, include_all=False):
    """Reports already identify the main run and the separate ONNX Runtime CUDA study."""
    sources = {}
    for field, label in (("ort_control", "ONNX Runtime CPU and WebGPU"),
                         ("steelix_control", "Steelix CPU and WGPU"), ("cuda", "Steelix CUDA")):
        if "revision" in model.get(field, {}):
            sources[label] = model[field]
        elif include_all and (field != "cuda" or "cuda" in model):
            sources[label] = model
    if include_all and "ort_cuda" in model:
        sources["ONNX Runtime CUDA"] = model["ort_cuda"]
    return sources


def control_note(records, models=MODELS, *, terminal=False):
    """Group measurements by their original date and revision across backends."""
    runs = {}
    for model in records:
        for label, source in measurement_sources(model, include_all=terminal).items():
            stamp = source["created_utc"][:10], source["revision"]
            runs.setdefault(stamp, {}).setdefault(label, []).append(models[model["model"]][0])
    if not runs:
        return ""
    notes = []
    for (date, revision), groups in sorted(runs.items()):
        labels = [label if len(names) == len(records) else f"{label} ({', '.join(names)})"
                  for label, names in groups.items()]
        link = revision[:7] if terminal else f"[{revision[:7]}](https://github.com/boquila/steelix/commit/{revision})"
        notes.append(f"{date} ({link}) · {', '.join(labels)}")
    if terminal:
        return "\n".join(notes)
    return "**Measurements reused from separate runs**\n\n" + "".join(f"- {note}\n" for note in notes) + "\n"


def cuda_notes(results):
    """Summarize the output checks and missing counters for the recorded CUDA runs."""
    models = [data for data, _ in results]
    if "ort_cuda" not in models[0]:
        return "", "", ""
    import cuda_plots

    checks = [c for m in models for c in m["ort_cuda"]["checks"]]
    n = len(checks)
    flagged = sum(not c["outputs_valid"] for c in checks)
    mixed = sum(bool(c["cpu_ops"]) for c in checks)
    passed = sum(performance_gate.valid_outputs(m["model"], c["batch"], c["outputs"])
                 for m in models for c in m["cuda"]["checks"])
    lead = (
        f"Steelix CUDA passed {passed}/{n} [output checks](#output-differences). "
        f"ONNX Runtime CUDA exceeded the CPU reference limits in {flagged}/{n} cases. "
        f"It used CPU operations in {mixed}/{n} cases. Its defaults allow lower-precision TF32 arithmetic.\n\n"
    )
    measured = {(m["model"], t["batch"]) for m in models for t in m["ort_cuda"]["trials"]
                if t["mode"] in ("memory", "allocations")}
    missing = n - len(measured)
    memory = (f"ONNX Runtime CUDA has no memory or allocation measurements for {missing}/{n} cases. "
              "Dashes mark unavailable values.\n\n" if missing else "")
    links = ""
    if cuda_plots.published(results, "five"):
        links = " · [CUDA trials](cuda-five.json.gz) · [CUDA measurements](cuda-measurements.csv.gz)"
    return lead, memory, links


def build_row(models, key, backend, device):
    """Identify the run for each backend even when only some measurements were reused."""
    runs = {}
    for model in models:
        source = provenance(model, key)
        stamp = source["created_utc"][:10], source["revision"]
        runs.setdefault(stamp, []).append(MODELS[model["model"]][0])
    links = []
    for (date, revision), names in sorted(runs.items()):
        scope = f" ({', '.join(names)})" if len(names) != len(models) else ""
        links.append(f"{date} [{revision[:7]}](https://github.com/boquila/steelix/commit/{revision}){scope}")
    return f"| {backend} | {device} | {', '.join(links)} |"


def document(results):
    models = [data for data, _ in results]
    data = models[0]
    host, m = data["host"], data["methodology"]
    api, baseline = latency_plot.gpu_backends(results)
    version = data["ort_build"].split("git-branch=")[-1].split(",")[0].removeprefix("rel-")
    speed, batching = throughput_notes(results, MODELS)
    cuda_lead, memory, cuda_links = cuda_notes(results)
    if batching:
        batching += "\n\n"

    def checks(item):
        return [c for c in item["checks"] + item.get("windows_webgpu", {}).get("checks", [])
                if "error" not in c]

    checked = [c["outputs"] for item in models for c in checks(item)]
    passed = sum(bool(outputs) and all(o["outside_tolerance"] == 0 for o in outputs)
                 for outputs in checked)
    text = [c for item in models if item["model"] == "embeddinggemma-300m" for c in checks(item)]
    misses = {c["runtime"] for c in text if c["outputs"][0]["outside_tolerance"]}
    accuracy = f"**CPU, WGPU and WebGPU** · {passed}/{len(checked)} runs passed every per-value check."
    if misses:
        who = "both runtimes" if len(misses) == 2 else RUNTIMES[next(iter(misses))]
        accuracy += f" Some EmbeddingGemma token values exceeded tolerance in {who}."
        if all(not o["outside_tolerance"] for outputs in checked for o in outputs if o["name"] != "last_hidden_state"):
            accuracy += " All other outputs passed."
        if all(performance_gate.valid_outputs("embeddinggemma-300m", c["batch"], c["outputs"]) for c in text):
            accuracy += " Every token vector passed the error and similarity checks."
    if "cuda" in data:
        tokens = [o for item in models for c in item["cuda"]["checks"] for o in c["outputs"]
                  if o["name"] == "last_hidden_state"]
        errors = sum(o["outside_tolerance"] for o in tokens)
        if errors:
            accuracy += f"\n\n**Steelix CUDA** · {errors:,} individual token values exceeded tolerance."
            if all(o.get("outside_vector_tolerance") == 0 for o in tokens):
                accuracy += " Every token passed when checked as a vector."
    differences = ort_cuda_details(models) if "ort_cuda" in data else ""

    coverage = any("asan_requests_per_call" in p["alloc"]
                   for _, groups in results for _, _, pair in groups for p in pair.values())
    heap_note = ("Rust and AddressSanitizer counts overlap. Drivers and custom allocators can bypass AddressSanitizer."
                 if coverage else "Windows heap counts unavailable.")
    active = []
    for model in models:
        for t in model["trials"] + model.get("cuda", {}).get("trials", []):
            sample = (t.get("allocation_counters") or {}).get("heap")
            if t["runtime"] != "steelix" or not sample or not sample["requests"]:
                continue
            device = {"wgpu": api, "cuda": "CUDA", "cpu": "CPU"}[t["backend"]]
            active.append(f"- Steelix {device} · {MODELS[model['model']][0]}, batch {t['batch']} · "
                          f"{sample['requests']:,} heap requests in {sample['runs']} calls. "
                          f"Rust recorded {sample['rust_requests']:,}.")
    if active:
        heap_note += "\n\n" + "\n".join(active)

    cpu_ops = [MODELS[item["model"]][0] for item in models if any(c.get("cpu_ops") for c in checks(item))]
    placement = f" WebGPU used CPU operations for {' and '.join(cpu_ops)}." if cpu_ops else ""
    if text:
        placement += " Steelix looked up EmbeddingGemma tokens on CPU before upload."
    if "ort_cuda" in data:
        mixed = [MODELS[item["model"]][0] for item in models if any(c["cpu_ops"] for c in item["ort_cuda"]["checks"])]
        if mixed:
            placement += f" ONNX Runtime CUDA used CPU operations for {', '.join(mixed)}."
    replay = " with command replay" if api == "WGPU (Vulkan HAL)" else ""
    graphics = "WebGPU on Vulkan and Direct3D 12" if latency_plot.has_windows(results) else baseline
    builds = [build_row(models, "steelix", "Steelix CPU and WGPU",
                        f'{host["steelix_gpu"]}{replay}. Shapes fixed at load.')]
    if "cuda" in data:
        from cuda_report import PRECISION, recorded_precision

        device = data["cuda"]["trials"][0]["device"]
        if recorded_precision(data["cuda"]) == PRECISION:
            device += " · " + PRECISION
        builds.append(build_row(models, "cuda", "Steelix CUDA", device))
    builds.append(build_row(models, "ort", f"ONNX Runtime {version} CPU and WebGPU",
                            f"{graphics}. Dynamic shapes except YOLO."))
    if "ort_cuda" in data:
        builds.append(build_row(models, "ort_cuda", f"ONNX Runtime {version} CUDA",
                                data["ort_cuda"]["device"] + " · Default settings"))
    sources = "\n".join(builds)
    revisions = ("Measurements reused from separate runs" if any(measurement_sources(item) for item in models)
                 else "Measurement dates and revisions")
    separate = " The CUDA runs were separate from the CPU and WebGPU runs." if "ort_cuda" in data else ""
    if any(t.get("activity", {}).get("status") == "unmonitored" for item in models
           for side in ("cuda", "ort_cuda") for t in item.get(side, {}).get("trials", [])):
        separate += " GPU utilization readings were incomplete. Other programs could affect timings."
    changed = [b for b, method in data.get("graph_validation", {}).items() if method == "graph_sha256_ir_opsets"]
    if changed:
        separate += f" YOLO batches {', '.join(changed)} matched the graph, IR and opsets despite different file hashes."
    batches = ", ".join(str(b) for b in m["batch_sizes"])
    if cuda_links:
        cuda_links += " · [CUDA details](cuda.md) · [Losses, ties and gaps](gate-findings.json)"
    return f"""# Switching from ONNX Runtime to Steelix

{speed}

{cuda_lead}Five models · Batch sizes {batches} · {host["cpu"]} · {m["threads"]} threads each · {host.get("ort_gpu", "GPU unavailable")}

[Setup and fairness](#setup) · [Raw data](#reproduce) · [All metrics](#all-metrics)

![Inputs per second and gain](assets/performance-overview.png)

## Time per batch

![Load, first result including load, warm median](assets/performance-load-times.png)

![Mean, median, p95 and p99 per batch](assets/performance-latency.png)

## Larger batches

{batching}![Throughput relative to batch 1](assets/performance-batching.png)

## Memory and allocations

{memory}![Peak RAM and sampled VRAM](assets/performance-memory.png)

<details>
<summary>Allocation counts and coverage</summary>

{heap_note}

![Windows heap](assets/performance-heap.png)

![Rust allocations](assets/performance-allocations.png)

![ONNX Runtime CPU pool](assets/performance-arena.png)

</details>

## Output differences

{accuracy}

<details>
<summary>Error limits and all measured differences</summary>

{differences}The reference was ONNX Runtime {data["reference"]} CPU per image or audio clip and per batch of text. The absolute error limit was `0.0001 × (1 + abs(reference))`. Each 768-value token vector, including padding, also had to meet the corresponding root mean square error limit and cosine similarity ≥ 0.9999999.

![Output errors](assets/performance-accuracy.png)

</details>

## All metrics

![Wins, ties and missing data](assets/performance-by-metric.png)

## Setup

Both runtimes used the same ONNX graphs, inputs, GPU and driver. Timings include transfers to and from the GPU.{separate}

**CPU work in GPU timings** ·{placement}

<details>
<summary>{revisions}</summary>

| Backend | Configuration | Date (UTC) and revision |
| --- | --- | --- |
{sources}

- **System** · {host["platform"]}. {cpu_setup(host)}
- **Timing** · Median of {m["repeats"]} processes, each with {m["warmup"]} warm-ups and {m["runs"]} calls. Startup includes device setup. Output checks can warm the shader cache.
- **Memory** · Separate passes for memory and allocations. Video memory samples every 5 ms can miss short peaks.
- **Text** · The [passages](../tools/passages.json) averaged 55% padding. Longer text may scale differently.

</details>

## Reproduce

[Trials](performance-comparison.csv) · [Raw measurements](performance-comparison.json){cuda_links} · [Models and inputs](../tools/study.json)

[Previous study · 2026-12-28 · Includes raw JSON and CSV](https://github.com/boquila/steelix/blob/47c3d6e4fe4c8d1d8ddd3dfd98ff3264285dde95/docs/performance-comparison.md)

Redraw the plots from saved measurements with `uv run tools/plot_bench.py`.

[BoquilaHub](hub.md) · [Ultralytics](ultralytics.md) · [Other models](other.md) · [Linux and Apple CPU](cpu-simd.md)
"""


def collect(data, *, other=False, pinned=False):
    if other:
        import other as study

        models = {k: (v["label"], v["task"]) for k, v in study.MODELS.items()}
    else:
        models = MODELS
    if [m["model"] for m in data["models"]] != list(models):
        raise ValueError("Unexpected comparison suite")
    performance_gate.validate_series(data, final=pinned)
    results = []
    for model in data["models"]:
        if other:
            study.validate(model, data["models"][0], pinned=pinned)
        elif not performance_gate.valid_checks(model):
            raise ValueError(f"{model['model']} has missing or failed output checks")
        groups = summarize(model, [trial_row(t) for t in model["trials"]])
        results.append((model, groups))
    return models, results


def draw(results, models, assets, other=False):
    """Draw all figures from saved measurements without altering the baseline rows."""
    import cuda_plots

    results = cuda_plots.augment(results, "other" if other else "five")
    prefix = "other" if other else "performance"
    assets.mkdir(parents=True, exist_ok=True)
    plots(results, assets, models=models, prefix=prefix)
    performance_gate.chart(results, models, assets / f"{prefix}-by-metric.png")
    api = latency_plot.gpu_backends(results)[0]
    batch_scaling.suite_chart(results, models, api, assets / f"{prefix}-batching.png")
    overview(results, assets / f"{prefix}-load-times.png", startup=True, models=models)
    title = "Other models" if other else None
    overview(results, assets / f"{prefix}-overview.png", models=models, study=title)
    latency_plot.paired(results, models, assets / f"{prefix}-latency.png",
                        throughput=False, study=title)


def publish(data, docs, *, other=False, pinned=False):
    models, results = collect(data, other=other, pinned=pinned)
    if any("cuda" in m for m in data["models"]):
        import cuda_report

        if other or not all("cuda" in m for m in data["models"]):
            raise ValueError("Expected CUDA results for the complete five-model suite")
        cuda_report.publish(data, docs)
    stem = "other" if other else STEM
    draw(results, models, docs / "assets", other=other)
    separate = any(measurement_sources(model) for model, _ in results)
    rows = [trial_row(t, model=model if separate else None) for model, _ in results
            for group in (model, model.get("windows_webgpu", {}), model.get("cuda", {}), model.get("ort_cuda", {}))
            for t in group.get("trials", [])]
    if other:
        import other as study

        report = study.document(results, models)
    else:
        report = document(results)
    save_csv(docs / f"{stem}.csv", rows)
    save_study(data, docs / (f"{stem}.json.gz" if other else f"{stem}.json"))
    save_bytes(docs / f"{stem}.md", report.encode())
