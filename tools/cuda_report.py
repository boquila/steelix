"""Compare Steelix backends using the paired study's inputs and trial metrics."""

import re
from collections import Counter
from math import isfinite, prod

import latency_plot
import performance_gate as gate
import performance_report as report
from study import GEMMA, hardware_name

BATCHES = (1, 4, 8)
RATE = "samples_per_second"
ORT_CUDA = "ONNX Runtime CUDA"
MISSING = "ONNX Runtime CUDA did not record RAM, VRAM or allocation counts."
LEGACY_PRECISION = "FP32, including three-part inputs for exact BF16 weights on SM80+"
PRECISION = ("On SM80+, eligible products with exact BF16 weights accumulate in FP32. "
             "GPU checks can permit two FP16 input terms in place of three BF16 terms")


def recorded_precision(series):
    """Absence is allowed on old records. Never infer their math from today's code."""
    if "precision" in series and series["precision"] not in (LEGACY_PRECISION, PRECISION):
        raise ValueError("Unknown Steelix CUDA precision")
    return series.get("precision")


def validate_counters(trial):
    counts = trial["allocation_counters"]
    fields = ("allocations", "reallocations", "deallocations", "bytes_allocated")
    if counts is not None and (not isinstance(counts, dict) or any(
            type(counts.get(k)) is not int or counts[k] < 0 for k in fields)):
        raise ValueError("Invalid CUDA Rust allocation counters")
    # Unavailable peaks stay missing in the gate. A reported VRAM peak
    # requires evidence that the video memory sampler actually ran.
    memory = trial["memory"]
    if memory is not None:
        if not isinstance(memory, dict):
            raise ValueError("Invalid CUDA memory record")
        for key in ("peak_rss_bytes", "peak_dedicated_vram_bytes"):
            peak = memory.get(key)
            if peak is not None and (type(peak) is not int or peak <= 0):
                raise ValueError("Invalid CUDA memory peak")
        samples = memory.get("gpu_samples")
        if memory.get("peak_dedicated_vram_bytes") is not None and (
                type(samples) is not int or samples <= 0):
            raise ValueError("Missing CUDA video memory samples")


def cuda_metrics(model):
    """Validate the extra path independently of the two ONNX Runtime providers."""
    cuda = model["cuda"]
    recorded_precision(cuda)
    hashes = cuda["binaries"]
    heap = "msvc-asan" in hashes
    builds = ["steelix-timing", "steelix-allocations"]
    if heap:
        builds.extend(["steelix-heap", "msvc-asan"])
    if (any(not re.fullmatch("[a-f0-9]{64}", hashes.get(k, "")) for k in builds)
            or len({hashes[k] for k in builds}) != len(builds)
            or hashes.get("msvc-asan") != model["binaries"].get("msvc-asan")):
        raise ValueError("Missing or inconsistent CUDA benchmark binaries")

    device = hardware_name(model["host"]["steelix_gpu"]) + " (CUDA)"
    if any((r["runtime"], r["backend"], r.get("device")) != ("steelix", "cuda", device)
           or r.get("execution_batch") != r["batch"] or r.get("cpu_fallback_allowed")
           or "webgpu_api" in r or "error" in r
           for r in cuda["checks"] + cuda["trials"]):
        raise ValueError("CUDA runtime, device or execution batch changed")
    if (sorted(c["batch"] for c in cuda["checks"]) != list(BATCHES)
            or any(not gate.valid_outputs(model["model"], c["batch"], c.get("outputs"))
                   for c in cuda["checks"])):
        raise ValueError("Missing or failed CUDA output checks")
    if model["model"] == "yolo26n-seg":
        for check in cuda["checks"]:
            for output in check["outputs"]:
                mean, peak = output.get("mean_abs"), output.get("max_abs")
                if (any(type(x) not in (int, float) or not isfinite(x) for x in (mean, peak))
                        or not 0 <= mean <= peak):
                    raise ValueError("Invalid CUDA detector differences")

    methodology = model["methodology"]
    passes = [("timing", i + 1, methodology["runs"]) for i in range(methodology["repeats"])]
    passes += [("memory", 1, 40), ("allocations", 1, 100)]
    expected = Counter((b, *p) for b in BATCHES for p in passes)
    rows = []
    for trial in cuda["trials"]:
        if ((trial["mode"] == "allocations") != (trial["allocation_counters"] is not None)
                or trial["mode"] != "memory" and trial["memory"] is not None):
            raise ValueError("CUDA timing, memory and allocation passes must be separate")
        validate_counters(trial)
        sample = (trial["allocation_counters"] or {}).get("heap")
        # trial_row also checks the collector's calibration and totals.
        if (trial["model"] != model["model"]
                or (sample is not None) != (heap and trial["mode"] == "allocations")
                or sample is not None and sample.get("runtime_sha256") != hashes["msvc-asan"]):
            raise ValueError("CUDA model or Windows heap collector changed")
        rows.append(report.trial_row(trial))
    if Counter((r["batch"], r["measurement"], r["trial"], r["calls"]) for r in rows) != expected:
        raise ValueError("Incomplete or duplicate CUDA trials")
    return {
        b: report.metrics(
            [r for r in rows if r["batch"] == b and r["measurement"] == "timing"],
            *(next(r for r in rows if r["batch"] == b and r["measurement"] == mode)
              for mode in ("memory", "allocations")),
        )
        for b in BATCHES
    }


def collect(data, *, include_ort_cuda=False):
    """Keep the original gate and partial-resume validation independent of the timing supplement."""
    models, results = report.collect(data)
    supplemental = include_ort_cuda and any("ort_cuda" in m for m in data["models"])
    if supplemental:
        results = report.throughput_rows(results)
    first = data["models"][0]
    api, web = latency_plot.gpu_backends(results)
    api = api.replace(" (Vulkan HAL)", " (Vulkan)")
    colors = latency_plot.bar_keys(api, web, latency_plot.has_windows(results), ort_cuda=supplemental)
    providers = [k for k in colors["GPU"] if k != "steelix"]
    keys = [("Steelix CUDA", latency_plot.COLORS["cuda"]), (f"Steelix {api}", colors["GPU"]["steelix"][1]),
            colors["CPU"]["steelix"], *(colors["GPU"][k] for k in providers)]
    rows = []
    for model, groups in results:
        gate.validate_build(model, first)
        methods = gate.validate_inputs(model["model"], model["inputs"])
        if model.get("graph_validation", dict.fromkeys(methods, "file_sha256")) != methods:
            raise ValueError("Missing or incorrect graph validation method")
        gate.validate_protocol(model)
        if recorded_precision(model["cuda"]) != recorded_precision(first["cuda"]):
            raise ValueError("CUDA precision changed during the study")
        if model["cuda"]["binaries"] != first["cuda"]["binaries"]:
            raise ValueError("CUDA benchmark binaries changed during the study")
        name = models[model["model"]][0]
        base = {(device, b): pair for device, b, pair in groups}
        cuda = {b: base["GPU", b]["cuda"] for b in BATCHES} if supplemental else cuda_metrics(model)
        for b in BATCHES:
            gpu = base["GPU", b]
            cases = [cuda[b], gpu["steelix"], base["CPU", b]["steelix"],
                     *(gpu[k] for k in providers)]
            best = latency_plot.best_ort_rate(gpu, ort_cuda=supplemental)
            rows.append((name, b, [
                dict(c, relative=c[RATE] / best if best and RATE in c else None)
                for c in cases
            ]))
    return keys, rows


def scaling(rows):
    """Compare each backend with its own batch 1 throughput."""
    for i in range(0, len(rows), len(BATCHES)):
        name, _, first = rows[i]
        larger = rows[i + 1:i + len(BATCHES)]
        yield name, None, [
            {b: cases[j][RATE] / case[RATE] for _, b, cases in larger}
            for j, case in enumerate(first)
        ]


def label(field, v, *, ratios=False):
    if v is None:
        return report.DASH
    if ratios or field == "relative":
        if v != 1 and round(v, 2) == 1:
            return f"{v:.4f}×"
        return f"{v:.2f}×"
    if field.endswith("_ms"):
        return f"{v:.3f}" if v < 10 else f"{v:.2f}"
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def chart(path, title, caption, keys, rows, columns, *, ratios=False, note=""):
    """Share a linear scale across backends and batches within each model."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.transforms import blended_transform_factory

    def value(case, field):
        return case.get(field, case.get("alloc", {}).get(field))

    ink, muted = latency_plot.INK, latency_plot.MUTED
    extra = .32 if note else 0
    height = 2.3 + (.22 * len(keys) + .16) * len(rows) + extra
    fig, axes = plt.subplots(1, len(columns), figsize=(15, height))
    fig.subplots_adjust(left=.265, right=.985, top=1 - 1.94 / height,
                        bottom=(.34 + extra) / height, wspace=.105)
    if note:
        fig.text(.014, .15 / height, note, color=muted, size=10.5)
    fig.text(.014, 1 - .16 / height, title, size=18, va="top", weight="bold", color=ink)
    fig.text(.014, 1 - .58 / height, caption, size=11, va="top", color=muted)
    fig.legend(handles=[Patch(color=c, label=k + ("*" if k == ORT_CUDA and note else ""))
                        for k, c in keys], frameon=False, columnspacing=1.1 if len(keys) > 5 else 2,
               loc="upper left", bbox_to_anchor=(.014, 1 - .98 / height),
               ncol=len(keys), borderpad=0, borderaxespad=0, fontsize=11, labelcolor=ink)
    left = blended_transform_factory(fig.transFigure, axes[0].transData)
    step = .84 / len(keys)
    offsets = [(i - (len(keys) - 1) / 2) * step for i in range(len(keys))]
    width = step * .8
    for ax, (field, heading, scale) in zip(axes, columns, strict=True):
        ax.set_title(heading, loc="left", size=12, weight="bold", color=ink, pad=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(len(rows) - .5, -.5)
        ax.axis("off")
        limits = {}
        common = ratios or field == "relative"
        span = .80 if ratios else .61
        for name, _, cases in rows:
            group = None if common else name
            for other, _, key in columns:
                if key == scale:
                    limits[group] = max(limits.get(group, 1 if common else 0),
                                        *(value(c, other) or 0 for c in cases))
        if common:
            ax.axvline(span / limits[None], color=muted, lw=1, ls="--", zorder=0)
        for i, (name, batch, cases) in enumerate(rows):
            new_model = i == 0 or name != rows[i - 1][0]
            if i:
                ax.axhline(i - .5, color="#bdcbd5" if new_model else "#e5ebef",
                           lw=1 if new_model else .7)
            if ax is axes[0]:
                if new_model:
                    ax.text(.014, i if ratios else i + 1, name, transform=left, color=ink,
                            va="center", size=11, weight="bold")
                if batch:
                    ax.text(.184, i, f"B{batch}", transform=left, va="center", color=muted, size=11)
            limit = limits[None if common else name] or 1
            for case, (key, color), dy in zip(cases, keys, offsets, strict=True):
                y = i + dy
                if ax is axes[0]:
                    short = key.split()[1] if key.startswith("Steelix") else key.split("/")[-1].split()[-1]
                    if key == ORT_CUDA:
                        short = "ORT CUDA"
                    ax.text(.248, y, short, transform=left, ha="right",
                            va="center", size=9.5, color=muted)
                    ax.plot(.256, y, "s", color=color, ms=5, transform=left, clip_on=False)
                v = value(case, field)
                if v:
                    ax.barh(y, (v / limit) * span, height=width, color=color)
                ax.text(1, y, label(field, v, ratios=ratios), ha="right", va="center", color=ink, size=10.4)
    fig.savefig(path, dpi=145, facecolor="white", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def detector_errors(data):
    """Plot each raw detector output separately so mask errors stay legible."""
    detector = next(m for m in data["models"] if m["model"] == "yolo26n-seg")
    checks = {c["batch"]: c["outputs"] for c in detector["cuda"]["checks"]}
    lines = ["Output           Batch  Largest difference       Mean difference          Over limit"]
    for i, name in enumerate(("Detections", "Mask prototypes")):
        outputs = [checks[b][i] for b in BATCHES]
        limits = {k: max(o[k] for o in outputs) for k in ("max_abs", "mean_abs")}
        for batch, output in zip(BATCHES, outputs, strict=True):
            bars = []
            for key, limit in limits.items():
                value = output[key]
                bar = "█" * round(10 * value / limit) if limit else ""
                bars.append(f"{bar:<10} {value:>11.6g}")
            lines.append(f"{name:<16} {batch:>5}  {bars[0]}   {bars[1]}   {output['outside_tolerance']:>10,}")
    return "\n".join(lines)


def document(data, keys, rows):
    def counts(i):
        pairs = [(c[0][RATE], c[i][RATE]) for _, _, c in rows if RATE in c[i]]
        wins = sum(left > right for left, right in pairs)
        return f"{wins}/{len(pairs)} against {keys[i][0]}" if pairs else f"no results for {keys[i][0]}"

    supplemental = keys[-1][0] == ORT_CUDA
    title = "WebGPU and CUDA" if supplemental else "WebGPU"
    baseline = "GPU" if supplemental else "WebGPU"
    reference = (", " if supplemental else " and ").join(counts(i) for i in range(3, len(keys)))
    measured = [c[0]["relative"] for _, _, c in rows if c[0]["relative"] is not None]
    wins = sum(r > 1 for r in measured)
    headline = (f"Steelix CUDA processed more inputs per second than the fastest available "
                f"ONNX Runtime {baseline} path in {wins}/{len(measured)} cases."
                if measured else "No WebGPU baseline was available.")
    first = data["models"][0]
    host = first["host"]
    revision = first["cuda"].get("revision", first["revision"])
    policy = recorded_precision(first["cuda"])
    arithmetic = (" includes 32-bit accumulation on Tensor Cores when weights fit exactly in BF16"
                  if policy == LEGACY_PRECISION else " · " + (policy or "Not recorded"))
    api_note = " D3D12 means Direct3D 12." if "windows_webgpu" in first else ""
    text = next(m for m in data["models"] if m["model"] == GEMMA)
    tokens = [c["outputs"][0] for c in text["cuda"]["checks"]]
    errors = sum(o["outside_tolerance"] for o in tokens)
    total = sum(prod(o["shape"]) for o in tokens)
    runtime = "Steelix CUDA" if supplemental else "CUDA"
    note = (f"{runtime} exceeded the per-value tolerance for {errors:,} of {total:,} EmbeddingGemma "
            "token values. For each token (a piece of text), the 768 values passed the error and similarity checks as a group."
            if errors else f"All {runtime} values passed the per-value tolerance check.")
    boxes = next(m for m in data["models"] if m["model"] == "yolo26n-seg")["cuda"]["checks"]
    decisions = ""
    if all(c["outputs"][0].get("unmatched_anchors") == 0 and "rows_above_0.001" in c["outputs"][0] for c in boxes):
        count = sum(c["outputs"][0]["rows_above_0.001"] for c in boxes)
        decisions = (f"Across the three batches, all {count:,} candidate boxes with a top class score of at least 0.001 in either result matched the CPU reference within tolerance. "
                     "No top score crossed that threshold, and the winning class agreed for every such box.")
    monitoring = ""
    if any(t.get("activity", {}).get("status") == "unmonitored"
           for m in data["models"] for t in m["cuda"]["trials"]):
        monitoring = " GPU utilization readings were incomplete. CPU load and GPU board power were also sampled."
    precision = ""
    scope = "The remaining plots compare Steelix backends."
    if supplemental:
        precision = report.ort_cuda_note(data["models"]).replace(
            "](#output-differences)", "](performance-comparison.md#output-differences)")
        scope = f"The latency and batching charts include the separate ONNX Runtime CUDA run. {MISSING}"
    return f"""# Switching from ONNX Runtime {title} to Steelix CUDA

**{headline}** Other programs on this computer can affect small differences.

{precision}{report.control_note(data["models"])}Within Steelix, CUDA won {counts(1)} and {counts(2)}.
The test used {hardware_name(host["steelix_gpu"])} and {host["cpu"]} with {host["threads"]} benchmark threads.

{note}
The [text passages](../tools/passages.json) averaged 55% padding. CUDA can reuse results for repeated rows, so longer text may scale differently.

![Throughput, load time, first result and warm median](assets/cuda-overview.png)

CUDA wins by {baseline} path were {reference}.{api_note} The [main chart](performance-comparison.md) identifies which {baseline} tests used CPU operations.
A dash marks an unavailable result. {scope}

![Warm median, p95 and p99 latency](assets/cuda-latency.png)

[Compare with ONNX Runtime](performance-comparison.md) · [Trial values](performance-comparison.csv) · [Raw measurements](performance-comparison.json) · [CUDA comparison checks](../tools/cuda_gate.py)

[Compare 520 more CUDA cases](cuda-study.md) · [Compare CUDA revisions and check the default build](cuda-development.md) · [All performance checks](gate-findings.json)

![Throughput relative to batch 1](assets/cuda-batching.png)

![Peak RAM, sampled video memory and allocations per call](assets/cuda-resources.png)

Windows totals the benchmark process’s local video memory across adapters. The sampler waits 5 ms between queries and may miss short peaks.

### Raw YOLO26n-seg differences

Steelix CUDA vs ONNX Runtime CPU. Lower absolute differences are better. Each output and column has its own scale.
The check includes every score, even below 0.001. The limit for each value is 0.0001 plus 0.01% of the absolute CPU value.

```text
{detector_errors(data)}
```

{decisions}

<details>
<summary>How to read the measurements</summary>

- A batch groups inputs in one call. An input is an image, a five-second audio clip or a text passage.
- The {baseline} ratio divides each median rate by the best available ONNX Runtime {baseline} median for the same model and batch. A ratio of 1× means equal throughput. Ratios share one scale. Time and throughput scales vary by model.
- Steelix CUDA [`{revision[:8]}`](https://github.com/boquila/steelix/commit/{revision}) and ONNX Runtime used the [same verified models and inputs](../tools/study.json). ONNX Runtime {first.get("reference", "")} CPU supplied the reference answers. Steelix looked up EmbeddingGemma tokens on the CPU before uploading them. [CUDA matrix precision](runtime.md#cuda){arithmetic}.
- Accuracy checks ran before timing. The CUDA driver could reuse compiled kernels from its cache. A first run with an empty cache can take longer.
- Each timing is the median across three trials of 100 calls after ten warm-up calls. Memory and allocations use separate passes.{monitoring}
- Rust counts allocations in Rust code. Microsoft AddressSanitizer (ASan) counts heap requests it can observe, including resizes. These counts overlap. Drivers may bypass ASan.

</details>
"""


def publish(data, docs):
    keys, rows = collect(data, include_ort_cuda=True)
    supplemental = keys[-1][0] == ORT_CUDA
    baseline = "ORT GPU" if supplemental else "WebGPU"
    note = ""
    if supplemental:
        failed = sum(not cases[-1]["outputs_valid"] for _, _, cases in rows)
        note = (f"* ONNX Runtime CUDA ran separately with default settings. {failed}/{len(rows)} cases exceeded "
                "the ONNX Runtime CPU error limits. Comparisons include all timings.")
    assets = docs / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    text = document(data, keys, rows)
    chart(assets / "cuda-overview.png", "Steelix and ONNX Runtime throughput and time to a result",
          f"↑ Higher is better   ↓ Lower is better   ·   B = batch size   ·   Dashed line = best {baseline} rate   ·   First includes load. Scales vary by model except for ratios.",
          keys, rows, [(RATE, "Inputs/s ↑", "rate"), ("relative", f"vs best {baseline} ↑", "relative"),
                       ("load_ms", "Load · ms ↓", "start"),
                       ("load_first_ms", "First · ms ↓", "start"), ("median_ms", "Warm · ms ↓", "warm")], note=note)

    def timed(series):
        return series[:3] + series[-1:] if supplemental else series[:3]

    keys = timed(keys)
    rows = [(model, b, timed(cases)) for model, b, cases in rows]
    chart(assets / "cuda-latency.png", "Warm time per batch   ↓   Lower is better",
          "B = batch size    ·    One scale per model. The 95th and 99th percentiles show how long slower calls took.",
          keys, rows, [(k + "_ms", label + " · ms", "time")
                       for k, label in (("median", "Median"), ("p95", "p95"), ("p99", "p99"))], note=note)
    chart(assets / "cuda-batching.png", "Throughput gain over batch 1   ↑   Higher is better",
          "The dashed line marks unchanged throughput. A gain of 2× means twice as many inputs per second on the same backend.",
          keys, list(scaling(rows)), [(b, f"Batch {b} vs batch 1", "gain") for b in (4, 8)], ratios=True, note=note)
    chart(assets / "cuda-resources.png", "Peak RAM, sampled video memory and allocation counts   ↓   Lower is better",
          "B = batch size    ·    Scale per model    ·    A dash means unavailable or inapplicable. Equal zero counts are ties. Rust and ASan counts overlap.",
          keys[:3], [(m, b, c[:3]) for m, b, c in rows], [("ram", "RAM · MiB", "ram"), ("vram", "Video RAM · MiB", "vram"),
                       ("rust_allocations_per_call", "Rust allocations/call", "rust"),
                       ("asan_requests_per_call", "ASan requests/call", "asan")], note=MISSING if supplemental else "")
    (docs / "cuda.md").write_text(text, encoding="utf-8", newline="\n")
