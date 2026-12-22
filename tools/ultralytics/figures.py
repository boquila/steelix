"""Plot measured rates and the coverage behind them using the main README style."""

from collections import Counter

if __package__:
    from .records import quality
    from .summary import TASKS, overview, scores, tasks
else:
    from records import quality
    from summary import TASKS, overview, scores, tasks

import batch_scaling
from latency_plot import COLORS, INK, MUTED, bar_keys, gpu_backends, paired
import performance_report

METRICS = {
    "samples_per_second": "Throughput ↑",
    "load_ms": "Load ↓", "load_first_ms": "First result ↓",
    "median_ms": "Warm median ↓", "mean_ms": "Warm mean ↓",
    "p95_ms": "Warm p95 ↓", "p99_ms": "Warm p99 ↓",
    "ram": "Peak RAM ↓", "vram": "Sampled VRAM ↓",
    "cold_load_ms": "Empty · load ↓", "cold_first_ms": "Empty · first result ↓",
    "cold_ram_mib": "Empty · RAM ↓", "cold_vram_mib": "Empty · sampled VRAM ↓",
    "rust_allocations_per_call": "Rust allocations ↓", "rust_reallocations_per_call": "Rust resizes ↓",
    "rust_deallocations_per_call": "Rust frees ↓", "rust_bytes_allocated_per_call": "Rust bytes ↓",
    "asan_requests_per_call": "ASan requests ↓", "asan_frees_per_call": "ASan frees ↓",
    "asan_requested_bytes_per_call": "ASan bytes ↓", "batch_scaling": "Batch scaling ↑",
}


def counts(path, title, caption, keys, columns, rows, *, pairs=False):
    """Stack proportional bars with exact counts in fixed columns, including zero ties."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    height = 1.65 + len(keys)*.48
    fig, ax = plt.subplots(figsize=(13, height))
    fig.subplots_adjust(left=.20, right=.985, bottom=.38/height, top=1-1.32/height)
    fig.text(.017, 1-.34/height, title, weight="bold", color=INK, fontsize=17)
    fig.text(.017, 1-.75/height, caption, fontsize=10.5, color=MUTED)
    panels = bar_keys("WGPU/Vulkan", "WebGPU/Vulkan", False) if pairs else {}
    legend = [entry for panel in panels.values() for entry in panel.values()]
    legend += [(name, color) for k, name, color in columns if k not in panels.get("CPU", {})]
    fig.legend(handles=[Patch(color=c, label=name) for name, c in legend],
               bbox_to_anchor=(.99, 1-.03/height), loc="upper right", fontsize=9.4,
               ncol=len(legend), frameon=False, handlelength=1, columnspacing=1.1)
    ax.set_xlim(0, 1)
    ax.set_ylim(len(keys)-.4, -.6)
    ax.axis("off")
    for section, (heading, values) in enumerate(rows):
        width = 1 / len(rows)
        x = section*width
        bar = (.38 if pairs else .30)*width
        col = (width - bar - .02)/len(columns)
        ax.text(x, -.77, "Vulkan" if heading == "GPU" else heading, weight="bold", color=INK, size=11)
        for j, (field, name, _) in enumerate(columns, 1):
            ax.text(x+bar+(j-.5)*col, -.77, name, ha="center", color=INK, size=9.5, weight="bold")
        for i, (metric, label) in enumerate(keys.items()):
            if section == 0:
                ax.text(-.225, i, label, va="center", color=INK, size=11, weight="bold")
                if i:
                    ax.axhline(i-.5, xmin=-.226, color="#e5ebef", linewidth=.7, clip_on=False)
            tallies = values[metric]
            total = sum(tallies.values())
            left = x
            for j, (field, name, color) in enumerate(columns, 1):
                n = tallies[field]
                if n:
                    size = n/total*bar
                    if pairs and field in panels[heading]:
                        color = panels[heading][field][1]
                    ax.barh(i, size, left=left, height=.54, color=color)
                    left += size
                ax.text(x+bar+(j-.5)*col, i, str(n) if total else "—", ha="center", va="center",
                        weight="bold" if n else "normal", color=INK if n else MUTED, size=10.5)
    fig.savefig(path, dpi=145, facecolor="white", bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


def outcomes(results, cases, assets):
    totals = list(scores(results))
    columns = [("steelix", "Steelix", COLORS["steelix"]), ("ort", "ORT", COLORS["ort"]),
               ("tie", "Tie", "#8ea5b7"), ("zero tie", "Both 0", "#d0dbe2"), ("missing", "Gap", "#ee9622")]
    data = [(dev, {k: Counter(o for _, d, _, m, o in totals if m == k and d == dev) for k in METRICS})
            for dev in ("CPU", "GPU")]
    cpu = data[0][1]
    counts(assets/"ultralytics-metrics.png", "Which runtime leads?",
           f"{cpu['samples_per_second'].total()} comparisons per bar, {cpu['batch_scaling'].total()} for scaling"
           "    ·    Empty = fresh shader cache    ·    ORT = ONNX Runtime",
           METRICS, columns, data, pairs=True)

    statuses = [("within tolerance", "Match", COLORS["steelix"]),
                ("control confirms low scores", "Low scores¹", "#53acce"),
                ("reordered detections", "Reordered", "#8ea5b7"),
                ("raw difference", "Raw diff.", "#eead36"),
                ("decision change", "Prediction Δ", "#c55257")]
    names = {"steelix-cpu": "Steelix CPU", "steelix-vulkan": "Steelix WGPU (Vulkan)",
             "ort-vulkan": "ORT WebGPU (Vulkan)"}
    data = {s: Counter(quality(g) for k, g in cases.items() if k[2] == s) for s in names}
    counts(assets/"ultralytics-accuracy.png", "Output checks",
           "Reference   ·   ONNX Runtime CPU    ·    ¹ Low scores also varied in the CPU control. Prediction Δ includes a single changed pixel.",
           names, statuses, [("Model and batch pairs", data)])


def catalog(results, labels, assets, study="Ultralytics"):
    paired(results, labels, assets/"ultralytics-all.svg", throughput=True,
           study=f"{study}   ·   {len(results)} models")


def cache_rows(results):
    """Show both driver cache states together without double counting any trial."""
    expanded = []
    for data, groups in results:
        lines = []
        for device, batch, pair in groups:
            if device == "CPU":
                lines.append((device, batch, pair))
                continue
            empty = {
                rt: dict(r, load_ms=r["cold_load_ms"], load_first_ms=r["cold_first_ms"],
                         ram=r["cold_ram_mib"], vram=r["cold_vram_mib"], median_ms=None)
                for rt, r in pair.items()
            }
            lines.append((device, f"{batch} · Shared", pair))
            lines.append((device, f"{batch} · Empty", empty))
        expanded.append((data, lines))
    return expanded


def render(results, labels, comparison, cases, assets):
    parts = tasks(results)
    names, rows = overview(parts)
    api, _, _ = gpu_backends(rows, names)
    assets.mkdir(exist_ok=True)
    catalog(results, labels, assets)
    paired(rows, names, assets/"ultralytics-overview.png", throughput=True, study="Ultralytics", aggregate=True)
    paired(rows, names, assets/"ultralytics-latency.png", throughput=False, study="Ultralytics", aggregate=True)
    startup = cache_rows(rows)
    performance_report.overview(startup, assets/"ultralytics-load.png", startup=True, models=names, aggregate=True)
    batch_scaling.suite_chart(rows, names, api, assets/"ultralytics-batching.png")
    other_names, series = comparison
    paired(series, other_names, assets/"ultralytics-studies.png", throughput=True, study="Case studies", aggregate=True)
    for task, group in parts.items():
        paired(group, labels, assets/f"ultralytics-{task}.png", throughput=True, study=TASKS[task])
        paired(group, labels, assets/f"ultralytics-{task}-tails.png", throughput=False, study=TASKS[task])
    outcomes(results, cases, assets)
    for suffix, title, columns in [
        ("memory", "Memory", [("ram", "Peak RAM · MiB"), ("vram", "Highest sampled VRAM · MiB")]),
        ("allocations", "Allocations per call",
         [("rust_allocations_per_call", "Rust allocations"), ("rust_bytes_allocated_per_call", "Rust bytes"),
          ("asan_requests_per_call", "ASan requests"), ("asan_requested_bytes_per_call", "ASan bytes")]),
    ]:
        series = startup if suffix == "memory" else rows
        performance_report.chart(series, [(k, t, ",.2f") for k, t in columns], title + "   ↓   Lower is better",
                                 "Arithmetic means by task    ·    Rust and ASan counts overlap." if suffix == "allocations"
                                 else "WGPU vs WebGPU on Vulkan   ·   Shared or empty shader cache   ·   Means include startup. VRAM samples can miss brief peaks.",
                                 assets/f"ultralytics-{suffix}.png", models=names)
