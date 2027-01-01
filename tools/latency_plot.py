"""Compare speed on CPU and GPU, with one scale per panel."""

INK, MUTED = "#172633", "#435568"
COLORS = {
    "steelix": "#33DA72", "cuda": "#B85400", "ort": "#5754A5",
    "windows": "#0A89B3", "ort_cuda": "#A72D69",
}
P95, P99 = "#FFB536", "#203548"


def has_windows(results):
    return any("windows" in pair for _, groups in results for _, _, pair in groups)


def best_ort_rate(pair, *, ort_cuda=False):
    """Keep the paired WebGPU baseline unless the overview includes ONNX Runtime CUDA."""
    providers = ("ort", "windows", "ort_cuda") if ort_cuda else ("ort", "windows")
    return max((r["samples_per_second"] for k, r in pair.items()
                if k in providers and r.get("samples_per_second") is not None), default=None)


def gain_baseline(pair, runtime, study):
    """The five-model overview compares both Steelix GPUs with the fastest ORT GPU."""
    if study and runtime == "cuda":
        return pair.get("ort_cuda", {}).get("samples_per_second")
    return best_ort_rate(pair, ort_cuda=not study)


def milliseconds(value):
    return format(value, ".3f" if value < 1 else ".2f")


def bar_keys(api, baseline, windows, *, cuda=False, ort_cuda=False):
    """Use one key per measured runtime and backend, even in a shared legend."""
    def label(name):
        return name.replace(" (Vulkan HAL)", "/Vulkan").replace(" (Vulkan)", "/Vulkan")

    graphics = {"steelix": (f"Steelix {label(api)}", COLORS["steelix"])}
    if cuda:
        graphics["cuda"] = ("Steelix CUDA", COLORS["cuda"])
    graphics["ort"] = (f"ONNX Runtime {label(baseline)}", COLORS["ort"])
    if windows:
        graphics["windows"] = ("ONNX Runtime WebGPU/D3D12", COLORS["windows"])
    if ort_cuda:
        graphics["ort_cuda"] = ("ONNX Runtime CUDA", COLORS["ort_cuda"])
    return {
        "CPU": {
            "steelix": ("Steelix CPU", "#17AD60"),
            "ort": ("ONNX Runtime CPU", "#516D89"),
        },
        "GPU": graphics,
    }


def panel_key(ax, entries, bottom):
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color=color, label=label) for label, color in entries.values()],
        loc="lower left",
        bbox_to_anchor=(ax.get_position().x0, bottom),
        bbox_transform=ax.figure.transFigure,
        borderpad=0, borderaxespad=0, frameon=False, handlelength=1.3,
        labelspacing=.35, handletextpad=.55, fontsize=10.1, labelcolor=INK,
    )


def geometry(count):
    """Bar centers and thickness within a single batch."""
    if count == 5:
        return (-.36, -.18, 0, .18, .36), .14
    if count == 4:
        return (-.33, -.11, .11, .33), .17
    if count == 3:
        return (-.28, 0, .28), .22
    if count == 2:
        return (-.19, .19), .30
    return (0,), .56


def chart(results, models, path):
    paired(results, models, path, throughput=False)


def gpu_backends(results):
    """Keep the same provider labels in every chart and in the report."""
    apis, baselines = set(), set()
    for data, groups in results:
        for device, _, pair in groups:
            if device == "GPU":
                apis.add(pair["steelix"]["backend"])
                api = data.get("host", {}).get("ort_webgpu")
                baselines.add(pair["ort"]["backend"] + (f" ({api})" if api else ""))
    if apis == {"WGPU (Vulkan)", "WGPU (Vulkan HAL)"}:
        apis = {"WGPU (Vulkan)"}
    (api,), (baseline,) = apis, baselines
    return api, baseline


def joined(items):
    return " and ".join(filter(None, (", ".join(items[:-1]), items[-1])))


def cpu_placement_notes(results, models):
    """Describe profiled CPU operators separately from host transfers."""
    def placements(source):
        by_model = {}
        for data, _ in results:
            series = data if source is None else data.get(source, {})
            for check in series.get("checks", []):
                if check["runtime"] == "ort" and check["backend"] != "cpu" and "cpu_ops" in check:
                    by_model.setdefault(data["model"], {})[check["batch"]] = bool(check["cpu_ops"])
        return by_model

    def describe(label, cases, suffix=""):
        if not cases:
            return []
        count = sum(sum(batches.values()) for batches in cases.values())
        total = sum(len(batches) for batches in cases.values())
        if not count:
            return [f"ONNX Runtime {label} ran no model operations on the CPU in these {total} tests."]
        # Combine models only when exactly the same batch sizes used CPU operators.
        groups = {}
        for model, batches in cases.items():
            active = tuple(sorted(b for b, used in batches.items() if used))
            if active:
                groups.setdefault(active, []).append(models[model][0].split()[0])
        parts = []
        for batches, names in groups.items():
            size = "batch" if len(batches) == 1 else "batches"
            parts.append(f"{joined(names)} at {size} {joined(list(map(str, batches)))}")
        return [f"ONNX Runtime {label} ran some operations on the CPU only for "
                f"{joined(parts)} ({count}/{total}{suffix})."]

    web, windows = placements(None), placements("windows_webgpu")
    if web == windows:
        lines = describe("WebGPU", web, " for each API")
    elif windows:
        lines = describe("WebGPU/Vulkan", web) + describe("WebGPU/D3D12", windows)
    else:
        lines = describe("WebGPU", web)
    return lines + describe("CUDA", placements("ort_cuda"))


def cuda_differences(pairs, aggregate, throughput):
    """Count only measured CUDA series. A group can contain several failed checks."""
    counts = []
    for key, name in (("cuda", "Steelix CUDA"), ("ort_cuda", "ONNX Runtime CUDA")):
        rows = [p[key] for p in pairs if p.get(key, {}).get("samples_per_second") is not None]
        failed = sum(r.get("outputs_valid") is False for r in rows)
        if failed:
            counts.append(f"{name} {failed}/{len(rows)}")
    if not counts:
        return ""
    unit = "Group rows with a model outside CPU tolerance" if aggregate else "Cases outside CPU tolerance"
    return "* " + unit + "   ·   " + "   ·   ".join(counts) + (". Gains include their timings." if throughput else ".")


def paired(results, models, path, *, throughput, study=None, aggregate=False):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import blended_transform_factory

    api, baseline = gpu_backends(results)
    windows = has_windows(results)
    gpu = [pair for _, groups in results for device, _, pair in groups if device == "GPU"]
    cuda = any("cuda" in pair for pair in gpu)
    ort_cuda = any("ort_cuda" in pair for pair in gpu)
    keys = bar_keys(api, baseline, windows, cuda=cuda, ort_cuda=ort_cuda)
    if throughput:
        title = "Steelix vs ONNX Runtime"
        subtitle = "Median inputs per second   ↑   Higher is better    ·    Each item counts once. Lines show trial ranges. Gain is relative to ONNX Runtime."
        if windows:
            subtitle = "Inputs per second   ↑   Higher is better    ·    Lines show trial ranges. Gain compares Steelix with the faster ONNX Runtime result in each row."
        if cuda or ort_cuda:
            subtitle = ("Inputs per second   ↑   Higher is better    ·    Lines show trial ranges. "
                        "Each Steelix gain uses the best ONNX Runtime median for the same model, batch and device.")
        headings = ("Median", "Range", "Gain")
        columns = (1.43, 1.97, 2.37)
        if study:
            title = f"{title}   ·   {study}"
            subtitle = "Inputs per second   ↑   Higher is better    ·    Each model and backend has its own scale. Time is the median per batch. Gain compares throughput."
            if windows:
                subtitle = "Inputs per second   ↑   Higher is better    ·    Median batch time. Scale per model and backend. Gain uses the faster ONNX Runtime median."
            if aggregate:
                subtitle = "Inputs per second   ↑   Higher is better    ·    Geometric means by group. Time is the median per batch. Each group and backend has its own scale."
            if cuda or ort_cuda:
                scope = "Geometric means per group" if aggregate else "Median time per batch"
                web = "the faster WebGPU" if windows else "WebGPU"
                subtitle = (f"Inputs per second   ↑   Higher is better    ·    {scope}. "
                            f"Gains compare CPU with CPU, WGPU with {web} and CUDA with CUDA.")
            headings = ("Inputs/s", "Time (ms)", "Gain")
            columns = (1.42, 1.94, 2.37)
        host = results[0][0]["host"]
        note = f"{host['cpu']}   ·   {host['steelix_gpu'].rsplit(' (', 1)[0]}"
    else:
        title = "Warm latency per batch"
        subtitle = "Milliseconds per batch after warm-up   ↓   Lower is better    ·    p95 and p99 show slower calls. Each value is the median across trials."
        if study:
            title += f"   ·   {study}"
            subtitle = "Milliseconds after warm-up   ↓   Lower is better    ·    p95 and p99 include every timed call. Each model and backend has its own scale."
            if windows:
                subtitle = "Milliseconds per warm batch   ↓   Lower is better    ·    Medians across trials. Scale varies by model and backend."
            if aggregate:
                subtitle = "Milliseconds after warm-up   ↓   Lower is better    ·    Geometric means of per-model times. Each group and backend has its own scale."
        headings = ("Mean", "Median", "p95", "p99")
        columns = (1.4, 1.73, 2.05, 2.37)
        note = "Includes transfers between host and device."
    rows = sum(device == "CPU" for _, groups in results for device, _, _ in groups)
    # Keep one continuous chart, with the key and units near each set of models.
    breaks = set(range(5, len(results), 5)) if study and not aggregate else set()
    top, row_height = {
        2: (1.83, .62), 3: (2.02, .87), 4: (2.19, .90), 5: (2.40, 1.10),
    }[len(keys["GPU"])]
    differences = cuda_differences(gpu, aggregate, throughput)
    notes = []
    if study and (cuda or ort_cuda):
        if differences:
            top += .30
        profiled = [p["ort_cuda"]["cpu_nodes"] for p in gpu
                    if p.get("ort_cuda", {}).get("cpu_nodes") is not None]
        if profiled:
            unit = "group rows" if aggregate else "cases"
            notes.append(f"ONNX Runtime CUDA used CPU operations in {sum(bool(v) for v in profiled)}/{len(profiled)} {unit}. "
                         "The timings include those operations.")
        notes.append("CUDA was measured separately. Each panel uses a separate scale per "
                     + ("group." if aggregate else "model.") + " WebGPU timings include any CPU operations.")
    else:
        if differences:
            notes.append(differences)
        if ort_cuda:
            notes.extend(cpu_placement_notes(results, models))
    bottom = 1 + .30 * len(notes)
    height = top + bottom + .02 + row_height * (rows + len(breaks))
    fig, axes = plt.subplots(1, 2, figsize=(14.8, height))
    fig.subplots_adjust(
        left=0.22, right=0.783, top=1 - top / height, bottom=bottom / height, wspace=1.6
    )
    fig.text(0.012, 1 - 0.5 / height, title, size=19, weight="bold", color=INK)
    if not throughput:
        fig.legend(
            handles=[Patch(color=P95, label="To p95"), Patch(color=P99, label="To p99")],
            loc="upper right", bbox_to_anchor=(0.995, 1 - 0.2 / height),
            frameon=False, ncol=2, fontsize=11, handlelength=1.4,
        )
    fig.text(0.012, 1 - 0.95 / height, subtitle, color=MUTED, size=11)
    if study and differences:
        fig.text(0.012, 1 - 1.24 / height, differences, color=MUTED, size=10.5)
    for ax, device in zip(axes, ("CPU", "GPU"), strict=True):
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=10, colors=MUTED, pad=6)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="x", color="#e2e8eb", lw=0.8)
        if study:
            ax.set_xticks([.25, .5, .75, 1], [])
        names = keys[device]
        panel_key(ax, names, 1 - (top - .12) / height)
        for x, name in zip(columns, headings, strict=True):
            ax.text(
                x,
                1 + .28 / (height - top - bottom),
                name,
                transform=ax.transAxes,
                ha="right",
                color=INK,
                size=10.5,
                weight="bold",
            )
        pos = 0
        largest = 0
        for index, (data, groups) in enumerate(results):
            if index in breaks:
                ax.axhspan(pos - .5, pos + .5, xmin=-1.34 if ax is axes[0] else 0,
                           xmax=2.6 if ax is axes[0] else 2.4, color="#f0f5f7", clip_on=False, zorder=2)
                offsets, _ = geometry(len(names))
                for (name, color), dy in zip(names.values(), offsets, strict=True):
                    ax.plot(.03, pos + dy, "s", ms=8, color=color,
                            transform=ax.get_yaxis_transform(), clip_on=False, zorder=3)
                    ax.text(.092, pos + dy, name, transform=ax.get_yaxis_transform(),
                            va="center", color=INK, size=9.7)
                for x, name in zip(columns, headings, strict=True):
                    ax.text(x, pos, name, transform=ax.get_yaxis_transform(), va="center",
                            ha="right", weight="bold", size=10, color=INK)
                pos += 1
            selected = [g for g in groups if g[0] == device]
            scale = 1
            if study:
                field = "samples_per_second" if throughput else "p99_ms"
                scale = max((r[field] for _, _, pair in selected for r in pair.values()
                             if r.get(field) is not None), default=1) or 1
            if ax is axes[0]:
                model, task, *_ = models[data["model"]]
                if throughput and not study:
                    task = f"{models[data['model']][3]}/s · {task}"
                center = pos + (len(selected) - 1) / 2
                for text, dy, size, color, weight in [
                    (model, -0.17, 11.5, INK, "bold"),
                    (task, 0.20, 9.5, MUTED, "normal"),
                ]:
                    ax.text(
                        0.012,
                        center + dy,
                        text,
                        transform=blended_transform_factory(
                            fig.transFigure, ax.transData
                        ),
                        va="center",
                        color=color,
                        weight=weight,
                        size=size,
                        gid=f"model-{data['model']}" if text == model else None,
                    )
            for idx, (_, batch, pair) in enumerate(selected):
                if pos:
                    ax.axhline(
                        pos - 0.5,
                        xmin=-1.34 if ax is axes[0] and not idx else 0,
                        xmax=2.4,
                        color="#e5ebef" if idx else "#bdcbd5",
                        lw=0.7 if idx else 1.1,
                        clip_on=False,
                    )
                if ax is axes[0]:
                    ax.text(
                        -0.06,
                        pos,
                        f"Batch {batch}",
                        transform=ax.get_yaxis_transform(),
                        va="center",
                        ha="right",
                        color=MUTED,
                        size=10.5,
                    )
                order = [rt for rt in names if rt in pair]
                offsets, width = geometry(len(order))
                for runtime, offset in zip(order, offsets, strict=True):
                    y = pos + offset
                    row = pair[runtime]
                    color = names[runtime][1]
                    if row.get("samples_per_second") is None:
                        ax.text(columns[0], y, "—", transform=ax.get_yaxis_transform(),
                                ha="right", va="center", color=MUTED)
                        continue
                    mark = "*" if runtime in ("cuda", "ort_cuda") and row.get("outputs_valid") is False else ""
                    if throughput:
                        rate = row["samples_per_second"]
                        ax.barh(y, rate / scale, height=width, color=color)
                        if study:
                            detail = milliseconds(row["median_ms"])
                            largest = 1
                        else:
                            low, high = row["range"]
                            detail = f"{low:.1f}–{high:.1f}"
                            largest = max(largest, high)
                            ax.errorbar(
                                rate,
                                y,
                                xerr=[[rate - low], [high - rate]],
                                fmt="none",
                                ecolor=INK,
                                capsize=3,
                                lw=1,
                            )
                        best = gain_baseline(pair, runtime, study) if runtime in ("steelix", "cuda") else None
                        labels = (
                            f"{rate:.1f}{mark}",
                            detail,
                            f"{rate/best-1:+.1%}" if best else "",
                        )
                    else:
                        values = [
                            row[k] for k in ("mean_ms", "median_ms", "p95_ms", "p99_ms")
                        ]
                        left = 0
                        for value, fill in zip(
                            values[1:], (color, P95, P99), strict=True
                        ):
                            ax.barh(y, (value - left) / scale, left=left / scale, height=width, color=fill)
                            left = value
                        labels = [milliseconds(value) for value in values]
                        labels[1] += mark
                        largest = 1 if study else max(largest, *values)
                    for x, label, name in zip(columns, labels, headings, strict=True):
                        if label:
                            ax.text(
                                x,
                                y,
                                label,
                                transform=ax.get_yaxis_transform(),
                                ha="right",
                                va="center",
                                size=10,
                                color=INK,
                                weight="bold"
                                if name in ("Gain", "Median", "Inputs/s")
                                else "normal",
                            )
                pos += 1
        ax.set_xlim(0, largest * 1.03)
        ax.set_ylim(pos - 0.5, -0.5)
    if windows:
        note += "   ·   D3D12 = Direct3D 12" + ("" if ort_cuda else " (Windows package)")
    if ort_cuda and not study:
        if any("steelix_control" in data for data, _ in results):
            note += "   ·   Each CUDA backend ran separately. ONNX Runtime CUDA used default settings."
        else:
            note += "   ·   ONNX Runtime CUDA ran separately with default settings."
    elif windows and not ort_cuda and any(c.get("cpu_ops") for data, _ in results
                                         for series in (data, data.get("windows_webgpu", {}))
                                         for c in series.get("checks", [])):
        note += "   ·   WebGPU ran some operations on CPU."
    elif study and not (windows or cuda or ort_cuda):
        note += "   ·   WebGPU times include any CPU operations."
    if any(row.get("samples_per_second") is None for _, groups in results
           for _, _, pair in groups for row in pair.values()):
        note += "   ·   — Unavailable" if ort_cuda else "   ·   — GPU-only result unavailable"
    for index, line in enumerate(notes):
        fig.text(0.012, (.15 + (len(notes) - index) * .30) / height, line, color=MUTED, size=10.5)
    fig.text(0.012, 0.15 / height, note, color=MUTED, size=10.5)
    # Long catalogs stay searchable and sharp at any zoom.
    svg = str(path).endswith(".svg")
    meta = {"Date": None, "Title": title, "Description": subtitle} if svg else None
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "steelix"}):
        fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.12, metadata=meta)
    plt.close(fig)
