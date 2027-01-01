"""Show the gain from batching independently of absolute throughput."""

from dataclasses import dataclass, replace
from statistics import median

import latency_plot
from webgpu_trace import missing


@dataclass(frozen=True)
class CudaGain:
    key: str
    ratio: float | None
    smaller_groups: bool
    different: bool
    cpu_ops: bool


def cuda_gains(first, larger, batch):
    """Keep the two CUDA baselines separate, including absent measurements."""
    for key in ("cuda", "ort_cuda"):
        if key not in first and key not in larger:
            continue
        one, many = first.get(key, {}), larger.get(key, {})
        a, b = one.get("samples_per_second"), many.get("samples_per_second")
        yield CudaGain(
            key, b / a if a and b else None,
            (many.get("execution_batch") or batch) < batch,
            any(row.get("outputs_valid") is False for row in (one, many)),
            any(row.get("cpu_ops") or row.get("cpu_nodes") for row in (one, many)),
        )


@dataclass(frozen=True)
class Scaling:
    model: str
    cpu: tuple[float | None, float | None]
    wgpu: tuple[float | None, float | None]
    sequential: tuple[str, ...] = ()
    baseline_sequential: tuple[str, ...] = ()
    windows: tuple[float | None, ...] = ()
    cuda: tuple[CudaGain, ...] = ()

    def comparisons(self):
        yield "CPU", self.cpu
        yield "GPU", self.wgpu
        if self.windows:
            yield "D3D12", (self.wgpu[0], self.windows[0])


def precision(values):
    distinct = {v for v in values if v is not None}
    return 3 if len({round(v, 2) for v in distinct}) < len(distinct) else 2


def suite_scaling(results, models, batch):
    def gain(rates, device, rt):
        if any("samples_per_second" not in rates[device, b].get(rt, {}) for b in (1, batch)):
            return None
        return (rates[device, batch][rt]["samples_per_second"]
                / rates[device, 1][rt]["samples_per_second"])

    for model, groups in results:
        rates = {(device, batch): pair for device, batch, pair in groups}
        if ("GPU", batch) not in rates:
            continue

        def sequential(runtime):
            return tuple(c["backend"] for c in model.get("checks", [])
                         if c["runtime"] == runtime and c["batch"] == batch
                         and batch > 1 and c.get("execution_batch") == 1)

        yield Scaling(
            models[model["model"]][0],
            tuple(gain(rates, "CPU", rt) for rt in ("steelix", "ort")),
            tuple(gain(rates, "GPU", rt) for rt in ("steelix", "ort")),
            sequential("steelix"),
            sequential("ort"),
            windows=(gain(rates, "GPU", "windows"),) if "windows" in rates["GPU", batch] else (),
            cuda=tuple(cuda_gains(rates["GPU", 1], rates["GPU", batch], batch)),
        )


def rate(run, batch):
    """Median inputs per second across independently timed trials."""
    if not run or missing(run) or not run.get("trials"):
        return None
    return median(
        1e9 * batch * len(t["latency_ns"]) / t["elapsed_ns"] for t in run["trials"]
    )


def hub_scaling(records, batch):
    """Compare variable-batch exports to the same runtime's batch 1."""
    import cuda_plots
    from study_report import published_hub

    published = published_hub(records)

    def gain(row, device, runtime):
        first = rate(row.get(f"{runtime}-{device}-1"), 1)
        larger = rate(row.get(f"{runtime}-{device}-{batch}"), batch)
        return larger / first if first and larger else None

    for name, row in sorted(records.items(), key=lambda item: item[0].lower()):
        if not row["native"]:
            continue

        yield Scaling(
            name,
            (gain(row, "cpu", "steelix"), gain(row, "cpu", "ort")),
            (gain(row, "wgpu", "steelix"), gain(row, "wgpu", "ort")),
            tuple(
                device
                for device in ("cpu", "wgpu")
                if row[f"steelix-{device}-{batch}"]["execution_batch"] == 1
            ),
            tuple(
                device
                for device in ("cpu", "wgpu")
                if row.get(f"ort-{device}-{batch}", {}).get("execution_batch") == 1
            ),
            cuda=tuple(cuda_gains(cuda_plots.get("hub", name, 1),
                                  cuda_plots.get("hub", name, batch), batch)) if published else (),
        )


def suite_chart(results, models, api, path):
    rows = []
    for group in zip(
        *(suite_scaling(results, models, batch) for batch in (4, 8)), strict=True
    ):
        for batch, case in zip((4, 8), group, strict=True):
            rows.append(replace(case, model=f"{case.model}   ·   B{batch}"))
    _chart({None: rows}, api, path, graphics=results[0][0].get("host", {}).get("ort_webgpu"))


def hub_chart(records, batches, api, path, *, label=str):
    groups = {
        b: [replace(r, model=label(r.model)) for r in hub_scaling(records, b)]
        for b in batches
    }
    host = next(iter(records.values())).get("host", {})
    _chart(groups, api, path, graphics=host.get("ort_webgpu"))


def _chart(groups, api, path, *, graphics=None):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    # The long study uses one column per batch. The detailed comparison
    # already labels every row with its batch and keeps two wide columns.
    study = None not in groups
    count = len(next(iter(groups.values())))
    columns = [
        (device, batch, rows)
        for device in ("cpu", "wgpu")
        for batch, rows in groups.items()
    ]
    ink, muted = "#172633", "#435568"
    all_rows = [r for rows in groups.values() for r in rows]
    windows = any(r.windows for r in all_rows)
    cuda = {gain.key for row in all_rows for gain in row.cuda}
    baseline = f"WebGPU ({graphics})" if graphics else "WebGPU"
    keys = latency_plot.bar_keys(api, baseline, windows,
                                cuda="cuda" in cuda, ort_cuda="ort_cuda" in cuda)
    series = len(keys["GPU"])
    top = 1.53 + .23 * (series - 2) + (.45 if study else 0)
    row_height = (.5 if study else .65) + .21 * (series - 2)
    height = top + 0.88 + count * row_height
    width = 19 if study and cuda else 16 if study or windows or cuda else 13
    fig, axes = plt.subplots(
        1, len(columns), figsize=(width, height), sharex=True
    )
    fig.subplots_adjust(
        left=0.2 if study else 0.25,
        right=0.97,
        top=1 - top / height,
        bottom=0.81 / height,
        wspace=0.14,
    )
    fig.text(
        0.014,
        1 - 0.10 / height,
        "Throughput gain vs batch 1   ·   Variable-batch models"
        if study
        else "Throughput gain   ·   Batch 4 and 8 vs batch 1",
        size=18,
        weight="bold",
        va="top",
        color=ink,
    )
    fig.text(
        0.014,
        1 - 0.56 / height,
        "Higher is better   ·   1× = same inputs per second as batch 1   ·   2× = twice as many",
        size=11,
        va="top",
        color=muted,
    )
    largest = 1
    markers = set()
    for ax, (device, batch, rows) in zip(axes, columns, strict=True):
        names = keys["CPU" if device == "cpu" else "GPU"]
        if ax in (axes[0], axes[len(groups)]):
            latency_plot.panel_key(ax, names, 1 - (top - (.55 if study else .14)) / height)
        if study:
            ax.set_title(f"Batch {batch}", loc="left", weight="bold", size=13, pad=10, color=ink)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=9, colors=muted, pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3 if study else 7))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}×"))
        ax.grid(axis="x", color="#e2e8eb", lw=0.8)
        ax.axvline(1, color=muted, lw=1, ls="--", zorder=0)
        for i, row in enumerate(rows):
            if ax is axes[0]:
                ax.text(
                    -0.04,
                    i,
                    row.model,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    size=9 if study else 10,
                    weight="bold",
                    color=ink,
                )
            if i and (study or not i % 2):
                ax.axhline(i - 0.5, color="#d8e0e5", lw=0.8)
            rates = dict(zip(("steelix", "ort"), getattr(row, device), strict=True))
            gains = {gain.key: gain for gain in row.cuda}
            if device == "wgpu":
                if row.windows:
                    rates["windows"] = row.windows[0]
                rates.update((key, gain.ratio) for key, gain in gains.items())
            values = [rates.get(rt) for rt in names]
            digits = precision(values)
            offsets, bar_height = latency_plot.geometry(len(values))
            for value, dy, rt in zip(values, offsets, names, strict=True):
                y = i + dy
                if value is None:
                    ax.text(0.02, y, "Unavailable", size=9, va="center", color=muted)
                    continue
                largest = max(largest, value)
                ax.barh(y, value, height=bar_height, color=names[rt][1])
                suffix = ""
                if rt in gains:
                    gain = gains[rt]
                    if gain.smaller_groups:
                        suffix += " †"
                    if gain.different:
                        suffix += " *"
                    if gain.cpu_ops:
                        suffix += " ‡"
                elif device in (row.sequential if rt == "steelix" else row.baseline_sequential):
                    suffix += " †"
                markers.update(suffix.split())
                ax.annotate(
                    f"{value:.{digits}f}×{suffix}",
                    (value, y),
                    xytext=(5, 0),
                    textcoords="offset points",
                    bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"),
                    va="center",
                    weight="bold",
                    size=9,
                    color=ink,
                )
    axes[0].set_xlim(0, largest * (1.82 if study and cuda else 1.72 if study else 1.22))
    notes = ["Compare absolute speed separately."]
    if "†" in markers:
        notes.append("† Processed in smaller groups.")
    if "*" in markers:
        notes.append("* CUDA output differed from its CPU reference at either batch size.")
    if "‡" in markers:
        notes.append("‡ ONNX Runtime CUDA also ran CPU operations.")
    fig.text(
        0.014,
        0.10 / height,
        "   ·   ".join(notes),
        size=10,
        color=muted,
    )
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
