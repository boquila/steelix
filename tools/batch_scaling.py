"""Show the gain from batching independently of absolute throughput."""

from dataclasses import dataclass, replace
from statistics import median

import latency_plot


@dataclass(frozen=True)
class Scaling:
    model: str
    cpu: tuple[float | None, float | None]
    wgpu: tuple[float | None, float | None]
    hybrid: bool
    sequential: tuple[str, ...] = ()
    baseline_sequential: tuple[str, ...] = ()
    windows: float | None = None

    def comparisons(self):
        yield "CPU", self.cpu
        yield "GPU", self.wgpu
        if self.windows is not None:
            yield "D3D12", (self.wgpu[0], self.windows)


def precision(values):
    distinct = {v for v in values if v is not None}
    return 3 if len({round(v, 2) for v in distinct}) < len(distinct) else 2


def suite_scaling(results, models, batch):
    def gain(rates, device, rt):
        return (rates[device, batch][rt]["samples_per_second"]
                / rates[device, 1][rt]["samples_per_second"])

    for model, groups in results:
        rates = {(device, batch): pair for device, batch, pair in groups}

        yield Scaling(
            models[model["model"]][0],
            tuple(gain(rates, "CPU", rt) for rt in ("steelix", "ort")),
            tuple(gain(rates, "GPU", rt) for rt in ("steelix", "ort")),
            any(" + CPU" in rates["GPU", b]["ort"]["backend"] for b in (1, batch)),
            windows=gain(rates, "GPU", "windows") if "windows" in rates["GPU", batch] else None,
        )


def rate(run, batch):
    """Median inputs per second across independently timed trials."""
    if not run or "error" in run or not run.get("trials"):
        return None
    return median(
        1e9 * batch * len(t["latency_ns"]) / t["elapsed_ns"] for t in run["trials"]
    )


def hub_scaling(records, batch):
    """Compare variable-batch exports to the same runtime's batch 1."""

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
            any(
                row.get(f"ort-wgpu-{b}", {}).get("cpu_fallback_allowed")
                for b in (1, batch)
            ),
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
        )


def suite_chart(results, models, api, path):
    rows = []
    for group in zip(
        *(suite_scaling(results, models, batch) for batch in (4, 8)), strict=True
    ):
        for batch, case in zip((4, 8), group, strict=True):
            rows.append(replace(case, model=f"{case.model}   ·   B{batch}"))
    _chart({None: rows}, api, path, graphics=results[0][0].get("host", {}).get("ort_webgpu"),
           embeddings=any(m["model"] == "embeddinggemma-300m" for m, _ in results))


def hub_chart(records, batches, api, path, *, label=str):
    groups = {
        b: [replace(r, model=label(r.model)) for r in hub_scaling(records, b)]
        for b in batches
    }
    host = next(iter(records.values())).get("host", {})
    _chart(groups, api, path, graphics=host.get("ort_webgpu"))


def _chart(groups, api, path, *, graphics=None, embeddings=False):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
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
    windows = any(r.windows is not None for rows in groups.values() for r in rows)
    names = latency_plot.legend_labels(windows)
    top = 1.77 if study else 1.42
    height = top + 0.88 + count * (0.5 if study else .86 if windows else .65)
    fig, axes = plt.subplots(
        1, len(columns), figsize=(16 if study or windows else 13, height), sharex=True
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
    fig.legend(
        handles=[
            Patch(color=latency_plot.COLORS[k], label=t)
            for k, t in names.items()
        ],
        loc="upper right",
        bbox_to_anchor=(0.995, 1),
        ncol=len(names),
        frameon=False,
        fontsize=11,
    )
    largest = 1
    for ax, (device, batch, rows) in zip(axes, columns, strict=True):
        baseline = f"WebGPU ({graphics})" if graphics else "WebGPU"
        heading = "CPU" if device == "cpu" else f"{api} vs {baseline}"
        if windows and device == "wgpu":
            heading = "Steelix WGPU/Vulkan vs ONNX Runtime WebGPU"
        if study:
            if ax in (axes[0], axes[len(groups)]):
                fig.text(
                    ax.get_position().x0,
                    1 - 1.13 / height,
                    heading,
                    size=13,
                    weight="bold",
                    color=ink,
                )
            heading = f"Batch {batch}"
        ax.set_title(heading, loc="left", weight="bold", size=13, pad=10, color=ink)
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
            values = getattr(row, device)
            if device == "wgpu" and row.windows is not None:
                values += (row.windows,)
            digits = precision(values)
            offsets, width = latency_plot.geometry(len(values))
            for value, dy, rt in zip(values, offsets, list(names)[:len(values)], strict=True):
                y = i + dy
                if value is None:
                    ax.text(0.02, y, "Unavailable", size=9, va="center", color=muted)
                    continue
                largest = max(largest, value)
                ax.barh(y, value, height=width, color=latency_plot.COLORS[rt])
                suffix = " ‡" if device == "wgpu" and rt != "steelix" and row.hybrid else ""
                if device in (row.sequential if rt == "steelix" else row.baseline_sequential):
                    suffix += " †"
                ax.annotate(
                    f"{value:.{digits}f}×{suffix}",
                    (value, y),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    weight="bold",
                    size=9,
                    color=ink,
                )
    axes[0].set_xlim(0, largest * (1.72 if study else 1.22))
    all_rows = [r for rows in groups.values() for r in rows]
    fig.text(
        0.014,
        0.10 / height,
        (
            "‡ ONNX Runtime allows WebGPU + CPU   ·   "
            if any(r.hybrid for r in all_rows)
            else ""
        )
        + ("Steelix reads token embeddings on CPU.   ·   " if embeddings else "")
        + "Compare absolute speed separately."
        + (
            "   ·   † One call per sample."
            if any(r.sequential or r.baseline_sequential for r in all_rows)
            else ""
        ),
        size=10,
        color=muted,
    )
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
