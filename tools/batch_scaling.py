"""Show the gain from batching independently of absolute throughput."""

from dataclasses import dataclass, replace
from statistics import median


@dataclass(frozen=True)
class Scaling:
    model: str
    cpu: tuple[float | None, float | None]
    wgpu: tuple[float | None, float | None]
    hybrid: bool
    sequential: tuple[str, ...] = ()
    baseline_sequential: tuple[str, ...] = ()


def precision(pair):
    a, b = pair
    if a is not None and b is not None and a != b and round(a, 2) == round(b, 2):
        return 3
    return 2


def suite_scaling(results, models, batch):
    def gain(rates, device):
        return tuple(
            rates[device, batch][rt]["samples_per_second"]
            / rates[device, 1][rt]["samples_per_second"]
            for rt in ("steelix", "ort")
        )

    for model, groups in results:
        rates = {(device, batch): pair for device, batch, pair in groups}

        yield Scaling(
            models[model["model"]][0],
            gain(rates, "CPU"),
            gain(rates, "GPU"),
            any(" + CPU" in rates["GPU", b]["ort"]["backend"] for b in (1, batch)),
        )


def rate(run, batch):
    """Median inputs per second across independently timed trials."""
    if not run or "error" in run or not run.get("trials"):
        return None
    return median(
        1e9 * batch * len(t["latency_ns"]) / t["elapsed_ns"] for t in run["trials"]
    )


def hub_scaling(records):
    def gain(row, device, runtime):
        first, second = (rate(row.get(f"{runtime}-{device}-{b}"), b) for b in (1, 2))
        return second / first if first and second else None

    for name, row in sorted(records.items(), key=lambda item: item[0].lower()):
        if not row["native"]:
            continue

        yield Scaling(
            name,
            (gain(row, "cpu", "steelix"), gain(row, "cpu", "ort")),
            (gain(row, "wgpu", "steelix"), gain(row, "wgpu", "ort")),
            any(
                row.get(f"ort-wgpu-{b}", {}).get("cpu_fallback_allowed") for b in (1, 2)
            ),
            tuple(
                device
                for device in ("cpu", "wgpu")
                if row[f"steelix-{device}-2"]["execution_batch"] == 1
            ),
            tuple(
                device
                for device in ("cpu", "wgpu")
                if row.get(f"ort-{device}-2", {}).get("execution_batch") == 1
            ),
        )


def suite_chart(results, models, api, path):
    rows = []
    for group in zip(
        *(suite_scaling(results, models, batch) for batch in (4, 8)), strict=True
    ):
        for batch, case in zip((4, 8), group, strict=True):
            rows.append(replace(case, model=f"{case.model}   ·   B{batch}"))
    chart(rows, None, api, path)


def chart(rows, batch, api, path):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MultipleLocator, StrMethodFormatter

    rows = list(rows)
    ink, muted = "#172633", "#435568"
    colors = ("#33DA72", "#5754A5")
    height = 2.3 + len(rows) * (0.65 if len(rows) > 6 else 0.86)
    fig, axes = plt.subplots(1, 2, figsize=(13, height), sharex=True)
    fig.subplots_adjust(
        left=0.235 if batch else 0.25,
        right=0.97,
        top=1 - 1.42 / height,
        bottom=0.81 / height,
        wspace=0.14,
    )
    fig.text(
        0.014,
        1 - 0.10 / height,
        f"Batch 1 → {batch}   ·   Throughput gain"
        if batch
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
            Patch(color=c, label=t)
            for c, t in zip(colors, ("Steelix", "ONNX Runtime"), strict=True)
        ],
        loc="upper right",
        bbox_to_anchor=(0.995, 1),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    largest = 1
    for ax, device, heading in zip(
        axes, ("cpu", "wgpu"), ("CPU", f"{api} vs WebGPU"), strict=True
    ):
        ax.set_title(heading, loc="left", weight="bold", size=13, pad=10, color=ink)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=9, colors=muted, pad=7)
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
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
                    size=10,
                    weight="bold",
                    color=ink,
                )
            if i and (batch or not i % 2):
                ax.axhline(i - 0.5, color="#d8e0e5", lw=0.8)
            for value, dy, color in zip(
                getattr(row, device), (-0.18, 0.18), colors, strict=True
            ):
                y = i + dy
                if value is None:
                    ax.text(0.02, y, "Unavailable", size=9, va="center", color=muted)
                    continue
                largest = max(largest, value)
                ax.barh(y, value, height=0.30, color=color)
                suffix = " ‡" if device == "wgpu" and dy > 0 and row.hybrid else ""
                if device in (row.sequential if dy < 0 else row.baseline_sequential):
                    suffix += " †"
                ax.annotate(
                    f"{value:.{precision(getattr(row, device))}f}×{suffix}",
                    (value, y),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    weight="bold",
                    size=9,
                    color=ink,
                )
    axes[0].set_xlim(0, largest * 1.22)
    fig.text(
        0.014,
        0.10 / height,
        ("‡ ONNX Runtime WebGPU + CPU   ·   " if any(r.hybrid for r in rows) else "")
        + "Compare absolute speed separately."
        + (
            "   ·   † Two single calls."
            if any(r.sequential or r.baseline_sequential for r in rows)
            else ""
        ),
        size=10,
        color=muted,
    )
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
