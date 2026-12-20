"""Compare warm batch times and their upper percentiles across the suite."""


def chart(results, models, path):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import blended_transform_factory

    ink, muted = "#172633", "#435568"
    colors = {"steelix": "#33DA72", "ort": "#5754A5"}
    p95, p99 = "#FFB536", "#203548"
    metrics = ("median_ms", "p95_ms", "p99_ms")
    gpu = [
        (models[data["model"]][0], pair)
        for data, groups in results
        for device, _, pair in groups
        if device == "GPU"
    ]
    (api,) = {pair["steelix"]["backend"] for _, pair in gpu}
    (baseline,) = {pair["ort"]["backend"].removesuffix(" + CPU") for _, pair in gpu}
    hybrid = list(
        dict.fromkeys(name for name, pair in gpu if pair["ort"]["backend"] != baseline)
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 8.3))
    fig.subplots_adjust(left=0.21, right=0.82, top=0.78, bottom=0.11, wspace=1.05)
    fig.text(0.012, 0.94, "Warm latency per batch", size=19, weight="bold", color=ink)
    fig.legend(
        handles=[
            Patch(color=colors["steelix"], label="Steelix median"),
            Patch(color=colors["ort"], label="ONNX Runtime median"),
            Patch(color=p95, label="To p95"),
            Patch(color=p99, label="To p99"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.995, 0.978),
        frameon=False,
        ncol=4,
        fontsize=11,
        columnspacing=1.4,
        handlelength=1.4,
    )
    fig.text(
        0.012,
        0.885,
        "Milliseconds after warm-up, including transfers   ↓   Lower is better"
        "     ·     95% of calls finish by p95 and 99% by p99.",
        color=muted,
        size=11,
    )
    for ax, device in zip(axes, ("CPU", "GPU"), strict=True):
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=10, colors=muted, pad=6)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="x", color="#e2e8eb", lw=0.8)
        heading = "CPU"
        if device == "GPU":
            heading = f"{api}\nvs {baseline}" + ("*" if hybrid else "")
        ax.set_title(heading, loc="left", weight="bold", size=12, pad=12, color=ink)
        columns = (1.29, 1.56, 1.83)
        for x, name in zip(columns, ("Median", "p95", "p99"), strict=True):
            ax.text(
                x,
                1.03,
                name,
                transform=ax.transAxes,
                ha="right",
                color=ink,
                size=11,
                weight="bold",
            )
        pos = 0
        largest = 0
        for data, groups in results:
            selected = [g for g in groups if g[0] == device]
            if ax is axes[0]:
                ax.text(
                    0.012,
                    pos + (len(selected) - 1) / 2,
                    models[data["model"]][0],
                    transform=blended_transform_factory(fig.transFigure, ax.transData),
                    va="center",
                    color=ink,
                    weight="bold",
                    size=11.5,
                )
            for idx, (_, batch, pair) in enumerate(selected):
                if pos:
                    ax.axhline(
                        pos - 0.5,
                        xmin=-1.0 if ax is axes[0] and not idx else 0,
                        xmax=1.86,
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
                        color=muted,
                        size=10.5,
                    )
                for runtime, offset in (("steelix", -0.19), ("ort", 0.19)):
                    y = pos + offset
                    left = 0
                    for x, key, color in zip(
                        columns, metrics, (colors[runtime], p95, p99), strict=True
                    ):
                        value = pair[runtime][key]
                        ax.barh(y, value - left, left=left, height=0.30, color=color)
                        ax.text(
                            x,
                            y,
                            f"{value:.2f}",
                            transform=ax.get_yaxis_transform(),
                            ha="right",
                            va="center",
                            size=11,
                            color=ink,
                            weight="bold" if key == "p99_ms" else "normal",
                        )
                        left = value
                    largest = max(largest, left)
                pos += 1
        ax.set_xlim(0, largest * 1.03)
        ax.set_ylim(pos - 0.5, -0.5)
    note = "Each panel has its own scale. Values are medians across trials."
    if hybrid:
        note += f"     * ONNX Runtime allows {baseline} + CPU for {', '.join(hybrid)}."
    fig.text(0.012, 0.018, note, color=muted, size=10.5)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
