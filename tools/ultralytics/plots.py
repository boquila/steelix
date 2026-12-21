"""Show the batch sizes together, with equal speed marked at 1×."""

import math


def speed_chart(names, ratios, path, *, title, subtitle, note):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator

    ink, muted = "#172633", "#465971"
    batches = (1, 4, 8)
    colors = ("#008650", "#5554A5", "#D56018")
    markers = ("o", "s", "^")
    heads = ("Steelix CPU vs ONNX Runtime CPU   ·   8 threads", "Steelix WGPU vs ONNX Runtime WebGPU   ·   Vulkan")
    n = len(names)
    h = 2.85 + .44 * n
    fig, axes = plt.subplots(1, 2, figsize=(14.5, h))
    fig.subplots_adjust(left=.169, right=.846, top=1-1.92/h, bottom=.85/h, wspace=.89)
    fig.text(.017, 1-.44/h, title, size=19, weight="bold", color=ink)
    fig.text(.017, 1-.81/h, subtitle, size=11, color=muted)
    fig.text(.017, .15/h, note, size=10, color=muted)
    for ax, dev, head in zip(axes, ("cpu", "vulkan"), heads, strict=True):
        values = list(ratios.values())
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Invalid speed ratio")
        lo = min(-1, math.floor(math.log2(min(values))))
        hi = max(1, math.ceil(math.log2(max(values))))
        ticks = [2**k for k in range(lo, hi+1)]
        ax.set_xscale("log", base=2)
        ax.set_xlim(ticks[0] * .92, ticks[-1] * 1.08)
        ax.set_ylim(n-.5, -.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(ticks, [f"{x:g}×" for x in ticks])
        ax.tick_params(length=0, pad=6, labelsize=10, colors=muted)
        ax.axvspan(ticks[0] * .92, 1, color="#FFF2ED", zorder=-3)
        ax.grid(axis="x", color="#E3E9EE", lw=.85)
        ax.axvline(1, color=ink, lw=1.15)
        trans = ax.get_yaxis_transform()
        ax.text(0, -.5-.55/.44, head, color=ink, weight="bold", fontsize=11, transform=trans)
        ax.text(0, -.5-.17/.44, "ORT faster", fontsize=9, color=muted, transform=trans)
        ax.text(1, -.5-.17/.44, "Steelix faster", ha="right", fontsize=9, color=muted, transform=trans)
        for j, b in enumerate(batches):
            x = 1.187 + .198*j
            ax.plot(x-.107, -.5-.214/.44, color=colors[j], marker=markers[j],
                    ms=6, transform=trans, clip_on=False)
            ax.text(x, -.5-.17/.44, f"B{b}", ha="right", color=colors[j],
                    transform=trans, size=10, weight="bold")
        for i, name in enumerate(names):
            if dev == "cpu":
                ax.text(-.046, i, name, ha="right", va="center", color=ink,
                        transform=trans, size=11, weight="medium")
            ax.plot([-.015, 1.605], [i+.5]*2, transform=trans, color="#E6EDF1",
                    lw=.75, clip_on=False, zorder=-2)
            v = [ratios[name, dev, b] for b in batches]
            y = [i-.235, i, i+.235]
            ax.plot(v, y, color="#B5C4CD", lw=1.4)
            for j, speed in enumerate(v):
                ax.plot(speed, y[j], marker=markers[j], color=colors[j], ms=6.7,
                        markeredgecolor="white", markeredgewidth=.55)
                exact = f"{speed:.2f}" if abs(speed-1) >= .005 else f"{speed:.3f}"
                if abs(speed-1) < .0005:
                    exact = "≈1"
                ax.text(1.187+.198*j, i, exact+"×", ha="right", va="center", color=colors[j],
                        transform=trans, size=11, weight="medium")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
