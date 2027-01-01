"""Plot the regular BoquilaHub CUDA pairs from the recorded measurements."""

from html import escape
from math import isfinite


BACKENDS = (
    ("cuda", "Steelix CUDA", "#B85400"),
    ("ort_cuda", "ONNX Runtime CUDA", "#A72D69"),
)
# The value labels retain the recorded precision, including fractional MiB.
# Each bar sits below its value, leaving room even for the longest rate.
COLUMNS = (
    ("samples_per_second", "Throughput", "inputs/s ↑", 202),
    ("load_ms", "Load", "ms ↓", 116),
    ("load_first_ms", "First result", "ms ↓", 119),
    ("median_ms", "Warm median", "ms ↓", 127),
    ("p95_ms", "p95 and p99", "ms ↓", 123),
    ("ram", "Peak RAM", "MiB ↓", 159),
    ("vram", "Peak VRAM", "MiB ↓", 118),
    ("rust_requests_per_call", "Rust", "requests/call ↓", 137),
    ("asan_requests_per_call", "Windows heap", "requests/call ↓", 139),
)
LEFT, TOP, HEADER, ROW, BLOCK = 442, 159, 57, 78, 12
WIDTH = LEFT + sum(col[3] for col in COLUMNS) + 10
INK, MUTED = "#172633", "#435568"


def _value(row, key):
    value = row.get(key, row.get("alloc", {}).get(key))
    if value is not None and (not isfinite(value) or value < 0):
        raise ValueError(f"Invalid Hub CUDA measurement for {key}")
    return value


def _chart(rows, batch):
    title = f"Steelix CUDA vs ONNX Runtime CUDA · BoquilaHub · Batch {batch}"
    height = TOP + ROW * len(rows) + HEADER * ((len(rows) + BLOCK - 1) // BLOCK) + 12
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" font-family="Segoe UI, Arial, sans-serif" '
        'style="font-variant-numeric:tabular-nums">',
        f"<title>{title}</title>",
        "<desc>Higher throughput is better. Lower times, memory and allocation counts are better. "
        "Each pair of bars shares a zero and a scale. DIFF marks an output difference.</desc>",
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, label, size=16, color=INK, bold=False, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(label))}</text>'
        )

    def rect(x, y, width, height, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}"/>')

    def headings(y):
        rect(0, y, WIDTH, HEADER, "#E7EEF4")
        text(16, y + 34, "Model", bold=True)
        text(286, y + 34, "Group", bold=True, align="middle")
        text(340, y + 34, "Output", bold=True)
        x = LEFT
        for _, name, unit, width in COLUMNS:
            text(x + width // 2, y + 23, name, bold=True, align="middle")
            text(x + width // 2, y + 44, unit, 15, MUTED, align="middle")
            x += width

    text(16, 33, title, 26, bold=True)
    for i, (_, name, color) in enumerate(BACKENDS):
        left = WIDTH - 550 + i * 224
        rect(left, 19, 26, 12, color)
        position = "Top" if i == 0 else "Bottom"
        text(left + 36, 32, f"{position} · {name}", 18, color, True)
    text(16, 63, "↑ Higher is better.   ↓ Lower is better.   Compare bars within each pair. "
         "Times cover the whole batch. First result includes loading. Warm median follows two warm-up calls.")
    text(16, 89, "DIFF marks a difference from that run’s ONNX Runtime CPU reference. "
         "+CPU means some operations ran on the CPU. Group shows how many inputs ran together. A dash means no reading.")
    text(16, 115, "Separate runs on the same RTX 5080. Five trials of five calls each. "
         "Both p95 and p99 select the slowest call in a trial. The chart shows the median across trials.",
         color=MUTED)
    text(16, 141, "Peak VRAM is sampled video memory. Rust and Windows heap requests overlap. "
         "For ONNX Runtime, Rust counts only the benchmark wrapper. Memory and counts use separate passes.",
         color=MUTED)

    y = TOP
    for index, (model, pair) in enumerate(rows):
        if index % BLOCK == 0:
            headings(y)
            y += HEADER
        if index % 2:
            rect(0, y, WIDTH, ROW, "#F3F6F9")
        text(16, y + 44, model, 15, bold=True)
        values = [pair[key] for key, _, _ in BACKENDS]
        for i, row in enumerate(values):
            _, name, color = BACKENDS[i]
            if row.get("p95_ms") != row.get("p99_ms"):
                raise ValueError(f"Expected matching Hub p95 and p99 for {model} batch {batch} on {name}")
            line = y + 25 + i * 36
            text(286, line, row.get("execution_batch") or "—", color=color, bold=True, align="middle")
            check = {True: "PASS", False: "DIFF", None: "—"}[row.get("outputs_valid")]
            if check == "DIFF":
                rect(335, line - 17, 48, 23, "#FFE6CA")
            text(340, line, check, 14, color, True)
            if row.get("cpu_nodes"):
                text(387, line, "+CPU", 14, color, True)
        x = LEFT
        for key, _, _, width in COLUMNS:
            numbers = [_value(row, key) for row in values]
            top = max((value or 0 for value in numbers)) or 1
            for i, number in enumerate(numbers):
                color = BACKENDS[i][2]
                line = y + 21 + i * 36
                label = "—" if number is None else str(number).removesuffix(".0")
                text(x + 10, line, label)
                if number is not None:
                    track = width - 20
                    rect(x + 10, line + 5, track, 8, "#DEE6EB")
                    if number:
                        rect(x + 10, line + 5, f"{track * number / top:.4f}", 8, color)
            x += width
        y += ROW
    return "\n".join([*svg, "</svg>", ""])


def render(records, assets):
    """Write one SVG for each batch, keeping the regular Hub chart's model order."""
    import cuda_plots

    assets.mkdir(parents=True, exist_ok=True)
    for batch in (1, 2, 4, 8):
        rows = [(model, cuda_plots.get("hub", model, batch)) for model in sorted(records, key=str.casefold)]
        path = assets / f"hub-cuda-details-{batch}.svg"
        path.write_text(_chart(rows, batch), encoding="utf-8", newline="\n")
