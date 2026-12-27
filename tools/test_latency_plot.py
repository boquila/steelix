"""Verify the warm latency overview against the individual benchmark calls."""

import json
import re
import unittest
from math import ceil
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from latency_plot import chart
from performance_report import MODELS, STEM, missing_gpu, summarize, trial_row


class LatencyPlotTests(unittest.TestCase):
    def test_percentile_endpoints_and_labels(self):
        from matplotlib.figure import Figure

        raw = Path(__file__).resolve().parents[1] / "docs" / f"{STEM}.json"
        models = json.loads(raw.read_bytes())["models"]
        results = [(m, summarize(m, list(map(trial_row, m["trials"])))) for m in models]
        with patch.object(Figure, "savefig", autospec=True) as save:
            chart(results, MODELS, None)
        fig = save.call_args.args[0]
        for ax, backend in zip(fig.axes, ("cpu", "wgpu"), strict=True):
            expected = []
            labels = []
            gaps = 0
            for model in models:
                for batch in (1, 4, 8):
                    series = [("steelix", model), ("ort", model)]
                    if backend == "wgpu" and "windows_webgpu" in model:
                        series.append(("ort", model["windows_webgpu"]))
                    for runtime, record in series:
                        check, = (c for c in record["checks"] if c["backend"] == backend
                                  and c["batch"] == batch and c["runtime"] == runtime)
                        if missing_gpu(model, check):
                            gaps += 1
                            continue
                        trials = [
                            sorted(t["latency_ns"])
                            for t in record["trials"]
                            if t["mode"] == "timing"
                            and t["batch"] == batch
                            and t["backend"] == backend
                            and t["runtime"] == runtime
                        ]
                        values = [median(map(median, trials))]
                        for p in (95, 99):
                            values.append(
                                median(t[ceil(len(t) * p / 100) - 1] for t in trials)
                            )
                        expected.extend(v / 1e6 for v in values)
                        labels.extend(
                            f"{v / 1e6:.2f}"
                            for v in (median(map(mean, trials)), *values)
                        )

            self.assertEqual(ax.get_xlim()[0], 0)
            self.assertGreaterEqual(ax.get_xlim()[1], max(expected))
            self.assertEqual(sum(t.get_text() == "—" for t in ax.texts), gaps)
            for i, (bar, value) in enumerate(zip(ax.patches, expected, strict=True)):
                self.assertAlmostEqual(bar.get_x(), expected[i - 1] if i % 3 else 0)
                self.assertAlmostEqual(bar.get_x() + bar.get_width(), value)
            self.assertEqual(
                [t.get_text() for t in ax.texts if re.fullmatch(r"\d+\.\d{2}", t.get_text())],
                labels,
            )
        cpu, graphics = [ax.get_legend() for ax in fig.axes]
        self.assertEqual([t.get_text() for t in cpu.get_texts()], ["Steelix CPU", "ONNX Runtime CPU"])
        self.assertEqual([t.get_text() for t in graphics.get_texts()], [
            "Steelix WGPU/Vulkan", "ONNX Runtime WebGPU/Vulkan", "ONNX Runtime WebGPU/D3D12",
        ])
        colors = set()
        for ax, key in zip(fig.axes, (cpu, graphics), strict=True):
            for i, swatch in enumerate(key.get_patches()):
                self.assertEqual(swatch.get_facecolor(), ax.patches[3 * i].get_facecolor())
                colors.add(swatch.get_facecolor())
        self.assertEqual(len(colors), 5)
        self.assertEqual(any("GPU-only result unavailable" in t.get_text() for t in fig.texts),
                         bool(gaps))
