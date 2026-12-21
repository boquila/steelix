"""Verify the warm latency overview against the individual benchmark calls."""

import json
import re
import unittest
from math import ceil
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from latency_plot import chart
from performance_report import MODELS, STEM, summarize, trial_row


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
            for model in models:
                for batch in (1, 4, 8):
                    series = [("steelix", model), ("ort", model)]
                    if backend == "wgpu" and "windows_webgpu" in model:
                        series.append(("ort", model["windows_webgpu"]))
                    for runtime, record in series:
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
            for i, (bar, value) in enumerate(zip(ax.patches, expected, strict=True)):
                self.assertAlmostEqual(bar.get_x(), expected[i - 1] if i % 3 else 0)
                self.assertAlmostEqual(bar.get_x() + bar.get_width(), value)
            self.assertEqual(
                [t.get_text() for t in ax.texts if re.fullmatch(r"\d+\.\d{2}", t.get_text())],
                labels,
            )
        backend = next(
            pair["steelix"]["backend"]
            for device, _, pair in results[0][1]
            if device == "GPU"
        )
        heading = fig.axes[1].get_title(loc="left")
        api = models[0]["host"].get("ort_webgpu")
        provider = f"WebGPU ({api})" if api else "WebGPU"
        if "windows_webgpu" in models[0]:
            self.assertIn("Steelix WGPU/Vulkan", heading)
            self.assertIn("ORT WebGPU", heading)
            legend = " ".join(t.get_text() for t in fig.legends[0].get_texts())
            self.assertIn("WebGPU/Vulkan", legend)
            self.assertIn("WebGPU/D3D12", legend)
            provider = "WebGPU (Vulkan and D3D12)"
        else:
            self.assertIn(backend, heading)
            self.assertIn(provider, heading)
        notes = [t.get_text() for t in fig.texts if f"{provider} + CPU" in t.get_text()]
        for model in models:
            allowed = any(t["cpu_fallback_allowed"] for t in model["trials"])
            name = MODELS[model["model"]][0]
            self.assertEqual(any(name in note for note in notes), allowed)
