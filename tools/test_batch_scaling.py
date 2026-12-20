"""Verify the combined batching chart against the raw elapsed times."""

import json
import unittest
from pathlib import Path
from statistics import median
from unittest.mock import patch

from batch_scaling import suite_chart
from performance_report import MODELS, STEM, summarize, trial_row


class BatchScalingTests(unittest.TestCase):
    def test_batch_four_and_eight_use_each_runtimes_own_baseline(self):
        from matplotlib.figure import Figure

        raw = Path(__file__).resolve().parents[1] / "docs" / f"{STEM}.json"
        models = json.loads(raw.read_bytes())["models"]
        results = [(m, summarize(m, list(map(trial_row, m["trials"])))) for m in models]
        api = next(
            pair["steelix"]["backend"]
            for device, _, pair in results[0][1]
            if device == "GPU"
        )
        with patch.object(Figure, "savefig", autospec=True) as save:
            suite_chart(results, MODELS, api, None)
        fig = save.call_args.args[0]
        cpu, wgpu = fig.axes
        self.assertEqual(
            any("WebGPU + CPU" in t.get_text() for t in fig.texts),
            any(t["cpu_fallback_allowed"] for m in models for t in m["trials"]),
        )
        self.assertEqual(cpu.get_xlim(), wgpu.get_xlim())
        self.assertEqual(cpu.get_xlim()[0], 0)
        self.assertEqual(cpu.get_title(loc="left"), "CPU")
        self.assertIn(api, wgpu.get_title(loc="left"))
        self.assertIn("WebGPU", wgpu.get_title(loc="left"))
        self.assertEqual(
            [
                " ".join(t.get_text().split())
                for t in cpu.texts
                if "×" not in t.get_text()
            ],
            [f"{MODELS[m['model']][0]} · B{b}" for m in models for b in (4, 8)],
        )
        for ax, backend in ((cpu, "cpu"), (wgpu, "wgpu")):
            values = []
            labels = []
            for model in models:
                for batch in (4, 8):
                    for runtime in ("steelix", "ort"):
                        trials = [
                            t
                            for t in model["trials"]
                            if t["mode"] == "timing"
                            and t["backend"] == backend
                            and t["runtime"] == runtime
                            and t["batch"] in (1, batch)
                        ]
                        rates = [
                            median(
                                b * len(t["latency_ns"]) / t["elapsed_ns"]
                                for t in trials
                                if t["batch"] == b
                            )
                            for b in (1, batch)
                        ]
                        gain = rates[1] / rates[0]
                        values.append(gain)
                        suffix = (
                            " ‡"
                            if any(t["cpu_fallback_allowed"] for t in trials)
                            else ""
                        )
                        if (
                            runtime == "ort"
                            and values[-2] != gain
                            and round(values[-2], 2) == round(gain, 2)
                        ):
                            labels[-1] = f"{values[-2]:.3f}×"
                            labels.append(f"{gain:.3f}×{suffix}")
                        else:
                            labels.append(f"{gain:.2f}×{suffix}")
            self.assertGreaterEqual(ax.get_xlim()[1], max(values))
            for bar, value in zip(ax.patches, values, strict=True):
                self.assertEqual(bar.get_x(), 0)
                self.assertAlmostEqual(bar.get_width(), value)
            self.assertEqual(
                [t.get_text() for t in ax.texts if "×" in t.get_text()], labels
            )
