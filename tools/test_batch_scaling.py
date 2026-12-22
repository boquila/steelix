"""Verify the combined batching chart against the raw elapsed times."""

import json
import unittest
from pathlib import Path
from statistics import median
from unittest.mock import patch

from batch_scaling import hub_chart, suite_chart
from performance_report import MODELS, STEM, summarize, trial_row


class BatchScalingTests(unittest.TestCase):
    def test_study_shows_six_gain_columns_and_marks_each_fallback(self):
        from matplotlib.figure import Figure

        model = {"native": True}
        for dev in ("cpu", "wgpu"):
            for b in (1, 2, 4, 8):
                for rt in ("steelix", "ort"):
                    elapsed = 100 if rt == "steelix" else 100 * b
                    model[f"{rt}-{dev}-{b}"] = {
                        "execution_batch": b,
                        "trials": [{"latency_ns": [elapsed], "elapsed_ns": elapsed}],
                    }
        model["steelix-cpu-4"]["execution_batch"] = 1
        model["ort-wgpu-2"].update(cpu_fallback_allowed=True, execution_batch=1)
        model["ort-wgpu-8"] = {"error": "unsupported"}
        records = {"dynamic": model, "fixed": {"native": False}}
        with patch.object(Figure, "savefig", autospec=True) as save:
            hub_chart(records, (2, 4, 8), "WGPU (Vulkan)", None)
        fig = save.call_args.args[0]
        self.assertEqual([t.get_text() for t in fig.axes[3].get_legend().get_texts()],
                         ["Steelix WGPU/Vulkan", "ONNX Runtime WebGPU"])
        for ax, device, batch in zip(
            fig.axes, ["cpu"] * 3 + ["wgpu"] * 3, (2, 4, 8) * 2, strict=True
        ):
            self.assertEqual(ax.get_title(loc="left"), f"Batch {batch}")
            missing = (device, batch) == ("wgpu", 8)
            self.assertEqual(
                [bar.get_width() for bar in ax.patches],
                [batch] if missing else [batch, 1],
            )
            labels = [t.get_text() for t in ax.texts]
            self.assertEqual("Unavailable" in labels, missing)
            self.assertEqual("4.00× †" in labels, (device, batch) == ("cpu", 4))
            self.assertEqual("1.00× ‡ †" in labels, (device, batch) == ("wgpu", 2))

    def test_catalog_names_the_api_and_has_no_unrelated_text_note(self):
        from matplotlib.figure import Figure

        model = {"model": "detect", "host": {"ort_webgpu": "Vulkan"}}
        pairs = [(d, b, {rt: {"samples_per_second": 10 * b, "backend": "WebGPU"}
                         for rt in ("ort", "steelix")})
                 for d in ("CPU", "GPU") for b in (1, 4, 8)]
        with patch.object(Figure, "savefig", autospec=True) as save:
            suite_chart([(model, pairs)], {"detect": ("Detection", "")}, "WGPU (Vulkan HAL)", None)
        fig = save.call_args.args[0]
        self.assertEqual([t.get_text() for t in fig.axes[1].get_legend().get_texts()],
                         ["Steelix WGPU/Vulkan", "ONNX Runtime WebGPU/Vulkan"])
        # Leave room for complete tick labels even at close to 8× the rate.
        for ax in fig.axes:
            visible = [v for v in ax.get_xticks() if 0 <= v <= ax.get_xlim()[1]]
            self.assertLessEqual(len(visible), 8)
        self.assertFalse(any("embeddings" in t.get_text() for t in fig.texts))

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
            any("allows WebGPU + CPU" in t.get_text() for t in fig.texts),
            any(t["cpu_fallback_allowed"] for m in models for t in m["trials"]),
        )
        self.assertTrue(
            any(
                "Steelix reads token embeddings on CPU" in t.get_text()
                for t in fig.texts
            )
        )
        self.assertEqual(cpu.get_xlim(), wgpu.get_xlim())
        self.assertEqual(cpu.get_xlim()[0], 0)
        self.assertEqual([t.get_text() for t in cpu.get_legend().get_texts()],
                         ["Steelix CPU", "ONNX Runtime CPU"])
        self.assertEqual([t.get_text() for t in wgpu.get_legend().get_texts()], [
            "Steelix WGPU/Vulkan", "ONNX Runtime WebGPU/Vulkan", "ONNX Runtime WebGPU/D3D12",
        ])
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
                    series = [("steelix", model), ("ort", model)]
                    if backend == "wgpu" and "windows_webgpu" in model:
                        series.append(("ort", model["windows_webgpu"]))
                    start = len(values)
                    suffixes = []
                    for runtime, record in series:
                        trials = [
                            t
                            for t in record["trials"]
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
                        suffixes.append(suffix)
                    gains = values[start:]
                    digits = 3 if len({f"{x:.2f}" for x in gains}) < len(set(gains)) else 2
                    labels.extend(f"{x:.{digits}f}×{suffix}"
                                  for x, suffix in zip(gains, suffixes, strict=True))
            self.assertGreaterEqual(ax.get_xlim()[1], max(values))
            for bar, value in zip(ax.patches, values, strict=True):
                self.assertEqual(bar.get_x(), 0)
                self.assertAlmostEqual(bar.get_width(), value)
            self.assertEqual(
                [t.get_text() for t in ax.texts if "×" in t.get_text()], labels
            )
