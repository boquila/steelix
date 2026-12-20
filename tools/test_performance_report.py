"""Check published artifacts against the raw trials with `python -m unittest discover tools`."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import batch_scaling
from performance_gate import audit, matrix, outcome
from performance_report import (
    MODELS,
    STEM,
    backend_name,
    overview,
    percentile,
    publish,
    summarize,
    trial_row,
)

DOCS = Path(__file__).resolve().parents[1] / "docs"


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads((DOCS / f"{STEM}.json").read_bytes())
        cls.trials = [t for model in cls.raw["models"] for t in model["trials"]]

    def test_gate_requires_full_catalog_and_matching_binaries(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        urls = [f"{name}.bq" for name in hub]
        with self.assertRaises(ValueError):
            list(audit(self.raw, hub, urls + ["missing.bq"]))
        first = next(iter(hub.values()))
        first["binaries"] = {}
        first["steelix-cpu-1"]["outputs"] = []
        gaps = list(audit(self.raw, hub, urls))
        self.assertIn(("Hub", "benchmark executables", "different build"), gaps)
        self.assertIn((next(iter(hub)), "Hub output check", "failed"), gaps)

    def test_strict_comparisons(self):
        self.assertEqual(outcome(1, 2), "steelix")
        self.assertEqual(outcome(1, 2, higher=True), "ort")
        self.assertEqual(outcome(0, 0), "tie")
        self.assertEqual(outcome(None, 2), "missing")
        self.assertEqual(outcome(float("nan"), 2), "missing")
        for model in self.raw["models"]:
            groups = summarize(model, [trial_row(t) for t in model["trials"]])
            for _, device, _, scores in matrix([(model, groups)]):
                self.assertEqual(len(scores), 12 if device == "CPU" else 13)
                self.assertEqual("vram" in scores, device != "CPU")

    def test_nearest_rank(self):
        self.assertEqual(percentile(range(1, 201), 95), 190)
        self.assertEqual(percentile(range(1, 201), 99), 198)

    def test_backend_labels(self):
        self.assertEqual(
            backend_name("steelix", "wgpu", "Adapter (Vulkan)"), "WGPU (Vulkan)"
        )
        self.assertEqual(
            backend_name("steelix", "wgpu", "Adapter (Metal)"), "WGPU (Metal)"
        )
        self.assertEqual(backend_name("steelix", "wgpu", "Adapter"), "WGPU")
        self.assertEqual(backend_name("ort", "wgpu", "Adapter"), "WebGPU")
        for record in self.trials:
            label = trial_row(record)["backend"]
            if record["backend"] == "cpu":
                self.assertEqual(label, "CPU")
            elif record["runtime"] == "ort":
                allowed = record["model"] == "dinov3-vits16"
                self.assertEqual(record["cpu_fallback_allowed"], allowed)
                self.assertEqual(label, "WebGPU + CPU" if allowed else "WebGPU")
            else:
                self.assertTrue(label.startswith("WGPU"))

    def test_reference_matrix(self):
        expected = {
            (b, d, r)
            for b in (1, 4)
            for d in ("cpu", "wgpu")
            for r in ("steelix", "ort")
        }
        outputs = {
            "yolo26n-seg": {"output0": [116, 8400], "output1": [32, 160, 160]},
            "dinov3-vits16": {"image_embeds": [384]},
            "perch-v2": {
                "embedding": [1536],
                "spatial_embedding": [16, 4, 1536],
                "spectrogram": [500, 128],
                "label": [14795],
            },
        }
        self.assertEqual([m["model"] for m in self.raw["models"]], list(outputs))
        for model in self.raw["models"]:
            name = model["model"]
            self.assertEqual(len(model["trials"]), 40)
            self.assertEqual(model["methodology"]["batch_sizes"], [1, 4])
            self.assertEqual(model["methodology"]["repeats"], 3)
            self.assertGreaterEqual(model["methodology"]["runs"], 100)
            for batch in (1, 4):
                inputs = model["inputs"][str(batch)]
                self.assertEqual(inputs["shape"][0], batch)
                self.assertEqual(len(inputs["samples"]), batch)
                self.assertRegex(inputs["input_sha256"], r"^[0-9a-f]{64}$")
            for key in ("host", "binaries", "methodology", "revision", "ort_build"):
                self.assertEqual(model[key], self.raw["models"][0][key])
            checks = model["checks"]
            self.assertEqual(len(checks), len(expected))
            self.assertEqual(
                expected, {(x["batch"], x["backend"], x["runtime"]) for x in checks}
            )
            self.assertEqual({t["model"] for t in model["trials"]}, {name})
            if name != "yolo26n-seg":
                self.assertEqual(
                    model["inputs"]["1"]["model_sha256"],
                    model["inputs"]["4"]["model_sha256"],
                )
            for check in checks:
                batch = check["batch"]
                self.assertEqual(
                    [(x["name"], x["shape"]) for x in check["outputs"]],
                    [(key, [batch, *dims]) for key, dims in outputs[name].items()],
                )
                self.assertFalse(any(x["outside_tolerance"] for x in check["outputs"]))

    def test_measurement_scopes(self):
        for trial in self.trials:
            row = trial_row(trial)
            if trial["mode"] == "timing":
                self.assertIsNone(trial["memory"])
                self.assertIsNone(trial["allocation_counters"])
                self.assertGreater(row["load_ms"], 0)
                self.assertGreaterEqual(row["load_first_ms"], row["load_ms"])
                self.assertGreaterEqual(row["p99_ms"], row["p95_ms"])
                self.assertGreaterEqual(row["p95_ms"], row["median_ms"])
            elif trial["mode"] == "allocations":
                self.assertIsNone(trial["memory"])
                self.assertGreaterEqual(row["rust_allocations_per_call"], 0)
                self.assertNotIn("median_ms", row)
            else:
                self.assertEqual(trial["mode"], "memory")
                self.assertIsNone(trial["allocation_counters"])
                self.assertNotIn("median_ms", row)

    def test_overview_bars_match_trials(self):
        from matplotlib.figure import Figure

        results = [
            (model, summarize(model, list(map(trial_row, model["trials"]))))
            for model in self.raw["models"]
        ]
        for startup in (False, True):
            with patch.object(Figure, "savefig", autospec=True) as save:
                overview(results, None, startup=startup)
            axes = save.call_args.args[0].axes
            self.assertEqual(len(axes), 2)
            for column, ax in enumerate(axes):
                field = (
                    ("load_ms", "load_first_ms")[column]
                    if startup
                    else "samples_per_second"
                )
                expected = [
                    pair[runtime][field]
                    for _, groups in results
                    for device, _, pair in groups
                    if startup or device == ("CPU", "GPU")[column]
                    for runtime in ("steelix", "ort")
                ]
                self.assertEqual([bar.get_width() for bar in ax.patches], expected)
                self.assertEqual(ax.get_xlim()[0], 0)
            if startup:
                self.assertEqual(axes[0].get_xlim(), axes[1].get_xlim())

    def test_scaling_bars(self):
        from matplotlib.figure import Figure

        results = [
            (m, summarize(m, list(map(trial_row, m["trials"]))))
            for m in self.raw["models"]
        ]
        with patch.object(Figure, "savefig", autospec=True) as save:
            batch_scaling.chart(
                batch_scaling.suite_scaling(results, MODELS), 4, "WGPU (Vulkan)", None
            )
        axes = save.call_args.args[0].axes
        self.assertEqual(axes[0].get_xlim(), axes[1].get_xlim())
        self.assertEqual(axes[0].get_xlim()[0], 0)
        for ax, idx in zip(axes, (0, 2), strict=True):
            expected = [
                groups[idx + 1][2][rt]["samples_per_second"]
                / groups[idx][2][rt]["samples_per_second"]
                for _, groups in results
                for rt in ("steelix", "ort")
            ]
            self.assertEqual([bar.get_width() for bar in ax.patches], expected)

    def test_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "docs"
            publish(self.raw, out)
            for ext in ("csv", "md"):
                file = f"{STEM}.{ext}"
                self.assertEqual(
                    (DOCS / file).read_text(encoding="utf-8"),
                    (out / file).read_text(encoding="utf-8"),
                )
            with (out / f"{STEM}.csv").open(encoding="utf-8") as file:
                self.assertEqual(len(list(csv.DictReader(file))), len(self.trials))
            report = (out / f"{STEM}.md").read_text(encoding="utf-8")
            for metric in (
                "throughput",
                "latency",
                "startup",
                "memory",
                "allocations",
                "arena",
                "accuracy",
            ):
                for *_, stem in MODELS.values():
                    name = f"assets/{stem}-{metric}.png"
                    self.assertIn(f"]({name})", report)
                    self.assertTrue((out / name).is_file())
                    self.assertTrue((DOCS / name).is_file())
            self.assertTrue((out / "assets/performance-overview.png").is_file())
            self.assertIn("assets/performance-overview.png", report)
            self.assertIn("assets/performance-batching.png", report)
            self.assertTrue((out / "assets/performance-batching.png").is_file())
            self.assertIn("assets/performance-by-metric.png", report)
            self.assertTrue((out / "assets/performance-by-metric.png").is_file())
            self.assertIn(
                "assets/performance-load-times.png", report.split("<details>")[0]
            )
            self.assertTrue((out / "assets/performance-load-times.png").is_file())
            self.assertTrue((DOCS / "assets/performance-load-times.png").is_file())
            readme = (DOCS.parent / "README.md").read_text(encoding="utf-8")
            self.assertIn("docs/assets/performance-overview.png", readme)
