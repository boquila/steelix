"""Check published artifacts against the raw trials with `python -m unittest discover tools`."""

import csv
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from statistics import median
from unittest.mock import patch

from performance_gate import audit, matrix, outcome
from performance_report import (
    STEM,
    backend_name,
    overview,
    percentile,
    plots,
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
        urls = [f"{name}.onnx" for name in hub]
        with self.assertRaises(ValueError):
            list(audit(self.raw, hub, urls + ["missing.onnx"]))
        first = next(iter(hub.values()))
        first["binaries"] = {}
        first["steelix-cpu-1"]["outputs"] = []
        gaps = list(audit(self.raw, hub, urls))
        self.assertIn(("Study", "benchmark executables", "different build"), gaps)
        self.assertIn((next(iter(hub)), "Study output check", "failed"), gaps)

    def test_gate_catches_stale_models_and_marginal_leads(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        urls = [f"{name}.onnx" for name in hub]
        model = "dinov3-vits16"
        row = hub[model]
        row["ort-cpu-1"]["outputs"] = []
        for rt, time in (("ort", 109), ("steelix", 100)):
            for trial in row[f"{rt}-cpu-1"]["trials"]:
                trial["latency_ns"] = [time] * 5
        findings = list(audit(self.raw, hub, urls))
        self.assertIn((model, "ORT output check", "failed"), findings)
        self.assertIn(
            (model + " CPU batch 1", "Study latency", "small or inconsistent lead"),
            findings,
        )
        suite = deepcopy(self.raw)
        next(m for m in suite["models"] if m["model"] == model)["inputs"]["1"][
            "model_sha256"
        ] = "changed"
        with self.assertRaisesRegex(ValueError, "graph differs"):
            list(audit(suite, hub, urls))

    def test_gate_requires_eight_and_only_exempts_zero_allocation_ties(self):
        suite = deepcopy(self.raw)
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        urls = [f"{name}.onnx" for name in hub]
        model = suite["models"][0]
        counters = [
            t["allocation_counters"]
            for t in model["trials"]
            if t["mode"] == "allocations" and t["batch"] == 8 and t["backend"] == "cpu"
        ]
        self.assertEqual(len(counters), 2)
        for calls, reason in [(0, "both zero"), (1, "tie")]:
            for counter in counters:
                counter["reallocations"] = calls
            self.assertIn(
                (
                    f"{model['model']} CPU vs CPU batch 8",
                    "rust_reallocations_per_call",
                    reason,
                ),
                list(audit(suite, hub, urls)),
            )
        model["checks"] = [check for check in model["checks"] if check["batch"] != 8]
        self.assertIn(
            (model["model"], "output check", "missing or failed"),
            list(audit(suite, hub, urls)),
        )
        model["methodology"]["batch_sizes"].remove(8)
        with self.assertRaisesRegex(ValueError, "Missing benchmark batch"):
            list(audit(suite, hub, urls))

    def test_matching_synthetic_outputs_cannot_hide_a_photo_error(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        name = "cai_uk_mammals_yolo10x_v1.0.0"
        for dev in ("cpu", "wgpu"):
            for batch in (1, 2):
                out = hub[name][f"steelix-{dev}-{batch}"]["outputs"][0]
                out.update(outside=0, outside_rows=0, highest_affected_score=0)
        hub[name]["photo_checks"]["steelix"]["wgpu"]["outputs"][0][
            "threshold_crossings"
        ] = 1
        self.assertIn(
            (name, "Study output check", "failed"),
            list(audit(self.raw, hub, [f"{n}.onnx" for n in hub])),
        )

    def test_reference_provider_cannot_borrow_steelix_photo_evidence(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        name = "cai_uk_mammals_yolo10x_v1.0.0"
        hub[name]["photo_checks"]["ort"]["cpu"]["outputs"][0]["threshold_crossings"] = 1
        gaps = list(audit(self.raw, hub, [f"{n}.onnx" for n in hub]))
        self.assertIn((name, "ORT output check", "failed"), gaps)
        self.assertNotIn((name, "Study output check", "failed"), gaps)

    def test_gate_compares_rate_even_when_median_latency_wins(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        name = "dinov3-vits16"
        for rt, times in (("steelix", [1, 1, 1, 1, 100]), ("ort", [2] * 5)):
            for trial in hub[name][f"{rt}-cpu-2"]["trials"]:
                trial.update(latency_ns=times, elapsed_ns=sum(times))
        gaps = list(audit(self.raw, hub, [f"{n}.onnx" for n in hub]))
        self.assertIn((name + " CPU batch 2", "Study throughput", "ort"), gaps)
        self.assertFalse(
            any(g[:2] == (name + " CPU batch 2", "Study latency") for g in gaps)
        )

    def test_gate_rejects_duplicate_and_missing_outputs(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        for duplicate in (True, False):
            suite = deepcopy(self.raw)
            data = suite["models"][0]
            check = data["checks"][0]
            if duplicate:
                extra = deepcopy(check)
                extra["outputs"][0]["outside_tolerance"] = 1
                data["checks"].append(extra)
            else:
                check["outputs"].pop()
            self.assertIn(
                (data["model"], "output check", "missing or failed"),
                list(audit(suite, hub, [f"{n}.onnx" for n in hub])),
            )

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
            for b in (1, 4, 8)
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
            self.assertEqual(len(model["trials"]), 60)
            self.assertEqual(model["methodology"]["batch_sizes"], [1, 4, 8])
            self.assertEqual(model["methodology"]["repeats"], 3)
            self.assertGreaterEqual(model["methodology"]["runs"], 100)
            samples = model["inputs"]["8"]["samples"]
            self.assertEqual(len(set(samples)), 8)
            for batch in (1, 4, 8):
                inputs = model["inputs"][str(batch)]
                self.assertEqual(samples[:batch], inputs["samples"])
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
                for batch in ("4", "8"):
                    self.assertEqual(
                        model["inputs"]["1"]["model_sha256"],
                        model["inputs"][batch]["model_sha256"],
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
            fields = (
                ("load_ms", "load_first_ms", "median_ms")
                if startup
                else ("samples_per_second", "samples_per_second")
            )
            self.assertEqual(len(axes), len(fields))
            for column, (ax, field) in enumerate(zip(axes, fields, strict=True)):
                expected = [
                    pair[runtime][field]
                    for _, groups in results
                    for device, _, pair in groups
                    if startup or device == ("CPU", "GPU")[column]
                    for runtime in ("steelix", "ort")
                ]
                self.assertEqual([bar.get_width() for bar in ax.patches], expected)
                self.assertTrue(all(bar.get_x() == 0 for bar in ax.patches))
                self.assertEqual(ax.get_xlim()[0], 0)
                if startup:
                    self.assertIn("ms", ax.get_title(loc="left"))
            if startup:
                self.assertEqual(axes[0].get_xlim(), axes[1].get_xlim())
                self.assertIn("Warm result", axes[2].get_title(loc="left"))
                self.assertNotEqual(axes[1].get_xlim(), axes[2].get_xlim())

    def test_trial_ranges_and_gains(self):
        from matplotlib.figure import Figure

        results = [
            (m, summarize(m, list(map(trial_row, m["trials"]))))
            for m in self.raw["models"]
        ]
        with patch.object(Figure, "savefig", autospec=True) as save:
            overview(results, None)
        for ax, backend in zip(
            save.call_args.args[0].axes, ("cpu", "wgpu"), strict=True
        ):
            labels = []
            for model, _ in results:
                for batch in (1, 4, 8):
                    rates = {}
                    for rt in ("steelix", "ort"):
                        values = [
                            batch * len(t["latency_ns"]) * 1e9 / t["elapsed_ns"]
                            for t in model["trials"]
                            if t["mode"] == "timing"
                            and t["backend"] == backend
                            and t["batch"] == batch
                            and t["runtime"] == rt
                        ]
                        rates[rt] = median(values)
                        labels.append(f"{min(values):.1f}–{max(values):.1f}")
                    labels.append(f"{rates['steelix'] / rates['ort'] - 1:+.1%}")
            self.assertCountEqual(
                [
                    t.get_text()
                    for t in ax.texts
                    if "–" in t.get_text() or "%" in t.get_text()
                ],
                labels,
            )

    def test_detail_charts_keep_all_measurements(self):
        from matplotlib.figure import Figure

        results = [
            (m, summarize(m, list(map(trial_row, m["trials"]))))
            for m in self.raw["models"]
        ]
        with patch.object(Figure, "savefig", autospec=True) as save:
            plots(results, Path("."))
        charts = {path.stem: fig for (fig, path), _ in save.call_args_list}
        for metric, fields in [
            ("memory", ("ram", "vram")),
            (
                "allocations",
                tuple(
                    f"rust_{k}_per_call"
                    for k in (
                        "allocations",
                        "reallocations",
                        "deallocations",
                        "bytes_allocated",
                    )
                ),
            ),
            (
                "arena",
                ("ort_cpu_NumAllocs_per_call", "ort_cpu_NumArenaExtensions_per_call"),
            ),
            ("accuracy", ("max_error", "max_mean", "outside")),
        ]:
            chart = charts[f"performance-{metric}"]
            axes = iter(chart.axes)
            for field in fields:
                values = []
                for model, groups in results:
                    for device, batch, pair in groups:
                        for rt, row in pair.items():
                            if metric == "arena" and rt != "ort":
                                continue
                            if metric == "memory":
                                values.append(row[field])
                            elif metric == "accuracy":
                                (outputs,) = [
                                    c["outputs"]
                                    for c in model["checks"]
                                    if c["backend"]
                                    == ("cpu" if device == "CPU" else "wgpu")
                                    and c["batch"] == batch
                                    and c["runtime"] == rt
                                ]
                                values.append(
                                    {
                                        "max_error": max(o["max_abs"] for o in outputs),
                                        "max_mean": max(o["mean_abs"] for o in outputs),
                                        "outside": sum(
                                            o["outside_tolerance"] for o in outputs
                                        ),
                                    }[field]
                                )
                            else:
                                values.append(row["alloc"].get(field))
                if all(v == 0 for v in values):
                    label = {
                        "outside": "values outside tolerance",
                        "rust_reallocations_per_call": "resizes",
                        "ort_cpu_NumArenaExtensions_per_call": "expansions",
                    }[field]
                    self.assertTrue(
                        any(
                            f"0 {label} in every case" in t.get_text()
                            for t in chart.texts
                        )
                    )
                    continue
                ax = next(axes)
                self.assertEqual(
                    [bar.get_width() for bar in ax.patches],
                    [v for v in values if v is not None],
                )
                self.assertEqual(
                    sum(t.get_text() == "—" for t in ax.texts), values.count(None)
                )
            self.assertIsNone(next(axes, None))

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
            self.assertEqual(json.loads((out / f"{STEM}.json").read_bytes()), self.raw)
            with (out / f"{STEM}.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            for row, trial in zip(rows, self.trials, strict=True):
                self.assertEqual(
                    {k: v for k, v in row.items() if v},
                    {k: str(v) for k, v in trial_row(trial).items() if v is not None},
                )
            report = (out / f"{STEM}.md").read_text(encoding="utf-8")
            expected = {
                f"performance-{metric}.png"
                for metric in (
                    "overview",
                    "load-times",
                    "latency",
                    "batching",
                    "by-metric",
                    "memory",
                    "allocations",
                    "arena",
                    "accuracy",
                )
            }
            self.assertEqual({p.name for p in (out / "assets").glob("*.png")}, expected)
            for name in expected:
                self.assertEqual(report.count(f"](assets/{name})"), 1)
                self.assertTrue((DOCS / "assets" / name).is_file())
            for metric in ("overview", "load-times", "latency", "batching"):
                self.assertIn(
                    f"assets/performance-{metric}.png", report.split("<details>")[0]
                )
            self.assertIn("[ONNX case study](hub.md)", report)
            readme = (DOCS.parent / "README.md").read_text(encoding="utf-8")
            self.assertIn("docs/assets/performance-overview.png", readme)
