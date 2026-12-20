"""Check published artifacts against the raw trials with `python -m unittest discover tools`."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from performance_report import STEM, backend_name, percentile, publish, trial_row

DOCS = Path(__file__).resolve().parents[1] / "docs"


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads((DOCS / f"{STEM}.json").read_bytes())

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
        for record in self.raw["trials"]:
            label = trial_row(record)["backend"]
            if record["backend"] == "cpu":
                self.assertEqual(label, "CPU")
            elif record["runtime"] == "ort":
                self.assertEqual(label, "WebGPU")
            else:
                self.assertTrue(label.startswith("WGPU"))

    def test_reference_matrix(self):
        expected = {
            (b, d, r)
            for b in (1, 4)
            for d in ("cpu", "wgpu")
            for r in ("steelix", "ort")
        }
        checks = self.raw["checks"]
        self.assertEqual(
            expected, {(x["batch"], x["backend"], x["runtime"]) for x in checks}
        )
        for check in checks:
            batch = check["batch"]
            self.assertEqual(
                [x["name"] for x in check["outputs"]], ["output0", "output1"]
            )
            self.assertEqual(
                [x["shape"] for x in check["outputs"]],
                [[batch, 116, 8400], [batch, 32, 160, 160]],
            )
            self.assertFalse(any(x["outside_tolerance"] for x in check["outputs"]))

    def test_measurement_scopes(self):
        for trial in self.raw["trials"]:
            row = trial_row(trial)
            if trial["mode"] == "timing":
                self.assertIsNone(trial["memory"])
                self.assertIsNone(trial["allocation_counters"])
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
                self.assertEqual(
                    len(list(csv.DictReader(file))), len(self.raw["trials"])
                )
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
                name = f"assets/inference-{metric}.png"
                self.assertIn(f"]({name})", report)
                self.assertTrue((out / name).is_file())
                self.assertTrue((DOCS / name).is_file())
            readme = (DOCS.parent / "README.md").read_text(encoding="utf-8")
            self.assertIn("docs/assets/inference-throughput.png", readme)
