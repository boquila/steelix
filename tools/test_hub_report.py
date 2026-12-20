"""Exercise the published catalog without fetching model weights in CI."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from batch_scaling import hub_scaling
from hub import detection_errors, failed, reusable
from hub_report import (
    BACKENDS,
    BATCHES,
    DATA,
    latency,
    low_score_only,
    matches,
    render,
    validate_coverage,
    win_count,
)


class HubReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads(DATA.read_bytes())

    def test_published_comparisons(self):
        self.assertTrue(self.rows)
        for name, row in self.rows.items():
            with self.subTest(model=name):
                self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(row["ops"])
                self.assertEqual(set(row["input_sha256"]), {"1", "2"})
                self.assertEqual(set(row["binaries"]), {"ort", "steelix"})
                if name == "dinov3-vits16":
                    self.assertTrue(row["ort-wgpu-1"]["cpu_fallback_allowed"])
                base = row["steelix-cpu-1"]["outputs"]
                self.assertTrue(base)
                for backend in BACKENDS:
                    for b in BATCHES:
                        case = row[f"steelix-{backend}-{b}"]
                        self.assertIn(case["execution_batch"], (1, b))
                        self.assertEqual(len(case["latency_ns"]), 5)
                        self.assertGreater(latency(case), 0)
                        for a, v in zip(base, case["outputs"], strict=True):
                            self.assertEqual(a["name"], v["name"])
                            self.assertEqual(v["shape"], [b, *a["shape"][1:]])
                            self.assertGreaterEqual(v["outside"], 0)
                            self.assertGreaterEqual(v["max_abs"], 0)
                        if not matches(row):
                            self.assertIn("max_score_error", case["outputs"][0])
                            self.assertLess(case["outputs"][0]["max_score_error"], 1e-4)

    def test_threshold_crossing_inside_float_tolerance(self):
        import numpy as np

        a = np.zeros((1, 2, 6), np.float32)
        a[0, :, 4] = [0.000999, 0.001001]
        stats = detection_errors(a, a[:, ::-1])
        self.assertEqual(stats["outside_rows"], 0)
        self.assertEqual(stats["threshold_crossings"], 2)

    def test_cai_photos(self):
        for version in ("10x", "26x"):
            row = self.rows[f"cai_uk_mammals_yolo{version}_v1.0.0"]
            name = f"cai_uk_mammals_yolo{version}_v1.0.0"
            self.assertTrue(low_score_only(name, row))
            self.assertFalse(low_score_only("another model", row))
            self.assertFalse(low_score_only(name, dict(row, photo_checks={})))

            for key, value in [
                ("rows_outside_above_0.001", 1),
                ("highest_affected_score", 0.001),
                ("max_score_error", 0.01),
            ]:
                bad = deepcopy(row)
                bad["steelix-wgpu-2"]["outputs"][0][key] = value
                self.assertFalse(low_score_only(name, bad))
            bad = deepcopy(row)
            del bad["photo_checks"]["cpu"]["outputs"][0]["ort_cpu_control"]
            self.assertFalse(low_score_only(name, bad))
            photos = row["photo_checks"]
            self.assertEqual(
                photos["cpu"]["input_sha256"], photos["wgpu"]["input_sha256"]
            )
            for backend in BACKENDS:
                out = photos[backend]["outputs"][0]
                self.assertEqual(out["shape"], [4, 300, 6])
                self.assertGreater(out["rows_above_0.001"], 0)
                self.assertEqual(out["rows_outside_above_0.001"], 0)

    def test_unavailable_baseline_never_counts_as_a_win(self):
        cases = {
            "a": {
                "steelix-cpu-1": {"latency_ns": [1]},
                "ort-cpu-1": {"error": "unavailable"},
            }
        }
        self.assertEqual(win_count(cases, "cpu", 1), (0, 0))
        cases["a"]["ort-cpu-1"] = {"latency_ns": [2]}
        self.assertEqual(win_count(cases, "cpu", 1), (1, 1))

    def test_failing_cases_do_not_pass_on_resume(self):
        self.assertTrue(failed({"runtime": "steelix", "outputs": [{"outside": 1}]}))
        self.assertTrue(failed({"runtime": "steelix", "error": "missing output"}))
        self.assertFalse(failed({"runtime": "steelix", "outputs": [{"outside": 0}]}))

    def test_partial_catalog_and_stale_results(self):
        with self.assertRaises(ValueError):
            validate_coverage({"a": {}}, ["a.bq", "b.bq"])
        case = {
            "sha256": "abc",
            "input_sha256": "xyz",
            "warmup": 2,
            "runs": 5,
            "binary_sha256": "bin",
        }
        self.assertTrue(reusable({**case, "outputs": []}, case))
        for key in case:
            self.assertFalse(reusable({**case, key: None}, case))

    def test_sequential_execution_with_no_baseline(self):
        row = {"native": True}
        for device in BACKENDS:
            run = {"elapsed_ns": 10, "latency_ns": [10], "execution_batch": 1}
            row[f"steelix-{device}-1"] = row[f"ort-{device}-1"] = run
            row[f"steelix-{device}-2"] = dict(run, elapsed_ns=20)
            row[f"ort-{device}-2"] = {"error": "unsupported"}
        (case,) = hub_scaling({"example": row})
        self.assertEqual(case.sequential, BACKENDS)
        self.assertEqual(case.cpu, (1.0, None))
        self.assertEqual(case.wgpu, (1.0, None))

    def test_batch_gain(self):
        rows = {r.model: r for r in hub_scaling(self.rows)}
        self.assertEqual(
            set(rows), {name for name, r in self.rows.items() if r["native"]}
        )
        for name, result in rows.items():
            for device in BACKENDS:
                for rt, value in zip(
                    ("steelix", "ort"), getattr(result, device), strict=True
                ):
                    one, two = [self.rows[name][f"{rt}-{device}-{b}"] for b in BATCHES]
                    if "error" in one or "error" in two:
                        self.assertIsNone(value)
                    else:
                        self.assertAlmostEqual(
                            value, 2 * one["elapsed_ns"] / two["elapsed_ns"]
                        )

    def test_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            render(self.rows, out)
            self.assertTrue((out / "assets/hub-batching.png").is_file())
            self.assertEqual(
                (out / "hub.md").read_text(encoding="utf-8"),
                (DATA.parent / "hub.md").read_text(encoding="utf-8"),
            )
            for batch in BATCHES:
                asset = f"assets/hub-batch-{batch}.png"
                self.assertTrue((out / asset).is_file())
                self.assertTrue((DATA.parent / asset).is_file())
