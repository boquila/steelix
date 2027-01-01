"""Regression checks for the four published reports. No inference or model files."""
from collections import Counter
import csv
from io import StringIO
import unittest

import cuda_plots
import cuda_sources


class PublishedCudaPlots(unittest.TestCase):
    def test_every_case_has_both_timings_and_explicit_resource_coverage(self):
        cases = cuda_plots.registry()
        self.assertEqual(Counter(k[0] for k in cases),
                         dict(five=15, hub=144, clouds=18, other=28, ultralytics=330))
        rows = list(csv.DictReader(StringIO(cuda_plots.csv_bytes().decode())))
        self.assertEqual(len(rows), 1070)
        self.assertEqual({(r["study"], r["model"], int(r["batch"]), r["runtime"]) for r in rows},
                         {(*key, label) for key in cases for label in cuda_plots.SIDES.values()})
        for row in rows:
            self.assertGreater(float(row["samples_per_second"]), 0)
            self.assertLessEqual(float(row["median_ms"]), float(row["p95_ms"]))
            self.assertLessEqual(float(row["p95_ms"]), float(row["p99_ms"]))
            available = row["study"] != "five" or row["runtime"] == "Steelix CUDA"
            for field in ("ram", "vram", "asan_requests_per_call", "rust_requests_per_call"):
                self.assertEqual(bool(row[field]), available, (row["model"], row["runtime"], field))

    def test_keep_exceptions_and_separate_cpu_references(self):
        cases = cuda_plots.registry()
        losses = {key for key, pair in cases.items()
                  if pair["cuda"]["samples_per_second"] < pair["ort_cuda"]["samples_per_second"]}
        self.assertEqual(losses, {("hub", "dinov3-vitl16", 4), ("hub", "dinov3-vitl16", 8),
                                  ("ultralytics", "yolov8m-pose", 1)})
        for side, expected in (("cuda", 125), ("ort_cuda", 506)):
            self.assertEqual(sum(not p[side]["outputs_valid"] for p in cases.values()), expected)
            self.assertEqual(sum(p[side]["cpu_reference_values_outside_tolerance"] > 0
                                 for p in cases.values()), 7)
        self.assertEqual(sum(p["ort_cuda"]["cpu_nodes"] > 0 for p in cases.values()), 140)

    def test_missing_case_or_changed_model_cannot_reuse_a_cuda_bar(self):
        cases = cuda_plots.registry().copy()
        cases.popitem()
        with self.assertRaises(ValueError):
            cuda_sources.validate(cuda_plots.DOCS, cases)
        model, groups = next(iter(cuda_sources._snapshot("five").values()))
        rows = [(model, groups)]
        augmented = cuda_plots.augment(rows, "five")
        for device, _, pair in augmented[0][1]:
            self.assertEqual("cuda" in pair and "ort_cuda" in pair, device == "GPU")
        changed = [(dict(model, inputs={}), groups)]
        self.assertIs(cuda_plots.augment(changed, "five"), changed)
        self.assertTrue(all("cuda" not in p for _, _, p in groups))
