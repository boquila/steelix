"""Use synthetic CUDA records in memory. No GPU or new measurements needed."""
import json
import unittest
from copy import deepcopy
from pathlib import Path
from statistics import median
from unittest.mock import patch

import cuda_report as report
from study import hardware_name


def fixture():
    raw = json.loads((Path(__file__).parents[1] / "docs/performance-comparison.json").read_bytes())
    for model in raw["models"]:
        device = hardware_name(model["host"]["steelix_gpu"]) + " (CUDA)"
        hashes = {"steelix-timing": "1" * 64, "steelix-allocations": "2" * 64}
        if "msvc-asan" in model["binaries"]:
            hashes.update({"steelix-heap": "3" * 64, "msvc-asan": model["binaries"]["msvc-asan"]})
        model["cuda"] = {"binaries": hashes}
        for field in ("checks", "trials"):
            model["cuda"][field] = [
                dict(deepcopy(t), device=device, backend="cuda")
                for t in model[field] if (t["runtime"], t["backend"]) == ("steelix", "wgpu")
            ]
        for t in model["cuda"]["trials"]:
            if t["mode"] == "timing":
                t["latency_ns"] = [t["trial"] * 1_000_000] * 100
                t["elapsed_ns"] = sum(t["latency_ns"])
    return raw


class CudaReport(unittest.TestCase):
    def test_best_webgpu_median_and_steelix_batch_scaling(self):
        data = fixture()
        original = deepcopy(data)
        keys, rows = report.collect(data)
        self.assertEqual(len(keys), len(set(c for _, c in keys)))
        self.assertEqual(len(rows), len(data["models"]) * 3)
        for i, (_, batch, cases) in enumerate(rows):
            m = data["models"][i // 3]
            self.assertEqual(cases[0][report.RATE], 500 * batch)
            self.assertEqual(cases[0]["median_ms"], 2)
            rates = []
            for path, case in zip((m, m["windows_webgpu"]), cases[3:], strict=True):
                trials = [t for t in path["trials"] if (t["runtime"], t["backend"], t["batch"],
                          t["mode"]) == ("ort", "wgpu", batch, "timing")]
                if trials:
                    rates.append(median(batch * 100 * 1e9 / t["elapsed_ns"] for t in trials))
                    self.assertEqual(case[report.RATE], rates[-1])
                else:
                    self.assertNotIn(report.RATE, case)
            expected = 500 * batch / max(rates) if rates else None
            self.assertEqual(cases[0]["relative"], expected)
        for _, _, scale in report.scaling([(m, b, cases[:3]) for m, b, cases in rows]):
            self.assertEqual(scale[0], {4: 4, 8: 8})
        self.assertEqual(data, original)

    def test_rejects_mixed_paths_and_incomplete_passes(self):
        m = fixture()["models"][0]
        cuda = m["cuda"]
        for row, fields in [
            (cuda["checks"][0], dict(device="another GPU (CUDA)")),
            (cuda["checks"][0], dict(execution_batch=99)),
            (cuda["checks"][0], dict(outputs=[])),
            (cuda["trials"][0], dict(runtime="ort")),
            (cuda["trials"][0], dict(webgpu_api="vulkan")),
            (cuda["trials"][0], dict(memory={"peak_rss_bytes": 1})),
            (cuda["binaries"], {"steelix-timing": cuda["binaries"]["steelix-allocations"]}),
        ]:
            with self.subTest(fields=fields), patch.dict(row, fields), self.assertRaises(ValueError):
                report.cuda_metrics(m)
        cuda["trials"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            report.cuda_metrics(m)
