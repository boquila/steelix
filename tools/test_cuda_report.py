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
        model["cuda"] = {"binaries": hashes, "precision": report.PRECISION}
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
    def test_precision_must_match_the_cuda_runner_for_every_model(self):
        data = fixture()
        cuda = data["models"][-1]["cuda"]
        cuda["precision"] = "FP16"
        with self.assertRaisesRegex(ValueError, "precision"):
            report.collect(data)
        del cuda["precision"]
        with self.assertRaisesRegex(ValueError, "precision"):
            report.collect(data)

    def test_precision_in_reports_comes_from_the_record(self):
        data = fixture()
        for value in (report.PRECISION, report.LEGACY_PRECISION, None):
            for m in data["models"]:
                if value:
                    m["cuda"]["precision"] = value
                else:
                    del m["cuda"]["precision"]
            page = report.document(data, *report.collect(data))
            self.assertEqual("Not recorded" in page, value is None)
            self.assertEqual("32-bit accumulation on Tensor Cores" in page, value == report.LEGACY_PRECISION)
            self.assertEqual("two FP16 input terms" in page, value == report.PRECISION)

    def test_raw_detector_errors_and_strict_threshold(self):
        data = fixture()
        detector = next(m for m in data["models"] if m["model"] == "yolo26n-seg")
        checks = detector["cuda"]["checks"]
        checks.reverse()
        for check in checks:
            detections, masks = check["outputs"]
            detections.update(max_abs=check["batch"] / 1000, mean_abs=0.000002)
            masks.update(max_abs=0.00003, mean_abs=0)
        page = report.document(data, *report.collect(data))
        self.assertIn("even below 0.001", page)
        self.assertIn("0.0001 plus 0.01%", page)
        rows = [s.split() for s in page.splitlines() if s.startswith(("Detections ", "Mask prototypes "))]
        self.assertEqual([r[1] for r in rows[:3]], ["1", "4", "8"])
        self.assertEqual([r[2] for r in rows[:3]], ["█", "█████", "██████████"])
        self.assertEqual([r[3] for r in rows[:3]], ["0.001", "0.004", "0.008"])
        self.assertTrue(all(r[-2:] == ["2e-06", "0"] for r in rows[:3]))
        self.assertEqual([r[2] for r in rows[3:]], ["1", "4", "8"])
        self.assertTrue(all(r[-3:] == ["3e-05", "0", "0"] for r in rows[3:]))
        output = checks[0]["outputs"][0]
        for fields in ({"max_abs": float("nan")}, {"mean_abs": -1}, {"mean_abs": 1}):
            with patch.dict(output, fields), self.assertRaisesRegex(ValueError, "detector"):
                report.cuda_metrics(detector)
        output["outside_tolerance"] = 1
        with self.assertRaisesRegex(ValueError, "output checks"):
            report.cuda_metrics(detector)

    def test_short_latency_values_preserve_microseconds(self):
        self.assertEqual(report.label("p99_ms", 1.1874), "1.187")
        self.assertEqual(report.label("p99_ms", 1.1903), "1.190")

    def test_ratio_labels_match_the_bar_scale(self):
        self.assertEqual(report.label("relative", .75), "0.75×")
        self.assertEqual(report.label("relative", .998), "0.9980×")
        self.assertEqual(report.label("relative", 1), "1.00×")
        self.assertEqual(report.label("relative", 1.5), "1.50×")
        self.assertEqual(report.label("relative", None), "—")
        self.assertEqual(report.label(4, 2, ratios=True), "2.00×")

    def test_token_exceptions_cover_every_cuda_batch_before_the_plot(self):
        data = fixture()
        text = next(m for m in data["models"] if m["model"] == report.GEMMA)
        checks = text["cuda"]["checks"]
        for check in checks:
            check["outputs"][0]["outside_tolerance"] = check["batch"]
        keys, rows = report.collect(data)
        page = report.document(data, keys, rows)
        intro = page.split("![", 1)[0]
        self.assertIn("13 of 1,277,952", intro)
        self.assertIn("55% padding", intro)
        self.assertIn("as a group", intro)
        self.assertIn("empty cache", page)
        self.assertIn("5 ms", page)
        self.assertIn("../tools/cuda_gate.py", page)
        for check in checks:
            check["outputs"][0]["outside_tolerance"] = 0
        self.assertIn("All CUDA values passed", report.document(data, keys, rows))

    def test_five_model_page_keeps_cuda_caveats_and_run_sources(self):
        data = fixture()
        page = report.document(data, *report.collect(data, include_ort_cuda=True))
        intro, rest = page.split("![", 1)
        checks = [c for m in data["models"] for c in m["ort_cuda"]["checks"]]
        failed = sum(not c["outputs_valid"] for c in checks)
        mixed = sum(bool(c["cpu_ops"]) for c in checks)
        self.assertIn(f"in {failed}/{len(checks)} cases", intro)
        self.assertIn(f"on CPU in {mixed}/{len(checks)}", intro)
        self.assertIn("performance-comparison.md#output-differences", intro)
        self.assertIn("TF32", intro)
        self.assertIn(report.MISSING, rest)
        self.assertIn("performance-comparison.json", rest)
        self.assertIn("performance-comparison.csv", rest)
        first = data["models"][0]
        for source in (first, first["ort_cuda"], first.get("ort_control", first),
                       first.get("steelix_control", first)):
            self.assertIn(source["revision"], rest)
            self.assertIn(source["created_utc"][:10], rest)

    def test_separate_cpu_and_graphics_controls_are_credited(self):
        data = fixture()
        for model in data["models"]:
            model["steelix_control"] = dict(revision="a" * 40, created_utc="2026-10-15T00:00:00Z")
            model["ort_control"] = dict(revision="b" * 40, created_utc="2026-10-16T00:00:00Z")
        page = report.document(data, *report.collect(data, include_ort_cuda=True))
        for field in ("steelix_control", "ort_control"):
            source = data["models"][0][field]
            self.assertIn(source["revision"], page)
            self.assertIn(source["created_utc"][:10], page)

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

    def test_cuda_timing_supplement_does_not_change_the_gate_or_add_resource_bars(self):
        data = fixture()
        legacy = report.collect(data)
        with patch.object(report, "chart") as draw, patch.object(Path, "mkdir"), patch.object(Path, "write_text"):
            report.publish(data, Path("unused"))
        overview, latency, batching, memory = draw.call_args_list
        self.assertIn("best ORT GPU", overview.args[2])
        for chart in (overview, latency, batching):
            self.assertEqual(chart.args[3][-1], ("ONNX Runtime CUDA", "#A72D69"))
            self.assertIn("error limits", chart.kwargs["note"])
        self.assertNotIn("ONNX Runtime CUDA", dict(memory.args[3]))
        self.assertIn("did not record RAM, VRAM or allocation counts", memory.kwargs["note"])
        for i, (_, batch, cases) in enumerate(overview.args[4]):
            trials = [t for t in data["models"][i // 3]["ort_cuda"]["trials"] if t["batch"] == batch]
            ort = cases[-1]
            self.assertEqual(ort[report.RATE], median(batch * 100 * 1e9 / t["elapsed_ns"] for t in trials))
            for metric in ("load", "load_first"):
                self.assertEqual(ort[metric + "_ms"], median(t[metric + "_ns"] for t in trials) / 1e6)
            for p in (95, 99):
                tail = median(sorted(t["latency_ns"])[p - 1] for t in trials)
                self.assertEqual(ort[f"p{p}_ms"], tail / 1e6)
            best = max(c[report.RATE] for c in cases[3:] if report.RATE in c)
            self.assertEqual(cases[0]["relative"], cases[0][report.RATE] / best)
            self.assertEqual(latency.args[4][i][2][-1], ort)
            if batch > 1:
                first = overview.args[4][i // 3 * 3][2][-1]
                self.assertEqual(batching.args[4][i // 3][2][-1][batch], ort[report.RATE] / first[report.RATE])
        for m in data["models"]:
            del m["ort_cuda"]
        self.assertEqual(report.collect(data, include_ort_cuda=True), legacy)
        self.assertNotIn("ONNX Runtime CUDA", report.document(data, *legacy))

    def test_graph_validation_matches_the_pinned_inputs(self):
        data = fixture()
        data["models"][0]["graph_validation"] = {"1": "unverified"}
        with self.assertRaisesRegex(ValueError, "graph validation"):
            report.collect(data)

    def test_missing_memory_is_distinct_from_invalid_measurements(self):
        model = fixture()["models"][0]
        trials = model["cuda"]["trials"]
        memory = next(t for t in trials if t["mode"] == "memory")
        counts = next(t["allocation_counters"] for t in trials if t["mode"] == "allocations")
        for row, fields in [
            (memory, dict(memory={"peak_rss_bytes": -1})),
            (memory, dict(memory={"peak_dedicated_vram_bytes": -1, "gpu_samples": 1})),
            (memory, dict(memory={"peak_dedicated_vram_bytes": 1000, "gpu_samples": 0})),
            (counts, dict(allocations=-1)),
            (counts, dict(bytes_allocated=True)),
        ]:
            with self.subTest(fields=fields), patch.dict(row, fields), self.assertRaises(ValueError):
                report.cuda_metrics(model)
        memory["memory"] = {"peak_rss_bytes": 1024, "peak_dedicated_vram_bytes": None}
        metrics = report.cuda_metrics(model)[memory["batch"]]
        self.assertEqual(metrics["ram"], 1024 / 2**20)
        self.assertIsNone(metrics["vram"])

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
