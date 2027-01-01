"""Drive the launcher from a clean directory, with simulated CPU and CUDA workers."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

import cli
from catalog import catalog, fixture
from reuse_tests import SimulatedWorkers
from sources import graph_sources


class Selection(SimulatedWorkers):
    def test_repeated_selectors_and_missing_combinations(self):
        self.manifest["cases"] = [fixture(), *catalog()]
        args = ["--plan", "--models", "linear", "--models", "yolov11n",
                "--backend", "steelix-cuda", "--backend", "ort-cuda"]
        plan = self.launch(args=args, output="preview.json")
        self.assertEqual(plan["backends"], ["steelix-cuda", "ort-cuda"])
        self.assertEqual(len(plan["cases"]), 2)
        self.assertEqual(len(plan["uncached_files"]), 1)
        self.assertGreater(plan["known_graph_bytes"], 0)
        error = self.launch(2, args=[*args, "--batches", "1", "4"], output="missing.json")
        self.assertIn("linear", error["error"])

    def test_unsupported_is_not_complete(self):
        report = {"total_cases": 2, "results": [{"unsupported": {"steelix-cuda": "unavailable"}},
                                               {"photo_check": {"unsupported": {"ort-vulkan": "unavailable"}}}]}
        self.assertEqual(cli.summarize(report), 2)
        self.assertEqual(report["unsupported_cases"], 2)
        self.assertEqual(report["completed_cases"], 0)

    def test_compact_build_supports_steelix_cuda_without_provider_libraries(self):
        self.manifest["compact"] = True
        report = self.launch(2, args=["--backend", "cuda"], output="pair.json")
        self.assertIn("full download", report["error"])
        self.assertFalse(self.calls)
        report = self.launch(args=["--backend", "steelix-cuda"])
        self.assertEqual(report["selected"], [fixture()])
        self.assertEqual(report["backends"], ["steelix-cuda"])
        self.assertTrue(report["settings"]["skip_app"])

    def test_compact_plan_omits_application_and_photo_downloads(self):
        self.manifest.update(compact=True, cases=[fixture(), *catalog()])
        plan = self.launch(args=["--plan", "--study", "all"], output="compact-plan.json")
        self.assertEqual(len(plan["cases"]), 535)
        self.assertEqual(len(plan["files"]), 439)
        self.assertFalse(any("app" in c or "photo_feed" in c for c in plan["cases"]))

    def test_compact_auto_uses_only_packaged_workers(self):
        self.manifest["compact"] = True
        self.host["cuda"]["driver_api"] = 12000
        report = self.launch(args=["--backend", "auto"])
        self.assertIn("steelix-cuda", report["backends"])
        self.assertNotIn("ort-cuda", report["backends"])
        self.assertEqual(list(report["results"][0]["measurements"]), report["backends"])

    def test_plan_needs_no_device_or_download(self):
        args = ["--plan", "--models", "linear", "--backend", "steelix-cuda"]
        with patch.object(cli.hardware, "snapshot", side_effect=AssertionError("device probe")), \
             patch("urllib.request.urlopen", side_effect=AssertionError("network access")):
            plan = self.launch(args=args, output="plan.json")
        self.assertEqual(plan["cases"], [fixture()])
        self.assertEqual(plan["backends"], ["steelix-cuda"])
        self.assertFalse(self.calls)
        self.assertFalse(self.cache.exists())

    def test_only_selected_workers_are_measured_and_new_backends_reuse_results(self):
        single = ["--models", "linear", "--backend", "steelix-cuda"]
        report = self.launch(args=single)
        result, = report["results"]
        self.assertEqual(report["backends"], ["steelix-cuda"])
        self.assertEqual(set(result["checks"]), {"ort-cpu", "steelix-cuda"})
        self.assertEqual(list(result["measurements"]), ["steelix-cuda"])
        self.assertFalse(result["throughput_ratios"])
        self.assertEqual({(side, trial) for _, side, trial, _ in self.calls},
                         {("ort-cpu", "verify"), ("steelix-cuda", "verify"),
                          ("steelix-cuda", "timing-0"), ("steelix-cuda", "memory"),
                          ("steelix-cuda", "allocations")})
        original = list(self.calls)
        resumed = self.launch(args=[*single, "--resume"])
        self.assertEqual(resumed["resumed_cases"], 1)
        self.assertEqual(resumed["results"], report["results"])
        mixed = [*single, "ort-cuda", "steelix-cpu"]
        self.assertEqual(self.launch(2, args=[*mixed, "--resume"]), resumed)
        self.assertEqual(self.calls, original)
        comparison = self.launch(args=mixed, output="comparison.json")
        added = {side for _, side, *_ in self.calls[len(original):]}
        self.assertEqual(added, {"ort-cuda", "steelix-cpu"})
        row, = comparison["results"]
        self.assertEqual(set(row["measurements"]), {"steelix-cuda", "ort-cuda", "steelix-cpu"})
        self.assertEqual(row["measurements"]["steelix-cuda"], result["measurements"]["steelix-cuda"])
        self.assertEqual(row["throughput_ratios"], {"steelix-cuda/ort-cuda": 1})

    def test_missing_requested_device_cannot_fall_back_to_cpu(self):
        del self.host["cuda"]
        report = self.launch(2, args=["--models", "linear", "--backend", "steelix-cuda"])
        self.assertIn("CUDA", report["error"])
        self.assertFalse(self.calls)

    def test_only_ort_cuda_requires_driver_13(self):
        self.host["cuda"]["driver_api"] = 12000
        args = ["--models", "linear", "--backend"]
        report = self.launch(2, args=[*args, "cuda"], output="pair.json")
        self.assertIn("CUDA 13", report["error"])
        self.assertFalse(self.calls)
        report = self.launch(args=[*args, "steelix-cuda"])
        self.assertEqual(list(report["results"][0]["measurements"]), ["steelix-cuda"])

    def test_short_name_prefers_public_hub_but_explicit_study_wins(self):
        self.manifest["cases"] = [fixture(), *catalog()]
        args = ["--plan", "--models", "yolo11n-seg", "--backend", "steelix-cuda"]
        public, = self.launch(args=args, output="hub.json")["cases"]
        self.assertEqual((public["study"], public["batch"]), ("hub", 1))
        other, = self.launch(args=[*args, "--study", "ultralytics"], output="other.json")["cases"]
        self.assertEqual((other["study"], other["batch"]), ("ultralytics", 1))
        self.assertNotIn("app", other)

    def test_two_models_from_default_config(self):
        models = ["bioclip2", "batdetect2-uk"]
        config = dict(models=models, batches=[1], backend=["steelix-cuda"], timing_only=True)
        Path("steelix-bench.config.json").write_text(json.dumps(config))
        self.manifest["cases"] = [fixture(), *catalog()]
        # Substitute tiny graphs. Keep each real study's generated input and expected digest.
        payloads = {sha256(name.encode()).hexdigest(): name.encode() for name in models}
        for case in self.manifest["cases"]:
            if case["model"] in models:
                case["graph"] = sha256(case["model"].encode()).hexdigest()

        def transfer(source, stream, sha):
            return stream.write(payloads[sha])

        with patch.dict(graph_sources(), dict.fromkeys(payloads, "mock")), \
             patch.object(cli.assets, "transfer", side_effect=transfer) as download:
            report = self.launch()
            self.assertEqual(download.call_count, 2)
        self.assertCountEqual([c["model"] for c in report["selected"]], models)
        for result in report["results"]:
            self.assertEqual(list(result["measurements"]), ["steelix-cuda"])
            self.assertNotIn("memory", result["measurements"]["steelix-cuda"])

    def test_local_graph_plan_and_run_use_identical_inputs(self):
        shutil.copyfile("linear.onnx", "my graph.onnx")
        args = ["--onnx", "my graph.onnx", "--shape", "1", "2", "--backend", "steelix-cpu"]
        with patch("urllib.request.urlopen", side_effect=AssertionError("network access")):
            plan = self.launch(args=[*args, "--plan"], output="plan.json")
            report = self.launch(args=args)
        self.assertEqual(report["selected"], plan["cases"])
        case, = report["selected"]
        self.assertEqual(case["study"], "local")
        self.assertEqual(case["graph"], fixture()["graph"])
        self.assertEqual(case["shape"], [1, 2])
        self.assertEqual(report["assets"]["downloaded_bytes"], 0)
        self.assertEqual(list(report["results"][0]["measurements"]), ["steelix-cpu"])
        original = list(self.calls)
        Path("my graph.onnx").rename("renamed.onnx")
        renamed = self.launch(args=["--onnx", "renamed.onnx", *args[2:]], output="renamed.json")
        self.assertEqual(self.calls, original)
        self.assertEqual(renamed["results"][0]["measurements"], report["results"][0]["measurements"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
