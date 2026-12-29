"""Verify the saved default ONNX Runtime CUDA supplement without a GPU or inference."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import benchmark_ort_cuda as supplement
from study import ROOT

SOURCE = ROOT / "docs/performance-comparison.json"


class SupplementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = json.loads(SOURCE.read_bytes())
        cls.models = [m for m in cls.study["models"] if "ort_cuda" in m]

    def test_saved_attempts_preserve_counter_availability(self):
        self.assertTrue(self.models)
        supplement.validate(self.study["models"])
        for model in self.models:
            for row in model["ort_cuda"]["trials"]:
                activity = row["activity"]
                self.assertIn(activity["status"], ("quiet", "unmonitored"))
                if activity["status"] == "quiet":
                    last = activity["attempts"][-1]
                    self.assertEqual(last["overlap"], [])
                    for phase in ("before", "during", "after"):
                        self.assertGreater(last[phase]["samples"], 0)
                        for metric in ("cpu_pct", "gpu_pct"):
                            v = last[phase][metric]
                            self.assertTrue(0 <= v["mean"] <= v["max"] <= 100)

    def test_supplement_changes_only_the_throughput_overview(self):
        from statistics import median
        import performance_report as report

        models, original = report.collect(supplement.without_cuda(self.study), pinned=True)
        _, augmented = report.collect(self.study, pinned=True)
        self.assertEqual([g for _, g in original], [g for _, g in augmented])
        self.assertEqual(supplement.gate.batch_gains(original, models),
                         supplement.gate.batch_gains(augmented, models))
        fastest = []
        for m in self.models:
            for batch in (1, 4, 8):
                def throughput(series):
                    return median(len(t["latency_ns"]) * batch * 1e9 / t["elapsed_ns"]
                                  for t in series["trials"] if t["batch"] == batch and t["mode"] == "timing"
                                  and t["runtime"] == "ort" and t["backend"] != "cpu")
                fastest.append(throughput(m["ort_cuda"]) >= max(throughput(m), throughput(m["windows_webgpu"])))
        self.assertIn(f"{sum(fastest)}/{len(fastest)} cases", report.throughput_summary(augmented, models))

    def test_resume_accepts_only_whole_checked_batches(self):
        models = supplement.without_cuda(self.study)["models"]
        series = self.models[0]["ort_cuda"]
        check = series["checks"][0]
        trials = [r for r in series["trials"] if r["batch"] == check["batch"]]
        model = next(m for m in models if m["model"] == check["model"])
        saved = model["ort_cuda"] = dict(series, checks=[check], trials=trials)
        supplement.validate(models, partial=True)
        with self.assertRaises(ValueError):
            supplement.validate(models)
        for update in (dict(checks=[]), dict(checks=[check, check]), dict(trials=trials[:-1]),
                       dict(trials=trials[:-1] + [trials[0]])):
            with patch.dict(saved, update), self.assertRaises(ValueError):
                supplement.validate(models, partial=True)

    def test_resume_rejects_changed_source_before_inference(self):
        # A previous checkpoint must still match all six original streams.
        original = supplement.without_cuda(self.study)
        original["models"][0]["created_utc"] = "2001-01-01T00:00:00+00:00"
        output = MagicMock()
        output.read_bytes.return_value = SOURCE.read_bytes()
        quick = MagicMock()
        quick.prepare.side_effect = AssertionError("unexpected inference")
        with (patch.dict(sys.modules, quick=quick, cuda_report=MagicMock()),
              patch.object(supplement, "identity", return_value={}),
              self.assertRaisesRegex(ValueError, "source study")):
            supplement.measure(original, Path("ort-bench"), output)

    def test_matching_publication_restores_missing_batches_without_running(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        series = self.models[0]["ort_cuda"]
        build = {k: v for k, v in series.items() if k not in ("created_utc", "checks", "trials", "ort_build")}
        build["revision"] = "a" * 40  # A newer checkout using the identical runner.
        check = series["checks"][0]
        trials = [dict(t) for t in series["trials"] if t["batch"] == check["batch"]]
        partial = supplement.without_cuda(self.study)
        partial["models"][0]["ort_cuda"] = dict(series, checks=[check], trials=trials)
        expected = supplement.digest(self.study)
        quick = MagicMock(CACHE=root)
        quick.prepare.side_effect = AssertionError("unexpected staging")
        with (patch("sys.stdout"), patch.dict(sys.modules, quick=quick),
              patch.object(supplement, "identity", return_value=build),
              patch.object(supplement.suite, "launch", side_effect=AssertionError("unexpected inference"))):
            for label, saved in (("absent", None), ("six", supplement.without_cuda(self.study)), ("partial", partial)):
                with self.subTest(output=label):
                    output = root / f"{label}.json"
                    if saved is not None:
                        supplement.save(saved, output)
                    base = supplement.without_cuda(self.study) if saved is None else json.loads(SOURCE.read_bytes())
                    result = supplement.measure(base, root / "ort-bench", output)
                    self.assertEqual(supplement.digest(result), expected)
                    self.assertEqual(supplement.digest(json.loads(output.read_bytes())), expected)

            # An interrupted study may also be the explicit input to a new file.
            output = root / "resume.json"
            with patch.object(supplement, "PUBLISHED", root / "unpublished.json"):
                for existing in (False, True):
                    if existing:
                        supplement.save(supplement.without_cuda(self.study), output)
                    result = supplement.measure(partial, root / "ort-bench", output,
                                                [check["model"]], [check["batch"]])
                    self.assertEqual(supplement.digest(result), supplement.digest(partial))
                    self.assertEqual(supplement.digest(json.loads(output.read_bytes())), supplement.digest(partial))

            # A different valid local timing is independent work, not a missing batch.
            trials[0]["elapsed_ns"] += 1
            supplement.validate(partial["models"], partial=True)
            output = root / "conflict.json"
            supplement.save(partial, output)
            previous = output.read_bytes()
            with self.assertRaises(ValueError):
                supplement.measure(self.study, root / "ort-bench", output)
            self.assertEqual(output.read_bytes(), previous)
            supplement.save(self.study, output)
            previous = output.read_bytes()
            with self.assertRaisesRegex(ValueError, "Conflicting CUDA results"):
                supplement.measure(partial, root / "ort-bench", output)
            self.assertEqual(output.read_bytes(), previous)

    def test_conflict_resumes_the_pending_batch_without_repeating_accepted_trials(self):
        model = self.models[0]
        name, series = model["model"], model["ort_cuda"]
        check = series["checks"][0]
        batch = check["batch"]
        trials = [r for r in series["trials"] if r["batch"] == batch]
        attempts = [(r, r["activity"]) for r in trials]
        attempts.insert(2, ({}, {"status": "possible_conflict"}))
        build = {k: v for k, v in series.items() if k not in ("created_utc", "checks", "trials", "ort_build")}
        root = Path(self.enterContext(TemporaryDirectory()))
        binary, output = root / "ort-bench", root / "results.json"
        quick = MagicMock(CACHE=root)
        quick.prepare.return_value = {batch: model["inputs"][str(batch)]}, {batch: []}

        def resume():
            return supplement.measure(supplement.without_cuda(self.study), binary, output, [name], [batch])

        def digest(path):
            return build["binary_sha256"] if path == binary else check["reference_sha256"]

        profile = {"device": check["device"]}, series["ort_build"]
        with (patch("sys.stdout"), patch.dict(sys.modules, quick=quick, cuda_report=MagicMock()),
              patch.object(supplement, "PUBLISHED", root / "unpublished.json"),
              patch.object(supplement, "identity", return_value=build),
              patch.object(supplement.study, "digest", side_effect=digest),
              patch.object(supplement.suite, "launch", return_value=profile) as launch,
              patch.object(supplement, "check_case", return_value=check),
              patch.object(supplement.benchmark_load, "run", side_effect=attempts) as timing):
            with self.assertRaisesRegex(ValueError, "Competing workload"):
                resume()
            pending, = root.glob("*.pending.gz")
            self.assertFalse(output.exists())
            resume()
            launch.assert_called_once()
            self.assertEqual(timing.call_count, len(trials) + 1)
        self.assertFalse(pending.exists())
        saved = json.loads(output.read_bytes())["models"][0]["ort_cuda"]
        self.assertEqual(saved["checks"], [check])
        self.assertEqual(saved["trials"], trials)

    def test_precision_override_rejected_before_driver_load(self):
        with (patch.dict(os.environ, NVIDIA_TF32_OVERRIDE="0"),
              patch.object(supplement, "device_zero", side_effect=AssertionError("unexpected GPU query")),
              self.assertRaisesRegex(ValueError, "NVIDIA_TF32_OVERRIDE")):
            supplement.identity(Path("ort-bench"), self.models[0])

    def test_rejects_mixed_providers_builds_and_instrumented_trials(self):
        series = self.models[0]["ort_cuda"]
        check, trial = series["checks"][0], series["trials"][0]
        for target, key, wrong in (
            (series, "provider_options", {"use_tf32": "0"}),
            (series, "binary_sha256", self.models[0]["binaries"]["ort-timing"] if len(self.models) > 1 else "bad"),
            (series, "libraries", {}),
            (series, "device", "another GPU"),
            (check, "source_sha256", "0" * 64),
            (check, "reference_sha256", "missing"),
            (check, "provider_nodes", {"CPUExecutionProvider": 1}),
            (check, "transfer_nodes", {"WebGpuExecutionProvider": 1}),
            (trial, "backend", "wgpu"),
            (trial, "webgpu_api", "vulkan"),
            (trial, "activity", {"status": "possible_conflict"}),
            (trial, "memory", {}),
            (trial, "allocation_counters", {}),
            (trial, "profile", "trace"),
            (trial, "latency_ns", trial["latency_ns"][:-1]),
        ):
            with self.subTest(key=key), patch.dict(target, {key: wrong}), self.assertRaises(ValueError):
                supplement.validate(self.models, partial=True)

    def test_outputs_preserve_shapes_counts_scores_and_actual_tolerance_status(self):
        for model in self.models:
            check = model["ort_cuda"]["checks"][0]
            with self.subTest(model=model["model"]), patch.dict(check, outputs_valid=not check["outputs_valid"]):
                with self.assertRaises(ValueError):
                    supplement.validate_outputs(model, check)
            for output in check["outputs"]:
                if "unmatched_anchors" in output:
                    affected = output["outside_rows"]
                    self.assertTrue(affected <= output["outside_tolerance"] <= affected * output["shape"][1])
                    parts = output["rows_outside_above_0.001"], output["threshold_crossings"], output["changed_decisions"]
                    self.assertLessEqual(parts[0], affected)
                    self.assertTrue(max(parts) <= output["unmatched_anchors"] <= min(output["rows_above_0.001"], sum(parts)))
                wrong = dict(shape=[], mean_abs=float("nan"), outside_tolerance=-1,
                             changed_labels=check["batch"] + 1, min_cosine=1.1, vectors=0,
                             unmatched_anchors=1.5)
                for key in output.keys() & wrong.keys():
                    with (self.subTest(output=output["name"], key=key),
                          patch.dict(output, {key: wrong[key]}), self.assertRaises(ValueError)):
                        supplement.validate_outputs(model, check)
