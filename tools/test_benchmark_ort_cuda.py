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

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(supplement.suite, "RAW", self.root / "measurements.json"))
        self.enterContext(patch.object(supplement, "DEFAULT", self.root / "with-ort-cuda.json"))
        self.enterContext(patch.object(supplement, "RUNNER", self.root / "ort-bench"))

    def new_steelix_build(self):
        base = supplement.without_cuda(json.loads(SOURCE.read_bytes()))
        for model in base["models"]:
            model.update(revision="a" * 40, created_utc="2027-01-01T00:00:00+00:00")
            model["binaries"]["steelix-timing"] = "b" * 64
            model["cuda"]["binaries"]["steelix-timing"] = "c" * 64
        return base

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

    def test_complete_report_validates_without_discovery(self):
        paths = (self.fail("unexpected file discovery") for _ in range(1))
        self.assertIs(supplement.complete_study(self.study, paths), self.study)
        with patch.dict(self.models[0]["ort_cuda"], trials=[]), self.assertRaises(ValueError):
            supplement.complete_study(self.study, paths)

    def test_report_ignores_absent_and_unrelated_candidates(self):
        base = supplement.without_cuda(self.study)
        missing, unrelated = MagicMock(), MagicMock()
        missing.read_bytes.side_effect = FileNotFoundError
        unrelated.read_bytes.return_value = b'{"models": [{"ort_cuda": null}]}'
        paths = [None, missing, unrelated, SOURCE]
        self.assertEqual(supplement.complete_study(base, paths), self.study)
        self.assertEqual(base, supplement.without_cuda(self.study))
        for model in base["models"]:
            model["host"] = dict(model["host"], display_drivers=[["different GPU", "1.0"]])
        self.assertIs(supplement.complete_study(base, paths), base)

    def test_changed_steelix_and_webgpu_runs_retain_original_cuda_controls(self):
        base = self.new_steelix_build()
        for model in base["models"]:
            model["host"].update(rust="new compiler", libraries={}, wgpu_backend="dx12", ort_webgpu="D3D12")
            model["windows_webgpu"]["libraries"] = {}
            model["ort_build"] += ", different WebGPU flags"
            for series in (model, model["cuda"]):
                series["binaries"] = dict.fromkeys(series["binaries"], "b" * 64)
                series["trials"][0]["elapsed_ns"] += 1
            for row in model["checks"] + model["trials"]:
                if (row["runtime"], row["backend"]) == ("ort", "wgpu"):
                    row["cpu_fallback_allowed"] = False
        before = supplement.digest(base)
        result = supplement.complete_study(base, [SOURCE])
        self.assertEqual(supplement.digest(base), before)
        self.assertEqual(supplement.without_cuda(result), base)
        self.assertEqual([m["ort_cuda"] for m in result["models"]], [m["ort_cuda"] for m in self.models])

    def test_partial_archive_restores_embeddinggemma_independently(self):
        gemma = next(m for m in self.models if m["model"] == "embeddinggemma-300m")
        base = supplement.without_cuda(self.study)
        candidate = {"models": [gemma]}
        result = supplement.attach_controls(base, candidate)
        self.assertEqual([m for m in result["models"] if "ort_cuda" in m], [gemma])
        saved = next(m for m in result["models"] if "ort_cuda" in m)
        self.assertIsNot(saved["ort_cuda"], gemma["ort_cuda"])
        self.assertEqual(supplement.attach_controls(result, self.study), self.study)
        self.assertFalse(any("ort_cuda" in m for m in base["models"]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            supplement.attach_controls(base, {"models": [gemma, gemma]})

    def test_control_identity_covers_host_inputs_outputs_and_method(self):
        base = supplement.without_cuda(json.loads(SOURCE.read_bytes()))
        model = next(m for m in base["models"] if m["model"] == "embeddinggemma-300m")
        candidate = {"models": [m for m in self.models if m["model"] == model["model"]]}
        host, case = model["host"], model["inputs"]["1"]
        output = next(c["outputs"][0] for c in model["checks"]
                      if (c["runtime"], c["backend"]) == ("ort", "cpu"))
        for target, key, wrong in (
            (host, "cpu", "other"), (host, "threads", 1), (host, "logical_cpus", 1),
            (host, "platform", "other"), (host, "ort_gpu", "other"),
            (host, "display_drivers", []), (host, "display_drivers", [[host["ort_gpu"], "other"]]),
            (model, "reference", "other"), (model, "onnx", "other"),
            (model, "ort_build", model["ort_build"].replace("git-commit-id=", "git-commit-id=0")),
            (model, "ort_build", model["ort_build"].replace("git-branch=", "git-branch=other")),
            (model["methodology"], "warmup", 1), (model["graph_validation"], "1", "other"),
            (case, "external_sha256", "0" * 64), (case, "input_sha256", "0" * 64),
            (case, "model_sha256", "0" * 64), (output, "shape", [1]), (output, "name", "other"),
        ):
            with self.subTest(key=key), patch.dict(target, {key: wrong}):
                self.assertIs(supplement.attach_controls(base, candidate), base)

    def test_report_requires_a_complete_superset_of_every_checkpoint(self):
        base = supplement.without_cuda(self.study)
        partial = supplement.without_cuda(self.study)
        series = self.models[0]["ort_cuda"]
        check = series["checks"][0]
        trials = [dict(t) for t in series["trials"] if t["batch"] == check["batch"]]
        partial["models"][0]["ort_cuda"] = dict(series, checks=[check], trials=trials)
        self.assertEqual(supplement.complete_study(partial, [SOURCE]), self.study)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            supplement.complete_study(partial, [])
        local = MagicMock()
        trials[0]["elapsed_ns"] += 1
        local.read_bytes.return_value = json.dumps(partial).encode()
        for paths in ([local, SOURCE], [SOURCE, local]):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                supplement.complete_study(base, paths)
        with patch.dict(series["trials"][0], elapsed_ns=series["trials"][0]["elapsed_ns"] + 1):
            local.read_bytes.return_value = json.dumps(self.study).encode()
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            supplement.complete_study(base, [SOURCE, local])
        trials.pop()
        local.read_bytes.return_value = json.dumps(partial).encode()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            supplement.complete_study(base, [SOURCE, local])

    def test_cli_reuses_embeddinggemma_after_a_steelix_rebuild_without_a_runner(self):
        name = supplement.study.GEMMA
        base = self.new_steelix_build()
        source = self.root / "new-study.json"
        supplement.save(base, source)
        quick = MagicMock(CACHE=self.root)
        quick.prepare.side_effect = AssertionError("unexpected input staging")
        with (patch("sys.stdout"), patch.dict(sys.modules, quick=quick),
              patch.object(supplement, "identity", side_effect=AssertionError("unexpected device query")),
              patch.object(supplement.suite, "launch", side_effect=AssertionError("unexpected inference")),
              patch.object(supplement.benchmark_load, "run", side_effect=AssertionError("unexpected timing"))):
            supplement.main([name, "--base", str(source)])
        saved = json.loads(supplement.DEFAULT.read_bytes())
        self.assertEqual(supplement.without_cuda(saved), base)
        expected = next(m["ort_cuda"] for m in self.models if m["model"] == name)
        actual = next(m["ort_cuda"] for m in saved["models"] if m["model"] == name)
        self.assertEqual(actual, expected)

    def test_local_controls_precede_runner_lookup_and_preserve_the_base(self):
        source = self.root / "base.json"
        base = self.new_steelix_build()
        supplement.save(base, source)
        name = self.models[0]["model"]
        with (patch.object(supplement, "PUBLISHED", self.root / "unpublished.json"),
              patch.object(supplement, "identity", side_effect=AssertionError("unexpected device query")),
              patch.object(supplement, "run_case", side_effect=AssertionError("unexpected timing")),
              patch("sys.stdout")):
            for path in supplement.local_studies():
                with self.subTest(path=path.name):
                    output = self.root / f"result-{path.name}"
                    supplement.save(self.study, path)
                    supplement.main([name, "--base", str(source), "--output", str(output)])
                    result = supplement.suite.read_study(output)
                    self.assertEqual(supplement.without_cuda(result), base)
                    self.assertEqual(result["models"][0]["ort_cuda"], self.models[0]["ort_cuda"])
                    self.assertEqual(supplement.suite.read_study(path), self.study)
                    path.unlink()
            stale = json.loads(SOURCE.read_bytes())
            stale["models"][0]["host"]["cpu"] = "other"
            supplement.save(stale, supplement.suite.RAW)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                supplement.measure(base, self.root / "missing-runner", self.root / "conflict.json", [name])
            with self.assertRaisesRegex(ValueError, "requested runner differs"):
                supplement.measure(self.study, source, self.root / "different.json", [name])

    def test_mixed_selection_stages_and_times_only_the_missing_batch(self):
        name, batch = "perch-v2", 8
        model = next(m for m in self.models if m["model"] == name)
        series = model["ort_cuda"]
        check = next(c for c in series["checks"] if c["batch"] == batch)
        trials = [r for r in series["trials"] if r["batch"] == batch]
        archive = json.loads(SOURCE.read_bytes())
        partial = next(m["ort_cuda"] for m in archive["models"] if m["model"] == name)
        for key in ("checks", "trials"):
            partial[key] = [row for row in partial[key] if row["batch"] != batch]
        supplement.save(archive, supplement.DEFAULT)

        binary, output = supplement.RUNNER, self.root / "results.json"
        build = {k: v for k, v in series.items() if k not in ("created_utc", "checks", "trials", "ort_build")}
        quick = MagicMock(CACHE=self.root)
        quick.prepare.return_value = {batch: model["inputs"][str(batch)]}, {batch: []}
        responses = [({"device": check["device"]}, series["ort_build"])]
        responses.extend((dict(t), series["ort_build"]) for t in trials)

        def digest(path):
            if path == binary:
                return build["binary_sha256"]
            self.assertEqual(path, self.root / "suite" / str(batch) / f"{name}.ort-cpu.npz")
            return check["reference_sha256"]

        def timed(run):
            row = run()
            return row, row["activity"]

        with (patch("sys.stdout"), patch.dict(sys.modules, quick=quick),
              patch.object(supplement, "PUBLISHED", self.root / "absent.json"),
              patch.object(supplement, "identity", return_value=build),
              patch.object(supplement.study, "digest", side_effect=digest),
              patch.object(supplement.suite, "launch", side_effect=responses) as launch,
              patch.object(supplement, "check_case", return_value=check),
              patch.object(supplement.benchmark_load, "run", side_effect=timed) as timing):
            result = supplement.measure(self.new_steelix_build(), None, output, [supplement.study.GEMMA, name])
        quick.prepare.assert_called_once()
        self.assertEqual(quick.prepare.call_args.args[:3], ("suite", name, [batch]))
        self.assertEqual(timing.call_count, supplement.suite.TRIALS)
        self.assertEqual([c.args for c in launch.call_args_list], [
            (name, binary, batch, "cuda", "timing", n)
            for n in [1] + [supplement.suite.RUNS] * supplement.suite.TRIALS
        ])
        self.assertEqual([m["ort_cuda"] for m in result["models"]], [m["ort_cuda"] for m in self.models])
        self.assertEqual(json.loads(output.read_bytes()), result)

    def test_matching_publication_restores_missing_batches_without_running(self):
        root = self.root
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
                    result = supplement.measure(base, None, output)
                    self.assertEqual(supplement.digest(result), expected)
                    self.assertEqual(supplement.digest(json.loads(output.read_bytes())), expected)

            # An interrupted study may also be the explicit input to a new file.
            output = root / "resume.json"
            with patch.object(supplement, "PUBLISHED", root / "unpublished.json"):
                for existing in (False, True):
                    if existing:
                        supplement.save(supplement.without_cuda(self.study), output)
                    result = supplement.measure(partial, None, output,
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
        root = self.root
        binary, output = root / "ort-bench", root / "results.json"
        quick = MagicMock(CACHE=root)
        quick.prepare.return_value = {batch: model["inputs"][str(batch)]}, {batch: []}

        def resume():
            return supplement.measure(supplement.without_cuda(self.study), None, output, [name], [batch])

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
