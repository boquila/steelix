"""Verify the offline study index without preparing inputs or running models."""
from collections import Counter
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import iteration_cases as cases


class IterationCasesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = cases.catalog(("hub", "ultralytics", "other"))

    def test_all_published_cases_are_kept_separate(self):
        self.assertEqual(Counter(k[0] for k in self.index), {"hub": 162, "ultralytics": 330, "other": 28})
        hub = self.index["hub", "yolo11n-seg", 1]["inputs"]
        ultra = self.index["ultralytics", "yolo11n-seg", 1]["inputs"]
        self.assertEqual(set(hub), {"model", "sha256", "input_sha256", "shape"})
        self.assertEqual(set(ultra), {"model", "batch", "task", "shape", "graph", "input"})
        self.assertNotEqual(hub["sha256"], ultra["graph"])
        self.assertEqual(self.index["hub", "age", 1]["inputs"]["shape"], [8192, 3])
        self.assertNotIn(("hub", "age", 4), self.index)
        self.assertNotIn(("other", "kokoro", 4), self.index)
        self.assertEqual(set(self.index["other", "minilm", 4]["inputs"]), {"model_sha256", "input_sha256", "feeds"})

    def test_recorded_execution_and_timing(self):
        for key, values in (
            (("hub", "OWL", 8), (1, 5, 2, 5)),
            (("hub", "Alita", 4), (4, 5, 2, 5)),
            (("hub", "age", 1), (1, 10, 2, 3)),
            (("other", "u2netp", 8), (1, 100, 10, 3)),
            (("other", "minilm", 4), (4, 100, 10, 3)),
            (("ultralytics", "yolo26n-seg", 4), (4, 20, 3, 5)),
        ):
            expected = dict(zip(("execution_batch", "runs", "warmup", "repeats"), values, strict=True))
            self.assertEqual(cases.protocol(*key), expected)
            self.assertEqual(self.index[key], dict(expected, inputs=self.index[key]["inputs"]))
            if key[1] != "OWL":
                with patch.object(cases, "_published", return_value={}):
                    self.assertEqual(cases.protocol(*key), expected)

    def test_only_requested_study_is_loaded_once(self):
        cases._published.cache_clear()
        self.addCleanup(cases._published.cache_clear)
        with patch.object(cases.suite, "read_study", wraps=cases.suite.read_study) as load:
            self.assertEqual(cases.catalog(()), {})
            cases.catalog(iter(["other", "other"]))
            cases.protocol("other", "minilm", 1)
            load.assert_called_once_with(cases.study.ROOT / "docs/other.json.gz")

    def test_changed_feeds_are_rejected(self):
        archive = cases.suite.read_study(cases.study.ROOT / "docs/other.json.gz")
        archive["models"][0]["inputs"]["1"]["input_sha256"] = "0" * 64
        cases._published.cache_clear()
        with patch.object(cases.suite, "read_study", return_value=archive):
            with self.assertRaisesRegex(ValueError, "feeds or output signatures changed"):
                cases.catalog(["other"])


class ControlArchiveTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(cases, "ARCHIVE", root / "ort-cuda.json.gz"))
        self.enterContext(patch.object(cases.iteration_cache, "ROOT", root / "local"))
        self.enterContext(patch.object(cases.cuda, "identity", side_effect=AssertionError("unexpected device")))
        self.enterContext(patch.object(cases.quick, "prepare", side_effect=AssertionError("unexpected staging")))
        self.anchor = cases.suite.read_study(cases.iteration_cache.PUBLISHED)["models"][0]
        self.inputs = {k: v for k, v in cases.catalog(["other"]).items() if k[1] == "minilm" and k[2] != 8}
        self.enterContext(patch.object(cases, "catalog", return_value=self.inputs))
        self.folder = cases.iteration_cache.ROOT / "other/minilm/ort-cuda"
        self.saved = self.save_case(1)

    def save_case(self, batch):
        source, name = "other", "minilm"
        inputs = self.inputs[source, name, batch]["inputs"]
        method = cases.protocol(source, name, batch)
        pinned = self.anchor["ort_cuda"]
        key = cases.cuda.digest([cases._identity(self.anchor)["build"], pinned["ort_build"],
                                 cases.cuda.control_host(self.anchor)])
        token = cases.cuda.digest([key, source, method, inputs])
        check = dict(pinned["checks"][0], model=name, batch=batch, execution_batch=batch)
        saved = {k: pinned[k] for k in ("created_utc", "revision", "ort_build", "binary_sha256", "device")}
        saved.update(study=source, inputs=inputs, methodology=method, check=check,
                     key=cases.cuda.digest([token, name, batch, check["reference_sha256"]]),
                     trials=[dict(t, model=name, execution_batch=batch) for t in pinned["trials"] if t["batch"] == batch],
                     memory=dict(runs=40, warmup=10, counters=dict(peak_rss_bytes=100, peak_dedicated_vram_bytes=80,
                                                                  gpu_samples=3)))
        cases.iteration_cache.write(self.folder / f"{batch}.json.gz", saved)
        return saved

    def results(self, *batches, plan=False):
        return list(cases.controls({("other", "minilm"): (None, batches)}, self.anchor, None, plan=plan))

    def test_complete_and_partial_archives_replay_without_assets_or_runner(self):
        import iterate

        with self.assertRaisesRegex(ValueError, "Incomplete"):
            cases.archive()
        self.assertFalse(cases.ARCHIVE.exists())
        self.assertEqual(cases.archive(partial=True), 1)
        with patch.object(cases.iteration_cache, "ROOT", self.folder / "empty"):
            self.assertEqual([r[-1] for r in self.results(1, 4, plan=True)], [True, False])
            self.assertEqual(self.results(1)[0][2], dict(self.saved, warmup=10))
        second = self.save_case(4)
        self.assertEqual(cases.archive(), 2)
        self.assertEqual(cases.iteration_cache.read(cases.ARCHIVE)["cases"], [self.saved, second])
        args = ["minilm", "--study", "other", "--backend", "ort-cuda", "--batches", "1", "4"]
        with (patch.object(cases.iteration_cache, "ROOT", self.folder / "empty"),
              patch.object(cases.cuda, "RUNNER", None), patch("sys.stdout", new_callable=io.StringIO) as out):
            self.assertEqual(iterate.main([*args, "--plan"]), 0)
            self.assertIn("2 recorded | 0 pending", out.getvalue())
            self.assertFalse(cases.iteration_cache.ROOT.exists())
            self.assertEqual(iterate.main(args), 0)
            self.assertIn("2 reused timings", out.getvalue())
            self.assertEqual(cases.archive(), 2)

    def test_local_prefix_is_reusable_but_changed_trials_and_builds_are_rejected(self):
        cases.archive(partial=True)
        partial = dict(self.saved, trials=self.saved["trials"][:1])
        path = self.folder / "1.json.gz"
        cases.iteration_cache.write(path, partial)
        self.assertEqual(self.results(1)[0][2]["trials"], self.saved["trials"])
        self.assertEqual(cases.iteration_cache.read(path), partial)
        for target, change in [(self.anchor["host"], dict(cpu="other")),
                               (self.anchor["ort_cuda"], dict(libraries={}))]:
            with patch.dict(target, change), self.assertRaisesRegex(ValueError, "Incompatible"):
                self.results(1, plan=True)
        partial["trials"][0]["elapsed_ns"] += 1
        cases.iteration_cache.write(path, partial)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.results(1)

    def test_plan_rejects_incomplete_checks_and_diagnostic_trials(self):
        trial = self.saved["trials"][0]
        for change in (dict(mode="memory"), dict(profile="trace"), dict(trial=True)):
            partial = dict(self.saved, trials=[dict(trial, **change)])
            cases.iteration_cache.write(self.folder / "1.json.gz", partial)
            with self.assertRaisesRegex(ValueError, "CUDA trial"):
                self.results(1, plan=True)
        for change in (dict(outputs=[]), dict(outputs_valid=1)):
            invalid = dict(self.saved, check=dict(self.saved["check"], **change))
            cases.iteration_cache.write(self.folder / "1.json.gz", invalid)
            with self.assertRaisesRegex(ValueError, "CUDA output check"):
                self.results(1, plan=True)

    def test_plan_checks_the_recorded_memory_pass(self):
        changed = dict(self.saved, memory=dict(self.saved["memory"], runs=1))
        cases.iteration_cache.write(self.folder / "1.json.gz", changed)
        with self.assertRaisesRegex(ValueError, "memory"):
            self.results(1, plan=True)

    def test_cloud_check_keeps_valid_differences(self):
        logits = dict(name="logits", shape=[33], outside_tolerance=0,
                      changed_labels=1, max_abs=1e-6, mean_abs=1e-7)
        check = dict(outputs=[logits], outputs_valid=False)
        cases._validate_outputs("hub", "species", check)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            cases._validate_outputs("hub", "species", dict(check, outputs_valid=True))
        with self.assertRaisesRegex(ValueError, "shapes"):
            cases._validate_outputs("hub", "species", dict(check, outputs=[dict(logits, shape=[1])]))

    def test_broken_archive_does_not_schedule_replacement_measurements(self):
        cases.archive(partial=True)
        data = cases.iteration_cache.read(cases.ARCHIVE)
        for rows in ([self.saved, self.saved], [dict(self.saved, trials=[])]):
            cases.iteration_cache.write(cases.ARCHIVE, dict(data, cases=rows))
            with self.assertRaisesRegex(ValueError, "Duplicate or incomplete"):
                self.results(1)


if __name__ == "__main__":
    unittest.main()
