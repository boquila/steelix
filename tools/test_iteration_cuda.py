"""Use synthetic records and real archive validation, without a model or CUDA device."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cuda_report
import iterate
import iteration_cuda as matched
from iteration_cuda import cache, cases, cuda, quick, study, suite


KEY = "hub", "example", 1
ARGS = ["--backend", "cuda", "--matched", "--study", "hub", "example"]
ACTIVITY = dict(status="unmonitored", attempts=[])


class MatchedTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        for module, name, suffix in [
            (study, "DATA", "."), (cache, "ROOT", "iterations"), (cache, "PUBLISHED", "suite.json"),
            (quick, "CACHE", "answers"), (matched, "LOCAL", "local"),
            (matched, "ARCHIVE", "steelix.json.gz"), (cases, "ARCHIVE", "ort.json.gz"),
        ]:
            self.enterContext(patch.object(module, name, root / suffix))
        self.out = self.enterContext(patch("sys.stdout", new_callable=io.StringIO))
        self.enterContext(patch.dict(quick.SOURCES, hub=(["example"], (1,))))
        self.enterContext(patch.object(iterate, "host_settings", side_effect=AssertionError("unexpected device probe")))
        self.path = matched.LOCAL / "hub/example/1.json.gz"
        self.reference = quick.reference_dir("hub", "example") / "1/example.ort-cpu.npz"
        self.reference.parent.mkdir(parents=True)
        self.reference.write_bytes(b"fixture")
        host = dict.fromkeys(cache.HOST_FIELDS)
        host.update(platform="Linux", ort_gpu="GPU", display_drivers=[["GPU", "test"]], reference="v1")
        origin = dict(revision="a" * 40, created_utc="2025-01-01T00:00:00Z")
        build = dict(binary_sha256="b" * 64, device="GPU", ort_build="test, build type=Release", **origin)
        libs = {f"libonnxruntime_providers_{name}.so": "c" * 64 for name in ("shared", "cuda")}
        pinned = dict(build, libraries=libs, precision=cuda.PROFILE, provider_options={})
        self.anchor = dict(host=host, reference="v1", ort_build=build["ort_build"], ort_cuda=pinned)
        cache.PUBLISHED.write_text(json.dumps(dict(models=[self.anchor])), encoding="utf8")
        identity = cases._identity(self.anchor)
        inputs = dict(sha256="d" * 64, input_sha256="e" * 64)
        method = dict(execution_batch=1, runs=5, repeats=3, warmup=2)
        self.enterContext(patch.object(cases, "_published", return_value={KEY: dict(method, inputs=inputs)}))
        token = cuda.digest([identity["build"], build["ort_build"], cuda.control_host(self.anchor)])
        token = cuda.digest([token, "hub", method, inputs])
        ref = study.digest(self.reference)
        outputs = [dict(name="out", shape=[1], outside=0, max_abs=0.)]
        check = dict(model="example", batch=1, execution_batch=1, outputs=outputs, outputs_valid=True,
                     reference_sha256=ref, provider_nodes={cuda.PROVIDER: 1}, cpu_ops={}, transfer_nodes={})
        trials = [dict(self.sample(5), runtime="ort", model="example", batch=1, trial=i, mode="timing",
                       backend="cuda", device="CUDA device 0", activity=ACTIVITY) for i in (1, 2, 3)]
        control = dict(build, study="hub", inputs=inputs, methodology=method, check=check, trials=trials,
                       key=cuda.digest([token, "example", 1, ref]))
        cache.write(cases.ARCHIVE, dict(identity, cases=[control]))

        files = ("steelix-timing", "steelix-allocations", "steelix-heap", "msvc-asan")
        self.hashes = {name: str(i) * 64 for i, name in enumerate(files)}
        runners = SimpleNamespace(files={k: k for k in files}, hashes=self.hashes, stamps=dict.fromkeys(files, 1),
                                  host=dict(host, environment={}, steelix_gpu="GPU"), revision="f" * 40,
                                  precision=cuda_report.PRECISION)
        self.runners = self.enterContext(patch.object(matched, "runners", return_value=runners))
        self.enterContext(patch.object(cuda, "runner_stamp", return_value=1))
        self.stage = self.enterContext(patch.object(quick, "stage", return_value=({1: inputs}, None)))
        self.enterContext(patch.object(quick, "cached_references", return_value={1: None}))
        self.enterContext(patch.object(quick, "check", return_value=(True, outputs)))
        self.launch = self.enterContext(patch.object(suite, "launch", side_effect=self.infer))
        self.guard = self.enterContext(patch.object(iterate.benchmark_load, "run",
                                                    side_effect=lambda run, **kw: (run(), ACTIVITY)))

    @staticmethod
    def sample(runs):
        return dict(device="GPU (CUDA)", execution_batch=1, load_ns=6, load_first_ns=8,
                    latency_ns=[2] * runs, elapsed_ns=2 * runs, memory=None, allocation_counters=None)

    def infer(self, name, runner, batch, backend, mode, runs, **options):
        self.assertIn(runner, self.hashes)
        info = self.sample(runs)
        if mode == "memory":
            info["memory"] = dict(peak_rss_bytes=50, peak_dedicated_vram_bytes=25, gpu_samples=3)
        if mode == "allocations":
            counts = dict(allocations=1, reallocations=0, deallocations=1, bytes_allocated=8)
            if options["asan"]:
                counts["heap"] = dict(collector=suite.heap_counts.COLLECTOR, controls=suite.heap_counts.CONTROLS,
                                      runtime_sha256=self.hashes["msvc-asan"], runs=runs, requests=1,
                                      frees=1, bytes=8, rust_requests=1, rust_frees=1)
            info["allocation_counters"] = counts
        return info, None

    def test_plan_and_missing_control_do_not_start_work(self):
        self.assertEqual(iterate.main([*ARGS, "--plan"]), 0)
        self.assertIn("1 pending", self.out.getvalue())
        with patch.object(cases, "ARCHIVE", study.DATA / "absent"):
            with self.assertRaisesRegex(ValueError, "(?i)missing.*control"):
                iterate.main(ARGS)
        self.runners.assert_not_called()
        self.stage.assert_not_called()
        self.launch.assert_not_called()
        self.assertFalse(matched.LOCAL.exists())

    def test_only_recognized_unsupported_errors_are_cached_and_reused(self):
        self.launch.side_effect = RuntimeError("unsupported operator in context: Error: CUDA out of memory")
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            iterate.main(ARGS)
        self.assertFalse(self.path.exists())

        reason = "unsupported CUDA operation Example"
        self.launch.side_effect = RuntimeError(f"runner: Error: {reason}")
        self.assertEqual(iterate.main(ARGS), 1)
        saved = cache.read(self.path)
        self.assertEqual(saved["unsupported"], reason)
        self.launch.reset_mock()
        self.assertEqual(iterate.main(ARGS), 1)
        for error, trials in [(True, []), ("CUDA out of memory", []), (reason, None), (reason, {})]:
            with self.subTest(error=error, trials=trials):
                cache.write(self.path, dict(saved, unsupported=error, trials=trials))
                with self.assertRaisesRegex(ValueError, "unsupported record"):
                    iterate.main(ARGS)
        self.launch.assert_not_called()

    def test_resume_only_missing_timings_then_reuse(self):
        activity = iter([ACTIVITY, dict(status="possible_conflict"), ACTIVITY, ACTIVITY])
        self.guard.side_effect = lambda run, **kw: (run(), next(activity))
        with self.assertRaisesRegex(ValueError, "busy"):
            iterate.main(ARGS)
        before = cache.read(self.path)
        self.assertEqual(before["precision"], cuda_report.PRECISION)
        self.assertEqual(len(before["trials"]), 1)
        self.assertIn("heap", before["allocations"]["counters"])
        self.launch.reset_mock()
        self.assertEqual(iterate.main(ARGS), 0)
        after = cache.read(self.path)
        self.assertEqual(before["trials"], after["trials"][:1])
        self.assertEqual([(c.args[4], c.args[5]) for c in self.launch.call_args_list], [("timing", 5)] * 2)
        self.assertEqual(iterate.main(ARGS), 0)
        self.assertEqual(self.launch.call_count, 2)

    def test_external_build_stays_unlabelled_on_replay(self):
        self.runners.return_value.precision = None
        self.assertEqual(iterate.main(ARGS), 0)
        data = cache.read(self.path)
        self.assertNotIn("precision", data)
        self.launch.reset_mock()
        self.assertEqual(iterate.main(ARGS), 0)
        self.assertEqual(cache.read(self.path), data)
        cache.write(self.path, dict(data, precision="FP16"))
        with self.assertRaisesRegex(ValueError, "precision"):
            iterate.main(ARGS)
        self.launch.assert_not_called()

    def test_changed_reference_blocks_measurement_before_staging(self):
        self.reference.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "reference"):
            iterate.main(ARGS)
        self.stage.assert_not_called()
        self.launch.assert_not_called()

    def test_publication_requires_a_complete_calibrated_heap_pass(self):
        self.assertEqual(iterate.main(ARGS), 0)
        row = cache.read(self.path)
        counts = row["allocations"]["counters"]
        counts["heap"]["controls"]["empty"][0] = 1
        for error in ("heap calibration", "Incomplete"):
            cache.write(self.path, row)
            with self.assertRaisesRegex(ValueError, error):
                iterate.main(["--matched", "--publish"])
            self.assertFalse(matched.ARCHIVE.exists())
            counts.pop("heap", None)
            row.pop("heap_origin", None)

    def test_archive_only_reads_both_publications_and_checks_control_link(self):
        self.assertEqual(iterate.main(ARGS), 0)
        self.assertEqual(iterate.main(["--matched", "--publish"]), 0)
        selection = {KEY[:2]: (None, [1])}
        self.runners.reset_mock()
        self.launch.reset_mock()
        self.stage.reset_mock()
        with patch.object(cache, "read", wraps=cache.read) as read:
            rows, hashes = matched.resolve(selection, self.anchor, folder=None)
        self.assertCountEqual([c.args[0] for c in read.call_args_list], [matched.ARCHIVE, cases.ARCHIVE])
        self.assertEqual(hashes, self.hashes)
        self.assertEqual(rows[KEY][1], cache.read(self.path))
        data = cache.read(matched.ARCHIVE)
        data["cases"][0]["ort_sha256"] = "0" * 64
        cache.write(matched.ARCHIVE, data)
        with self.assertRaisesRegex(ValueError, "control"):
            matched.resolve(selection, self.anchor, folder=None)
        self.runners.assert_not_called()
        self.stage.assert_not_called()
        self.launch.assert_not_called()
