"""Exercise the iteration CLI with real cache files and simulated runners."""
import csv
import io
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import iterate


MODEL = "dinov3-vits16"


class IterateTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.exe = root / "steelix-bench"
        self.exe.write_bytes(b"first build")
        self.enterContext(patch.object(iterate.suite, "RAW", root / "measurements.json"))
        self.enterContext(patch.object(iterate.supplement, "DEFAULT", root / "with-ort-cuda.json"))
        self.enterContext(patch.object(iterate.supplement, "RUNNER", root / "ort-bench"))
        self.enterContext(patch("iteration_cases.ARCHIVE", root / "ort-cuda.json.gz"))
        self.enterContext(patch.object(iterate.cache, "ROOT", root / "results"))
        self.enterContext(patch.object(iterate.quick, "CACHE", root / "references"))
        self.enterContext(patch.object(iterate.suite, "command", return_value="a" * 40))
        self.enterContext(patch.object(iterate, "host_settings", return_value={"cpu": "test"}))
        self.enterContext(patch("sys.stdout", new_callable=io.StringIO))
        self.build = self.enterContext(patch.object(iterate, "build", return_value={"timing": self.exe}))
        self.prepare = self.enterContext(patch.object(iterate.quick, "prepare", side_effect=self.stage))
        self.check = self.enterContext(patch.object(iterate.quick, "check"))
        self.check.return_value = True, [{"outside_tolerance": 0}]
        self.launch = self.enterContext(patch.object(iterate.suite, "launch", side_effect=self.infer))
        self.activity = self.enterContext(patch.object(iterate.benchmark_load, "run", side_effect=self.guard))

    @staticmethod
    def stage(source, name, batches, folder, assets, *, references):
        for batch in batches:
            path = references / str(batch) / f"{name}.ort-cpu.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"CPU reference")
        return {b: dict(name=name, batch=b) for b in batches}, dict.fromkeys(batches)

    @staticmethod
    def infer(name, binary, batch, backend, mode, runs, **options):
        device = {"cuda": "GPU (CUDA)", "wgpu": "GPU (Vulkan)", "cpu": "CPU"}[backend]
        memory = dict(peak_rss_bytes=2**20, peak_dedicated_vram_bytes=2**21, gpu_samples=3)
        return dict(device=device, execution_batch=batch, load_ns=20, load_first_ns=30,
                    latency_ns=[1_000_000] * runs, elapsed_ns=runs * 1_000_000,
                    memory=memory if mode == "memory" else None, allocation_counters=None), None

    @staticmethod
    def guard(run, **options):
        return run(), dict(status="unmonitored", attempts=[])

    def latest(self):
        with (iterate.cache.ROOT / "latest.csv").open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_build_once_for_all_models_then_reuse_all_passes(self):
        args = [MODEL, "perch-v2", "--batches", "1", "4", "--backend", "cuda"]
        self.assertEqual(iterate.main(args), 0)
        self.build.assert_called_once_with("cuda", False)
        self.assertEqual(self.check.call_count, 4)
        self.assertEqual([(c.args[0], c.args[2], c.args[4], c.kwargs["save"]) for c in self.launch.call_args_list],
                         [(name, batch, mode, mode == "memory") for name in args[:2] for batch in (1, 4)
                          for mode in ("memory", "timing", "timing", "timing")])
        self.launch.reset_mock()
        self.assertEqual(iterate.main(args), 0)
        self.assertEqual(self.build.call_count, 2)
        self.launch.assert_not_called()
        self.assertEqual(self.check.call_count, 4)
        rows = self.latest()
        self.assertEqual([float(r["samples_per_second"]) for r in rows], [1000, 4000, 1000, 4000])
        self.assertTrue(all(r["reused"] == "memory,timing" and float(r["vram"]) == 2 for r in rows))
        self.assertTrue(all(not call.args[3].exists() for call in self.prepare.call_args_list))

    def test_invalid_selection_stops_before_build(self):
        for args in ([MODEL, "unknown-model"], [MODEL, "--study", "suite", "--batches", "2"],
                     [MODEL, "--backend", "ort-cuda", "--runs", "2"]):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                iterate.main(args)
        self.build.assert_not_called()
        self.prepare.assert_not_called()

    def test_quick_rejects_incompatible_flags_before_build(self):
        for extra in (["--backend", "ort-cuda"], ["--allocations"], ["--runs", "7"], ["--repeats", "2"]):
            with self.subTest(extra=extra), patch("sys.stderr"), self.assertRaises(SystemExit):
                iterate.main([MODEL, "--quick", *extra])
        self.build.assert_not_called()
        self.prepare.assert_not_called()

    def test_quick_uses_one_checked_timing_per_batch(self):
        args = [MODEL, "--quick", "--runner", str(self.exe), "--backend", "wgpu", "--batches", "1", "4"]
        self.assertEqual(iterate.main(args), 0)
        self.build.assert_not_called()
        self.assertEqual([c.args[1:] for c in self.launch.call_args_list],
                         [(self.exe.resolve(), b, "wgpu", "timing", 10) for b in (1, 4)])
        self.assertTrue(all(c.kwargs["save"] and c.kwargs["warmup"] == 1 for c in self.launch.call_args_list))
        self.assertEqual(self.activity.call_count, 2)
        self.assertTrue(all(c.kwargs["quick"] and c.kwargs["gpu"] for c in self.activity.call_args_list))
        self.assertEqual([c.args[2] for c in self.check.call_args_list], [1, 4])
        rows = self.latest()
        self.assertEqual([float(r["samples_per_second"]) for r in rows], [1000, 4000])
        for row in rows:
            self.assertEqual((row["warmup"], row["runs"], row["repeats"]), ("1", "10", "1"))
            self.assertTrue(all(row[k] == "" for k in ("ram", "vram", "p95_ms", "p99_ms")))

    def test_full_results_take_precedence_over_quick(self):
        self.assertEqual(iterate.main([MODEL, "--quick"]), 0)
        self.launch.reset_mock()
        self.assertEqual(iterate.main([MODEL]), 0)
        self.assertEqual([c.args[4] for c in self.launch.call_args_list], ["memory", "timing", "timing", "timing"])
        self.launch.reset_mock()
        self.assertEqual(iterate.main([MODEL, "--quick"]), 0)
        self.launch.assert_not_called()
        row, = self.latest()
        self.assertEqual(row["reused"], "memory,timing")
        self.assertEqual((row["warmup"], row["runs"], row["repeats"]), ("10", "100", "3"))
        self.assertEqual([float(row[k]) for k in ("ram", "vram", "p95_ms", "p99_ms")], [1, 2, 1, 1])

    def test_quick_retries_unchecked_outputs_and_replays_checked_differences(self):
        args = [MODEL, "--quick"]
        self.check.side_effect = [RuntimeError("interrupted"), (False, [{"outside_tolerance": 1}])]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            iterate.main(args)
        self.assertFalse(any(iterate.cache.ROOT.rglob("*.json.gz")))
        self.assertEqual(iterate.main(args), 1)
        self.assertEqual(iterate.main(args), 1)
        self.assertEqual(self.launch.call_count, 2)
        row, = self.latest()
        self.assertEqual((row["reused"], row["outputs_passed"], row["outside_tolerance"]), ("timing", "False", "1"))

    def test_quick_discards_contested_timing(self):
        args = [MODEL, "--quick"]
        self.activity.side_effect = lambda run, **kw: (run(), dict(status="possible_conflict", attempts=[]))
        with self.assertRaisesRegex(ValueError, "busy"):
            iterate.main(args)
        self.check.assert_not_called()
        self.activity.side_effect = self.guard
        self.assertEqual(iterate.main(args), 0)
        self.assertEqual(self.launch.call_count, 2)
        self.assertEqual(self.latest()[0]["reused"], "")

    def test_new_binary_or_backend_requires_fresh_measurements(self):
        args = [MODEL, "--repeats", "1"]
        self.assertEqual(iterate.main(args + ["--backend", "cuda"]), 0)
        self.exe.write_bytes(b"second build")
        self.assertEqual(iterate.main(args + ["--backend", "cuda"]), 0)
        self.assertEqual(iterate.main(args + ["--backend", "wgpu"]), 0)
        self.assertEqual([c.args[3] for c in self.launch.call_args_list], ["cuda"] * 4 + ["wgpu"] * 2)

    def test_external_runner_skips_build_and_uses_requested_protocol(self):
        args = [MODEL, "--runner", str(self.exe), "--batches", "4", "--runs", "7", "--repeats", "1"]
        self.assertEqual(iterate.main(args), 0)
        self.assertEqual([c.args[1:] for c in self.launch.call_args_list], [
            (self.exe.resolve(), 4, "cuda", "memory", 40),
            (self.exe.resolve(), 4, "cuda", "timing", 7),
        ])
        row, = self.latest()
        self.assertEqual(row["revision"], "external")
        self.assertEqual(self.exe.read_bytes(), b"first build")
        self.assertEqual(row["binary_sha256"], iterate.study.digest(self.exe))
        for extra in (["--allocations"], ["--backend", "ort-cuda"]):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                iterate.main([MODEL, "--runner", str(self.exe), *extra])
        self.build.assert_not_called()

    def test_only_new_passing_timings_advance_the_comparison(self):
        def result(tag, rate, *, passed=True, reused=""):
            row = dict(revision=tag * 40, binary_sha256=tag * 64, outputs_passed=passed, reused=reused,
                       created_utc=f"2026-01-0{ord(tag)-96}T00:00:00+00:00",
                       device="GPU (CUDA)", execution_batch=1, samples_per_second=rate,
                       median_ms=1000 / rate, p95_ms=12, p99_ms=14, ram=1, vram=2)
            iterate.compare(row, dict(binary=row["binary_sha256"], model=MODEL, backend="cuda"), {})
            return row

        first = result("a", 100)
        result("b", 200, passed=False)
        fresh = result("c", 125)
        self.assertEqual(fresh["previous_binary_sha256"], first["binary_sha256"])
        self.assertEqual(fresh["change_samples_per_second_pct"], 25)
        self.assertAlmostEqual(fresh["change_median_ms_pct"], -20)
        replay = result("c", 125, reused="memory,timing")
        self.assertEqual(replay["previous_revision"], first["revision"])
        result("a", 100, reused="memory,timing")
        recovered = result("d", 150, reused="timing")
        self.assertEqual(recovered["previous_binary_sha256"], fresh["binary_sha256"])
        self.assertEqual(result("e", 135)["previous_binary_sha256"], recovered["binary_sha256"])

    def test_ort_cuda_plan_never_needs_a_runner_or_writes_data(self):
        with patch("sys.stdout", new_callable=io.StringIO) as out, patch.object(iterate.supplement, "identity") as gpu:
            iterate.main(["--backend", "ort-cuda", "--all", "--plan"])
            self.assertIn("179 cases | 5 recorded | 174 pending", out.getvalue())
        self.assertFalse(iterate.cache.ROOT.exists())
        for mock in (self.build, gpu, self.prepare, self.launch, self.activity):
            mock.assert_not_called()

    def mock_ort_cuda(self, platform):
        import iteration_cases

        self.enterContext(patch.object(iterate.supplement, "os")).name = platform
        inputs = iteration_cases.catalog(["hub", "ultralytics", "other"])
        runner = iterate.supplement.RUNNER
        runner.write_bytes(b"test")
        series = json.loads(iterate.cache.PUBLISHED.read_bytes())["models"][0]["ort_cuda"]
        build = {k: v for k, v in series.items() if k not in ("created_utc", "checks", "trials", "ort_build")}
        gpu = self.enterContext(patch.object(iterate.supplement, "identity", return_value=build))

        def prepare(source, name, batches, *args, **kw):
            _, answers = self.stage(source, name, batches, *args, **kw)
            return {b: inputs[source, name, b]["inputs"] for b in batches}, answers

        def launch(*args, **kw):
            result, _ = self.infer(*args, **kw)
            del result["execution_batch"]  # Only Steelix reports this on stderr.
            if kw["profile"]:
                trace = kw["cache"] / "profile"
                trace.write_text('[{"cat":"Node","name":"x_kernel_time","args":'
                                 '{"provider":"CUDAExecutionProvider","op_name":"Add"}}]')
                result["profile"] = str(trace)
            return dict(result, device="CUDA device 0"), series["ort_build"]

        self.prepare.side_effect = prepare
        self.launch.side_effect = launch
        return runner, gpu

    def test_ort_cuda_resumes_the_remaining_trials_and_skips_completed_models(self):
        runner, gpu = self.mock_ort_cuda("posix")
        args = ["OWL", "yolo26n", "minilm", iterate.study.GEMMA, "--backend", "ort-cuda", "--batches", "4"]
        statuses = iter(["unmonitored", "possible_conflict"])
        self.activity.side_effect = lambda run, **kw: (run(), dict(status=next(statuses), attempts=[]))
        with self.assertRaisesRegex(ValueError, "Competing workload"):
            iterate.main(args)
        self.activity.side_effect = self.guard
        self.launch.reset_mock()
        self.assertEqual(iterate.main(args), 0)
        self.assertEqual([c.args[5] for c in self.launch.call_args_list], [5]*4 + [1] + [20]*5 + [1] + [100]*3)
        self.assertEqual([c.kwargs["sequential"] for c in self.launch.call_args_list], [True]*4 + [False]*10)
        self.assertEqual(self.check.call_count, 3)
        self.assertEqual([r["execution_batch"] for r in self.latest()], ["4", "1", "4", "4"])
        self.assertTrue(all(not r["ram"] and not r["vram"] for r in self.latest()))
        iterate.supplement.os.name = "nt"  # Never backfill archived controls.
        runner.unlink()
        for mock in (gpu, self.prepare, self.launch, self.activity):
            mock.reset_mock()
        self.assertEqual(iterate.main(args), 0)
        self.assertTrue(all(r["reused"] == "timing" for r in self.latest()))
        for mock in (self.build, gpu, self.prepare, self.launch, self.activity):
            mock.assert_not_called()

    def test_new_windows_controls_checkpoint_memory_before_timing(self):
        runner, gpu = self.mock_ort_cuda("nt")
        args = ["OWL", "yolo26n", "minilm", "--backend", "ort-cuda", "--batches", "4"]
        self.activity.side_effect = RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            iterate.main(args)
        path = iterate.cache.ROOT / "hub/OWL/ort-cuda/4.json.gz"
        saved = iterate.cache.read(path)
        self.assertEqual(saved["trials"], [])
        self.assertEqual(saved["memory"]["counters"]["gpu_samples"], 3)
        self.activity.side_effect = self.guard
        self.assertEqual(iterate.main(args), 0)
        memory = [c for c in self.launch.call_args_list if c.args[4] == "memory"]
        self.assertEqual([(c.args[0], c.args[5], c.kwargs["warmup"], c.kwargs["sequential"]) for c in memory],
                         [("OWL", 5, 2, True), ("yolo26n", 10, 3, False), ("minilm", 40, 10, False)])
        self.assertTrue(all(not c.kwargs["save"] and not c.kwargs["profile"] for c in memory))
        complete = iterate.cache.read(path)
        self.assertEqual(complete["memory"], saved["memory"])
        self.assertEqual(len(complete["trials"]), 5)
        self.assertTrue(all(t["memory"] is None for t in complete["trials"]))
        runner.unlink()
        self.launch.reset_mock()
        gpu.reset_mock()
        self.assertEqual(iterate.main(args), 0)
        self.assertEqual([(r["memory_runs"], r["memory_warmup"]) for r in self.latest()],
                         [("5", "2"), ("10", "3"), ("40", "10")])
        self.assertTrue(all((float(r["ram"]), float(r["vram"])) == (1, 2) for r in self.latest()))
        counters = saved["memory"]["counters"]
        missing = dict(counters, peak_dedicated_vram_bytes=None, gpu_samples=0)
        iterate.cache.write(path, dict(complete, memory=dict(saved["memory"], counters=missing)))
        self.assertEqual(iterate.main(args), 0)
        self.assertEqual(self.latest()[0]["vram"], "")
        for invalid in (dict(runs=99), dict(warmup=0), dict(counters=None),
                        dict(counters=dict(counters, gpu_samples=0)), dict(counters=dict(counters, rss_bytes=-1))):
            iterate.cache.write(path, dict(complete, memory=dict(saved["memory"], **invalid)))
            with self.assertRaisesRegex(ValueError, "memory"):
                iterate.main(args)
        self.launch.assert_not_called()
        gpu.assert_not_called()

    def test_ort_cuda_diagnostics_are_separate_and_only_for_new_cases(self):
        counts = iterate.suite.heap_counts
        runner, gpu = self.mock_ort_cuda("nt")
        args = ["OWL", "yolo26n", "minilm", "--backend", "ort-cuda", "--batches", "4",
                "--diagnostics", str(runner.parent)]
        plain, heap, dll = (runner.with_name(f) for f in ("ort-allocations.exe", "ort-heap.exe", "asan.dll"))
        for path in (plain, heap, dll):
            path.write_bytes(path.name.encode())
        runtime = self.enterContext(patch.object(counts, "runtime", return_value=dll))
        original = self.launch.side_effect
        interrupted = True

        def launch(name, binary, batch, backend, mode, runs, **kw):
            nonlocal interrupted
            info, version = original(name, binary, batch, backend, mode, runs, **kw)
            if mode != "allocations":
                return info, version
            self.assertFalse(kw["save"] or kw["profile"])
            self.assertEqual(kw["asan"], dll if binary == heap else None)
            self.assertEqual(kw["sequential"], name == "OWL")
            before = dict(NumAllocs="6", NumArenaExtensions="2", NumArenaShrinkages="0", NumReserves="0")
            after = dict(NumAllocs="19", NumArenaExtensions="1", NumArenaShrinkages="1", NumReserves="3")
            info["allocation_counters"] = dict(allocations=7, reallocations=0, deallocations=7, bytes_allocated=73,
                                               native_before=dict(cpu=before, cuda=before),
                                               native_after=dict(cpu=before, cuda=after))
            if binary == heap:
                if interrupted:
                    interrupted = False
                    heap.write_bytes(b"changed")
                info["allocation_counters"].update(allocations=9, heap=dict(
                    collector=counts.COLLECTOR, controls=counts.CONTROLS, runtime_sha256=iterate.study.digest(dll),
                    runs=runs, requests=12, frees=12, bytes=100, rust_requests=9, rust_frees=7))
            return info, version

        self.launch.side_effect = launch
        with self.assertRaisesRegex(ValueError, "changed CUDA allocation diagnostics"):
            iterate.main(args)
        path = iterate.cache.ROOT / "hub/OWL/ort-cuda/4.json.gz"
        partial = iterate.cache.read(path)
        self.assertNotIn("heap", partial["allocations"]["counters"])
        self.assertEqual(partial["trials"], [])
        with self.assertRaisesRegex(ValueError, "Changed CUDA diagnostic binaries"):
            iterate.main(args)
        heap.write_bytes(heap.name.encode())
        with patch.object(iterate.study, "digest", wraps=iterate.study.digest) as digest:
            self.assertEqual(iterate.main(args), 0)
            for exe in (plain, heap):
                self.assertEqual(sum(call.args[0] == exe for call in digest.call_args_list), 1)
        passes = [(c.args[1], c.args[5], c.kwargs["warmup"]) for c in self.launch.call_args_list
                  if c.args[4] == "allocations"]
        self.assertEqual(passes, [(plain, 5, 2), (heap, 5, 2), (heap, 5, 2), (plain, 10, 3), (heap, 10, 3),
                                  (plain, 100, 10), (heap, 100, 10)])
        self.assertEqual([r["allocation_runs"] for r in self.latest()], ["5", "10", "100"])
        for row in self.latest():
            self.assertEqual((row["rust_allocations"], row["asan_requests"], row["ort_cpu_requests"],
                              row["ort_cuda_requests"], row["ort_cuda_backing_allocations"]),
                             ("7", "12", "0", "13", "3"))
            self.assertEqual(row["allocation_binary_sha256"], iterate.study.digest(plain))
            self.assertEqual(row["heap_binary_sha256"], iterate.study.digest(heap))
        for binary in (runner, plain, heap, dll):
            binary.unlink()
        for mock in (self.launch, self.prepare, runtime, gpu):
            mock.reset_mock()
        self.assertEqual(iterate.main(args), 0)
        saved = iterate.cache.read(path)
        self.assertTrue(all(t["allocation_counters"] is None for t in saved["trials"]))
        counters = saved["allocations"]["counters"]
        counters["native_after"]["cuda"]["NumAllocs"] = "0"
        iterate.cache.write(path, saved)
        with self.assertRaisesRegex(ValueError, "arena deltas"):
            iterate.main(args)
        counters["native_before"]["cuda"] = counters["native_after"]["cuda"] = None
        iterate.cache.write(path, saved)
        self.assertEqual(iterate.main(args), 0)
        self.assertEqual(self.latest()[0]["ort_cuda_requests"], "")
        counters["heap"]["controls"]["empty"][0] = 1
        iterate.cache.write(path, saved)
        with self.assertRaisesRegex(ValueError, "heap calibration"):
            iterate.main(args)
        for mock in (self.launch, self.prepare, runtime, gpu):
            mock.assert_not_called()

    def test_ort_cuda_diagnostics_do_not_backfill_existing_controls(self):
        runner, gpu = self.mock_ort_cuda("nt")
        args = ["OWL", iterate.study.GEMMA, "--backend", "ort-cuda", "--batches", "4"]
        self.assertEqual(iterate.main(args), 0)
        runner.unlink()
        self.launch.reset_mock()
        gpu.reset_mock()
        with patch.object(iterate.suite.heap_counts, "runtime", side_effect=AssertionError):
            self.assertEqual(iterate.main([*args, "--diagnostics", str(runner.parent)]), 0)
        self.assertTrue(all("allocation_runs" not in row for row in self.latest()))
        gpu.assert_not_called()
        self.launch.assert_not_called()

    def test_ort_cuda_reuses_gemma_without_local_binaries_or_hardware(self):
        name = iterate.study.GEMMA
        models = json.loads(iterate.cache.PUBLISHED.read_bytes())["models"]
        series, = [m["ort_cuda"] for m in models if m["model"] == name]
        self.enterContext(patch.object(iterate.supplement, "RUNNER", None))
        for target in ("iterate.supplement.measure", "iterate.supplement.identity",
                       "iterate.supplement.device_zero", "iterate.study.digest", "iterate.subprocess.run"):
            self.enterContext(patch(target, side_effect=AssertionError(f"Unexpected {target}")))
        args = [name, "--backend", "ort-cuda"]
        self.assertEqual(iterate.main(args), 0)
        self.assertEqual([r["batch"] for r in self.latest()], ["1"])
        self.assertEqual(iterate.main([*args, "--batches", "1", "4", "8"]), 0)
        for check, row in zip(series["checks"], self.latest(), strict=True):
            batch = check["batch"]
            rates = [batch * len(t["latency_ns"]) * 1e9 / t["elapsed_ns"]
                     for t in series["trials"] if t["batch"] == batch]
            self.assertEqual((row["model"], int(row["batch"]), row["reused"]), (name, batch, "timing"))
            self.assertEqual(float(row["samples_per_second"]), median(rates))
            self.assertEqual(row["outputs_passed"], str(check["outputs_valid"]))
            self.assertEqual(row["binary_sha256"], series["binary_sha256"])
        for mock in (self.build, self.prepare, self.launch, self.activity, iterate.host_settings):
            mock.assert_not_called()

    def test_ort_cuda_checks_explicit_runner_before_reusing_results(self):
        runner = self.exe.with_name("ort-bench")
        args = [iterate.study.GEMMA, "--backend", "ort-cuda", "--runner", str(runner)]
        expected = json.loads(iterate.cache.PUBLISHED.read_bytes())["models"][0]["ort_cuda"]["binary_sha256"]
        with patch.object(iterate.supplement, "measure") as measure, patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                iterate.main(args)
            runner.write_bytes(b"unexpected build")
            with self.assertRaises(SystemExit):
                iterate.main(args)
            with patch.object(iterate.study, "digest", return_value=expected):
                self.assertEqual(iterate.main(args), 0)
            measure.assert_not_called()
        self.assertEqual(runner.read_bytes(), b"unexpected build")
        self.assertEqual(self.latest()[0]["reused"], "timing")

    def test_ort_cuda_uses_local_studies_without_a_runner(self):
        complete = json.loads(iterate.cache.PUBLISHED.read_bytes())
        partial = iterate.supplement.without_cuda(complete)
        name = complete["models"][0]["model"]
        source = self.exe.parent / "published.json"
        args = [name, "--backend", "ort-cuda", "--batches", "1", "8"]
        with (patch.object(iterate.cache, "PUBLISHED", source),
              patch.object(iterate.supplement, "RUNNER", None),
              patch.object(iterate.supplement, "measure", side_effect=AssertionError("unexpected timing"))):
            for path in iterate.supplement.local_studies():
                with self.subTest(path=path.name):
                    iterate.supplement.save(complete, path)
                    for base in (partial, dict(partial, models=partial["models"][1:])):
                        iterate.supplement.save(base, source)
                        self.assertEqual(iterate.main(args), 0)
                        self.assertEqual([(r["batch"], r["reused"]) for r in self.latest()],
                                         [("1", "timing"), ("8", "timing")])
                    path.unlink()
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                iterate.main(args)
        self.launch.assert_not_called()
        self.prepare.assert_not_called()

    def test_ort_cuda_requests_measurement_only_for_missing_controls(self):
        data = json.loads(iterate.cache.PUBLISHED.read_bytes())
        name = iterate.study.GEMMA
        series, = [m["ort_cuda"] for m in data["models"] if m["model"] == name]
        for field in ("checks", "trials"):
            series[field] = [r for r in series[field] if r["batch"] != 8]
        runner = self.exe.with_name("ort-bench")
        runner.write_bytes(b"existing ORT build")
        complete = json.loads(iterate.cache.PUBLISHED.read_bytes())
        with (patch.object(iterate.cache, "PUBLISHED") as source,
              patch.object(iterate.supplement, "RUNNER", runner),
              patch.object(iterate.supplement, "measure", autospec=True, return_value=complete) as measure):
            source.read_bytes.return_value = json.dumps(data).encode()
            args = [name, "--backend", "ort-cuda", "--batches", "4"]
            self.assertEqual(iterate.main(args), 0)
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                iterate.main([*args, "8"])
            measure.assert_not_called()
            with patch.object(iterate.study, "digest", return_value=series["binary_sha256"]):
                self.assertEqual(iterate.main([*args, "8"]), 0)
        measure.assert_called_once()
        self.assertEqual(measure.call_args.args[1], runner.resolve())
        self.assertEqual(list(measure.call_args.args[3]), [name])
        self.assertEqual(measure.call_args.args[4], (4, 8))
        self.assertEqual([(r["batch"], r["reused"]) for r in self.latest()], [("4", "timing"), ("8", "")])
        self.build.assert_not_called()
        self.launch.assert_not_called()

    def test_cached_output_difference_still_fails(self):
        self.check.return_value = False, [{"outside_tolerance": 1}]
        self.assertEqual(iterate.main([MODEL]), 1)
        self.launch.reset_mock()
        self.assertEqual(iterate.main([MODEL]), 1)
        self.launch.assert_not_called()
        self.assertEqual(self.latest()[0]["outputs_passed"], "False")

    def test_resume_keeps_the_first_timing_when_the_second_is_contested(self):
        args = [MODEL, "--repeats", "3"]
        states = iter(["unmonitored", "unmonitored", "possible_conflict", "unmonitored", "unmonitored"])
        self.activity.side_effect = lambda run, **kw: (run(), dict(status=next(states), attempts=[]))
        with self.assertRaisesRegex(ValueError, "busy"):
            iterate.main(args)
        self.launch.reset_mock()
        self.assertEqual(iterate.main(args), 0)
        self.assertEqual([c.args[4] for c in self.launch.call_args_list], ["timing", "timing"])
        self.assertFalse(any(iterate.cache.ROOT.rglob("*.partial.json.gz")))

    def test_conflict_discards_timing_and_keeps_completed_memory_pass(self):
        args = [MODEL, "--repeats", "1"]
        states = iter(["unmonitored", "possible_conflict", "unmonitored"])
        self.activity.side_effect = lambda run, **kw: (run(), dict(status=next(states), attempts=[]))
        with self.assertRaisesRegex(ValueError, "busy"):
            iterate.main(args)
        self.assertEqual(iterate.main(args), 0)
        self.assertEqual([c.args[4] for c in self.launch.call_args_list], ["memory", "timing", "timing"])
        self.assertEqual(self.latest()[0]["reused"], "memory")
