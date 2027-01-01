"""Verify benchmark reuse without running a model or querying the host."""
import gzip
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import benchmark_ort_cuda as supplement
import benchmark_performance as suite
import iterate
import iteration_cache as cache


@patch.dict(os.environ, clear=True)
class PublishedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        models = json.loads(cache.PUBLISHED.read_bytes())["models"]
        cls.model = model = models[0]
        cls.query = dict(models=models, name=model["model"], backend="cuda", batch=1,
                         host=model["host"], case=model["inputs"]["1"], mode="timing",
                         binary_sha256=model["cuda"]["binaries"]["steelix-timing"])

    def test_exact_pass_uses_original_measurements(self):
        series = self.model["cuda"]
        for mode, build, count in (("timing", "timing", 3), ("memory", "timing", 1),
                                   ("allocations", "allocations", 1)):
            query = dict(self.query, mode=mode, binary_sha256=series["binaries"]["steelix-" + build])
            revision, check, rows = cache.lookup(**query)
            self.assertEqual(revision, self.model["revision"])
            self.assertEqual(check, next(c for c in series["checks"] if c["batch"] == 1))
            self.assertEqual(len(rows), count)
            self.assertEqual(rows, [r for r in series["trials"] if r["batch"] == 1 and r["mode"] == mode])

    def test_changed_measurements_are_not_reused(self):
        for change in (
            dict(host=dict(self.query["host"], display_drivers=[["different", "1.0"]])),
            dict(binary_sha256="0" * 64),
            dict(case=dict(self.query["case"], input_sha256="0" * 64)),
        ):
            with self.subTest(field=next(iter(change))):
                self.assertIsNone(cache.lookup(**(self.query | change)))
        with patch.dict(self.model["methodology"], warmup=1):
            self.assertIsNone(cache.lookup(**self.query))
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1"):
            self.assertIsNone(cache.lookup(**self.query))

    def mock_host(self, **changes):
        host = self.model["host"] | changes
        self.enterContext(patch.object(iterate.study, "host_identity", side_effect=lambda _: host.copy()))
        self.enterContext(patch.object(iterate.supplement, "device_zero", return_value=host["ort_gpu"]))
        return self.enterContext(patch.object(subprocess, "check_output", side_effect=AssertionError))

    def test_adapter_overrides_invalidate_local_and_published_gpu_keys(self):
        probe = self.mock_host()
        for backend, names in (("cuda", ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")),
                               ("wgpu", ("DRI_PRIME", "VK_DRIVER_FILES", "VK_ICD_FILENAMES", "WGPU_ADAPTER_NAME"))):
            series = self.model["cuda"] if backend == "cuda" else self.model
            query = dict(self.query, backend=backend, binary_sha256=series["binaries"]["steelix-timing"])
            host = iterate.host_settings(backend)
            expected = dict(self.model["host"], environment={})
            expected.pop("libraries")
            if backend == "cuda":
                expected.pop("wgpu_backend")
                expected["steelix_gpu"] = expected["ort_gpu"]
            self.assertEqual(host, expected)
            self.assertIsNotNone(cache.lookup(**dict(query, host=host)))
            for name in names:
                with self.subTest(name=name), patch.dict(os.environ, {name: "1"}):
                    changed = iterate.host_settings(backend)
                    self.assertNotEqual(cache.key(host), cache.key(changed))
                    self.assertIsNone(cache.lookup(**query))
                self.assertIsNone(cache.lookup(**dict(query, host=changed)))
        probe.assert_not_called()

    def test_driver_fingerprint_or_isolated_run_when_os_lacks_driver_info(self):
        probe = self.mock_host(platform="Linux", display_drivers=[])
        iterate.host_settings("cpu")
        probe.assert_not_called()
        for backend, command, identity in (("cuda", "nvidia-smi", b"GPU-private, "),
                                           ("wgpu", "vulkaninfo", b"driverVersion = ")):
            probe.side_effect = [identity + b"1", identity + b"1", identity + b"2",
                                 FileNotFoundError(), subprocess.TimeoutExpired(command, 5), b""]
            first = iterate.host_settings(backend)
            self.assertEqual(probe.call_args.args[0][0], command)
            self.assertNotIn("GPU-private", json.dumps(first))
            self.assertEqual(first, iterate.host_settings(backend))
            self.assertNotEqual(first, iterate.host_settings(backend))
            unknown = {cache.key(iterate.host_settings(backend)) for _ in range(3)}
            self.assertEqual(len(unknown), 3)
            self.assertNotIn(cache.key(first), unknown)


@patch.dict(os.environ, clear=True)
class ComparisonTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.data = json.loads(cache.PUBLISHED.read_bytes())
        first = self.data["models"][0]

        def runners(names, prefix=""):
            result = {}
            for name in names:
                path = root / (name if name == "msvc-asan" else prefix + name)
                path.write_bytes(path.name.encode())
                result[tuple(name.split("-"))] = path
            return result

        binaries = runners(first["binaries"])
        cuda = runners(first["cuda"]["binaries"], "cuda-")
        dawn = root / "webgpu_dawn.dll"
        dawn.write_bytes(b"Vulkan")
        for model in self.data["models"]:
            for series, files in ((model, binaries), (model["cuda"], cuda)):
                series["binaries"] = {"-".join(k): cache.study.digest(p) for k, p in files.items()}
            model["host"]["libraries"] = {dawn.name: cache.study.digest(dawn)}
        libraries = dict(first["windows_webgpu"]["libraries"], unrelated="0" * 64)
        host = {k: first["host"][k] for k in cache.HOST_FIELDS}
        self.args = dict(binaries=binaries, windows=binaries.copy(), cuda=cuda, dawn_vulkan=dawn,
                         host=dict(host, libraries=libraries, wgpu_backend=None))

    def matches(self, **changes):
        return cache.matches_comparison(self.data, **(self.args | changes))

    def test_exact_paired_build_with_unrelated_release_files(self):
        self.assertTrue(self.matches())
        with patch.dict(self.data["models"][0], ort_cuda={}):
            self.assertTrue(self.matches())
        for control in ("windows", "cuda", "dawn_vulkan"):
            with self.subTest(control=control):
                self.assertFalse(self.matches(**{control: None}))
        for group, key in (("binaries", ("msvc", "asan")), ("windows", ("ort", "heap")),
                           ("cuda", ("steelix", "allocations")), ("binaries", ("steelix", "timing"))):
            with self.subTest(group=group, key=key), patch.dict(self.args[group], {key: self.args["dawn_vulkan"]}):
                self.assertFalse(self.matches())
        libraries = self.args["host"]["libraries"]
        for dll in ("dxcompiler.dll", "webgpu_dawn.dll"):
            with patch.dict(libraries, {dll: "1" * 64}):
                self.assertFalse(self.matches())
        self.args["dawn_vulkan"].write_bytes(b"new")
        self.assertFalse(self.matches())
        self.args["dawn_vulkan"].unlink()
        self.assertFalse(self.matches())

    def test_unidentified_driver_overrides_and_mixed_studies_miss(self):
        for drivers in ([], [["another", "1"]], [["one", "1"], ["two", "2"]]):
            self.assertFalse(self.matches(host=dict(self.args["host"], display_drivers=drivers)))
        for key in ("DRI_PRIME", "VK_DRIVER_FILES", "CUDA_VISIBLE_DEVICES"):
            with patch.dict(os.environ, {key: "1"}):
                self.assertFalse(self.matches())
        last = self.data["models"][-1]
        for key, value in (("revision", "0" * 40), ("binaries", {}), ("cuda", {}), ("windows_webgpu", {})):
            with patch.dict(last, {key: value}):
                self.assertFalse(self.matches())

    def test_recorded_controls_do_not_require_installed_ort_libraries(self):
        main = {k: v for k, v in self.args["binaries"].items() if k[0] != "ort"}
        self.args.update(binaries=main, windows=main.copy())
        self.args["host"]["libraries"] = {}
        self.assertTrue(self.matches())
        self.assertTrue(self.matches(dawn_vulkan=None))
        with patch.dict(main, {("msvc", "asan"): self.args["dawn_vulkan"]}):
            self.assertFalse(self.matches(windows=main.copy()))
        self.args["dawn_vulkan"].write_bytes(b"changed")
        self.assertFalse(self.matches())

    def test_packaged_only_comparison_respects_wgpu_backend(self):
        for model in self.data["models"]:
            model.pop("cuda")
            model["host"]["libraries"] = model.pop("windows_webgpu")["libraries"]
            model["host"].pop("ort_webgpu")
        self.args.update(windows=None, cuda=None, dawn_vulkan=None)
        self.assertFalse(self.matches())
        self.args["host"]["wgpu_backend"] = "vulkan"
        self.assertTrue(self.matches())
        for model in self.data["models"]:
            model["host"]["libraries"].clear()
        self.assertFalse(self.matches())


class PairedStudyTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ))
        for key in cache.ENVIRONMENT["wgpu"] + cache.ENVIRONMENT["cuda"]:
            os.environ.pop(key, None)
        self.saved = json.loads(cache.PUBLISHED.read_bytes())
        first = self.saved["models"][0]
        self.args = SimpleNamespace(study="suite", cuda=True, windows_control=True, probe=False,
                                    dawn_vulkan=root / "webgpu_dawn.dll")
        self.host = {k: first["host"][k] for k in cache.HOST_FIELDS}
        self.host.update(libraries={}, wgpu_backend="vulkan")
        self.digests = {self.args.dawn_vulkan: first["host"]["libraries"]["webgpu_dawn.dll"]}

        def runners(files, prefix):
            paths = {tuple(key.split("-")): root / prefix / key for key in files}
            self.digests.update({path: files["-".join(key)] for key, path in paths.items()})
            return paths

        self.main = runners({k: v for k, v in first["binaries"].items() if not k.startswith("ort-")}, "main")
        self.cuda = runners(first["cuda"]["binaries"], "cuda")
        self.enterContext(patch.object(suite, "CACHE", root))
        self.enterContext(patch.object(suite, "RAW", root / "measurements.json"))
        self.enterContext(patch.object(supplement, "DEFAULT", root / "with-ort-cuda.json"))
        supplement.save(supplement.without_cuda(self.saved), suite.RAW)
        self.enterContext(patch.object(cache.study, "digest", side_effect=self.digests.__getitem__))
        self.enterContext(patch.object(suite, "host_identity", return_value=self.host))
        self.enterContext(patch("sys.stdout"))
        for name in ("measure", "launch", "vulkan_runners", "command", "build"):
            self.enterContext(patch.object(suite, name, side_effect=AssertionError(f"Unexpected {name}")))
        inputs = {m["model"]: {int(b): v for b, v in m["inputs"].items()} for m in self.saved["models"]}
        self.reference = Mock(side_effect=AssertionError("unexpected CPU inference"))
        self.stage = self.enterContext(patch.object(
            suite, "stage", side_effect=lambda name, *args, **kw: (inputs[name], self.reference)))

    def test_collection_reuses_six_paired_series_and_original_cuda_controls(self):
        before = suite.RAW.read_bytes()
        with (patch.object(suite, "build", side_effect=[self.cuda, self.main]) as build,
              patch.object(suite, "read_study", wraps=suite.read_study) as read):
            result = suite.collect_measurements(self.args, suite.CACHE)
        read.assert_any_call(suite.RAW)
        self.assertEqual(build.call_args_list, [call(timing_only=False, cuda=True),
                                               call(timing_only=False, steelix_only=True)])
        self.assertEqual([c.args[0] for c in self.stage.call_args_list], list(suite.MODELS))
        self.reference.assert_not_called()
        self.assertEqual(cache.key(result), cache.key(self.saved))
        self.assertEqual(suite.RAW.read_bytes(), before)

    def test_published_six_series_use_the_matching_local_supplement(self):
        with (patch.object(supplement, "PUBLISHED", suite.RAW),
              patch.object(supplement, "DEFAULT", cache.PUBLISHED),
              patch.object(suite, "RAW", suite.CACHE / "absent.json")):
            result = suite.paired_study(self.args, self.main, self.main.copy(), self.cuda)
        self.assertEqual(cache.key(result), cache.key(self.saved))
        self.reference.assert_not_called()

    def test_paired_study_misses_changed_runner_host_or_graph(self):
        def lookup():
            return suite.paired_study(self.args, self.main, self.main.copy(), self.cuda)

        with patch.dict(self.digests, {self.cuda["steelix", "timing"]: "0" * 64}):
            self.assertIsNone(lookup())
        with patch.dict(self.host, cpu="different"):
            self.assertIsNone(lookup())
        self.stage.assert_not_called()
        # A fresh YOLO export can retain its graph signature but have different file bytes.
        with patch.dict(self.saved["models"][0]["inputs"]["1"], model_sha256="a" * 64):
            self.assertIsNone(lookup())
        self.stage.assert_called()
        self.reference.assert_not_called()

    def test_controls_accept_both_archives_and_an_independent_steelix_build(self):
        other = suite.read_study(cache.PUBLISHED.with_name("other.json.gz"))
        for data in (self.saved, other):
            for saved in data["models"]:
                with self.subTest(model=saved["model"]):
                    cache.validate_control(saved, model=saved["model"], sources=saved["inputs"], host=self.host,
                                           dawn_vulkan=self.args.dawn_vulkan, windows=True, other_study=data is other)
        saved = self.saved["models"][0]
        saved["revision"] = "a" * 40
        saved["binaries"]["steelix-timing"] = "b" * 64
        sources = {int(b): v for b, v in saved["inputs"].items()}
        del saved["windows_webgpu"]
        cache.validate_control(saved, model=saved["model"], sources=sources, host=self.host,
                               dawn_vulkan=None, windows=False)

    def test_changed_or_incomplete_ort_controls_are_rejected(self):
        saved = self.saved["models"][0]
        args = dict(model=saved["model"], sources=saved["inputs"], host=self.host,
                    dawn_vulkan=self.args.dawn_vulkan, windows=True)
        windows = saved["windows_webgpu"]
        gpu = next(c for c in saved["checks"] if (c["runtime"], c["backend"]) == ("ort", "wgpu"))
        cpu = next(t for t in saved["trials"] if (t["runtime"], t["backend"]) == ("ort", "cpu"))
        for target, key, wrong in (
            (self.host, "display_drivers", []), (self.host, "cpu", "other"),
            (self.digests, self.args.dawn_vulkan, "0" * 64), (args, "sources", {}),
            (saved, "ort_build", "debug"), (saved["binaries"], "ort-timing", "bad"),
            (saved["methodology"], "runs", 10), (gpu, "provider_nodes", {}),
            (cpu, "latency_ns", cpu["latency_ns"][:-1]), (gpu, "execution_batch", 0),
            (windows, "checks", windows["checks"][:-1]), (windows, "trials", windows["trials"][:-1]),
        ):
            with self.subTest(key=key), patch.dict(target, {key: wrong}), self.assertRaises(ValueError):
                cache.validate_control(saved, **args)
        del saved["windows_webgpu"]
        with self.assertRaises(ValueError):
            cache.validate_control(saved, **args)


class IterationCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "iterations"
        case = dict(model="example", backend="cuda", batch=1, mode="timing")
        self.config = dict(case, runs=2, repeats=1, binary="1" * 64)
        self.row = dict(case, runtime="steelix", trial=1, device="GPU (CUDA)", execution_batch=1,
                        load_ns=20, load_first_ns=30, latency_ns=[4, 5], elapsed_ns=10,
                        memory=None, allocation_counters=None, activity={"status": "unmonitored", "attempts": []})

    def store(self, rows):
        return cache.store(self.folder, self.config, "a" * 40, True, [{"outside_tolerance": 0}], rows)

    def test_round_trip_checks_the_digest_and_configuration(self):
        self.assertIsNone(cache.cached(self.folder, self.config))
        saved = self.store([self.row])
        self.assertEqual(cache.cached(self.folder, self.config), saved)
        self.assertIsNone(cache.cached(self.folder, dict(self.config, binary="2" * 64)))
        path, = self.folder.glob("*.json.gz")
        data = json.loads(gzip.decompress(path.read_bytes()))
        data["trials"][0]["elapsed_ns"] += 1
        path.write_bytes(gzip.compress(json.dumps(data).encode()))
        with self.assertRaisesRegex(ValueError, "Damaged"):
            cache.cached(self.folder, self.config)

    def test_valid_digest_does_not_make_invalid_or_conflicting_trials_reusable(self):
        saved = self.store([self.row])
        path, = self.folder.glob("*.json.gz")
        for rows in ([], [self.row, self.row], [dict(self.row, latency_ns=[4])],
                     [dict(self.row, backend="wgpu")], [dict(self.row, trial=2)],
                     [dict(self.row, activity={"status": "possible_conflict"})]):
            with self.subTest(rows=rows):
                cache.write(path, dict(saved, trials=rows))
                with self.assertRaises(ValueError):
                    cache.cached(self.folder, self.config)

    def test_partial_timings_survive_retries_and_failed_final_write(self):
        self.config.update(repeats=2)
        rows = [self.row, dict(self.row, trial=2)]
        self.assertEqual(cache.progress(self.folder, self.config), [])
        cache.checkpoint(self.folder, self.config, rows[:1])
        cache.checkpoint(self.folder, self.config, rows[:1])
        self.assertEqual(cache.progress(self.folder, self.config), rows[:1])
        self.assertEqual(cache.progress(self.folder, dict(self.config, binary="2" * 64)), [])
        self.assertIsNone(cache.cached(self.folder, self.config))
        cache.checkpoint(self.folder, self.config, rows)
        with patch.object(Path, "replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.store(rows)
        self.assertEqual(cache.progress(self.folder, self.config), rows)
        self.assertIsNone(cache.cached(self.folder, self.config))
        self.assertEqual(len(list(self.folder.iterdir())), 1)
        saved = self.store(rows)
        cache.checkpoint(self.folder, self.config, rows)
        with self.assertRaisesRegex(ValueError, "finalized"):
            cache.checkpoint(self.folder, self.config, [dict(self.row, elapsed_ns=12)])
        self.assertEqual(cache.progress(self.folder, self.config), [])
        self.assertEqual(cache.cached(self.folder, self.config), saved)
        self.assertEqual(len(list(self.folder.iterdir())), 1)

    def test_rejected_checkpoints_preserve_the_last_accepted_prefix(self):
        self.config.update(repeats=2, study="suite", host={"steelix_gpu": "GPU"})
        cache.checkpoint(self.folder, self.config, [self.row])
        for change in (dict(trial=3), dict(device="Other (CUDA)"), dict(runtime="ort"),
                       dict(binary_sha256="2" * 64), dict(execution_batch=2), dict(memory={}),
                       dict(activity={"status": "possible_conflict", "attempts": []})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                second = dict(self.row, trial=2) | change
                cache.checkpoint(self.folder, self.config, [self.row, second])
        replaced = [dict(self.row, elapsed_ns=11), dict(self.row, trial=2)]
        with self.assertRaisesRegex(ValueError, "changed"):
            self.store(replaced)
        with self.assertRaises(ValueError):
            cache.checkpoint(self.folder, dict(self.config, mode="memory"), [dict(self.row, mode="memory")])
        self.assertEqual(cache.progress(self.folder, self.config), [self.row])

    def test_checkpoint_requires_integrity_and_exact_configuration(self):
        cache.checkpoint(self.folder, self.config, [self.row])
        path, = self.folder.iterdir()
        data = cache.read(path)
        cache.write(path, dict(data, config=dict(self.config, binary="2" * 64)))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            cache.progress(self.folder, self.config)
        cache.write(path, dict(data, trials=[dict(self.row, model="other")]))
        with self.assertRaises(ValueError):
            cache.progress(self.folder, self.config)
        path.write_bytes(b"interrupted write")
        with self.assertRaisesRegex(ValueError, "Damaged"):
            cache.progress(self.folder, self.config)

    def test_only_a_resolved_activity_retry_can_be_resumed(self):
        readings = dict(samples=3, cpu_pct=dict(mean=5, max=6), gpu_pct=dict(mean=1, max=2))
        attempt = dict(before=readings, during=readings, after=readings, wait_s=1)
        attempts = [dict(attempt, overlap=["cpu_peak"])]
        row = dict(self.row, activity=dict(status="quiet", attempts=attempts))
        with self.assertRaises(ValueError):
            cache.checkpoint(self.folder, self.config, [row])
        attempts.append(dict(attempt, overlap=[]))
        cache.checkpoint(self.folder, self.config, [row])
        self.assertEqual(cache.progress(self.folder, self.config), [row])
