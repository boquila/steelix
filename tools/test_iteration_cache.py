"""Verify benchmark reuse without running a model or querying the host."""
import gzip
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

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
