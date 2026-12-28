"""Exercise the ONNX benchmark protocol without ONNX, drivers or binaries."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

import benchmark_models as bench
import benchmark_performance as suite
import numpy as np

CPU_SHAPE = "Attempting to broadcast an axis by a dimension other than 1. 64 by 128"
GPU_SHAPE = (
    "left operand cannot broadcast on dim 3 LeftShape: {2,64}, RightShape: {1,128}"
)
PROVIDER = "This session contains graph nodes assigned to CPU, but fallback to CPU EP has been explicitly disabled by the user."
ORT_BUILD = "ORT Build Info: git-branch=rel-1.31.0"


def success(stderr=ORT_BUILD, **overrides):
    row = {
        "device": "Example adapter",
        "latency_ns": [10, 11, 12, 13, 14],
        "elapsed_ns": 65,
        "load_ns": 100,
        "load_first_ns": 120,
    }
    return subprocess.CompletedProcess([], 0, json.dumps(row | overrides), stderr)


def failure(message):
    return subprocess.CompletedProcess([], 1, "", message)


class MeasureTests(unittest.TestCase):
    def setUp(self):
        self.info = {
            "runtime": "ort",
            "backend": "wgpu",
            "shape": [2, 3],
            "native": True,
            "runs": 5,
        }

    def simulate(self, *responses, repeats=1):
        # Snapshot settings at launch. A retry mutates its own environment.
        replies = iter(responses)
        calls = []

        def launch(cmd, *, env, **kwargs):
            calls.append(env.copy())
            return next(replies)

        with patch.object(bench.subprocess, "run", launch):
            for _ in range(repeats):
                bench.measure(self.info, "runner", "work", {}, False)
        return calls

    def test_native_shape_retry_is_recorded_and_reused(self):
        initial = self.info
        for backend, message in (
            ("cpu", CPU_SHAPE),
            ("wgpu", GPU_SHAPE),
            ("wgpu", GPU_SHAPE.replace("left", "right")),
        ):
            with self.subTest(message=message):
                self.info = initial | {"backend": backend}
                log = f'Error "directory/path: {message}\\n", ptr: 0x1234'
                if backend == "wgpu":
                    log = f"{message}\x1b[m\n{log}"
                err = failure(log)
                calls = self.simulate(err, *[success()] * 5, repeats=5)
                self.assertEqual(calls, [{}] + [{"ORT_SEQUENTIAL": "1"}] * 5)
                self.assertEqual(self.info["native_error"], message)
                self.assertEqual(self.info["execution_batch"], 1)
                self.assertEqual(len(self.info["trials"]), 5)

    def test_unrelated_errors_never_retry(self):
        for runtime, backend, batch, message in (
            ("ort", "cpu", 2, PROVIDER),
            ("ort", "wgpu", 2, "broadcast kernel compilation failed"),
            ("ort", "wgpu", 2, "Attempting to broadcast status failed"),
            (
                "ort",
                "wgpu",
                2,
                "left operand cannot broadcast because the device failed",
            ),
            ("ort", "wgpu", 2, "device lost"),
            ("ort", "wgpu", 1, GPU_SHAPE),
            ("steelix", "wgpu", 2, GPU_SHAPE),
            ("steelix", "wgpu", 2, PROVIDER),
        ):
            with self.subTest(runtime=runtime, backend=backend, message=message):
                self.info.update(runtime=runtime, backend=backend, shape=[batch, 3])
                with self.assertRaises(RuntimeError):
                    self.simulate(failure(message))
                self.assertNotIn("trials", self.info)
                self.assertNotIn("native_error", self.info)

    def test_fixed_graph_starts_sequentially_without_synthetic_error(self):
        self.info["native"] = False
        self.assertEqual(self.simulate(success()), [{"ORT_SEQUENTIAL": "1"}])
        self.assertEqual(self.info["execution_batch"], 1)
        self.assertNotIn("native_error", self.info)

    def test_gpu_requires_full_device_support(self):
        self.assertEqual(self.simulate(failure(PROVIDER)), [{}])
        self.assertEqual(self.info["error"], "GPU-only unsupported")
        self.assertNotIn("trials", self.info)
        self.assertFalse(bench.failed(self.info))

    def test_named_folder_is_not_an_execution_batch(self):
        cache = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.dict(os.environ, ORT_WEBGPU_DEFAULTS="1", ORT_SEQUENTIAL="1"):
            with patch.object(suite.subprocess, "run", return_value=success()) as run:
                info, _ = suite.launch("cloud", Path("ort-timing"), "cloud", "wgpu", "timing", 5,
                                       cache=cache, require_joint=False)
        self.assertNotIn("execution_batch", info)
        for key in ("ORT_WEBGPU_DEFAULTS", "ORT_SEQUENTIAL"):
            self.assertNotIn(key, run.call_args.kwargs["env"])

    def test_only_unsupported_gpu_checks_skip_measurements(self):
        cache = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for binary, backend, check, message, error in (
            ("ort-timing", "wgpu", True, PROVIDER, suite.UnsupportedGpu),
            ("ort-timing", "wgpu", False, PROVIDER, RuntimeError),
            ("ort-timing", "wgpu", True, "device lost", RuntimeError),
            ("steelix-timing", "wgpu", True, PROVIDER, RuntimeError),
            ("ort-timing", "cpu", True, PROVIDER, RuntimeError),
        ):
            with patch.object(suite.subprocess, "run", return_value=failure(message)) as run:
                with self.assertRaises(RuntimeError) as raised:
                    suite.launch("test", Path(binary), 1, backend, "timing", 1, check, cache=cache)
                self.assertIs(type(raised.exception), error)
                run.assert_called_once()

    def test_cannot_mix_devices_or_builds(self):
        self.simulate(success())
        with self.assertRaisesRegex(ValueError, "device"):
            self.simulate(success(device="Different adapter"))
        with self.assertRaises(RuntimeError):
            self.simulate(failure(PROVIDER))
        with self.assertRaisesRegex(ValueError, "ORT build"):
            self.simulate(success(ORT_BUILD + " different"))
        self.assertEqual(len(self.info["trials"]), 1)

    def test_sequential_save_requires_fresh_output_for_each_sample(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.info["native"] = False
        meta = work / "outputs.json"
        meta.write_text('[["y", [2, 3]]]')
        data = np.arange(6, dtype=np.float32).reshape(2, 3)
        with (
            patch.object(bench.subprocess, "run", return_value=success()),
            self.assertRaises(FileNotFoundError),
        ):
            bench.measure(self.info, "runner", work, {}, True)

        def launch(cmd, *, env, **kwargs):
            self.assertEqual(env["ORT_SEQUENTIAL"], "1")
            self.assertEqual(env["SAVE_OUTPUTS"], "1")
            meta.write_text('[["y", [2, 3]]]')
            data[::-1].tofile(work / "out0.bin")
            return success()

        with patch.object(bench.subprocess, "run", launch):
            bench.measure(self.info, "runner", work, {}, True)
        check = bench.compare(work / "ort", [("y", data, None)])
        self.assertEqual(check[0]["outside"], 6)

    def test_rejects_bad_runner_outputs(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        values = np.array([1, 2], dtype="<f4")
        data = values.tobytes()
        for meta, raw in (
            ([], data),
            ([["", [2]]], data),
            ([["y", [2]], ["y", [2]]], data),
            ([["x", [2]]], data),
            ([["y", [1, 2]]], data),
            ([["y", None]], data),
            ([["y", [-1]]], data),
            ([["y", [2]]], data + b"x"),
            ([["y", [2]]], data[:4]),
            ([["y", [2]]], np.array([1, np.nan], dtype="<f4").tobytes()),
        ):
            (path / "outputs.json").write_text(json.dumps(meta))
            (path / "out0.bin").write_bytes(raw)
            with self.subTest(meta=meta, raw=raw), self.assertRaises(ValueError):
                bench.compare(path, [("y", values, None)])

    def test_labels_and_masks_require_exact_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "outputs.json").write_text('[["labels",[1,2]],["mask",[1,2]]]')
            np.array([100001, 10], np.float32).tofile(path / "out0.bin")
            np.array([0, 0.99999], np.float32).tofile(path / "out1.bin")
            checks = bench.compare(
                path,
                [
                    ("labels", np.array([[100000, 10]], dtype=np.int64), None),
                    ("mask", np.array([[False, True]]), None),
                ],
            )
            self.assertEqual([o["outside"] for o in checks], [1, 1])

    def test_reference_runs_each_sample_in_order_even_for_joint_batches(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        module = Mock()
        session = module.InferenceSession.return_value
        session.get_inputs.return_value = [Namespace(name="x")]
        session.get_outputs.return_value = [Namespace(name="y")]
        session.run.side_effect = lambda _, feed: [feed["x"] * 2]
        with patch.dict(sys.modules, onnxruntime=module):
            for batch in (2, 4, 8):
                session.run.reset_mock()
                inputs = np.arange(batch * 3, dtype=np.float32).reshape(batch, 3)
                inputs.tofile(work / "input.bin")
                ((name, result, stats),) = bench.reference(work, inputs.shape)
                self.assertEqual((name, stats), ("y", None))
                np.testing.assert_array_equal(result, inputs * 2)
                for call, sample in zip(
                    session.run.call_args_list, inputs, strict=True
                ):
                    np.testing.assert_array_equal(call.args[1]["x"], sample[None])

    def test_invalid_times_and_execution_batches_are_not_saved(self):
        for changes in (
            {"latency_ns": [10] * 4},
            {"latency_ns": [10] * 4 + [0]},
            {"latency_ns": [-1] * 5},
            {"latency_ns": [True] * 5},
            {"elapsed_ns": 59},
            {"elapsed_ns": 65.0},
            {"load_ns": 0},
            {"load_ns": True},
            {"load_ns": None},
            {"load_first_ns": 101.5},
            {"load_first_ns": 99},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.simulate(success(**changes))
        self.info["runtime"] = "steelix"
        for log in ("", "execution_batch=0", "execution_batch=3"):
            with self.subTest(log=log), self.assertRaises(ValueError):
                self.simulate(success(log))
        self.assertNotIn("trials", self.info)


class RunTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cache = root / "runs"
        self.bins = root / "bin"
        self.bins.mkdir()
        for runtime in bench.RUNTIMES:
            self.executable(runtime).write_bytes(runtime.encode())
        models = root / "models"
        models.mkdir()
        (models / "sample.onnx").touch()
        self.args = Namespace(
            models=models, runs=5, warmup=2, only=["sample"], resume=True
        )
        self.enterContext(
            patch.multiple(bench, DIRECTORY=root, CACHE=self.cache, BIN=self.bins)
        )
        self.enterContext(
            patch.object(
                bench,
                "prepare",
                return_value={
                    "model": "sample",
                    "native": True,
                    "shape": [2, 3],
                    "sha256": "graph",
                    "input_sha256": "input",
                },
            )
        )
        self.data = np.arange(6, dtype=np.float32).reshape(2, 3)
        self.reference = self.enterContext(
            patch.object(bench, "reference", return_value=[("y", self.data, None)])
        )
        self.host = self.enterContext(
            patch.object(bench, "host_identity", return_value={"cpu": "Test"})
        )
        self.mismatch = None
        self.enterContext(patch("builtins.print"))
        self.enterContext(
            patch.dict(
                os.environ,
                SAVE_OUTPUTS="1",
                ORT_SEQUENTIAL="1",
            )
        )
        self.calls = []

        def launch(cmd, *, env, **kwargs):
            runtime = cmd[0].name.split("-")[0]
            self.assertNotIn("ORT_SEQUENTIAL", env)
            self.calls.append((runtime, env.get("SAVE_OUTPUTS")))
            if env.get("SAVE_OUTPUTS"):
                work = cmd[1]
                (work / "outputs.json").write_text('[["y", [2, 3]]]')
                actual = self.data[::-1] if runtime == self.mismatch else self.data
                actual.tofile(work / "out0.bin")
            return success("execution_batch=2" if runtime == "steelix" else ORT_BUILD)

        self.enterContext(patch.object(bench.subprocess, "run", launch))

    def executable(self, runtime):
        return self.bins / (runtime + "-bench" + (".exe" if os.name == "nt" else ""))

    def pair(self):
        return bench.run(self.args, "cpu", 2, ("steelix", "ort"))

    def test_alternates_and_compares_both_outputs_to_one_reference(self):
        self.assertEqual(self.pair(), [])
        self.assertEqual(
            self.calls,
            [("steelix", None), ("ort", None), ("ort", None), ("steelix", None)] * 2
            + [("steelix", "1"), ("ort", "1")],
        )
        self.reference.assert_called_once_with(
            self.cache / "work-cpu-2", [2, 3], control=False
        )
        for rt in bench.RUNTIMES:
            result = json.loads((self.cache / f"{rt}-cpu-2/sample.json").read_bytes())
            self.assertEqual(len(result["trials"]), 5)
            self.assertEqual(result["outputs"][0]["outside"], 0)
            self.assertEqual(result["host"], self.host.return_value)
            if rt == "ort":
                self.assertEqual(result["ort_build"], ORT_BUILD)

    def test_resume_remeasures_both_when_host_changes(self):
        self.assertEqual(self.pair(), [])
        self.calls.clear()
        self.host.return_value = {"cpu": "Other"}
        self.assertEqual(self.pair(), [])
        self.assertEqual(len(self.calls), 10)

    def test_photo_checks_compare_each_runtime_against_the_same_reference(self):
        def measure(info, exe, work, env, save):
            self.assertTrue(save)
            self.assertEqual(info["runs"], 1)
            info["trials"] = [{"latency_ns": [10]}]

        def compare(folder, reference):
            return [{"outside": 0, "threshold_crossings": int(folder.name == "ort")}]

        with (
            patch.object(bench, "verify_assets"),
            patch.object(bench, "measure", measure),
            patch.object(bench, "compare", compare),
        ):
            failures = bench.run(
                self.args, "cpu", 4, bench.RUNTIMES, self.cache.parent / "assets"
            )
        self.assertEqual(failures, ["sample"])
        self.reference.assert_called_once_with(
            self.cache / "work-cpu-4-photos", [2, 3], control=True
        )
        for rt in bench.RUNTIMES:
            path = self.cache / f"{rt}-cpu-4-photos/sample.json"
            case = json.loads(path.read_bytes())
            self.assertEqual(bench.failed(case), rt == "ort")

    def test_custom_photos_cannot_replace_official_inputs(self):
        custom = self.cache.parent / "other"
        with (
            patch.object(bench, "measure") as measure,
            patch.object(bench, "compare", return_value=[{"outside": 0}]),
        ):

            def record(info, *args):
                info["trials"] = [{"latency_ns": [10]}]

            measure.side_effect = record
            self.assertEqual(bench.run(self.args, "cpu", 4, ("steelix",), custom), [])
        path = "steelix-cpu-4-photos/sample.json"
        self.assertFalse((self.cache / path).exists())
        self.assertTrue((self.cache.parent / "custom" / path).is_file())

    def test_staged_photos_must_match_manifest(self):
        directory = self.cache.parent / "assets"
        directory.mkdir()
        (directory / "img.jpg").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "img.jpg"):
            bench.run(self.args, "cpu", 4, ("steelix",), directory)
        self.assertEqual(self.calls, [])

    def test_resume_remeasures_both_if_either_binary_changes(self):
        self.assertEqual(self.pair(), [])
        for rt in bench.RUNTIMES:
            with self.subTest(runtime=rt):
                self.calls.clear()
                self.assertEqual(self.pair(), [])
                self.assertEqual(self.calls, [])
                self.executable(rt).write_bytes(b"new build")
                self.assertEqual(self.pair(), [])
                self.assertCountEqual(
                    [r for r, _ in self.calls], ["steelix", "ort"] * 5
                )

    def test_resume_does_not_hide_failed_output_check(self):
        self.mismatch = "ort"
        self.assertEqual(self.pair(), ["sample"])
        for rt in bench.RUNTIMES:
            row = json.loads((self.cache / f"{rt}-cpu-2/sample.json").read_bytes())
            self.assertEqual(row["outputs"][0]["outside"], 6 if rt == "ort" else 0)
        self.calls.clear()
        self.assertEqual(self.pair(), ["sample"])
        self.assertEqual(self.calls, [])
