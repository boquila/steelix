"""Exercise the comparison loop without building or running a model."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy
import PIL

import benchmark_ort_cuda as supplement
import benchmark_performance as suite
from iteration_cache import ENVIRONMENT, read as read_checkpoint
from performance_report import provenance
from study import GEMMA, ROOT


class CompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        study = json.loads((ROOT / "docs/performance-comparison.json").read_bytes())
        cls.models = {m["model"]: m for m in study["models"]}

    def compare(self, name, *, baseline=None, restart=None, changed=("cpu", "wgpu", "cuda")):
        saved = self.models[name]
        root = Path(self.enterContext(TemporaryDirectory()))
        revision = "a" * 40
        args = SimpleNamespace(dawn_vulkan=root / "webgpu_dawn.dll", windows_control=True, cuda=True, probe=False)
        binaries = {}
        cuda = {}
        for mode in ("timing", "allocations", "heap"):
            binaries["steelix", mode] = root / f"steelix-{mode}.exe"
            cuda["steelix", mode] = root / f"steelix-cuda-{mode}.exe"
            if baseline is None:
                binaries["ort", mode] = root / f"ort-{mode}.exe"
        cuda["msvc", "asan"] = binaries["msvc", "asan"] = root / "msvc-asan.dll"
        windows = binaries.copy()
        for key, path in binaries.items():
            if key[0] == "ort":
                windows[key] = root / "release" / path.name

        def digest(path):
            if path.name.startswith("steelix-"):
                if path in cuda.values() and "cuda" not in changed:
                    return saved["cuda"]["binaries"][path.stem.replace("-cuda", "")]
                if path in binaries.values() and "wgpu" not in changed:
                    return saved["binaries"][path.stem]
                return sha256((revision + path.name).encode()).hexdigest()
            return saved["binaries"][path.stem]

        def host(directory):
            identity = deepcopy(saved["host"])
            for key in ("ort_gpu", "steelix_gpu", "rust", "ort_webgpu"):
                del identity[key]
            if baseline is not None:
                self.assertIsNone(directory)
                identity["libraries"] = {}
            elif directory == root / "release":
                identity["libraries"] = saved["windows_webgpu"]["libraries"]
            return identity

        calls = Counter()
        check = MagicMock()
        interrupt = restart == "timing"

        def launch(model, binary, batch, backend, mode, runs, save=False, *, webgpu=None, asan=None, **kw):
            nonlocal interrupt
            self.assertEqual(model, name)
            runtime = binary.stem.split("-")[0]
            if baseline is not None:
                self.assertEqual(runtime, "steelix")
            phase = "check" if save else "heap" if asan else mode
            key = runtime, webgpu or backend, batch, phase
            if interrupt and key == ("ort", "vulkan", 1, "timing") and calls[key] == 2:
                interrupt = False
                raise InterruptedError("stop after two Vulkan timings")
            calls[key] += 1
            device = {"cpu": "CPU", "cuda": saved["host"]["ort_gpu"] + " (CUDA)",
                      "wgpu": saved["host"][runtime + "_gpu"]}[backend]
            info = dict(device=device, execution_batch=batch, elapsed_ns=runs, allocation_counters={})
            if runtime == "ort":
                self.assertLessEqual(calls[key], suite.TRIALS if phase == "timing" else 1, key)
                series = saved["windows_webgpu"] if webgpu == "d3d12" else saved
                if save:
                    row = next(r for r in series["checks"] if r["runtime"] == "ort"
                               and r["batch"] == batch and r["backend"] == backend)
                    check.return_value = deepcopy(row["outputs"])
                    if webgpu:
                        info["profile"] = {k: row[k] for k in ("provider_nodes", "transfer_nodes", "cpu_ops")}
                        info["cpu_fallback_allowed"] = True
                else:
                    trial = calls[key] if phase == "timing" else 1
                    row = next(r for r in series["trials"] if r["runtime"] == "ort"
                               and r["batch"] == batch and r["backend"] == backend
                               and r["mode"] == mode and r["trial"] == trial)
                    fields = ("model", "runtime", "backend", "batch", "mode", "trial", "webgpu_api", "activity")
                    info = deepcopy({k: v for k, v in row.items() if k not in fields})
            elif save:
                check.return_value = deepcopy(outputs[batch])
            if asan:
                info["allocation_counters"].setdefault("heap", dict(runtime_sha256=digest(asan)))
            return info, saved["ort_build"] if runtime == "ort" else None

        sources = {int(b): deepcopy(source) for b, source in saved["inputs"].items()}
        outputs = {r["batch"]: r["outputs"] for r in saved["checks"] if r["backend"] == "cpu"}
        self.enterContext(patch.dict("sys.modules", onnx=SimpleNamespace(__version__=saved["onnx"])))
        environment = self.enterContext(patch.dict("os.environ"))
        for key in ENVIRONMENT["wgpu"] + ENVIRONMENT["cuda"]:
            environment.pop(key, None)
        self.enterContext(patch("study.digest", return_value=saved["host"]["libraries"]["webgpu_dawn.dll"]))
        self.enterContext(patch("benchmark_load.run", lambda fn, **kw: (fn(), dict(status="unmonitored", attempts=[]))))
        self.enterContext(patch.object(suite, "build", side_effect=AssertionError("unexpected build")))
        self.enterContext(patch.object(suite.webgpu_trace, "consume", lambda profile, row, _: row.update(profile)))
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch.multiple(
            suite, CACHE=root, host_identity=host, launch=launch, file_digest=digest,
            command=lambda cmd, *args: revision if cmd == "git" else saved["host"]["rust"],
            prepare=lambda *args, **kw: (sources, {}, []),
            check_options=lambda *args: {},
            check=check,
        ))
        if restart == "timing":
            with self.assertRaisesRegex(InterruptedError, "two Vulkan timings"):
                suite.measure(name, args, binaries, windows, cuda)
        if restart == "probe":
            args.probe = True
            timing = [{k: p for k, p in files.items() if k[1] == "timing"}
                      for files in (binaries, windows, cuda)]
            probe = suite.measure(name, args, *timing)
            self.assertFalse(probe["trials"])
            self.assertEqual(sum(v for k, v in calls.items() if k[0] == "ort"), 3 * len(suite.BATCHES))
            args.probe = False
        if restart:
            path = root / f"{name}.pending.json.gz"
            final = root / f"{name}.json"
            self.assertFalse(final.exists())
            pending = read_checkpoint(path)
            self.assertEqual([r["trial"] for r in pending["trials"] if r["backend"] == "wgpu"],
                             [1, 2] if restart == "timing" else [])
            original = {k: pending[k] for k in ("revision", "created_utc")}
            revision = "b" * 40
        result = suite.measure(name, args, binaries, windows, cuda, baseline=baseline)
        routes = [] if restart else [("steelix", backend) for backend in changed]
        if restart:
            self.assertFalse(path.exists())
            self.assertEqual(suite.read_study(final), result)
            self.assertEqual(result["ort_control"], original)
            self.assertNotEqual(result["revision"], original["revision"])
            calls = Counter({k: v for k, v in calls.items() if k[0] == "ort"})
            def ort_rows(rows):
                return [{k: v for k, v in r.items() if k != "activity"}
                        for r in rows if r["runtime"] == "ort"]

            for old, new in ((saved, result), (saved["windows_webgpu"], result["windows_webgpu"])):
                for field in ("checks", "trials"):
                    self.assertCountEqual(ort_rows(old[field]), ort_rows(new[field]))
        if baseline is None:
            routes.extend(("ort", backend) for backend in ("cpu", "vulkan", "d3d12"))
        phases = dict(check=1, timing=suite.TRIALS, memory=1, allocations=1, heap=1)
        self.assertEqual(calls, Counter({
            (runtime, backend, batch, phase): count
            for runtime, backend in routes for batch in suite.BATCHES for phase, count in phases.items()
        }))
        return result

    def test_new_steelix_build_reuses_embeddinggemma_controls(self):
        saved = dict(self.models[GEMMA], numpy=numpy.__version__, pillow=PIL.__version__)
        baseline = deepcopy(saved)
        result = self.compare(GEMMA, baseline=baseline)
        self.assertEqual(baseline, saved)
        self.assertNotEqual(result["revision"], saved["revision"])
        self.assertEqual(result["ort_control"], provenance(saved, "ort"))
        for old, new in ((saved, result), (saved["cuda"], result["cuda"])):
            self.assertNotEqual(old["binaries"]["steelix-timing"], new["binaries"]["steelix-timing"])
        for key in ("checks", "trials"):
            self.assertEqual([r for r in result[key] if r["runtime"] == "ort"],
                             [r for r in saved[key] if r["runtime"] == "ort"])
        for key in ("ort_build", "windows_webgpu"):
            self.assertEqual(result[key], saved[key])
        for key in ("libraries", "ort_webgpu", "ort_gpu"):
            self.assertEqual(result["host"][key], saved["host"][key])
        for key, digest in saved["binaries"].items():
            if not key.startswith("steelix-"):
                self.assertEqual(result["binaries"][key], digest)

    def test_only_the_changed_steelix_build_runs(self):
        saved = dict(self.models[GEMMA], numpy=numpy.__version__, pillow=PIL.__version__)
        for changed in (("cuda",), ("cpu", "wgpu")):
            with self.subTest(changed=changed):
                result = self.compare(GEMMA, baseline=deepcopy(saved), changed=changed)
                self.assertEqual(result["ort_control"], provenance(saved, "ort"))
                if "cuda" in changed:
                    self.assertEqual(result["steelix_control"], provenance(saved, "steelix"))
                    for field in ("checks", "trials"):
                        self.assertEqual(result[field], saved[field])
                else:
                    self.assertEqual(result["cuda"], {**provenance(saved, "cuda"), **saved["cuda"]})

    def test_model_without_baseline_runs_its_own_controls(self):
        result = self.compare("perch-v2")
        self.assertEqual(result["ort_build"], self.models["perch-v2"]["ort_build"])
        self.assertEqual(len(result["windows_webgpu"]["checks"]), len(suite.BATCHES))

    def test_interrupted_new_model_resumes_only_pending_ort_timings(self):
        self.compare("perch-v2", restart="timing")

    def test_probe_then_measure_reuses_new_model_ort_checks(self):
        self.compare("perch-v2", restart="probe")


class SchedulingTests(unittest.TestCase):
    new = "perch-v2"

    def setUp(self):
        root = self.root = Path(self.enterContext(TemporaryDirectory()))
        self.args = SimpleNamespace(study="suite", windows_control=True, cuda=True, probe=False,
                                    dawn_vulkan=root / "webgpu_dawn.dll")
        study = suite.read_study(supplement.PUBLISHED)
        self.models = {m["model"]: m for m in study["models"]}
        self.fifth = self.models[self.new]
        self.revision = "a" * 40
        self.output = root / suite.RAW.name
        published = root / "published.json"
        supplement.save(dict(study, models=[m for m in study["models"] if m["model"] != self.new]), published)
        self.release, self.vulkan = root / "release", root / "vulkan"
        self.release.mkdir()
        for mode in ("heap", "allocations", "timing"):
            (self.release / (f"ort-{mode}" + (".exe" if os.name == "nt" else ""))).touch()

        def build(*, timing_only, cuda=False, steelix_only=False):
            self.assertTrue(cuda or steelix_only)
            prefix = "steelix-cuda" if cuda else "steelix"
            files = {("steelix", mode): root / f"{prefix}-{mode}" for mode in ("timing", "heap", "allocations")}
            files["msvc", "asan"] = root / "msvc-asan"
            return files

        def digest(path):
            if path == self.args.dawn_vulkan:
                return self.fifth["host"]["libraries"][path.name]
            if path.name.startswith("steelix-"):
                return sha256((self.revision + path.name).encode()).hexdigest()
            return self.fifth["binaries"][path.stem]

        self.live = []

        def measure(name, args, main, windows, cuda, *, baseline=None):
            if baseline is None:
                self.live.append(name)
                self.assertEqual(main["ort", "timing"].parent, self.vulkan)
                self.assertEqual(windows["ort", "timing"].parent, self.release)
            else:
                self.assertEqual(baseline["model"], name)
                self.assertFalse(any(rt == "ort" for rt, _ in (*main, *(windows or {}))))
                if windows:
                    self.assertIn("windows_webgpu", baseline)
            model = deepcopy(self.models[name])
            del model["ort_cuda"]
            model["revision"] = self.revision
            for series, runners in ((model, main), (model["cuda"], cuda)):
                if runners:
                    series["binaries"].update({f"{rt}-{mode}": digest(path) for (rt, mode), path in runners.items()})
            if not cuda:
                del model["cuda"]
            if not windows:
                del model["windows_webgpu"]
            return model

        series = self.fifth["ort_cuda"]
        build_info = {k: v for k, v in series.items() if k not in ("created_utc", "checks", "trials", "ort_build")}
        self.batches = []

        def run_case(model, batch, *args):
            self.assertEqual(model["model"], self.new)
            self.batches.append(batch)
            record = model["ort_cuda"]
            record["ort_build"] = series["ort_build"]
            for key in ("checks", "trials"):
                record[key].extend(row for row in series[key] if row["batch"] == batch)

        quick = MagicMock(CACHE=root)
        quick.prepare.return_value = ({int(b): x for b, x in self.fifth["inputs"].items()},
                                      dict.fromkeys(suite.BATCHES))
        environment = self.enterContext(patch.dict(os.environ))
        for key in ENVIRONMENT["wgpu"] + ENVIRONMENT["cuda"]:
            environment.pop(key, None)
        self.enterContext(patch.dict("sys.modules", quick=quick))
        self.enterContext(patch("study.digest", digest))
        self.enterContext(patch("builtins.print"))
        self.measure = MagicMock(side_effect=measure)

        def host(path):
            details = deepcopy(self.fifth["host"])
            if path == self.release:
                details["libraries"] = dict(self.fifth["windows_webgpu"]["libraries"],
                                            **{"onnxruntime_providers_cuda.dll": "0" * 64})
            return details

        self.enterContext(patch.multiple(
            suite, CACHE=root, RAW=self.output, BUILD_CACHE=root, build=build, measure=self.measure,
            WEBGPU_BUILD_CACHE=root / "webgpu", host_identity=host, file_digest=digest,
            vulkan_runners=lambda *args: self.vulkan, same_inputs=lambda *args: True,
            launch=MagicMock(side_effect=AssertionError("unexpected inference")),
        ))
        self.enterContext(patch.multiple(
            supplement, PUBLISHED=published, DEFAULT=root / "default.json", RUNNER=root / "ort-bench",
            identity=lambda *args: build_info, run_case=run_case,
        ))
        self.schedule = self.enterContext(patch.object(supplement, "measure", wraps=supplement.measure))

    def collect(self):
        result = suite.collect_measurements(self.args, self.root)
        self.assertEqual(result, suite.read_study(self.output))
        return {m["model"]: m["ort_cuda"] for m in result["models"]}

    def test_only_new_model_gets_ort_runners_and_rebuilds_reuse_its_controls(self):
        recorded = self.collect()
        self.assertEqual(self.live, [self.new])
        self.assertEqual(self.batches, list(suite.BATCHES))
        self.schedule.assert_called_once()
        self.assertEqual(self.schedule.call_args.args[3], [self.new])
        for name in self.models.keys() - {self.new}:
            self.assertEqual(recorded[name], self.models[name]["ort_cuda"])
        self.measure.reset_mock()
        self.assertEqual(self.collect(), recorded)
        self.measure.assert_not_called()
        self.revision = "b" * 40
        self.assertEqual(self.collect(), recorded)
        self.assertEqual(self.measure.call_count, len(self.models))
        self.assertEqual(self.live, [self.new])
        self.schedule.assert_called_once()

    def test_narrow_rebuilds_preserve_unpublished_controls(self):
        controls = self.collect()
        for revision, cuda, windows in (("b", False, True), ("c", True, False), ("d", False, False)):
            with self.subTest(cuda=cuda, windows=windows):
                full = self.output.read_bytes()
                self.revision = revision * 40
                self.args.cuda, self.args.windows_control = cuda, windows
                narrow = suite.collect_measurements(self.args, self.root)
                self.assertEqual(self.output.read_bytes(), full)
                for model in narrow["models"]:
                    self.assertEqual("cuda" in model, cuda)
                    self.assertEqual("windows_webgpu" in model, windows)
                self.measure.reset_mock()
                self.assertEqual(suite.collect_measurements(self.args, self.root), narrow)
                self.measure.assert_not_called()
                self.args.cuda = self.args.windows_control = True
                self.assertEqual(self.collect(), controls)
                self.assertEqual(self.live, [self.new])
                self.assertEqual(self.batches, list(suite.BATCHES))
                self.schedule.assert_called_once()
        self.assertEqual(len(list(self.root.glob("measurements*.json"))), 2)

    def test_local_partial_supplement_resumes_only_missing_batches(self):
        self.collect()
        partial = suite.read_study(self.output)
        series = next(m["ort_cuda"] for m in partial["models"] if m["model"] == self.new)
        for key in ("checks", "trials"):
            series[key] = [row for row in series[key] if row["batch"] == 1]
        supplement.save(partial, self.output)
        self.measure.reset_mock()
        self.batches.clear()
        self.collect()
        self.measure.assert_not_called()
        self.assertEqual(self.live, [self.new])
        self.assertEqual(self.batches, [4, 8])

    def test_missing_original_runner_is_not_rebuilt_or_replaced(self):
        executable = next(self.release.glob("ort-timing*"))
        executable.unlink()
        with self.assertRaisesRegex(ValueError, "original ONNX Runtime"):
            self.collect()
        self.measure.assert_not_called()
        self.schedule.assert_not_called()
        self.assertFalse(executable.exists())

    def test_fresh_model_needs_matching_dawn_before_any_timing(self):
        identity = suite.host_identity(self.release)
        identity["libraries"]["webgpu_dawn.dll"] = "0" * 64
        with patch.object(suite, "host_identity", return_value=identity):
            with self.assertRaisesRegex(ValueError, "packaged WebGPU"):
                self.collect()
        self.measure.assert_not_called()
        self.schedule.assert_not_called()


if __name__ == "__main__":
    unittest.main()
