"""Exercise the zero-argument launcher and restart logic without native inference."""
from contextlib import chdir, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import cli
from catalog import ROOT, catalog, fixture
import reuse
import runner


class Restart(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(chdir(tmp.name))
        self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(patch.dict(os.environ, LOCALAPPDATA=tmp.name, STEELIX_BENCH_URL=""))
        self.enterContext(patch.object(cli, "BUNDLE", self.root))
        self.enterContext(patch.object(runner, "API", "Vulkan"))
        self.gpu = dict(name="Test GPU", type="discrete")
        self.host = dict(cpu="Test CPU", adapters=[self.gpu], cuda=dict(self.gpu, driver_api=13000, compute_capability=[8, 0]))
        self.enterContext(patch.object(cli.hardware, "snapshot", return_value=self.host))
        self.args = cli.arguments([])
        self.args.backend = "all"
        self.sides = runner.routes(fixture(), self.args)
        self.case = dict(fixture(), study="five", model="test")
        self.manifest = dict(revision="A", cases=[fixture(), self.case], files_sha256={})
        for side in self.sides:
            for mode in ("timing", "allocations"):
                path = runner.worker(side, mode, self.args)
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(path.name.encode())
                self.manifest["files_sha256"][path.relative_to(self.root).as_posix()] = cli.assets.digest(path)
        self.output = self.root / "steelix-bench.json"
        self.cache = self.args.cache
        self.cache.mkdir()
        shutil.copyfile(ROOT / "tests/fixtures/linear.onnx", "linear.onnx")
        shutil.copyfile("linear.onnx", self.cache / self.case["graph"])
        (self.cache / self.case["feed"]).write_bytes(bytes.fromhex("0000803f00000040"))
        self.calls = []
        self.interrupt = None
        self.fail = None
        self.enterContext(patch.object(runner, "_run", side_effect=self.worker))
        self.enterContext(patch.object(runner.webgpu_trace, "validate"))
        self.enterContext(patch.object(runner, "DEFAULTS", dict(runner.DEFAULTS, five=(2, 1, 1, 1, 1))))

    def worker(self, case, side, mode, runs, warmup, work, args, policy, control, shader):
        call = (case["model"], side, args.trial, control)
        if self.interrupt == call:
            raise KeyboardInterrupt
        if self.fail == call:
            raise RuntimeError("interrupted worker")
        self.assertNotIn(call, self.calls)
        self.calls.append(call)
        device = {"ort-vulkan": "Test GPU", "steelix-vulkan": "Test GPU (Vulkan)",
                  "ort-cuda": "CUDA device 0", "steelix-cuda": "Test GPU (CUDA)"}.get(side, "CPU")
        data = dict(device=device, load_ns=1, load_first_ns=3, elapsed_ns=2*runs, latency_ns=[2]*runs,
                    execution_batch=1)
        if side == "steelix-cpu":
            data["cpu_isa"] = "generic"
        if mode == "verify":
            (work / "outputs.json").write_text('[["y",[1,3]]]')
            np.array([10, 12, 14], dtype="<f4").tofile(work / "out0.bin")
        if mode == "memory":
            data["memory"] = dict(peak_rss_bytes=200, peak_dedicated_vram_bytes=100)
        if mode == "allocations":
            data["allocation_counters"] = dict(allocations=0, reallocations=0, deallocations=0, bytes_allocated=0)
        return data

    def launch(self, expected=0):
        (self.root / "build.json").write_text(json.dumps(self.manifest))
        self.assertEqual(cli.main([]), expected)
        return json.loads(self.output.read_bytes())

    def test_pending_mirror_does_not_run_smoke(self):
        self.manifest["cases"] = [fixture(), *catalog()]
        report = self.launch(2)
        self.assertEqual(report["status"], "awaiting_models")
        self.assertEqual(report["total_cases"], 535)
        self.assertEqual(len(report["missing_files"]), 529)
        self.assertEqual(set(report["backends"]), {"ort-cpu", "ort-vulkan", "ort-cuda",
                                                   "steelix-cpu", "steelix-vulkan", "steelix-cuda"})
        self.assertEqual(self.calls, [])

    def test_interruption_then_rebuild_only_changed_worker(self):
        self.interrupt = ("test", "ort-cuda", "timing-1", False)
        self.launch(2)
        self.assertIn(("test", "ort-cuda", "timing-0", False), self.calls)
        self.interrupt = None
        first = self.launch()
        self.assertEqual(set(first["results"][0]["measurements"]), set(self.sides))
        self.assertEqual(len(self.calls), 37)
        self.assertEqual(self.launch(), first)
        self.output.unlink()
        self.assertEqual(self.launch()["passes"]["saved"], 0)
        self.calls.clear()
        self.manifest["revision"] = "B"
        self.assertEqual(self.launch()["passes"]["saved"], 0)
        self.assertFalse(self.calls)
        exe = runner.worker("steelix-cpu", "allocations", self.args)
        exe.write_bytes(b"new")
        self.manifest["files_sha256"][exe.relative_to(self.root).as_posix()] = cli.assets.digest(exe)
        result = self.launch()["results"][0]
        self.assertEqual(len(self.calls), 3)
        for side in self.sides:
            row = result["measurements"][side]
            self.assertEqual(row["timing"][0]["source"]["revision"], "A")
            self.assertEqual(row["allocations"]["source"]["revision"], "B" if side.startswith("steelix") else "A")

    def test_one_failed_worker_does_not_lose_other_paths(self):
        self.fail = ("test", "ort-vulkan", "timing-1", False)
        result = self.launch(2)["results"][0]
        self.assertEqual(len(result["partial_trials"]["ort-vulkan"]), 1)
        self.assertEqual(len(result["measurements"]), 5)
        self.fail = None
        self.assertEqual(self.launch()["passes"]["saved"], 3)

    def test_does_not_rerun_after_cache_loss(self):
        first = self.launch()
        self.manifest["revision"] = "B"
        (self.cache / "measurements/passes.sqlite").unlink()
        self.assertEqual(self.launch(2), first)

    def test_mismatched_host_preserves_original(self):
        report = self.launch()
        self.host["cpu"] = "another CPU"
        self.assertEqual(self.launch(2), report)

    def test_damaged_cache_stops_before_new_work(self):
        self.launch()
        self.output.unlink()
        with reuse.session(self.args):
            with self.args.db:
                self.args.db.execute("UPDATE passes SET checksum='damaged'")
        self.assertIn("Damaged measurement", self.launch(2)["error"])

    def test_old_cuda_hardware_keeps_cpu_and_vulkan(self):
        self.host["cuda"]["compute_capability"] = [6, 1]
        report = self.launch()
        self.assertIn("compute capability", report["cuda_skipped"])
        self.assertEqual(len(report["backends"]), 4)

    def test_no_graphics_or_cuda(self):
        self.host.clear()
        self.host.update(cpu="Test CPU", adapters=[])
        report = self.launch()
        self.assertEqual(report["backends"], ["ort-cpu", "steelix-cpu"])
        self.assertIn("gpu_skipped", report)
        self.assertIn("cuda_skipped", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
