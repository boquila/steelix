"""Checks for decisions that must not depend on the CI runner's actual GPU."""
from types import SimpleNamespace
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cli import arguments, select
import reuse
import runner
import webgpu_trace


class Policy(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(allow_software=False, expect_gpu=None)

    def test_cpu_isa_is_scoped_to_steelix_cpu(self):
        args = arguments(["--cpu-isa", "avx2"])
        self.assertTrue(args.no_arguments)
        self.assertEqual(args.backend, "cpu")
        self.assertEqual(arguments(["--cpu-isa=avx2", "--backend", "both"]).backend, "both")
        self.assertEqual(arguments([]).backend, "cpu")
        key = "STEELIX_BENCH_CPU_ISA"
        with patch.dict(os.environ, {key: "avx2"}):
            self.assertNotIn(key, runner.child_env(".", "steelix-cpu", "auto"))
            for side in ("ort-cpu", "ort-vulkan", "steelix-wgpu"):
                self.assertNotIn(key, runner.child_env(".", side, args.cpu_isa))
            self.assertEqual(runner.child_env(".", "steelix-cpu", args.cpu_isa)[key], "avx2")
        for value in (None, "generic", "avx512", "neon"):
            with self.assertRaises(ValueError):
                runner.check_cpu_isa({"cpu_isa": value}, args.cpu_isa)

    def test_device_names(self):
        for name in ("AMD Radeon RX 7900 XTX", "Intel(R) Arc(TM) B580 Graphics", "NVIDIA GeForce RTX 5080"):
            devices = {"ort-vulkan": name, "steelix-vulkan": name + " (Vulkan HAL)", "ort-cpu": "CPU"}
            adapter = {"name": name, "type": "discrete"}
            self.assertEqual(runner.check_adapter(devices, [adapter], self.args), adapter)
            with self.assertRaisesRegex(ValueError, "uniquely"):
                runner.check_adapter(devices, [adapter, adapter], self.args)
            devices["ort-vulkan"] = "different GPU"
            with self.assertRaisesRegex(ValueError, "Different GPU"):
                runner.check_adapter(devices, [adapter], self.args)

    def test_software_requires_opt_in(self):
        adapter = {"name": "llvmpipe", "type": "cpu"}
        devices = {"ort-vulkan": "llvmpipe", "steelix-vulkan": "llvmpipe (Vulkan)"}
        with self.assertRaisesRegex(ValueError, "Software Vulkan"):
            runner.check_adapter(devices, [adapter], self.args)
        self.args.allow_software = True
        self.args.expect_gpu = "Arc"
        with self.assertRaisesRegex(ValueError, "Expected Arc"):
            runner.check_adapter(devices, [adapter], self.args)

    def test_gpu_pair_is_mandatory(self):
        for api in ("Vulkan", "Metal"):
            with patch.object(runner, "API", api):
                args = arguments(["--backend", "gpu"])
                self.assertEqual(runner.routes({"study": "smoke"}, args),
                                 [f"steelix-{api.lower()}", f"ort-{api.lower()}"])
        device = {"name": "Apple M4", "type": "integrated"}
        sides = {"ort-metal": "Apple M4 (Metal)", "steelix-metal": "Apple M4 (Metal)"}
        self.assertEqual(runner.check_adapter(sides, [device], self.args), device)
        cpu = {"cat": "Node", "name": "Add_kernel_time",
               "args": {"provider": "CPUExecutionProvider", "op_name": "Add"}}
        with self.assertRaisesRegex(ValueError, "no WebGPU"):
            webgpu_trace.summarize([cpu])

    def test_order(self):
        sides = ["ort-cpu", "steelix-cpu", "steelix-vulkan", "ort-vulkan", "ort-d3d12"]
        self.assertEqual([runner.order(sides, i)[2] for i in range(3)], sides[2:])
        self.assertEqual(runner.order(sides, 1)[:2], sides[:2][::-1])

    @patch.object(runner, "API", "Vulkan")
    def test_six_routes_and_paired_ratios(self):
        case = {"study": "five"}
        self.args.d3d12 = False
        cpu = ["ort-cpu", "steelix-cpu"]
        vulkan = ["steelix-vulkan", "ort-vulkan"]
        cuda = ["steelix-cuda", "ort-cuda"]
        for selected, rows in (("cuda", cuda), ("vulkan", vulkan), ("cpu-cuda", cpu + cuda),
                               ("both", cpu + vulkan), ("all", cpu + vulkan + cuda)):
            self.args.backend = selected
            self.assertEqual(runner.routes(case, self.args), rows)
        measurements = {side: {"summary": {"inputs_per_second": n}} for n, side in enumerate(rows, 1)}
        self.assertEqual(runner.ratios_for(measurements), {
            "steelix-cpu/ort-cpu": 2, "steelix-vulkan/ort-vulkan": 3/4, "steelix-cuda/ort-cuda": 5/6,
        })
        checks = {name: {} for name in measurements}
        checks["ort-cuda"] = {"cpu_ops": {"Shape": 1}}
        self.assertNotIn("steelix-cuda/ort-cuda", runner.ratios_for(measurements, checks))
        del measurements["steelix-cuda"]
        self.assertNotIn("steelix-cuda/ort-cuda", runner.ratios_for(measurements))

    def test_cuda_ordinal_and_gpu_identity(self):
        gpu = dict(name="NVIDIA A100", type="discrete")
        self.args.hardware = {"cuda": gpu}
        devices = {"ort-cuda": "CUDA device 0", "steelix-cuda": "NVIDIA A100 (CUDA)"}
        self.assertEqual(runner.check_adapter(devices, [], self.args), gpu)
        with self.assertRaisesRegex(ValueError, "Different GPU"):
            runner.check_adapter(devices | {"ort-vulkan": "Intel Arc"}, [gpu], self.args)
        with self.assertRaisesRegex(ValueError, "CUDA device 0"):
            runner.validate_device("ort-cuda", {"device": "CUDA device 1"}, self.args)
        with self.assertRaisesRegex(ValueError, "CUDA device 0"):
            runner.validate_device("steelix-cuda", {"device": "NVIDIA A100 (Vulkan)"}, self.args)

    def test_other_empty_tensor_and_classification(self):
        case = dict(study="other", model="whisper-decoder", batch=1)
        output = {"logits": np.array([[[1., 1.]]]), "cache": np.empty((0, 6, 1, 64))}
        got = output | {"logits": np.array([[[1., 1.00001]]])}
        rows = runner.differences(case, got, output)
        self.assertEqual(rows[1]["max_abs"], 0.)
        self.assertEqual(rows[1]["mean_abs"], 0.)
        self.assertEqual(rows[0]["outside"], 0)
        self.assertTrue(runner.differs(case, {"outputs": rows}))

    @patch.object(runner, "API", "Vulkan")
    def test_cuda_verification_and_unsupported_route(self):
        args = arguments(["--backend", "cpu", "--timing-only", "--trials", "2", "--runs", "1"])
        args.backend = "cuda"
        args.hardware = dict(adapters=[], cuda=dict(name="NVIDIA A100", type="discrete"))
        with tempfile.TemporaryDirectory() as tmp:
            args.cache = args.bundle = args.shaders = work = Path(tmp)
            sides = ["ort-cpu", "steelix-cuda", "ort-cuda"]
            files = {runner.worker(s, "timing", args).relative_to(work).as_posix(): s for s in sides}
            args.build = dict(revision="test", files_sha256=files)
            case = dict(study="hub", model="example", batch=1)

            def child(cmd, env, cwd, sample):
                exe, _, device, _, _, mode = cmd
                self.assertEqual(mode, "timing")
                if exe.name.startswith("steelix-"):
                    self.assertEqual(device, "cuda")
                    self.assertEqual(exe.parent.name, "runners")
                    return subprocess.CompletedProcess(cmd, 1, b"", b"unsupported CUDA operation Test"), None
                stderr = b"ORT Build Info: test\n"
                if device == "cuda":
                    self.assertEqual(exe.parent.name, "cuda")
                    for key in ("ORT_WEBGPU_API", "ORT_WEBGPU_DEFAULTS", "BENCH_VERIFY_VULKAN_LOADER",
                                "WGPU_BACKEND", "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE"):
                        self.assertNotIn(key, env)
                    if "SAVE_OUTPUTS" in env:
                        self.assertIn("ORT_PROFILE_PATH", env)
                        stderr += b"profile=trace.json\n"
                        event = dict(cat="Node", name="Add_kernel_time",
                                     args=dict(provider="CUDAExecutionProvider", op_name="Add"))
                        (cwd / "trace.json").write_text(json.dumps([event]))
                    else:
                        self.assertNotIn("ORT_PROFILE_PATH", env)
                if "SAVE_OUTPUTS" in env:
                    (cwd / "outputs.json").write_text('[["y",[1]]]')
                    np.array([1.], dtype="<f4").tofile(cwd / "out0.bin")
                data = dict(device="CUDA device 0" if device == "cuda" else "CPU",
                            load_ns=2, load_first_ns=3, elapsed_ns=5, latency_ns=[4])
                return subprocess.CompletedProcess(cmd, 0, json.dumps(data).encode(), stderr), None

            with patch.object(runner, "run_child", side_effect=child) as invoke, reuse.session(args):
                result = runner.measure(case, work, args, 0)
                self.assertIn("steelix-cuda", result["unsupported"])
                self.assertEqual(list(result["measurements"]), ["ort-cuda"])
                self.assertEqual(result["checks"]["ort-cuda"]["provider_nodes"], {"CUDAExecutionProvider": 1})
                self.assertEqual(invoke.call_count, 6)  # Four verification workers and two timing trials.
                self.assertEqual(runner.measure(case, work, args, 0), result)
                self.assertEqual(invoke.call_count, 6)

    def test_missing_batch(self):
        with self.assertRaisesRegex(ValueError, "No matching batch"):
            select([{"model": "one", "study": "five", "batch": 1}],
                   arguments(["--study", "five", "--batches", "2"]))

    def test_text_vector_gate(self):
        rows = [dict(name=name, outside_vector_tolerance=0, min_cosine=1.0, outside=0)
                for name in ("last_hidden_state", "sentence_embedding")]
        rows[0]["outside"] = 3
        self.assertFalse(runner.differs({"external": "weights"}, {"outputs": rows}))
        rows[1]["outside"] = 1
        self.assertTrue(runner.differs({"external": "weights"}, {"outputs": rows}))
        rows[1]["outside"] = 0
        rows[0]["outside_vector_tolerance"] = 1
        self.assertTrue(runner.differs({"external": "weights"}, {"outputs": rows}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
