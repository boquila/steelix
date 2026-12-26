"""Checks for decisions that must not depend on the CI runner's actual GPU."""
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

from cli import arguments, select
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
        self.assertEqual(arguments([]).backend, "auto")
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
