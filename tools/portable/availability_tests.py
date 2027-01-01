"""Check explicit backend selection against simulated devices and package contents."""
import unittest
from unittest.mock import patch

import cli
from reuse_tests import SimulatedWorkers


CPU = ["ort-cpu", "steelix-cpu"]
CUDA = ["steelix-cuda", "ort-cuda"]
VULKAN = ["steelix-vulkan", "ort-vulkan"]


class Availability(SimulatedWorkers):
    def check_partial_run(self, selectors, requested, surviving):
        args = ["--models", "linear", "--backend", *selectors]
        strict = self.launch(2, args=args, output="strict.json")
        self.assertTrue(strict["error"])
        self.assertFalse(self.calls)

        report = self.launch(args=[*args, "--skip-unavailable"])
        self.assertEqual(report["status"], "complete_with_skips")
        self.assertEqual(report["requested_backends"], requested)
        self.assertEqual(report["backends"], surviving)
        skipped = report["skipped_backends"]
        self.assertEqual(set(skipped), set(requested) - set(surviving))
        for reason in skipped.values():
            self.assertIsInstance(reason, str)
            self.assertTrue(reason.strip())

        result, = report["results"]
        self.assertEqual(list(result["measurements"]), surviving)
        # The CPU reference may run for verification even in a GPU-only study.
        measured = {side for _, side, trial, _ in self.calls if trial != "verify"}
        self.assertEqual(measured, set(surviving))
        self.assertFalse({side for _, side, *_ in self.calls}.intersection(skipped))
        return result

    def test_missing_cuda_keeps_explicit_cpu_and_vulkan(self):
        del self.host["cuda"]
        self.check_partial_run(["steelix-vulkan", "cuda", "steelix-cpu"],
                               ["steelix-vulkan", *CUDA, "steelix-cpu"],
                               ["steelix-vulkan", "steelix-cpu"])

    def test_missing_vulkan_keeps_requested_cpu_pair(self):
        self.host["adapters"] = []
        self.check_partial_run(["cpu", "gpu"], CPU + VULKAN, CPU)

    def test_cuda_12_keeps_only_steelix_in_cuda_pair(self):
        self.host["cuda"]["driver_api"] = 12000
        result = self.check_partial_run(["cuda"], CUDA, ["steelix-cuda"])
        self.assertFalse(result["throughput_ratios"])

    def test_compact_build_keeps_steelix_cuda_and_both_cpu_workers(self):
        self.manifest["compact"] = True
        result = self.check_partial_run(["cuda", "cpu"], CUDA + CPU, ["steelix-cuda", *CPU])
        self.assertEqual(set(result["throughput_ratios"]), {"steelix-cpu/ort-cpu"})

    def test_no_requested_device_stops_before_download_or_inference(self):
        del self.host["cuda"]
        self.host["adapters"] = []
        args = ["--models", "test", "--base-url", "mirror", "--backend", "gpu", "cuda", "--skip-unavailable"]
        with patch.object(cli.assets, "download") as download:
            report = self.launch(2, args=args)
            download.assert_not_called()
        self.assertEqual(report["status"], "error")
        self.assertTrue(report["error"])
        self.assertEqual(report["requested_backends"], VULKAN + CUDA)
        self.assertEqual(report["backends"], [])
        self.assertEqual(set(report["skipped_backends"]), set(VULKAN + CUDA))
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
