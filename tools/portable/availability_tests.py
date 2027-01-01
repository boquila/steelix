"""Check explicit backend selection against simulated devices and package contents."""
import unittest
from unittest.mock import patch

import cli
from reuse_tests import SimulatedWorkers


CPU = ["ort-cpu", "steelix-cpu"]
CUDA = ["steelix-cuda", "ort-cuda"]
VULKAN = ["steelix-vulkan", "ort-vulkan"]


class Availability(SimulatedWorkers):
    def check_auto_probe_failure(self, api, failed, healthy):
        reason = f"{api} inventory probe timed out"
        self.host["probe_errors"] = {api: reason}
        expected = dict.fromkeys(failed, reason)
        for extra in ([], ["--skip-unavailable"]):
            with self.subTest(extra=extra):
                self.calls.clear()
                report = self.launch(2, args=["--check", "--backend", "auto", *extra],
                                     output=f"check-{len(extra)}.json")
                self.assertEqual(report["status"], "error")
                self.assertEqual(report["backend_errors"], expected)
                self.assertFalse(set(failed) & {side for _, side, *_ in self.calls})

        self.calls.clear()
        report = self.launch(2, args=["--models", "linear", "--backend", "auto", "--skip-unavailable"])
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["backend_errors"], expected)
        self.assertFalse(set(failed) & set(report["skipped_backends"]))
        result, = report["results"]
        self.assertEqual(set(result["measurements"]), set(healthy))
        self.assertFalse(set(failed) & {side for _, side, *_ in self.calls})

    def test_auto_cuda_probe_failure_is_not_an_absent_device(self):
        del self.host["cuda"]
        self.check_auto_probe_failure("cuda", CUDA, CPU + VULKAN)

    def test_auto_vulkan_probe_failure_is_not_an_absent_device(self):
        self.host["adapters"] = []
        self.check_auto_probe_failure("vulkan", VULKAN, CPU + CUDA)

    def test_cpu_ignores_unrequested_gpu_probe_failures(self):
        del self.host["cuda"]
        self.host["adapters"] = []
        self.host["probe_errors"] = {"cuda": "CUDA probe crashed", "vulkan": "Vulkan probe timed out"}
        report = self.launch(args=["--models", "linear", "--backend", "cpu"])
        self.assertEqual(report["status"], "complete")
        self.assertFalse(report.get("backend_errors"))
        self.assertEqual(set(report["results"][0]["measurements"]), set(CPU))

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

    def test_software_only_vulkan_cannot_count_as_a_gpu(self):
        self.host["adapters"] = [dict(name="llvmpipe", type="other")]
        self.check_partial_run(["vulkan", "cuda"], VULKAN + CUDA, CUDA)

    def test_low_compute_capability_keeps_graphics(self):
        self.host["cuda"]["compute_capability"] = [7, 0]
        self.check_partial_run(["cuda", "vulkan"], CUDA + VULKAN, VULKAN)
        self.assertIn("compute capability 7.5", self.log.getvalue())

    def test_cuda_12_keeps_only_steelix_in_cuda_pair(self):
        self.host["cuda"]["driver_api"] = 12000
        result = self.check_partial_run(["cuda"], CUDA, ["steelix-cuda"])
        self.assertFalse(result["throughput_ratios"])

    def test_compact_build_keeps_steelix_cuda_and_both_cpu_workers(self):
        self.manifest["compact"] = True
        result = self.check_partial_run(["cuda", "cpu"], CUDA + CPU, ["steelix-cuda", *CPU])
        self.assertEqual(set(result["throughput_ratios"]), {"steelix-cpu/ort-cpu"})

    def test_skips_cannot_override_a_difference_or_failure(self):
        for expected, status, result in ((1, "differences", {"different": True}),
                                         (2, "incomplete", {"error": "failed"})):
            report = dict(total_cases=1, skipped_backends={"steelix-cuda": "missing"}, results=[result])
            self.assertEqual(cli.summarize(report), expected)
            self.assertEqual(report["status"], status)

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
