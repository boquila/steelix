"""A device can be present in the inventory yet fail its first worker launch."""
import unittest

import numpy as np

import runner
from reuse_tests import SimulatedWorkers


class AvailabilityProbe(SimulatedWorkers):
    reason = "CUDA driver initialization failed"
    mixed = ["--backend", "steelix-cuda", "steelix-cpu", "--skip-unavailable"]

    def setUp(self):
        super().setUp()
        self.problem = runner.BackendUnavailable(self.reason)
        self.failure_stage = ("smoke", "verify")

    def worker(self, case, side, mode, runs, warmup, work, *args):
        data = super().worker(case, side, mode, runs, warmup, work, *args)
        if side == "steelix-cuda" and (case["study"], mode) == self.failure_stage:
            if self.problem == "wrong adapter":
                data["device"] = "Another GPU (CUDA)"
            elif self.problem == "wrong outputs":
                np.array([10, 12, 15], dtype="<f4").tofile(work / "out0.bin")
            elif self.problem:
                raise self.problem
        return data

    def test_check_skips_only_with_explicit_opt_in(self):
        strict = self.launch(2, args=["--check", "--backend", "steelix-cuda", "steelix-cpu"],
                             output="strict.json")
        self.assertIn(self.reason, strict["error"])
        self.calls.clear()
        checked = self.launch(args=["--check", *self.mixed], output="check.json")
        self.assertEqual(checked["status"], "checked_with_skips")
        self.assertEqual(checked["requested_backends"], ["steelix-cuda", "steelix-cpu"])
        self.assertEqual(checked["backends"], ["steelix-cpu"])
        self.assertIn(self.reason, checked["skipped_backends"]["steelix-cuda"])
        self.assertEqual(set(checked["preflight"]["checks"]), {"ort-cpu", "steelix-cpu"})
        self.assertIn(("linear", "steelix-cuda", "verify", False), self.calls)
        self.assertTrue(all(call[2] == "verify" for call in self.calls))

    def test_surviving_cuda_worker_is_reused_when_its_peer_recovers(self):
        self.seed_study()
        args = ["--models", "test", "--backend", "cuda", "--skip-unavailable"]
        first = self.launch(args=args)
        self.assertEqual(first["status"], "complete_with_skips")
        self.assertEqual(first["requested_backends"], ["steelix-cuda", "ort-cuda"])
        self.assertEqual(first["backends"], ["ort-cuda"])
        self.assertIn(self.reason, first["skipped_backends"]["steelix-cuda"])
        result, = first["results"]
        self.assertEqual(list(result["measurements"]), ["ort-cuda"])
        self.assertFalse(result["throughput_ratios"])
        self.assertEqual({side for _, side, trial, _ in self.calls if trial != "verify"}, {"ort-cuda"})
        self.assertFalse(any(name == "test" and side == "steelix-cuda" for name, side, *_ in self.calls))

        self.problem = None
        self.calls.clear()
        recovered = self.launch(args=args, output="recovered.json")
        self.assertEqual(recovered["status"], "complete")
        self.assertEqual(recovered["backends"], ["steelix-cuda", "ort-cuda"])
        self.assertFalse(recovered.get("skipped_backends"))
        self.assertIn(("linear", "steelix-cuda", "verify", False), self.calls)
        self.assertEqual({side for _, side, trial, _ in self.calls if trial != "verify"}, {"steelix-cuda"})
        new, = recovered["results"]
        self.assertEqual(new["measurements"]["ort-cuda"], result["measurements"]["ort-cuda"])
        self.assertIn("steelix-cuda/ort-cuda", new["throughput_ratios"])

    def test_last_failed_probe_cannot_turn_reference_into_a_benchmark(self):
        report = self.launch(2, args=["--backend", "steelix-cuda", "--skip-unavailable"])
        self.assertEqual(report["status"], "error")
        self.assertEqual(report["backends"], [])
        self.assertIn(self.reason, report["skipped_backends"]["steelix-cuda"])
        self.assertIn(("linear", "steelix-cuda", "verify", False), self.calls)
        self.assertTrue(all(call[2] == "verify" for call in self.calls))

    def test_expect_gpu_still_requires_a_live_gpu(self):
        report = self.launch(2, args=[*self.mixed, "--expect-gpu", "Test GPU"])
        self.assertEqual(report["status"], "error")
        self.assertIn("GPU", report["error"])
        self.assertIn(("linear", "steelix-cuda", "verify", False), self.calls)
        self.assertTrue(all(call[2] == "verify" for call in self.calls))

    def test_skip_never_hides_invalid_probe_results_or_unrelated_errors(self):
        for i, problem in enumerate(("wrong adapter", "wrong outputs",
                                     runner.Unsupported("unsupported operator Test"),
                                     RuntimeError("unexpected worker exit"))):
            with self.subTest(problem=problem):
                self.problem = problem
                self.calls.clear()
                report = self.launch(2, args=["--check", *self.mixed], output=f"failure-{i}.json")
                self.assertEqual(report["status"], "error")
                self.assertTrue(report["error"])
                self.assertNotIn("steelix-cuda", report.get("skipped_backends", {}))
                self.assertIn(("linear", "steelix-cuda", "verify", False), self.calls)

    def test_failure_after_successful_probe_is_a_failed_measurement(self):
        self.seed_study()
        self.failure_stage = ("five", "timing")
        report = self.launch(2, args=["--models", "test", *self.mixed])
        self.assertEqual(report["status"], "incomplete")
        self.assertFalse(report.get("skipped_backends"))
        self.assertIn("steelix-cuda", report["preflight"]["checks"])
        result, = report["results"]
        self.assertIn(self.reason, result["error"])
        self.assertIn("steelix-cpu", result["measurements"])

    def test_cached_startup_success_cannot_mask_changed_outputs(self):
        self.problem = None
        first = self.launch(args=self.mixed)
        self.calls.clear()
        resumed = self.launch(args=[*self.mixed, "--resume"])
        self.assertEqual(resumed["results"], first["results"])
        self.assertEqual(self.calls, [("linear", "steelix-cuda", "verify", False)])
        self.problem = "wrong outputs"
        self.calls.clear()
        failed = self.launch(2, args=self.mixed, output="wrong-output.json")
        self.assertEqual(failed["status"], "error")
        self.assertTrue(failed["preflight"]["different"])
        self.assertFalse(failed["skipped_backends"])
        self.assertTrue(all(call[2] == "verify" for call in self.calls))


if __name__ == "__main__":
    unittest.main(verbosity=2)
