"""Resume a study with unavailable devices without losing its measured subset."""
import json
import unittest

import runner
from reuse_tests import SimulatedWorkers


class AvailabilityResume(SimulatedWorkers):
    requested = ["--models", "test", "--backend", "steelix-cpu", "steelix-cuda"]

    def setUp(self):
        super().setUp()
        self.seed_study()
        del self.host["cuda"]

    def partial(self, *additional):
        report = self.launch(args=[*self.requested, *additional, "--skip-unavailable"])
        self.assertEqual(report["status"], "complete_with_skips")
        self.assertEqual(report["backends"], ["steelix-cpu"])
        self.assertEqual(set(report["skipped_backends"]), {"steelix-cuda"})
        self.assertTrue(report["skipped_backends"]["steelix-cuda"].strip())
        case, = report["results"]
        self.assertEqual(set(case["measurements"]), {"steelix-cpu"})
        return report

    def test_same_subset_preserves_original_passes(self):
        first = self.partial()
        self.assertIn(("test", "steelix-cpu", "timing-1", False), self.calls)
        self.calls.clear()
        resumed = self.partial("--resume")
        self.assertEqual(resumed["results"], first["results"])
        self.assertEqual(resumed["skipped_backends"], first["skipped_backends"])
        self.assertFalse([call for call in self.calls if call[2] != "verify"])

    def test_strict_resume_rejects_partial_and_preserves_checkpoint(self):
        first = self.partial()
        self.calls.clear()
        after = self.launch(2, args=[*self.requested, "--resume"])
        self.assertEqual(after, first)
        self.assertFalse([call for call in self.calls if call[2] != "verify"])

    def test_adding_backend_to_new_report_reuses_surviving_subset(self):
        first = self.partial()
        self.calls.clear()
        expanded = self.launch(args=[*self.requested, "ort-cpu", "--skip-unavailable"],
                               output="expanded.json")
        self.assertEqual(expanded["status"], "complete_with_skips")
        self.assertCountEqual(expanded["backends"], ["steelix-cpu", "ort-cpu"])
        self.assertEqual(set(expanded["skipped_backends"]), {"steelix-cuda"})
        case, = expanded["results"]
        self.assertEqual(set(case["measurements"]), {"steelix-cpu", "ort-cpu"})
        self.assertEqual(case["measurements"]["steelix-cpu"],
                         first["results"][0]["measurements"]["steelix-cpu"])
        measured = [call for call in self.calls if call[2] != "verify"]
        self.assertIn(("test", "ort-cpu", "timing-0", False), measured)
        self.assertEqual({call[1] for call in measured}, {"ort-cpu"})

    def test_live_check_after_partial_report_does_not_use_saved_preflight(self):
        first = self.partial()
        self.assertIn("steelix-cpu", first["preflight"]["checks"])
        self.calls.clear()
        self.fail_call = ("linear", "steelix-cpu", "verify", False)
        failed = self.launch(2, args=["--check", "--backend", "steelix-cpu"],
                             output="health.json")
        self.assertEqual(failed["status"], "error")
        self.assertIn("interrupted worker", failed["error"])
        self.assertIn(("linear", "ort-cpu", "verify", False), self.calls)
        self.fail_call = None
        self.calls.clear()
        self.assertEqual(self.partial("--resume")["results"], first["results"])


class StartupChange(SimulatedWorkers):
    """Keep the hardware inventory fixed while a worker changes availability."""
    requested = ["--models", "test", "--backend", "steelix-cpu", "steelix-cuda", "--skip-unavailable"]
    startup_error = None

    def setUp(self):
        super().setUp()
        self.seed_study()

    def worker(self, case, side, mode, *args):
        data = super().worker(case, side, mode, *args)
        if self.startup_error and (case["study"], side, mode) == ("smoke", "steelix-cuda", "verify"):
            raise self.startup_error
        return data

    def resume(self, first):
        self.calls.clear()
        report = self.launch(args=[*self.requested, "--resume"])
        self.assertIn(("linear", "steelix-cuda", "verify", False), self.calls)
        archive, = self.root.glob("steelix-bench-*.json")
        self.assertEqual(json.loads(archive.read_bytes()), first)
        self.assertEqual(report["results"][0]["measurements"]["steelix-cpu"],
                         first["results"][0]["measurements"]["steelix-cpu"])
        return report

    def test_retry_after_startup_failure_measures_only_recovered_worker(self):
        self.startup_error = RuntimeError("transient worker exit")
        first = self.launch(2, args=self.requested)
        self.assertEqual(first["status"], "incomplete")
        self.assertIn("steelix-cuda", first["backend_errors"])
        self.assertEqual(first["backends"], ["steelix-cpu"])

        self.startup_error = None
        report = self.resume(first)
        self.assertEqual(report["status"], "complete")
        self.assertFalse(report.get("backend_errors"))
        self.assertFalse(report["skipped_backends"])
        self.assertEqual(report["backends"], ["steelix-cpu", "steelix-cuda"])
        self.assertEqual(list(report["results"][0]["measurements"]), report["backends"])
        self.assertCountEqual([c for c in self.calls if c[2] != "verify"],
                              [("test", "steelix-cuda", trial, False)
                               for trial in ("timing-0", "timing-1", "memory", "allocations")])

    def test_live_startup_failure_cannot_restore_previous_gpu_success(self):
        first = self.launch(args=self.requested)
        self.assertEqual(first["status"], "complete")
        self.assertIn("steelix-cuda", first["results"][0]["measurements"])

        self.startup_error = runner.BackendUnavailable("CUDA driver initialization failed")
        report = self.resume(first)
        self.assertEqual(report["status"], "complete_with_skips")
        self.assertEqual(report["backends"], ["steelix-cpu"])
        self.assertEqual(report["skipped_backends"], {"steelix-cuda": str(self.startup_error)})
        self.assertEqual(list(report["results"][0]["measurements"]), ["steelix-cpu"])
        self.assertFalse([c for c in self.calls if c[2] != "verify"])

    def test_failed_gpu_placement_does_not_disable_future_probes(self):
        self.startup_error = runner.Unsupported("No input or output assigned to a GPU")
        first = self.launch(2, args=self.requested)
        self.assertEqual(first["status"], "incomplete")
        self.assertFalse(first["skipped_backends"])
        self.assertIn("steelix-cuda", first["backend_errors"])
        self.startup_error = None
        self.assertEqual(self.resume(first)["status"], "complete")


if __name__ == "__main__":
    unittest.main(verbosity=2)
