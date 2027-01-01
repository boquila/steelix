"""Resume a study with unavailable devices without losing its measured subset."""
import unittest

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
