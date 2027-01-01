"""Verify portable backend requests without GPU probes, downloads or native workers."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cli
import runner
from reuse_tests import SimulatedWorkers


class AvailabilityPlan(SimulatedWorkers):
    def assert_selection(self, report, requested, remaining):
        self.assertEqual(report["requested_backends"], requested)
        self.assertEqual(report["backends"], remaining)
        skipped = report["skipped_backends"]
        self.assertEqual(set(skipped), set(requested) - set(remaining))
        for reason in skipped.values():
            self.assertIsInstance(reason, str)
            self.assertTrue(reason.strip())

    def test_skip_never_accepts_misspelled_backend(self):
        with self.assertRaises(SystemExit) as exc:
            cli.arguments(["--skip-unavailable", "--backend", "steelix-cpu", "steelix-cdua"])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("steelix-cdua", self.log.getvalue())

    def test_compact_plan_checks_package_only(self):
        self.manifest["compact"] = True
        self.host.pop("cuda")
        requested = ["steelix-cuda", "ort-cuda"]
        args = ["--skip-unavailable", "--models", "linear", "--backend", *requested]
        with patch.object(cli.hardware, "snapshot", side_effect=AssertionError("device probe")), \
             patch.object(cli.assets, "download", side_effect=AssertionError("download")), \
             patch("urllib.request.urlopen", side_effect=AssertionError("network access")):
            plan = self.launch(args=["--plan", *args], output="preview.json")
        self.assertEqual(plan["status"], "plan")
        self.assert_selection(plan, requested, ["steelix-cuda"])
        self.assertFalse(self.calls)
        self.assertFalse(self.cache.exists())

        # The real launch must also remove the packaged worker with no device.
        failed = self.launch(2, args=args)
        self.assertEqual(failed["status"], "error")
        self.assert_selection(failed, requested, [])
        self.assertFalse(self.calls)

    @patch.object(runner, "API", "Metal")
    @patch("sys.platform", "darwin")
    def test_cross_platform_sidecar_plan_and_bare_launch_agree(self):
        self.host.pop("cuda")
        requested = ["steelix-cuda", "steelix-cpu", "steelix-vulkan", "ort-vulkan", "ort-cuda"]
        config = Path("steelix-bench.config.json")
        config.write_text(json.dumps(dict(models=["linear"], backend=requested, skip_unavailable=True)))
        with patch.object(cli.hardware, "snapshot", side_effect=AssertionError("device probe")), \
             patch.object(cli.assets, "download", side_effect=AssertionError("download")):
            plan = self.launch(args=["--config", str(config), "--plan"], output="preview.json")
        self.assertEqual(plan["status"], "plan")
        self.assert_selection(plan, requested, ["steelix-cpu"])
        self.assertFalse(self.calls)
        report = self.launch()
        self.assertEqual(report["status"], "complete_with_skips")
        self.assert_selection(report, requested, ["steelix-cpu"])
        result, = report["results"]
        self.assertEqual(list(result["measurements"]), ["steelix-cpu"])
        self.assertEqual({side for _, side, *_ in self.calls}, {"steelix-cpu", "ort-cpu"})

    def test_expect_gpu_cannot_be_weakened_by_skip(self):
        self.host.pop("cuda")
        self.host["adapters"] = []
        args = ["--backend", "steelix-cuda", "steelix-cpu", "--skip-unavailable", "--expect-gpu", "Test"]
        report = self.launch(2, args=args)
        self.assertEqual(report["status"], "error")
        self.assertIn("GPU", report["error"])
        self.assertFalse(self.calls)

    @patch.object(runner, "API", "Metal")
    def test_explicit_vulkan_is_never_translated_to_metal(self):
        args = ["--backend", "vulkan", "cuda", "gpu", "all", "--skip-unavailable", "--plan"]
        report = self.launch(args=args, output="preview.json")
        allowed = ["steelix-metal", "ort-metal", "ort-cpu", "steelix-cpu"]
        excluded = ["steelix-vulkan", "ort-vulkan", "steelix-cuda", "ort-cuda"]
        self.assert_selection(report, excluded + allowed, allowed)
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
