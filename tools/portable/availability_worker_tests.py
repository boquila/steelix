"""Exercise worker error classification without starting a GPU process."""
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner


class WorkerAvailability(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = SimpleNamespace(bundle=self.work, shaders=self.work, cpu_isa="auto", threads=1,
                                    skip_unavailable=True)

    def assert_worker_error(self, expected, side, stderr, *, code=1, study="smoke", mode="verify"):
        case = dict(study=study, batch=1)
        process = subprocess.CompletedProcess([], code, stdout=b"", stderr=stderr.encode())
        with patch.object(subprocess, "run", return_value=process) as invoke:
            with self.assertRaises(RuntimeError) as caught:
                runner._run(case, side, mode, 1, 1, self.work, self.args, {})
            invoke.assert_called_once()
        # Unsupported and BackendUnavailable are both RuntimeError subclasses.
        self.assertIs(type(caught.exception), expected, str(caught.exception))

    def test_confirmed_device_errors_during_gpu_probe(self):
        for side, message in (
            ("steelix-cuda", "could not initialize CUDA device 0\nCaused by: CUDA driver not found"),
            ("steelix-cuda", "Steelix requires a CUDA 12 or newer driver"),
            ("steelix-cuda", "Steelix requires CUDA compute capability 7.5 or newer"),
            ("ort-cuda", "CUDA driver version is insufficient for CUDA runtime version"),
            ("ort-cuda", "no CUDA-capable device is detected"),
            ("steelix-vulkan", "requesting a WGPU adapter"),
            ("steelix-metal", "requesting a WGPU adapter"),
        ):
            with self.subTest(side=side, message=message):
                self.assert_worker_error(runner.BackendUnavailable, side, f"Error: {message}\n")

    def test_generic_initialization_context_cannot_hide_a_worker_failure(self):
        self.assert_worker_error(RuntimeError, "steelix-cuda",
                                 "Error: could not initialize CUDA device 0\nCaused by: CUDA_ERROR_OUT_OF_MEMORY")
        self.assert_worker_error(runner.Unsupported, "steelix-cuda", "Error: unsupported CUDA operation Test")
        self.assert_worker_error(runner.Unsupported, "ort-vulkan", "no input or output assigned to a GPU")

    def test_abnormal_exit_with_driver_message_is_a_failure(self):
        for code in (-11, 0xC0000005, 101):
            with self.subTest(code=code):
                self.assert_worker_error(RuntimeError, "steelix-cuda", "Error: CUDA driver not found", code=code)

    def test_only_bundled_gpu_verification_can_be_skipped(self):
        for study, mode in (("hub", "verify"), ("local", "verify"), ("smoke", "timing")):
            with self.subTest(study=study, mode=mode):
                self.assert_worker_error(RuntimeError, "steelix-cuda", "Error: CUDA driver not found",
                                         study=study, mode=mode)
        self.assert_worker_error(RuntimeError, "ort-cpu", "no CUDA-capable device is detected")


if __name__ == "__main__":
    unittest.main(verbosity=2)
