"""Backend selection, application checks and local graph outputs without hardware."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reuse
import runner


class SelectedWorkers(unittest.TestCase):
    def setUp(self):
        self.gpu = dict(name="Test GPU", type="discrete")
        self.args = SimpleNamespace(threads=1, runs=1, trials=1, warmup=1, timing_only=True,
                                    hardware=dict(cuda=self.gpu, adapters=[self.gpu]),
                                    cpu_isa="auto", expect_gpu=None, allow_software=False)

    def test_application_uses_only_selected_adapters(self):
        self.args.sides = []
        with self.assertRaisesRegex(ValueError, "at least one"):
            runner.routes({}, self.args)
        for api in ("Vulkan", "Metal"):
            with patch.object(runner, "API", api):
                graphics = f"steelix-{api.lower()}"
                for selected, expected in (
                    (["steelix-cuda"], []),
                    (["ort-cpu", f"ort-{api.lower()}"], []),
                    (["steelix-cpu", "ort-cuda"], ["cpu", "steelix-cpu"]),
                    ([graphics], ["cpu", "steelix-wgpu"]),
                    ([graphics, "steelix-cpu"], ["cpu", "steelix-cpu", "steelix-wgpu"]),
                ):
                    self.args.sides = selected
                    self.assertEqual(runner.routes({}, self.args), selected)
                    self.assertEqual(runner.application_sides({}, self.args), expected)
                    if not expected:
                        self.assertEqual(runner.application({}, None, None, self.args), {})

    @patch.object(runner, "API", "Vulkan")
    def test_resume_graphics_application_without_cpu_adapter(self):
        self.args.sides = ["steelix-vulkan"]
        case = dict(study="ultralytics", batch=1, app="app")
        trial = dict(device="Test GPU (Vulkan)", elapsed_ns=2, latency_ns=[2], load_ns=1, load_first_ns=3)
        measurements = dict(timing=[trial], summary=runner.summarize([trial], 1))
        checks = {"ort-cpu": dict(device="CPU", outputs=[{}]),
                  "steelix-vulkan": dict(device=trial["device"], outputs=[{}])}
        result = dict(case=case, checks=checks, different=False, adapter=self.gpu,
                      settings=runner.settings(case, self.args), measurements={"steelix-vulkan": measurements},
                      throughput_ratios={}, application={"cpu": {"batch": 1}, "steelix-wgpu": {"batch": 1}})
        self.assertTrue(runner.complete(result, self.args))
        del result["application"]["steelix-wgpu"]
        self.assertFalse(runner.complete(result, self.args))

    def test_local_output_names_do_not_infer_model_semantics(self):
        case = dict(study="local", model="silero-vad", batch=1)
        outputs = {"logits": np.array(1.), "last_hidden_state": np.empty((1, 0)), "waveform": np.array([0.])}
        rows = runner.differences(case, outputs, outputs)
        self.assertEqual([row["shape"] for row in rows], [[], [1, 0], [1]])
        self.assertTrue(all(row["mean_abs"] == 0 and row["outside"] == 0 for row in rows))
        changed = runner.differences(case, dict(outputs, logits=np.array(2.)), outputs)
        self.assertTrue(runner.differs(case, dict(outputs=changed)))
        with self.assertRaisesRegex(ValueError, "Invalid output"):
            runner.differences(case, dict(outputs, logits=np.array([1.])), outputs)
        reference = {"x": np.array([[.5]])}
        changed = {"x": np.array([[.49999]])}
        self.assertFalse(runner.differs(case, dict(outputs=runner.differences(case, changed, reference))))
        catalog = dict(case, study="other")
        self.assertTrue(runner.differs(catalog, dict(outputs=runner.differences(catalog, changed, reference))))

    def test_unsupported_steelix_cuda_stays_cached_when_adding_cpu(self):
        args = self.args
        args.sides = ["steelix-cuda"]
        case = dict(study="local", model="example", batch=1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "_run") as worker:
            args.cache = args.bundle = work = Path(tmp)
            files = {runner.worker(s, "timing", args).relative_to(work).as_posix(): s
                     for s in ("steelix-cuda", "ort-cpu", "steelix-cpu")}
            args.build = dict(revision="test", files_sha256=files)
            (work / "outputs.json").write_text('[["y",[1]]]')
            np.array([1.], dtype="<f4").tofile(work / "out0.bin")
            cpu = dict(device="CPU", load_ns=1, load_first_ns=3, elapsed_ns=2, latency_ns=[2])
            steelix = dict(cpu, cpu_isa="generic")
            worker.side_effect = [cpu, runner.Unsupported("operation unavailable"), steelix, steelix.copy()]
            with reuse.session(args):
                first = runner.measure(case, work, args, 0)
                self.assertEqual(first["measurements"], {})
                self.assertEqual(first["unsupported"], {"steelix-cuda": "operation unavailable"})
                args.sides.append("steelix-cpu")
                second = runner.measure(case, work, args, 0)
                self.assertEqual(second["unsupported"], first["unsupported"])
                self.assertEqual(list(second["measurements"]), ["steelix-cpu"])
                self.assertEqual(second["throughput_ratios"], {})
                self.assertFalse(runner.complete(second | {"case": case}, args))
                self.assertEqual([c.args[1:3] for c in worker.call_args_list], [
                    ("ort-cpu", "verify"), ("steelix-cuda", "verify"),
                    ("steelix-cpu", "verify"), ("steelix-cpu", "timing")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
