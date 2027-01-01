"""Backend selection, application checks and local graph outputs without hardware."""
import os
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

    def test_hub_detector_decisions_within_element_tolerance(self):
        for model in ("yolov11n", "yolo11n-seg"):
            case = dict(study="hub", model=model, batch=1)
            channels = 84 if model == "yolov11n" else 116
            ref = np.zeros((1, channels, 8400), dtype=np.float32)
            ref[0, 4, 0] = .00099
            ref[0, 4:6, 1] = [.5, .49999]
            if channels == 116:
                ref[0, 84, :] = .9  # Mask coefficients are not class scores.
            actual = ref.copy()
            actual[0, 4, 0] = .00101
            actual[0, 5, 1] = .50001
            row, = runner.differences(case, {"output0": actual}, {"output0": ref})
            self.assertEqual(row["outside"], 0)
            self.assertEqual(row["threshold_crossings"], 1)
            self.assertEqual(row["changed_decisions"], 1)
            self.assertTrue(runner.differs(case, {"outputs": [row]}))
            self.assertIsNone(runner.hub_detector(dict(case, study="local")))
            with self.assertRaisesRegex(ValueError, "shape"):
                runner.differences(case, {"output0": actual[:, :, :1]}, {"output0": ref[:, :, :1]})

    def test_hub_objectness_weights_class_confidence(self):
        case = dict(study="hub", model="MDv1000-spruce", batch=1)
        ref = np.zeros((1, 25200, 8), dtype=np.float32)
        ref[0, 0, 4:6] = [.00199, .5]
        actual = ref.copy()
        actual[0, 0, 4] = .00201
        row, = runner.differences(case, {"output0": actual}, {"output0": ref})
        self.assertEqual(row["outside"], 0)
        self.assertEqual(row["threshold_crossings"], 1)
        self.assertTrue(runner.differs(case, {"outputs": [row]}))

    def test_fresh_verify_clears_previous_worker_outputs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "run_child") as child:
            work = self.args.shaders = self.args.bundle = Path(tmp)
            child.return_value = SimpleNamespace(returncode=1, stderr=b"test worker"), None
            for study, mode in (("local", "local-fp32"), ("hub", "1")):
                for filename in ("outputs.json", "out0.bin", "out11.bin", "input.bin"):
                    (work / filename).touch()
                with self.assertRaisesRegex(RuntimeError, "test worker"):
                    runner._run({"study": study}, "ort-cpu", "verify", 1, 1, work, self.args, {})
                self.assertEqual(child.call_args.args[1]["SAVE_OUTPUTS"], mode)
                self.assertEqual(list(work.iterdir()), [work / "input.bin"])

    def test_cuda_environment_with_no_path(self):
        with patch.dict(os.environ, {}, clear=True):
            env = runner.child_env("runners", "steelix-cuda")
            if os.name == "nt":
                self.assertEqual(env["PATH"], "cuda")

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
