"""Quick checks must be isolated from the published release benchmarks."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import quick


def stub_ort():
    ort = Mock(__version__="test")
    ort.get_build_info.return_value = "build 1"
    return ort


class QuickCheck(unittest.TestCase):
    def test_reference_cache_invalidates_without_reusing_stale_answers(self):
        ort = stub_ort()
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        compute = Mock(return_value=[("z", x), ("a", x.astype(np.uint8))])
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", onnxruntime=ort):
            path = Path(tmp) / "reference.npz"
            case = dict(model_sha256="graph", input_sha256="pixels", external_sha256="weights")
            quick.cached_reference(path, case, compute)
            with patch("sys.stdout", new_callable=io.StringIO):
                rows = quick.cached_reference(path, case, compute)
            for original, cached in zip(compute.return_value, rows, strict=True):
                self.assertEqual(original[0], cached[0])
                np.testing.assert_array_equal(original[1], cached[1], strict=True)
            compute.assert_called_once_with()
            for field in case:
                case[field] += "-new"
                quick.cached_reference(path, case, compute)
            ort.get_build_info.return_value = "build 2"
            quick.cached_reference(path, case, compute)
            path.write_bytes(b"partial")
            quick.cached_reference(path, case, compute)
            self.assertEqual(compute.call_count, 6)

    def test_build_only_the_incremental_steelix_runner_in_its_own_directory(self):
        with patch.object(quick.subprocess, "run") as build:
            exe = quick.build()
        command = build.call_args.args[0]
        self.assertEqual(command[command.index("--bin") + 1], "steelix-bench")
        self.assertIn("--no-default-features", command)
        self.assertEqual(command[command.index("--target-dir") + 1], quick.CACHE)
        self.assertEqual(build.call_args.kwargs["env"]["CARGO_INCREMENTAL"], "1")
        self.assertTrue(exe.is_relative_to(quick.CACHE))
        self.assertFalse(exe.is_relative_to(quick.suite.CACHE))

    def test_probe_skips_allocation_builds_without_changing_full_runs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(quick.subprocess, "run") as cargo, \
                patch.object(quick.suite.heap_counts, "runtime", return_value=None) as detect:
            cache = Path(tmp)
            (cache / "release").mkdir()
            for runtime in quick.suite.RUNTIMES:
                suffix = ".exe" if quick.os.name == "nt" else ""
                (cache / "release" / (runtime + "-bench" + suffix)).touch()
            probe = quick.suite.build(cache, timing_only=True)
            detect.assert_not_called()
            self.assertEqual(cargo.call_count, 1)
            self.assertEqual({mode for _, mode in probe}, {"timing"})
            full = quick.suite.build(cache)
            self.assertEqual(cargo.call_count, 3)
            self.assertEqual({mode for _, mode in full}, {"timing", "allocations"})

    def test_one_batch_checks_the_top_class_and_counts_inputs(self):
        name = quick.study.SPECIESNET
        models = json.loads((quick.study.ROOT / "docs/performance-comparison.json").read_bytes())["models"]
        source = next(m for m in models if m["model"] == name)["inputs"]["4"]
        scores = np.zeros((4, 2498), np.float32)
        scores[:, :2] = [0.50001, 0.49999]
        with tempfile.TemporaryDirectory() as tmp, patch.object(quick, "CACHE", Path(tmp)), \
                patch.object(quick, "build"), patch.object(quick.suite, "stage") as stage, \
                patch.dict("sys.modules", onnxruntime=stub_ort()), \
                patch.object(quick.suite, "launch") as run, patch("sys.stdout", new_callable=io.StringIO) as out:
            predict = Mock(return_value=({4: [scores]}, ["Identity:0"]))
            stage.return_value = {4: source}, predict
            cache = Path(tmp) / "suite"
            work = cache / "4"
            work.mkdir(parents=True)
            (work / "outputs.json").write_text('[["Identity:0", [4, 2498]]]')
            run.return_value = dict(load_ns=100, elapsed_ns=1e9, latency_ns=[1e6] * quick.RUNS), None
            args = [name, "--batch", "4", "--backend", "cpu"]
            scores.tofile(work / "out0.bin")
            self.assertEqual(quick.main(args), 0)
            self.assertEqual(stage.call_args.kwargs, dict(batches=(4,), cache=cache))
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.kwargs["cache"], cache)
            self.assertTrue(run.call_args.kwargs["save"])
            self.assertIn(f"{4 * quick.RUNS:.1f} inputs/s", out.getvalue())
            changed = scores.copy()
            changed[0, :2] = scores[0, 1::-1]
            changed.tofile(work / "out0.bin")
            self.assertEqual(quick.main(args), 1)
            self.assertIn("outputs differ", out.getvalue())
            self.assertEqual(run.call_count, 2)
            predict.assert_called_once_with()

    def test_batch_and_asset_directory_select_the_right_graph_for_shared_names(self):
        with patch.object(quick, "build"), patch.object(quick, "prepare") as prepare, \
                patch.dict("sys.modules", onnxruntime=stub_ort()), \
                patch.object(quick.suite, "launch") as run, patch("sys.stdout", new_callable=io.StringIO):
            prepare.return_value.return_value = True, []
            run.return_value = dict(load_ns=100, elapsed_ns=1e9, latency_ns=[1e6] * quick.RUNS), None
            self.assertEqual(quick.main([quick.study.SPECIESNET, "--batch", "2", "--backend", "cpu"]), 0)
            self.assertEqual(prepare.call_args.args[0], "hub")
            args = ["yolo26n-seg", "--dir", "assets", "--backend", "cpu"]
            self.assertEqual(quick.main(args), 0)
            self.assertEqual(prepare.call_args.args[0], "ultralytics")
            self.assertEqual(prepare.call_args.args[-1], Path("assets").resolve())
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                quick.main([*args, "--study", "suite"])

    def test_quick_hub_inputs_are_pinned_without_reparsing_or_overwriting_models(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(quick.study, "DIRECTORY", Path(tmp)), \
                patch.dict(quick.study.MODELS, {}):
            models, work = Path(tmp) / "models", Path(tmp) / "work"
            models.mkdir()
            work.mkdir()
            for name, dims in [("audio", [1, 8]), ("image", [1, 3, 5, 5])]:
                path = models / f"{name}.onnx"
                path.write_bytes(name.encode())
                quick.study.MODELS[name] = dict(shape=dims, sha256=quick.study.digest(path))
                case = quick.stage_hub(name, 4, work)
                self.assertEqual(case["shape"], [4, *dims[1:]])
                self.assertEqual(dims[0], 1)
                self.assertEqual(case["input_sha256"], quick.study.digest(work / "input.bin"))
                self.assertEqual((work / "model.onnx").read_bytes(), path.read_bytes())
            with patch.object(Path, "hardlink_to", side_effect=OSError):
                quick.stage_hub("audio", 1, work)
            self.assertEqual((models / "image.onnx").read_bytes(), b"image")
            self.assertEqual((work / "model.onnx").read_bytes(), b"audio")
            (models / "audio.onnx").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "study.json"):
                quick.stage_hub("audio", 1, work)

    def test_static_export_reference_receives_one_whole_batch(self):
        ort = Mock(__version__="test")
        ref = ort.InferenceSession.return_value
        ref.get_inputs.return_value = ref.get_outputs.return_value = [Mock()]
        ref.run.return_value = [np.zeros((4, 300, 6), np.float32)]
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", onnxruntime=ort):
            x = np.arange(20, dtype=np.float32).reshape(4, 5)
            x.tofile(Path(tmp) / "input.bin")
            quick.hub.reference(Path(tmp), x.shape, joint=True, control=True)
            self.assertEqual(ref.run.call_count, 2)
            for call in ref.run.call_args_list:
                np.testing.assert_array_equal(next(iter(call.args[1].values())), x)
