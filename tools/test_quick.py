"""Quick checks must be isolated from the published release benchmarks."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import quick


def stub_ort():
    ort = Mock(__version__="test")
    ort.get_build_info.return_value = "build 1"
    return ort


class ModelSelection(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()

    def test_names_keep_the_original_resolution_order_and_deduplicate(self):
        names = ["minilm", "yolo26n-seg", "minilm"]
        with patch.object(quick, "select_model", wraps=quick.select_model) as resolve:
            selected = quick.select_models(self.parser, names, [8, 1, 8])
        self.assertEqual(list(selected), [("other", "minilm"), ("suite", "yolo26n-seg")])
        self.assertEqual(resolve.call_count, 2)
        self.assertEqual(selected["other", "minilm"][1], (8, 1))
        shared = quick.select_models(self.parser, [quick.study.SPECIESNET], [2])
        self.assertEqual(list(shared), [("hub", quick.study.SPECIESNET)])

    def test_all_preserves_inputs_and_supported_batches_per_study(self):
        manifest = quick.study.MANIFEST
        studies = {"suite": manifest["suite"], "hub": manifest["models"],
                   "ultralytics": quick.catalog.MODELS, "other": manifest["other"]["models"]}
        selected = quick.select_models(self.parser, [], [1, 2, 4, 8], include_all=True)
        self.assertEqual(len(selected), sum(map(len, studies.values())))
        self.assertEqual(list(selected), [(s, name) for s, models in studies.items() for name in models])
        for (source, name), (path, batches) in selected.items():
            allowed = (1, 4, 8)
            if source == "hub":
                allowed = (1,) if "sample" in studies[source][name] else (1, 2, 4, 8)
            elif source == "other":
                allowed = quick.other.batches(name)
            self.assertEqual(batches, allowed, (source, name))
            self.assertTrue(path.is_absolute())
        self.assertIn(("suite", "yolo26n-seg"), selected)
        self.assertIn(("ultralytics", "yolo26n-seg"), selected)
        self.assertEqual(selected["hub", "age"], ((quick.study.DIRECTORY / "models").resolve(), (1,)))
        self.assertEqual(selected["other", "kokoro"][1], (1,))

    def test_all_filters_unsupported_models_and_scopes_assets(self):
        for source in (None, "hub"):
            selected = quick.select_models(self.parser, [], [2], source, include_all=True)
            self.assertEqual(list(selected), [("hub", name) for name in quick.study.MODELS])
        selected = quick.select_models(self.parser, [], [8, 4, 8], "ultralytics", Path("assets"), include_all=True)
        self.assertEqual(list(selected), [("ultralytics", name) for name in quick.catalog.MODELS])
        self.assertEqual(set(selected.values()), {(Path("assets").resolve(), (8, 4))})

    def test_rejects_empty_conflicting_or_ambiguous_requests(self):
        for names, batches, source, assets, sweep in (
            ([], [1], None, None, False), (["minilm"], [1], None, None, True),
            (["unknown"], [1], None, None, False), (["age"], [1, 4], "hub", None, False),
            (["kokoro"], [8], "other", None, False), ([], [2], "suite", None, True),
            ([], [1], None, "assets", True), ([], [1], "hub", "assets", True),
            (["minilm"], [1], "other", "assets", False),
        ):
            with self.subTest(names=names, source=source), patch("sys.stderr"), self.assertRaises(SystemExit):
                quick.select_models(self.parser, names, batches, source, assets, include_all=sweep)


class QuickCheck(unittest.TestCase):
    def test_reference_cache_invalidates_without_reusing_stale_answers(self):
        ort = stub_ort()
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        compute = Mock(return_value={2: [("z", x), ("a", x.astype(np.uint8))]})
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", onnxruntime=ort):
            path = Path(tmp) / "2" / "model.ort-cpu.npz"
            case = dict(model_sha256="graph", input_sha256="pixels", external_sha256="weights")
            quick.cached_references(Path(tmp), "model", {2: case}, compute)
            with patch("sys.stdout", new_callable=io.StringIO):
                rows = quick.cached_references(Path(tmp), "model", {2: case}, compute)
            for original, cached in zip(compute.return_value[2], rows[2], strict=True):
                self.assertEqual(original[0], cached[0])
                np.testing.assert_array_equal(original[1], cached[1], strict=True)
            compute.assert_called_once_with((2,))
            for field in case:
                case[field] += "-new"
                quick.cached_references(Path(tmp), "model", {2: case}, compute)
            ort.get_build_info.return_value = "build 2"
            quick.cached_references(Path(tmp), "model", {2: case}, compute)
            path.write_bytes(b"partial")
            quick.cached_references(Path(tmp), "model", {2: case}, compute)
            self.assertEqual(compute.call_count, 6)

    def test_build_only_the_incremental_steelix_runner_in_its_own_directory(self):
        with patch.object(quick.subprocess, "run") as build:
            exe = quick.build()
        command = build.call_args.args[0]
        self.assertEqual(command[command.index("--bin") + 1], "steelix-bench")
        self.assertIn("--no-default-features", command)
        self.assertNotIn("--features", command)
        self.assertEqual(command[command.index("--target-dir") + 1], quick.BUILD_CACHE)
        self.assertEqual(build.call_args.kwargs["env"]["CARGO_INCREMENTAL"], "1")
        self.assertTrue(exe.is_relative_to(quick.BUILD_CACHE))
        self.assertFalse(exe.is_relative_to(quick.suite.BUILD_CACHE))

    def test_cuda_is_opt_in_for_both_build_and_execution(self):
        self.assertEqual(quick.study.BACKENDS, ("cpu", "wgpu"))
        with patch.object(quick.subprocess, "run") as build, \
                patch.object(quick, "prepare", return_value=({1: {}}, {1: []})), \
                patch.object(quick, "check", return_value=(True, [])), \
                patch.object(quick.suite, "launch") as run, patch("sys.stdout", new_callable=io.StringIO) as out:
            run.return_value = dict(device="RTX (CUDA)", load_ns=100, elapsed_ns=1e9, latency_ns=[1e6]), None
            self.assertEqual(quick.main([quick.study.SPECIESNET, "--backend", "cuda"]), 0)
            command = build.call_args.args[0]
            self.assertIn("--no-default-features", command)
            self.assertEqual(command[command.index("--features") + 1], "cuda")
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[3], "cuda")
            self.assertIn("CUDA RTX", out.getvalue())
            self.assertNotIn("WGPU", out.getvalue())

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
            cache = Path(tmp) / "suite" / name
            work = cache / "4"
            work.mkdir(parents=True)
            (work / "outputs.json").write_text('[["Identity:0", [4, 2498]]]')
            run.return_value = dict(device="Vulkan", load_ns=100, elapsed_ns=1e9, latency_ns=[1e6] * quick.RUNS), None
            args = [name, "--batch", "4", "--backend", "cpu"]
            scores.tofile(work / "out0.bin")
            self.assertEqual(quick.main(args), 0)
            self.assertEqual(stage.call_args.kwargs, dict(batches=(4,), cache=cache, link=True))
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
            predict.assert_called_once_with((4,))

    def test_multiple_batches_share_one_build_and_only_fill_missing_answers(self):
        name = quick.study.SPECIESNET
        models = json.loads((quick.study.ROOT / "docs/performance-comparison.json").read_bytes())["models"]
        inputs = next(m["inputs"] for m in models if m["model"] == name)
        predict = Mock(return_value=({b: [np.zeros(b)] for b in (1, 4, 8)}, ["out"]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(quick, "CACHE", Path(tmp)), \
                patch.object(quick, "build") as build, patch.object(quick.suite, "stage") as stage, \
                patch.dict("sys.modules", onnxruntime=stub_ort()), \
                patch.object(quick.suite, "launch") as run, patch.object(quick, "check") as check, \
                patch("sys.stdout", new_callable=io.StringIO):
            run.return_value = dict(device="Vulkan", load_ns=100, elapsed_ns=1e9, latency_ns=[1e6] * quick.RUNS), None
            stage.return_value = {4: inputs["4"]}, predict
            check.return_value = True, []
            self.assertEqual(quick.main(["--batch", "4", name]), 0)
            predict.reset_mock()
            run.reset_mock()
            build.reset_mock()
            stage.return_value = {b: inputs[str(b)] for b in (8, 4, 1)}, predict
            check.side_effect = [(b != 4, []) for b in (8, 4, 1) for _ in range(2)]
            self.assertEqual(quick.main([name, "--batches", "8", "4", "1", "4"]), 1)
            build.assert_called_once_with()
            self.assertEqual(stage.call_args.kwargs["batches"], (8, 4, 1))
            predict.assert_called_once_with((8, 1))
            self.assertEqual([(c.args[2], c.args[3]) for c in run.call_args_list],
                             [(b, d) for b in (8, 4, 1) for d in quick.study.BACKENDS])
            for call in check.call_args_list:
                self.assertEqual(len(call.args[-1][0][1]), call.args[2])

    def test_batch_and_asset_directory_select_the_right_graph_for_shared_names(self):
        with patch.object(quick, "build"), patch.object(quick, "prepare") as prepare, \
                patch.dict("sys.modules", onnxruntime=stub_ort()), \
                patch.object(quick, "check", return_value=(True, [])), \
                patch.object(quick.suite, "launch") as run, patch("sys.stdout", new_callable=io.StringIO):
            prepare.return_value = {1: {}, 2: {}}, {1: [], 2: []}
            run.return_value = dict(device="Vulkan", load_ns=100, elapsed_ns=1e9, latency_ns=[1e6] * quick.RUNS), None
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
                case = quick.stage_hub(name, (1, 4), work)[4]
                self.assertEqual(case["shape"], [4, *dims[1:]])
                self.assertEqual(dims[0], 1)
                self.assertEqual(case["input_sha256"], quick.study.digest(work / "4/input.bin"))
                self.assertEqual((work / "4/model.onnx").read_bytes(), path.read_bytes())
            with patch.object(Path, "hardlink_to", side_effect=OSError):
                quick.stage_hub("audio", (1, 4), work)
            self.assertEqual((models / "image.onnx").read_bytes(), b"image")
            self.assertEqual((work / "4/model.onnx").read_bytes(), b"audio")
            (models / "audio.onnx").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "study.json"):
                quick.stage_hub("audio", (1, 4), work)

    def test_prepared_hub_sample_runs_whole_and_reuses_reference(self):
        ort = stub_ort()
        ref = ort.InferenceSession.return_value
        ref.get_inputs.return_value = [SimpleNamespace(name="xyz")]
        ref.get_outputs.return_value = [SimpleNamespace(name="logits")]
        scores = np.array([0.5, 0.50001], np.float32)
        ref.run.return_value = [scores]
        xyz = np.arange(6, dtype=np.float32).reshape(2, 3)
        with tempfile.TemporaryDirectory() as tmp, patch.object(quick, "CACHE", Path(tmp) / "quick"), \
                patch.object(quick, "build") as build, patch.dict("sys.modules", onnxruntime=ort), \
                patch.object(quick.suite, "launch") as run, patch("sys.stdout", new_callable=io.StringIO):
            root = Path(tmp)
            graph, sample = root / "example.onnx", root / "xyz.npy"
            graph.write_bytes(b"graph")
            np.save(sample, xyz)
            spec = dict(source=graph.name, sha256=quick.study.digest(graph), sample="xyz")
            case = dict(file=sample.name, sha256=quick.study.digest(sample), shape=[2, 3],
                        input_sha256=sha256(xyz.tobytes()).hexdigest())
            work = quick.CACHE / "hub/example/1"
            work.mkdir(parents=True)
            (work / "outputs.json").write_text('[["logits", [2]]]')
            run.return_value = dict(load_ns=100, elapsed_ns=1e9, latency_ns=[1e6]), None
            args = ["example", "--study", "hub", "--dir", tmp, "--backend", "cpu"]
            with patch.dict(quick.study.PROFILE_MODELS, example=spec), \
                    patch.dict(quick.study.MANIFEST["models"], example=spec), \
                    patch.dict(quick.study.MANIFEST["samples"], xyz=case):
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    quick.main([*args, "--batch", "4"])
                build.assert_not_called()
                scores.tofile(work / "out0.bin")
                self.assertEqual(quick.main(args), 0)
                self.assertTrue((work / "unbatched").exists())
                scores[::-1].tofile(work / "out0.bin")
                self.assertEqual(quick.main(args), 1)
                ref.run.assert_called_once()
                np.testing.assert_array_equal(ref.run.call_args.args[1]["xyz"], xyz)

    def test_pinned_suite_links_never_receive_another_graph(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(quick.suite.PINNED_MODELS, {}), \
                patch.object(quick.suite, "samples", return_value=(np.ones((4, 8)), ["a"] * 4)):
            root, work = Path(tmp), Path(tmp) / "work"
            paths = Mock(models=root)
            for name in ("first", "second"):
                path = root / f"{name}.onnx"
                path.write_bytes(name.encode())
                quick.suite.PINNED_MODELS[name] = dict(sha256=quick.study.digest(path))
            for link in (False, True):
                with patch.object(quick.suite, "file_digest", wraps=quick.study.digest) as digest:
                    quick.suite.stage("first", paths, batches=(1, 4), cache=work, link=True)
                    digest.assert_called_once_with(root / "first.onnx")
                quick.suite.stage("second", paths, batches=(1,), cache=work, link=link)
                self.assertEqual((root / "first.onnx").read_bytes(), b"first")
                self.assertEqual((work / "1/model.onnx").read_bytes(), b"second")
                self.assertEqual((work / "4/model.onnx").read_bytes(), b"first")
            (root / "model.onnx").write_bytes(b"text")
            (root / "model.onnx_data").write_bytes(b"weights")
            tokens = np.ones((4, 128), dtype=np.int64)
            with patch.object(quick.suite, "verify_gemma"), \
                    patch("text_inputs.text_inputs", return_value=(tokens, tokens, ["a"] * 4)):
                quick.suite.stage_text(root, (4,), work)
            self.assertEqual((root / "first.onnx").read_bytes(), b"first")
            self.assertEqual((work / "4/model.onnx").read_bytes(), b"text")
            (root / "first.onnx").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "study.json"):
                quick.suite.stage("first", paths, cache=work, link=True)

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
