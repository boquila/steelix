"""Verify model preparation offline and tie published results to the study manifest."""

import io
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

import benchmark_performance
import study
from text_inputs import PASSAGES, TEXT_HASHES, text_inputs

DOCS = Path(__file__).resolve().parents[1] / "docs"


class StageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "staged" / "graph.onnx"
        self.graph = b"graph\x00\xff"
        self.spec = {
            "source": "https://example.invalid/models/graph.onnx",
            "sha256": sha256(self.graph).hexdigest(),
        }
        self.fetch = self.enterContext(patch("study.urllib.request.urlopen"))

    def test_whole_file_and_verified_cache(self):
        self.fetch.return_value = io.BytesIO(self.graph)
        study.stage(self.spec, self.dest)
        self.assertEqual(self.dest.read_bytes(), self.graph)
        study.stage(self.spec, self.dest)
        self.fetch.assert_called_once()

    def test_suite_stages_the_models_in_the_study_manifest(self):
        self.assertNotIn(study.GEMMA, study.MODELS)
        with patch("study.stage") as stage, patch("builtins.print"):
            study.main(["--suite", "--source", str(self.root)])
        self.assertEqual(
            [call.args[1] for call in stage.call_args_list],
            [
                study.DIRECTORY / "models/SpeciesNetv4.0.0a.onnx",
                study.DIRECTORY / "models/dinov3-vits16.onnx",
                study.DIRECTORY / "models/perch-v2.onnx",
                study.SUITE / "yolo26n-seg.pt",
                study.GEMMA_DIR / "model.onnx",
                study.GEMMA_DIR / "model.onnx_data",
                study.GEMMA_DIR / "tokenizer.json",
                *(
                    study.DIRECTORY / "assets" / name
                    for name in study.MANIFEST["assets"]
                ),
            ],
        )
        for call in stage.call_args_list:
            self.assertEqual(call.args[2], [self.root])

    def test_graph_external_weights_and_tokenizer_are_rechecked(self):
        for name in study.GEMMA_FILES:
            (self.root / name).write_bytes(self.graph)
        with patch.dict(study.GEMMA_FILES, dict.fromkeys(study.GEMMA_FILES, self.spec)):
            study.verify_gemma(self.root)
            for name in study.GEMMA_FILES:
                file = self.root / name
                file.write_bytes(b"changed")
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                    if name == "tokenizer.json":
                        text_inputs(self.root, 1)
                    else:
                        study.verify_gemma(self.root)
                file.write_bytes(self.graph)

    def test_passages_are_prompted_and_padded_without_truncation(self):
        (self.root / "tokenizer.json").write_bytes(self.graph)
        module = Mock()
        tokenizer = module.Tokenizer.from_file.return_value
        tokenizer.encode.return_value = Namespace(
            ids=[2, 9, 1] + [0] * 125, attention_mask=[1] * 3 + [0] * 125
        )
        with (
            patch.dict(sys.modules, tokenizers=module),
            patch.dict(study.GEMMA_FILES, {"tokenizer.json": self.spec}),
        ):
            ids, mask, names = text_inputs(self.root, 8)
            self.assertEqual(names, list(PASSAGES))
            self.assertEqual(
                [call.args[0] for call in tokenizer.encode.call_args_list],
                ["title: none | text: " + text for text in PASSAGES.values()],
            )
            tokenizer.enable_padding.assert_called_once_with(
                length=128, direction="right", pad_id=0, pad_token="<pad>"
            )
            for array in (ids, mask):
                self.assertEqual(array.shape, (8, 128))
                self.assertEqual(array.dtype, "int64")
            self.assertEqual(ids[0, :4].tolist(), [2, 9, 1, 0])
            self.assertEqual(mask[0, :4].tolist(), [1, 1, 1, 0])
            tokenizer.encode.return_value.ids.append(1)
            with self.assertRaisesRegex(ValueError, "128 tokens"):
                text_inputs(self.root, 1)

    def test_graph_digest_is_checked_again_after_staging(self):
        for model in (study.SPECIESNET, "dinov3-vits16", "perch-v2"):
            path = self.root / f"{model}.onnx"
            path.write_bytes(b"changed")
            with (
                self.subTest(model=model),
                self.assertRaisesRegex(ValueError, "study.json"),
            ):
                benchmark_performance.prepare(model, Namespace(models=self.root))

    def test_custom_source_media_are_pinned_to_the_same_files(self):
        for model, first in (
            (study.SPECIESNET, "img.jpg"),
            ("dinov3-vits16", "img.jpg"),
            ("yolo26n-seg", "img.jpg"),
            ("perch-v2", "bird.mp3"),
        ):
            (self.root / first).write_bytes(b"changed")
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, first):
                benchmark_performance.samples(model, self.root)

    def test_classifier_uses_channel_last_images_and_horizontal_flips(self):
        import numpy as np
        from PIL import Image

        image = Image.new("RGB", (480, 480), "red")
        image.paste("blue", (240, 0, 480, 480))
        for path in study.PHOTOS:
            (self.root / path).parent.mkdir(exist_ok=True, parents=True)
            image.save(self.root / path, format="PNG")
        with patch("benchmark_performance.verify_assets"):
            inputs, names = benchmark_performance.samples(study.SPECIESNET, self.root)
            small, sources = benchmark_performance.samples(study.SPECIESNET, self.root, 1)
        np.testing.assert_array_equal(small, inputs[:1])
        self.assertEqual(sources, names[:1])
        self.assertEqual(inputs.shape, (8, 480, 480, 3))
        self.assertEqual(inputs.dtype, np.float32)
        self.assertEqual(len(set(names)), 8)
        np.testing.assert_array_equal(inputs[0, 0, 0], [1, 0, 0])
        np.testing.assert_array_equal(inputs[0, -1, -1], [0, 0, 1])
        np.testing.assert_array_equal(inputs[4:], inputs[:4, :, ::-1])

    def test_single_clip_uses_only_the_first_audio_decoder(self):
        import numpy as np

        clip = np.zeros(160000, dtype="<f4")
        with patch("benchmark_performance.verify_assets"), patch(
            "benchmark_performance.subprocess.check_output", return_value=clip.tobytes()
        ) as decode:
            x, names = benchmark_performance.samples("perch-v2", self.root, 1)
        decode.assert_called_once()
        np.testing.assert_array_equal(x, clip[None])
        self.assertEqual(names, ["bird.mp3 @ 0s"])

    def test_ort_build_ignores_provider_warnings(self):
        version = "ORT Build Info: git-branch=rel-1.31.0"
        self.assertEqual(study.ort_build(f"warning\n{version}\nother"), version)
        with self.assertRaisesRegex(ValueError, "ORT build"):
            study.ort_build("warning")

    def test_identity_tracks_backend_libraries_and_reference(self):
        library = self.root / "webgpu_dawn.dll"
        library.write_bytes(b"first")
        runtime = Namespace(__version__="1.0")
        with (
            patch.dict(sys.modules, onnxruntime=runtime),
            patch.dict(os.environ, WGPU_BACKEND="vulkan"),
        ):
            first = study.host_identity(self.root)
            self.assertEqual(first["reference"], "1.0")
            self.assertIn("affinity_disabled", first)
            self.assertEqual(first["wgpu_backend"], "vulkan")
            self.assertEqual(first["libraries"], {library.name: study.digest(library)})
            library.write_bytes(b"second")
            self.assertNotEqual(first, study.host_identity(self.root))

    def test_local_archive_extracts_only_the_pinned_range(self):
        header = b"header" + bytes(1 << 20)
        graph = bytes(1 << 20) + self.graph
        (self.root / "bundle.bin").write_bytes(header + graph + b"other data")
        spec = {
            "source": "https://example.invalid/bundle.bin",
            "offset": len(header),
            "length": len(graph),
            "sha256": sha256(graph).hexdigest(),
        }
        study.stage(spec, self.dest, [self.root / "missing", self.root])
        self.assertEqual(self.dest.read_bytes(), graph)
        self.fetch.assert_not_called()

    def test_existing_unverified_file_is_never_replaced(self):
        self.dest.parent.mkdir()
        self.dest.write_bytes(b"local changes")
        with self.assertRaises(ValueError):
            study.stage(self.spec, self.dest)
        self.assertEqual(self.dest.read_bytes(), b"local changes")
        self.fetch.assert_not_called()

    def test_bad_checksum_and_truncated_ranges_leave_no_partial_file(self):
        for contents, options in [
            (b"changed", {}),
            (b"short", {"offset": 6, "length": len(self.graph)}),
            (b"!" + self.graph, {"offset": 1, "length": len(self.graph) + 1}),
            (b"!changed", {"offset": 1, "length": len(self.graph)}),
        ]:
            with self.subTest(contents=contents):
                self.fetch.return_value = io.BytesIO(contents)
                with self.assertRaises(ValueError):
                    study.stage(self.spec | options, self.dest)
                self.assertFalse(self.dest.exists())
                self.assertEqual(list(self.dest.parent.iterdir()), [])


class StudyCoverageTests(unittest.TestCase):
    def test_saved_graphs_and_input_shapes_match_manifest(self):
        records = json.loads((DOCS / "hub-results.json").read_bytes())
        self.assertEqual(set(records), set(study.MODELS))
        self.assertEqual(
            {name for name, row in records.items() if row.get("photo_checks")},
            study.PHOTO_MODELS,
        )
        for name, spec in study.MODELS.items():
            with self.subTest(model=name):
                self.assertEqual(records[name]["sha256"], spec["sha256"])
                self.assertEqual(records[name]["shape"], spec["shape"])

    def test_performance_suite_uses_pinned_graphs_and_media(self):
        suite = json.loads((DOCS / "performance-comparison.json").read_bytes())
        media = set()
        for model in suite["models"]:
            for inputs in model["inputs"].values():
                if model["model"] == study.GEMMA:
                    batch = len(inputs["samples"])
                    self.assertEqual(inputs["samples"], list(PASSAGES)[:batch])
                    self.assertEqual(inputs["shape"], [batch, 128])
                    self.assertEqual(inputs["input_sha256"], TEXT_HASHES[batch])
                    self.assertEqual(
                        inputs["model_sha256"],
                        study.GEMMA_FILES["model.onnx"]["sha256"],
                    )
                    continue
                # YOLO26n-seg is exported separately for this benchmark.
                if model["model"] != "yolo26n-seg":
                    spec = study.MODELS[model["model"]]
                    self.assertEqual(inputs["model_sha256"], spec["sha256"])
                    self.assertEqual(inputs["shape"][1:], spec["shape"][1:])
                for sample in inputs["samples"]:
                    media.add(sample.removesuffix(" (horizontal flip)").split(" @ ")[0])
        self.assertEqual(media, set(study.MANIFEST["assets"]))
