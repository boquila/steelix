"""Batch-one image checks with synthetic results and no native runners."""
from contextlib import redirect_stderr, redirect_stdout
import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.ultralytics import check_cuda as cuda


class CudaDetectors(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = self.root / "1"
        folder.mkdir()
        (folder / "model.onnx").write_bytes(b"graph")
        (folder / "input.bin").write_bytes(b"input")
        (folder / "input-shape.json").write_text("[1,3,1,1]")
        self.case = dict(model="example", batch=1, task="detect", shape=[1, 3, 1, 1],
                         graph=cuda.digest(folder / "model.onnx"), input=cuda.digest(folder / "input.bin"))
        self.binaries = dict(ort="ort-timing", wgpu="steelix-timing", cuda="steelix-cuda-timing")
        self.ref = np.zeros((1, 300, 6), np.float32)
        self.different = self.ref.copy()
        self.different[0, 0, 0] = 1

    def check(self, gpu="GPU", control="version", values=None):
        runs = [({"device": "CPU"}, "version"), ({"device": "CPU"}, control),
                ({"device": "GPU (Vulkan HAL)"}, None), ({"device": f"{gpu} (CUDA)"}, None)]
        outputs = [{"boxes": v} for v in values or [self.ref] * 4]
        with (patch.object(cuda, "launch", side_effect=runs) as launch,
              patch.object(cuda, "read_outputs", side_effect=outputs),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            row = cuda.check(self.case, self.case, self.root, self.binaries, {})
        self.assertEqual([(c.args[1], c.args[3], c.kwargs["control"]) for c in launch.call_args_list],
                         [("ort-timing", "cpu", False), ("ort-timing", "cpu", True),
                          ("steelix-timing", "wgpu", False), ("steelix-cuda-timing", "cuda", False)])
        return row

    def test_requires_matching_gpu_and_cpu_control(self):
        self.assertTrue(self.check()["passed"])
        self.assertFalse(self.check(gpu="other")["passed"])
        self.assertFalse(self.check(control="changed")["passed"])

    def test_preserves_raw_differences_and_requires_independent_evidence(self):
        for control, accepted in ((self.different, True), (self.ref, False)):
            row = self.check(values=[self.ref, control, self.ref, self.different])
            self.assertEqual(row["passed"], accepted)
            self.assertEqual(row["checks"]["cuda"]["outputs"][0]["outside"], 1)

    def test_published_identities_are_verified_before_launch(self):
        archive = self.root / "study.json.gz"
        case = dict(self.case, backend="ort-cpu", mode="verify", images=cuda.REVISION)
        with gzip.open(archive, "wt") as file:
            json.dump({"rows": [{"case": case}]}, file)
        expected = cuda.published_cases(archive)["example"]
        self.assertEqual(expected, self.case)
        for key in ("graph", "input", "shape", "task"):
            with self.assertRaisesRegex(ValueError, "published study"):
                cuda.check({**self.case, key: "changed"}, expected, self.root, self.binaries, {})

    def test_new_exports_require_opt_in_and_the_same_weights_and_input(self):
        case = dict(self.case, model=cuda.IMAGES[0])
        old = dict(case, graph="archived")
        self.assertEqual(cuda.graph_source(case, case, None), {"source": "published"})
        with self.assertRaisesRegex(ValueError, "published study"):
            cuda.graph_source(case, old, None)
        weights = self.root / "models" / (case["model"] + ".pt")
        weights.parent.mkdir()
        weights.write_bytes(b"weights")
        sha = cuda.digest(weights)
        with patch.dict(cuda.FILES, {weights.name: sha}):
            self.assertEqual(cuda.graph_source(case, old, self.root),
                             dict(source="new export", weights=sha, published_graph="archived"))
            for key in ("task", "shape", "batch", "input"):
                with self.assertRaisesRegex(ValueError, "published study"):
                    cuda.graph_source({**case, key: "changed"}, old, self.root)
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Unverified weights"):
                cuda.graph_source(case, old, self.root)
