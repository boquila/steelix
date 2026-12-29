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


class PublishedCudaDetectors(unittest.TestCase):
    def test_published_detector_checks(self):
        docs = cuda.REPO / "docs"
        data = json.loads((docs / "cuda-detectors.json").read_bytes())
        with gzip.open(docs / "cuda-development.json.gz") as file:
            progress = json.load(file)["progress"]
        config = progress["config"]
        vulkan, = {c["checks"]["wgpu"]["device"] for c in progress["cases"]}
        self.assertEqual(data["checkout_head"], config["revisions"]["current"])
        self.assertEqual(data["threads"], config["reference"][0])
        self.assertEqual(data["gpu"], cuda.hardware_name(vulkan))
        self.assertEqual(set(data["binaries"]), {"ort", "wgpu", "cuda"})
        for backend in ("wgpu", "cuda"):
            self.assertEqual(data["binaries"][backend], config["sha256"][backend])
        self.assertRegex(data["binaries"]["ort"], r"^[0-9a-f]{64}$")
        study = json.loads((docs / "performance-comparison.json").read_bytes())
        for model in study["models"]:
            if model["revision"] != data["checkout_head"]:
                continue
            self.assertEqual(data["ort"], model["ort_build"])
            self.assertEqual(data["binaries"]["ort"], model["binaries"]["ort-timing"])
        self.assertEqual(data["cpu_optimization"], dict(ref="enabled", control="disabled"))
        self.assertEqual(data["expected_images_revision"], cuda.REVISION)
        self.assertFalse(data["allow_new_exports"])
        expected = cuda.published_cases(cuda.ARCHIVE)
        names = "yolo26n yolo26n-seg rtdetr-l yolo26n-pose yolo26n-obb yolo26n-cls yolo26n-sem yolo26n-depth".split()
        self.assertCountEqual([row["case"]["model"] for row in data["cases"]], names)
        for row in data["cases"]:
            case, checks = row["case"], row["checks"]
            self.assertEqual(case, expected[case["model"]])
            self.assertEqual((row["source"], row["passed"]), ("published", True))
            self.assertEqual(set(checks), {"ref", "control", "wgpu", "cuda"})
            signature = cuda.records.validate_outputs(checks["ref"]["outputs"], 1, case["task"])
            self.assertFalse(any(o["outside"] for o in checks["ref"]["outputs"]))
            for label, check in checks.items():
                self.assertEqual(cuda.records.validate_outputs(check["outputs"], 1, case["task"]), signature)
                self.assertFalse(any(cuda.accuracy.decision_changes(o) for o in check["outputs"]))
                if label in ("ref", "control"):
                    self.assertEqual(check["device"], "CPU")
                    continue
                device = data["gpu"] + " (CUDA)" if label == "cuda" else vulkan
                self.assertEqual(check["device"], device)
                quality = cuda.records.quality({("verify", 1): check, ("control", 1): checks["control"]})
                self.assertIn(quality, cuda.ACCEPTED)
                self.assertEqual(check["quality"], quality)

    def test_published_detector_plot(self):
        from xml.etree import ElementTree

        docs = cuda.REPO / "docs"
        data = json.loads((docs / "cuda-detectors.json").read_bytes())
        svg = ElementTree.parse(docs / "assets/cuda-detectors.svg")
        labels = [node.text for node in svg.findall("{*}g/{*}text")]
        description = svg.findtext("{*}desc")
        self.assertIn(f"Steelix {data['checkout_head'][:8]}", labels)
        detectors = {}
        for row in data["cases"]:
            outputs = {key: check["outputs"][0] for key, check in row["checks"].items()}
            if "rows_above_0.001" in outputs["ref"]:
                self.assertEqual(len({o["rows_above_0.001"] for o in outputs.values()}), 1)
                detectors[row["case"]["model"]] = outputs
        total = sum(outputs["ref"]["rows_above_0.001"] for outputs in detectors.values())
        headline = f"All {total:,} detections scoring at least 0.001 matched"
        self.assertEqual(svg.findtext("{*}title"), headline)
        self.assertIn(headline, labels)
        self.assertIn(f"All {total:,} detections at or above 0.001", description)
        shown = {"yolo26n-pose": "YOLO26n-pose", "rtdetr-l": "RT-DETR-L"}
        backends = {"cuda": "Steelix CUDA", "wgpu": "Steelix WGPU (Vulkan)",
                    "control": "ONNX Runtime CPU, optimizations off"}
        self.assertEqual(len(detectors), 5)
        self.assertEqual(set(shown), {model for model, outputs in detectors.items()
                                     if any(o["outside"] for o in outputs.values())})
        groups = svg.findall("{*}g/{*}g")
        self.assertEqual(len(groups), len(shown) * len(backends))
        widths = {}
        for model, name in shown.items():
            outputs = detectors[model]
            count = outputs["ref"]["rows_above_0.001"]
            self.assertIn(name, labels)
            self.assertIn(f"{name} matched all {count} detections at or above 0.001", description)
            for key, backend in backends.items():
                output = outputs[key]
                values, rows = output["outside"], output["outside_rows"]
                title = f"{name}, {backend}, {values:,} values outside tolerance in {rows:,} rows."
                self.assertIn(title, description)
                group, = [g for g in groups if g.findtext("{*}title") == title]
                self.assertEqual([t.text for t in group.findall("{*}text")],
                                 [backend, f"{values:,}", f"{rows:,}"])
                marker, *bars = group.findall("{*}rect")
                fields = [k for k in ("outside", "outside_rows") if output[k]]
                for field, bar in zip(fields, bars, strict=True):
                    self.assertEqual(bar.get("fill"), marker.get("fill"))
                    width = float(bar.get("width"))
                    self.assertGreater(width, 0)
                    fraction = output[field] / max(o[field] for o in outputs.values())
                    full = widths.setdefault(field, width / fraction)
                    self.assertAlmostEqual(width, full * fraction, delta=0.001)
