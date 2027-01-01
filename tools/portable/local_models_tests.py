"""Verify offline local studies and input integrity."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import local_models
import numpy as np
from reuse_tests import SimulatedWorkers


class LocalModels(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "example.onnx"
        self.file.write_bytes(b"graph")
        self.args = SimpleNamespace(onnx=[self.file], shape=[1, 2], input=None)

    def test_plan_and_stage_two_models(self):
        other = self.root / "new model" / self.file.name
        other.parent.mkdir()
        other.write_bytes(b"second graph")
        self.args.onnx.append(other)
        self.args.shape = [2, 3, 448, 448]
        rows = local_models.cases(self.args)
        self.assertNotEqual(rows[0]["model"], rows[1]["model"])
        self.assertNotIn(str(self.root.name), json.dumps(rows))
        self.assertEqual(len(list(self.root.rglob("*"))), 3)
        expected = (
            np.random.default_rng(42)
            .random(self.args.shape, dtype=np.float32)
            .tobytes()
        )
        for i, row in enumerate(rows):
            self.assertEqual(row["batch"], 2)
            self.assertEqual(row["feed"], sha256(expected).hexdigest())
            work = self.root / str(i)
            local_models.stage(row, self.args, work)
            self.assertEqual(
                (work / "model.onnx").read_bytes(), self.args.onnx[i].read_bytes()
            )
            self.assertEqual((work / "input.bin").read_bytes(), expected)
            self.assertEqual(
                json.loads((work / "input-shape.json").read_bytes()), self.args.shape
            )

    def test_raw_input_and_changes_after_planning(self):
        data = self.args.input = self.root / "samples.bin"
        data.write_bytes(np.array([1.0, 2.0], dtype="<f4").tobytes())
        (case,) = local_models.cases(self.args)
        work = self.root / "work"
        local_models.stage(case, self.args, work)
        self.assertEqual((work / "input.bin").read_bytes(), data.read_bytes())
        data.write_bytes(bytes(8))
        with self.assertRaisesRegex(ValueError, "input changed"):
            local_models.stage(case, self.args, self.root / "mismatch")
        self.file.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "graph changed"):
            local_models.stage(case, self.args, self.root / "changed")

    def test_invalid_requests(self):
        for shape in (None, [], [0], [1, -2], [1_000_000] * 4):
            self.args.shape = shape
            with self.assertRaisesRegex(ValueError, "--shape"):
                local_models.cases(self.args)
        self.args.shape = [1, 2]
        self.args.input = self.file
        with self.assertRaisesRegex(ValueError, "8 bytes"):
            local_models.cases(self.args)
        self.args.input = None
        self.args.onnx.append(self.file)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            local_models.cases(self.args)
        self.file.unlink()
        with self.assertRaisesRegex(ValueError, "--onnx"):
            local_models.cases(self.args)


class LocalReuse(SimulatedWorkers):
    @patch("urllib.request.urlopen", side_effect=AssertionError("network access"))
    def test_reuse_requires_identical_input(self, request):
        path = self.root / "my graph.onnx"
        path.write_bytes((self.root / "linear.onnx").read_bytes())
        args = [
            "--backend",
            "steelix-cpu",
            "--shape",
            "1",
            "2",
            "--onnx",
            path.name,
            "--input",
            "sample.bin",
        ]
        sample = Path("sample.bin")
        sample.write_bytes(bytes(8))
        first = self.launch(args=args)
        sample.write_bytes(np.ones(2, dtype="<f4").tobytes())
        self.calls.clear()
        second = self.launch(args=args, output="second.json")
        self.assertNotEqual(first["selected"][0]["feed"], second["selected"][0]["feed"])
        self.assertEqual({name for name, *_ in self.calls}, {"my graph"})
        sample.rename("renamed.bin")
        self.calls.clear()
        third = self.launch(args=[*args[:-1], "renamed.bin"], output="third.json")
        self.assertEqual(
            second["results"][0]["measurements"], third["results"][0]["measurements"]
        )
        self.assertFalse(self.calls)
        request.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
