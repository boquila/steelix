"""Verify prepared Other inputs without model weights or inference."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import other


class OtherInputTests(unittest.TestCase):
    def test_prepared_inputs_match_saved_controls_after_json_round_trip(self):
        ids = np.array([[3, 5]], dtype="<i8")
        with (TemporaryDirectory() as tmp, patch.object(other, "graph"),
              patch("benchmark_performance.link_or_copy"),
              patch.object(other, "inputs", return_value={"input_ids": ids})):
            cases, _ = other.prepare("minilm", [1], Path(tmp))
            self.assertEqual(cases[1], json.loads(json.dumps(cases[1])))
            self.assertEqual((Path(tmp) / "1/inputs.json").read_bytes(), b'[["input_ids", "i64", [1, 2]]]')
