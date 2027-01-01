"""Verify prepared Other inputs without model weights or inference."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import other


class OtherInputTests(unittest.TestCase):
    def test_graphics_throughput_and_accuracy_use_the_same_webgpu_path(self):
        def check(runtime, api, errors):
            return dict(runtime=runtime, backend="wgpu", batch=1, webgpu_api=api,
                        outputs=[dict(outside_tolerance=errors)])

        model = dict(model="minilm", host={"ort_webgpu": "Vulkan"},
                     checks=[check("steelix", None, 0), check("ort", "vulkan", 0)],
                     windows_webgpu={"checks": [check("ort", "d3d12", 1)]})
        pair = dict(steelix=dict(backend="WGPU (Vulkan)", samples_per_second=20),
                    ort=dict(backend="WebGPU", samples_per_second=10),
                    windows=dict(backend="WebGPU", samples_per_second=30))
        groups = [("GPU", 1, pair)]
        lead, rows, _ = other._summary([(model, groups)])
        self.assertIn("0/1", lead)
        self.assertIn("0/1", rows)
        pair["windows"]["samples_per_second"] = 5
        lead, rows, _ = other._summary([(model, groups)])
        self.assertIn("1/1", lead)
        self.assertIn("1/1", rows)

    def test_prepared_inputs_match_saved_controls_after_json_round_trip(self):
        ids = np.array([[3, 5]], dtype="<i8")
        with (TemporaryDirectory() as tmp, patch.object(other, "graph"),
              patch("benchmark_performance.link_or_copy"),
              patch.object(other, "inputs", return_value={"input_ids": ids})):
            cases, _ = other.prepare("minilm", [1], Path(tmp))
            self.assertEqual(cases[1], json.loads(json.dumps(cases[1])))
            self.assertEqual((Path(tmp) / "1/inputs.json").read_bytes(), b'[["input_ids", "i64", [1, 2]]]')
