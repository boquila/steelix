"""Small fixtures for the public-image benchmark. No external graphs or devices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.ultralytics import accuracy
from tools.ultralytics.compare import compare
from tools.ultralytics.providers import summarize
from tools.ultralytics.accuracy import detector_matches, matching


class Predictions(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, name, *examples):
        path = self.root / name
        path.mkdir(exist_ok=True)
        records = []
        for i, example in enumerate(examples):
            row = dict(image=[8, 8], input=[4, 4], path=f"{i}.jpg")
            for key, data in example.items():
                a = np.array(data, dtype="<u2" if key == "semantic_mask" else "<f4")
                row[key] = list(a.shape)
                a.tofile(path / f"{i}-{key}.bin")
            records.append(row)
        (path / "results.json").write_text(json.dumps(records))
        return path

    def test_box_reordering_moves_the_matching_mask(self):
        a = dict(boxes=[[0, 0, 1, 1, .9, 0], [1, 0, 2, 1, .9, 0]], masks=[[[0, 1]], [[1, 0]]])
        reference = self.save("cpu", a)
        b = {k: v[::-1] for k, v in a.items()}
        self.assertEqual(compare(reference, self.save("test", b))["mask_error"], 0)
        b["masks"] = a["masks"]
        self.assertEqual(compare(reference, self.save("test", b))["mask_error"], 1)
        b["boxes"][0][-1] = 2
        with self.assertRaisesRegex(ValueError, "class"):
            compare(reference, self.save("test", b))

    def test_every_image_and_value_is_checked(self):
        a = {"probs": [.0001, .9999]}
        reference = self.save("cpu", a, a)
        for bad in ({"probs": [1., 0.]}, {"probs": [np.nan, 1.]}, {}, {"probs": [1.]}):
            with self.assertRaises(ValueError):
                compare(reference, self.save("test", a, bad))
        with self.assertRaises(ValueError):
            compare(reference, self.save("test", a))
        empty = self.save("empty", {})
        with self.assertRaises(ValueError):
            compare(empty, empty)

    def test_changed_pixel_fraction(self):
        a = self.save("a", dict(semantic_mask=[[301, 1], [401, 3]]))
        b = self.save("b", dict(semantic_mask=[[301, 1], [145, 3]]))
        self.assertEqual(compare(a, b)["changed_labels"], .25)


    def test_empty_pose_frame_needs_no_boxes(self):
        empty = dict(keypoints=np.empty((0, 17, 3)))
        pose = dict(boxes=[[0, 0, 1, 1, .9, 0]], keypoints=np.ones((1, 17, 3)))
        ref = self.save("ref", pose, empty)
        self.assertEqual(compare(ref, self.save("same", pose, empty))["keypoint_px"], 0)
        with self.assertRaises(ValueError):
            compare(ref, self.save("dropped", empty, empty))

    def test_tied_classifier_uses_the_app_winner(self):
        ref = self.save("ref", {"probs": [.5, .5]})
        with self.assertRaisesRegex(ValueError, "winning class"):
            compare(ref, self.save("test", {"probs": [.50001, .49999]}))

    def test_ambiguous_boxes_use_scores_and_payloads(self):
        a = dict(boxes=[[10, 0, 20, 1, .9, 0], [10.008, 0, 20, 1, .901, 0]])
        b = dict(boxes=[[10.008, 0, 20, 1, .9, 0], [10, 0, 20, 1, .901, 0]])
        self.assertEqual(compare(self.save("ref", a), self.save("test", b))["score"], 0)
        a["boxes"][1] = a["boxes"][0]
        a["masks"] = [[[1, 0]], [[0, 1]]]
        b = dict(boxes=a["boxes"], masks=a["masks"][::-1])
        self.assertEqual(compare(self.save("ref", a), self.save("test", b))["mask_error"], 0)


class Execution(unittest.TestCase):
    def test_dense_detection_checks_small_class_and_confidence_changes(self):
        ref = np.zeros((2, 6, 8), np.float32)
        ref[0, 4:, 0] = .5
        ref[1, 4:, 6] = .00099
        candidate = ref.copy()
        candidate[0, 5, 0] += .00001
        candidate[1, 4, 6] += .00002
        row, = accuracy.compare("detect", {"out": candidate}, {"out": ref})
        self.assertEqual(row["outside"], 0)
        self.assertEqual(row["changed_decisions"], 1)
        self.assertEqual(row["threshold_crossings"], 1)
        self.assertEqual(accuracy.decision_changes(row), 2)

    def test_dense_head_keeps_masks_angles_and_keypoints_out_of_the_score(self):
        for task, tail in (("pose", 51), ("segment", 32), ("obb", 1)):
            ref = np.zeros((1, 5+tail, 64), np.float32)
            ref[0, 4, 5] = .8
            candidate = ref.copy()
            candidate[0, -1, :] = 4
            row, = accuracy.compare(task, {"out": candidate}, {"out": ref})
            self.assertEqual(row["rows_above_0.001"], 1)
            self.assertEqual(row["threshold_crossings"], 0)
            self.assertEqual(accuracy.decision_changes(row), 1)

    def test_raw_classification_matches_app_ties(self):
        ref = {"out": np.array([[.5, .5]], np.float32)}
        out = {"out": np.array([[.50001, .49999]], np.float32)}
        row, = accuracy.compare("classify", out, ref)
        self.assertEqual(accuracy.decision_changes(row), 1)
        row, = accuracy.compare("orientation", out, ref)
        self.assertEqual(accuracy.decision_changes(row), 0)

    def test_transfers_do_not_count_as_compute(self):
        def event(provider, op):
            return dict(cat="Node", name=f"{op}_kernel_time",
                        args=dict(node_index=op, op_name=op, provider=provider))

        gpu = "WebGpuExecutionProvider"
        events = [event(gpu, "MemcpyFromHost"), event("CPUExecutionProvider", "Add")]
        with self.assertRaisesRegex(ValueError, "no WebGPU"):
            summarize(events)
        result = summarize((events + [event(gpu, "Conv")]) * 2)
        self.assertEqual(result["cpu_ops"], {"Add": 1})
        self.assertEqual(result["provider_nodes"][gpu], 1)
        self.assertEqual(result["transfer_nodes"][gpu], 1)

    def test_reordering_cannot_hide_duplication_or_threshold_crossings(self):
        a = np.array([[[1, 2, 3, 4, .0011, 0], [4, 3, 2, 1, .0011, 0]]], np.float32)
        b = a[:, ::-1].copy()
        self.assertEqual(sum(detector_matches(b, a).values()), 0)
        b[0, 1] = b[0, 0]
        self.assertEqual(sum(detector_matches(b, a).values()), 2)
        b[0, 1, 4] = .00099
        self.assertEqual(sum(detector_matches(b, a).values()), 1)
        b[0, 0, 5] = 1
        self.assertEqual(sum(detector_matches(b, a).values()), 3)
        self.assertEqual(matching([[1, 2], [1, 3], [1, 3]]), {0: 2, 1: 3, 2: 1})
