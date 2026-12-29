"""Verify the offline study index without preparing inputs or running models."""
from collections import Counter
import unittest
from unittest.mock import patch

import iteration_cases as cases


class IterationCasesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = cases.catalog(("hub", "ultralytics", "other"))

    def test_all_published_cases_are_kept_separate(self):
        self.assertEqual(Counter(k[0] for k in self.index), {"hub": 162, "ultralytics": 330, "other": 28})
        hub = self.index["hub", "yolo11n-seg", 1]["inputs"]
        ultra = self.index["ultralytics", "yolo11n-seg", 1]["inputs"]
        self.assertEqual(set(hub), {"model", "sha256", "input_sha256", "shape"})
        self.assertEqual(set(ultra), {"model", "batch", "task", "shape", "graph", "input"})
        self.assertNotEqual(hub["sha256"], ultra["graph"])
        self.assertEqual(self.index["hub", "age", 1]["inputs"]["shape"], [8192, 3])
        self.assertNotIn(("hub", "age", 4), self.index)
        self.assertNotIn(("other", "kokoro", 4), self.index)
        self.assertEqual(set(self.index["other", "minilm", 4]["inputs"]), {"model_sha256", "input_sha256", "feeds"})

    def test_recorded_execution_and_timing(self):
        for key, values in (
            (("hub", "OWL", 8), (1, 5, 2, 5)),
            (("hub", "Alita", 4), (4, 5, 2, 5)),
            (("hub", "age", 1), (1, 10, 2, 3)),
            (("other", "u2netp", 8), (1, 100, 10, 3)),
            (("other", "minilm", 4), (4, 100, 10, 3)),
            (("ultralytics", "yolo26n-seg", 4), (4, 20, 3, 5)),
        ):
            expected = dict(zip(("execution_batch", "runs", "warmup", "repeats"), values, strict=True))
            self.assertEqual(cases.protocol(*key), expected)
            self.assertEqual(self.index[key], dict(expected, inputs=self.index[key]["inputs"]))
            if key[1] != "OWL":
                with patch.object(cases, "_published", return_value={}):
                    self.assertEqual(cases.protocol(*key), expected)

    def test_only_requested_study_is_loaded_once(self):
        cases._published.cache_clear()
        self.addCleanup(cases._published.cache_clear)
        with patch.object(cases.suite, "read_study", wraps=cases.suite.read_study) as load:
            self.assertEqual(cases.catalog(()), {})
            cases.catalog(iter(["other", "other"]))
            cases.protocol("other", "minilm", 1)
            load.assert_called_once_with(cases.study.ROOT / "docs/other.json.gz")

    def test_changed_feeds_are_rejected(self):
        archive = cases.suite.read_study(cases.study.ROOT / "docs/other.json.gz")
        archive["models"][0]["inputs"]["1"]["input_sha256"] = "0" * 64
        cases._published.cache_clear()
        with patch.object(cases.suite, "read_study", return_value=archive):
            with self.assertRaisesRegex(ValueError, "feeds or output signatures changed"):
                cases.catalog(["other"])


if __name__ == "__main__":
    unittest.main()
