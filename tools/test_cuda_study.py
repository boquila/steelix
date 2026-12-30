"""Exercise the published comparison using small, independent examples."""
from base64 import b64decode
from contextlib import redirect_stderr
import gzip
import io
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import cuda_study as study


def measured(speed, *, accuracy="PASS", heap=0, binary="a"):
    return dict(status="timed", accuracy=accuracy, samples_per_second=speed, median_ms=1000 / speed,
                ram=200, alloc={study.RUST: 0, study.HEAP: heap}, binary_sha256=binary)


def compare(*pairs):
    rows = {("hub", "demo", batch): dict(study="hub", model="demo", batch=batch, steelix=left, ort=right)
            for batch, left, right in pairs}
    study.compare(rows)
    return list(rows.values())


class ComparisonTests(unittest.TestCase):
    def test_published_inputs_and_complete_chart_are_protected(self):
        incomplete = {"cases": [{"steelix": {"status": "missing"}, "ort": {"status": "timed"}}]}
        with patch.object(study, "collect", return_value=incomplete) as collect, redirect_stderr(io.StringIO()):
            for path in (study.cases.ARCHIVE, study.iteration_cuda.ARCHIVE, study.cache.PUBLISHED,
                         Path(study.__file__).with_suffix(".html")):
                with self.assertRaises(SystemExit):
                    study.main(["--out", str(path)])
            collect.assert_not_called()
            with self.assertRaises(SystemExit):
                study.main([])

    def test_controls_without_a_timing_pair_report_their_checks(self):
        baseline = dict(measured(10, accuracy="DIFF"), cuda_requests_per_call=2,
                        cuda_backing_allocations_per_call=0, cpu_nodes=1, activity=["unmonitored"])
        rows = compare((1, dict(status="missing", alloc={}), baseline))
        data = dict(ort_identity={"host": {"ort_gpu": "device"}}, cases=rows)
        svg = study.overview(data)
        for result in (svg, study.interactive(data)):
            self.assertIn("Complete timings · Steelix 0 · ORT 1", result)
            self.assertIn("ORT 0 passed, 1 DIFF", result)
            self.assertNotIn("Timed cases with an output difference (0)", result)
        self.assertIn("1 needed no new backing allocations", svg)
        self.assertIn("Cases with ORT CPU compute · 1", svg)

    def test_profile_counts_do_not_explain_output_differences(self):
        ort = dict(measured(100, accuracy="DIFF"), cpu_nodes=0, execution_batch=1,
                   activity=["unmonitored"], accepted_trials=3, cpu_sampled_trials=3, power_sampled_trials=3)
        rows = compare((1, measured(110), dict(ort, cpu_nodes=2)), (4, measured(200), ort))
        data = dict(ort_identity={"host": {"ort_gpu": "device"}}, cases=rows)
        for render in (study.overview, study.interactive):
            output = render(data)
            self.assertIn("Of 2 ORT cases marked DIFF, 1 showed no CPU compute", output)
            self.assertIn("smaller groups · Steelix 0 · ORT 1", output)
            self.assertIn("every accepted trial", output)
        rows[1]["ort"]["power_sampled_trials"] = 2
        self.assertNotIn("every accepted trial", study.overview(data))

    def test_full_gpu_batch_requires_both_timings_and_known_placement(self):
        def result(batch):
            return dict(measured(100), execution_batch=batch, cpu_nodes=0, cuda_nodes=5)

        one, four = compare((1, result(1), dict(result(1), cpu_nodes=1)),
                            (4, result(4), dict(result(4), accuracy="DIFF")))
        self.assertFalse(one["full_gpu_batch"])
        self.assertTrue(four["full_gpu_batch"])
        self.assertFalse(four["batch1_full_gpu_batch"])
        self.assertFalse(study.qualified(four))
        for key in study.SIDES:
            for change in (dict(execution_batch=1), dict(status="partial")):
                row = {**four, key: dict(four[key], **change)}
                self.assertFalse(study.full_gpu_batch(row, 4))
        for change in (dict(cpu_nodes=None), dict(cuda_nodes=None), dict(cuda_nodes=0)):
            self.assertFalse(study.full_gpu_batch(dict(four, ort=dict(four["ort"], **change)), 4))

    def test_missing_detection_checks_cannot_pass(self):
        check = dict(outputs_valid=True, outputs=[dict(name="scores", shape=[1, 300, 6], outside=0, max_abs=0.)])
        with self.assertRaisesRegex(ValueError, "Incomplete detect"):
            study.iteration_cuda.accuracy("ultralytics", "demo", 1, check, {"task": "detect"})

    def test_batch_gain_and_speed_can_favor_different_runtimes(self):
        one, four = compare((1, measured(300), measured(100, accuracy="DIFF")),
                            (4, measured(600), measured(400, heap=4)))
        self.assertEqual(four["outcomes"][study.RATE], "steelix")
        self.assertEqual(four["outcomes"]["scaling"], "ort")
        self.assertEqual(four["outcomes"]["median_ms"], "steelix")
        self.assertEqual(four["outcomes"]["ram"], "tie")
        self.assertEqual(four["outcomes"][study.RUST], "tie")
        self.assertEqual(four["steelix_minus_ort"][study.HEAP], -4)
        self.assertEqual(four["steelix_minus_ort"]["scaling"], -2)
        self.assertNotIn("scaling", one["outcomes"])
        self.assertFalse(study.qualified(one))
        self.assertTrue(study.qualified(four))
        self.assertFalse(study.qualified(four, "scaling"))
        timed, passed, _ = study.coverage_summary([one, four])
        self.assertEqual((timed, passed), ([one, four], [four]))

    def test_fixed_batch_exports_retain_the_correct_batch_one_graph(self):
        def case(graph, rate):
            return dict(graph_sha256=graph, steelix=measured(rate), ort=measured(30))

        rows = {("ultralytics", "demo", 1): case("a", 10), ("ultralytics", "demo", 4): case("b", 20),
                ("hub", "demo", 1): case("c", 30), ("hub", "demo", 4): case("c", 40)}
        study.compare(rows)
        larger = rows["ultralytics", "demo", 4]
        self.assertEqual(study.flat(larger)["batch1_graph_sha256"], "a")
        self.assertEqual(larger["steelix"]["scaling"], 2)
        self.assertEqual(rows["hub", "demo", 4]["batch1_graph_sha256"], "c")

    def test_missing_metric_and_changed_binary_cannot_tie(self):
        one, two = compare((1, measured(10), measured(10)),
                           (2, measured(20, binary="b"), measured(20)))
        self.assertEqual(one["outcomes"][study.RATE], "tie")
        for key in ("scaling", "vram"):
            self.assertEqual(two["outcomes"][key], "missing")
            self.assertNotIn(key, two["steelix_minus_ort"])
        self.assertNotIn("steelix_sampled_peak_vram_mib", study.flat(two))

    def test_trial_overlap_uses_only_passing_pairs_with_ranges(self):
        def baseline():
            return dict(measured(100), range=[95, 105])

        rows = compare((1, dict(measured(101), range=[99, 110]), baseline()),
                       (2, dict(measured(120), range=[110, 130]), baseline()),
                       (4, dict(baseline(), accuracy="DIFF"), baseline()),
                       (8, measured(130), baseline()))
        data = dict(ort_identity={"host": {"ort_gpu": "device"}}, cases=rows)
        for render in (study.overview, study.interactive):
            output = render(data)
            self.assertIn("1 of 2 recorded pairs", output)
            self.assertIn("Steelix was faster in 3 of 3 cases", output)
        self.assertEqual(rows[0]["outcomes"][study.RATE], "steelix")

    def test_exports_keep_unavailable_cases_and_exact_values(self):
        ort = dict(measured(2.5), cuda_requests_per_call=70, cuda_backing_allocations_per_call=0)
        rows = compare((1, measured(3.125), ort),
                       (4, dict(status="unsupported", alloc={}, error="X </script>"), measured(4)))
        data = dict(ort_identity={"host": {"ort_gpu": "device & name"}}, cases=rows)
        svg = "".join(ElementTree.fromstring(study.overview(data)).itertext())
        self.assertIn("1 unsupported", svg)
        self.assertNotIn("Overlapping trial ranges", svg)
        html = study.interactive(data)
        for text in (svg, html):
            self.assertIn("only the Rust benchmark wrapper", text)
        self.assertEqual(study.flat(rows[0])["ort_cuda_requests_per_call"], 70)
        self.assertEqual(study.flat(rows[0])["ort_cuda_backing_allocations_per_call"], 0)
        self.assertIn("0.0001 + 0.0001 × |CPU value|", html)
        self.assertIn("Record dates in UTC", html)
        self.assertNotIn("X </script>", html)
        self.assertNotRegex(html, r"@[A-Z]+@")
        payload = re.search(r'id="data">([^<]+)</script>', html)[1]
        self.assertEqual(json.loads(gzip.decompress(b64decode(payload))), data)
        self.assertEqual(study.flat(rows[0])["steelix_minus_ort_samples_per_second"], .625)


    def test_decision_checks_distinguish_ordered_rows_from_missing_detections(self):
        self.assertEqual(study.decision_check([dict(outside=15)]), "not checked")
        for item in (dict(changed_labels=1), dict(threshold_crossings=1),
                     dict(changed_decisions=1), dict(unmatched_anchors=1, changed_decisions=0),
                     dict(missing_above_0_001=0, extra_above_0_001=1)):
            self.assertEqual(study.decision_check([dict(outside=0), item]), "changed")
        for item in (dict(changed_steps=2, changed_decisions=0),
                     dict(missing_above_0_001=0, extra_above_0_001=0, threshold_crossings=2)):
            self.assertEqual(study.decision_check([item]), "matched")

    def test_diagnostics_do_not_reclassify_raw_differences(self):
        def result(status):
            return dict(measured(100, accuracy="DIFF"), decision_check=status)
        rows = compare((1, measured(110), result("changed")),
                       (4, measured(120), result("matched")), (8, measured(130), result("not checked")))
        self.assertEqual(rows[1]["ort"]["batch1_decision_check"], "changed")
        self.assertEqual(study.coverage_summary(rows)[1], [])
        self.assertIn("1 changed · 1 matched · 1 not checked", " ".join(study.context_notes(rows)))

    def test_hub_detector_requires_threshold_checks(self):
        row = dict(name="boxes", shape=[1, 300, 6], outside=0, max_abs=0., max_score_error=0.,
                   outside_rows=0, highest_affected_score=0., **{"rows_above_0.001": 1, "rows_outside_above_0.001": 0})
        check = dict(outputs_valid=True, outputs=[row])
        for invalid in ({}, {"threshold_crossings": 2}):
            row.update(invalid)
            with self.assertRaisesRegex(ValueError, "Incomplete Hub detector"):
                study.iteration_cuda.accuracy("hub", "demo", 1, check, {})
        row["threshold_crossings"] = 0
        self.assertEqual(study.iteration_cuda.accuracy("hub", "demo", 1, check, {}), (0., 0))
