"""Reconcile each published gate finding with the original measurements."""

import gzip
import json
import unittest
from collections import Counter
from unittest.mock import patch

import cuda_gate
import gate_findings
import performance_gate as gate
import performance_report as report
import point_cloud_report as profiles
from study import MODELS, ROOT
from study_report import paired_snapshot

DOCS = ROOT / "docs"


class PublishedGateFindings(unittest.TestCase):
    def test_only_compared_series_contribute_revisions(self):
        def source(revision):
            return dict(revision=revision, created_utc="2026-12-29T00:00:00Z")

        model = dict(source("fresh"), cuda={}, steelix_control=source("cpu-wgpu"),
                     ort_control=source("ort"), ort_cuda=source("overview"))
        with patch("sys.stderr"):
            self.assertEqual(gate_findings.pack("suite", [], [model])["revisions"], ["cpu-wgpu", "ort"])
            cuda = gate_findings.pack("suite", [], [model], include_cuda=True)
            self.assertEqual(cuda["revisions"], ["cpu-wgpu", "fresh", "ort", "overview"])
            model["cuda"] = source("cuda")
            cuda = gate_findings.pack("suite", [], [model], include_cuda=True)
            self.assertEqual(cuda["revisions"], ["cpu-wgpu", "cuda", "ort", "overview"])

    def test_findings_match_each_study(self):
        data = json.loads((DOCS / "gate-findings.json").read_bytes())
        for gate_name in ("cuda_gate", "performance_gate"):
            self.assertLessEqual(data[gate_name]["counts"].keys(), data["statuses"].keys())
        suite = json.loads((DOCS / "performance-comparison.json").read_bytes())
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        clouds = json.loads(profiles.DATA.read_bytes())
        other = json.loads(gzip.decompress((DOCS / "other.json.gz").read_bytes()))

        # The main gate combines the five-model study and the archived batch study.
        models, results = report.collect(suite, pinned=True)
        primary = Counter(gate.comparison_findings(results, models))
        combined = Counter(gate.audit(suite, hub, [f"{name}.onnx" for name in MODELS]))
        self.assertLessEqual(primary, combined)
        self.check_gate(data["performance_gate"], {"both zero", "low scores only"}, {
            "performance-comparison.json": (suite["models"], primary),
            "hub-results.json": ([paired_snapshot(hub, DOCS)], combined - primary),
            profiles.DATA.name: (clouds["models"], profiles.audit(profiles.collect(clouds)[0])),
            "other.json.gz": (other["models"], gate.audit_other(other)),
        })
        self.check_gate(data["cuda_gate"], {"both zero"}, {
            "performance-comparison.json": (suite["models"], cuda_gate.audit(suite)),
        }, include_cuda=True)

    def check_gate(self, export, allowed, expected, *, include_cuda=False):
        self.assertCountEqual([s["source"] for s in export["studies"]], list(expected))
        totals = Counter()
        for study in export["studies"]:
            name = study["source"]
            with self.subTest(source=name):
                models, rows = expected[name]
                fields = ("steelix_control", "ort_control") + (("cuda",) if include_cuda else ())
                revisions = {m.get(field, {}).get("revision", m["revision"]) for m in models for field in fields}
                if include_cuda:
                    revisions.update(m["ort_cuda"]["revision"] for m in models if "ort_cuda" in m)
                self.assertEqual(study["revisions"], sorted(revisions))
                errors = [dict(model=m["model"], **c)
                          for m in models for series in (m, m.get("windows_webgpu", {}))
                          for c in series.get("checks", []) if "error" in c]
                self.assertCountEqual(study.get("unavailable_routes", []), errors)
                actual = Counter((case, metric, group["status"])
                                 for group in study["findings"]
                                 for case in group["cases"] for metric in group["metrics"])
                self.assertEqual(actual, Counter(rows))
                counts = Counter(status for _, _, status in actual.elements())
                self.assertEqual(study["counts"], dict(counts))
                totals.update(counts)
        self.assertEqual(export["counts"], dict(totals))
        self.assertEqual(export["exit_code"], int(bool(totals.keys() - allowed)))
