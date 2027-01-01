"""Reproduce the published CUDA plot from both archives without inference."""
from base64 import b64decode
from collections import Counter
from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path
import re
from statistics import median
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import cuda_study as study


DOCS = Path(__file__).resolve().parents[1] / "docs"


class CudaArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = study.collect()
        with gzip.open(DOCS / "steelix-cuda.json.gz") as stream:
            cls.native = json.load(stream)
        with gzip.open(DOCS / "ort-cuda.json.gz") as stream:
            cls.controls = {r["key"]: r for r in json.load(stream)["cases"]}

    def test_published_plot_and_coverage(self):
        rows = self.report["cases"]
        self.assertEqual(self.native["schema"], "steelix-bench/v4")
        self.assertEqual(Counter(r["suite"] for r in rows),
                         {"hub": 144, "clouds": 18, "other": 28, "ultralytics": 330})
        self.assertEqual(Counter((r["steelix"]["accuracy"], r["ort"]["accuracy"]) for r in rows),
                         {("PASS", "PASS"): 29, ("PASS", "DIFF"): 366, ("DIFF", "DIFF"): 125})
        self.assertEqual(Counter(r["steelix"]["cpu_reference"] for r in rows),
                         {"1.27.0": 21, "1.31.0": 499})
        svg = (DOCS / "assets/cuda-study.svg").read_text(encoding="utf-8")
        self.assertEqual(study.overview(self.report), svg)
        self.assertEqual(sum(r["cpu_reference_values_outside_tolerance"] > 0 for r in rows), 7)
        self.assertEqual(sum(r["outcomes"][study.RATE] == "ort" for r in rows), 3)
        self.assertEqual(sum(r["full_gpu_batch"] for r in rows), 319)
        sheets = DOCS / "assets/cuda-study"
        charts = dict(study.sheets(rows))
        self.assertCountEqual(charts, [p.stem for p in sheets.glob("*.svg")])
        for slug, chart in charts.items():
            ElementTree.fromstring(chart)
            self.assertEqual(chart, (sheets / (slug + ".svg")).read_text(encoding="utf-8"))

    def test_interactive_and_csv_keep_every_case(self):
        html = (DOCS / "cuda-study.html").read_text(encoding="utf-8")
        # Compressed bytes can vary across zlib versions.
        pattern = re.compile(r'id="data">([^<]+)</script>')
        payload = pattern.search(html)[1]
        self.assertEqual(json.loads(gzip.decompress(b64decode(payload))), self.report)
        self.assertEqual(pattern.sub("", html), pattern.sub("", study.interactive(self.report)))
        with gzip.open(DOCS / "cuda-study.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            for record, actual in zip(self.report["cases"], csv.DictReader(stream), strict=True):
                expected = study.flat(record)
                self.assertEqual({k: str(v) for k, v in expected.items() if v is not None and v != ""},
                                 {k: v for k, v in actual.items() if v})

    def test_imported_partial_and_complete_cases_are_registered(self):
        imported = [r for r in self.native["results"] if "imported" in r]
        self.assertEqual(Counter(r["imported"]["timing_trials"] for r in imported), {5: 20, 0: 1})
        partial, = [r for r in imported if not r["imported"]["timing_trials"]]
        m = partial["measurements"]["steelix-cuda"]
        self.assertTrue(m["memory"]["source"]["imported"])
        self.assertTrue(all(x["source"]["revision"] == self.native["build"]["revision"]
                            for x in [*m["timing"], m["allocations"], m["heap"]]))

    def test_archive_rejects_mismatched_measurements(self):
        native = study.iteration_cuda.native
        row = next(r for r in self.native["results"] if "imported" not in r and not r["different"])
        inputs = row["case"]
        control = next(c for c in self.controls.values() if c["check"]["model"] == inputs["model"]
                       and c["check"]["batch"] == inputs["batch"] and c["study"] == inputs["study"])

        def project(r):
            return native._case(r, self.native["build"], self.report["steelix_binaries"],
                                self.report["ort_identity"]["host"], control)

        for mutate in (lambda r: r["case"].update(feed="0" * 64),
                       lambda r: r["settings"].update(threads=99),
                       lambda r: r["measurements"]["steelix-cuda"]["timing"].pop(),
                       lambda r: r["measurements"]["steelix-cuda"]["heap"]["source"].update(binary_sha256=""),
                       lambda r: r["measurements"]["steelix-cuda"]["memory"].update(runs=99)):
            changed = deepcopy(row)
            mutate(changed)
            with self.assertRaises(ValueError):
                project(changed)
        changed = deepcopy(row)
        changed["different"] = True
        changed["checks"]["ort-cpu-unoptimized"] = {"different": True, "outputs": []}
        self.assertTrue(project(changed)["check"]["outputs_valid"])

    def test_archived_cases_do_not_start_workers(self):
        anchor = study.suite.read_study(study.cache.PUBLISHED)["models"][0]
        selected = {}
        for r in self.report["cases"]:
            selected.setdefault((r["study"], r["model"]), (None, []))[1].append(r["batch"])
        with patch.object(study.suite, "launch", side_effect=AssertionError("unexpected inference")):
            pairs, _ = study.iteration_cuda.resolve(selected, anchor, folder=None)
        self.assertEqual(sum(study.iteration_cuda.complete(s) for _, s in pairs.values()), 520)

    def test_only_the_original_checkpoint_can_coexist_with_an_import(self):
        matched = study.iteration_cuda
        anchor = study.suite.read_study(study.cache.PUBLISHED)["models"][0]
        archived = matched.archived()
        key, row = next((k, v) for k, v in archived.items() if v["original_record"])
        local = {"checkpoint": "original"}
        row["original_record"] = study.cache.key(local)
        selected = {key[:2]: (None, [key[2]])}
        control = self.controls[row["ort_key"]]
        controls = [(*key[:2], control, control["check"], True)]
        with (patch.object(matched, "archived", return_value=archived),
              patch.object(study.cases, "controls", return_value=controls),
              patch.object(study.cache, "read", return_value=local)):
            resolved, _ = matched.resolve(selected, anchor, folder=matched.LOCAL)
            self.assertIs(resolved[key][1], row)
            local["checkpoint"] = "different"
            with self.assertRaisesRegex(ValueError, "Conflicting local"):
                matched.resolve(selected, anchor, folder=matched.LOCAL)

    def test_every_pair_preserves_its_measurements(self):
        raw = {(r["case"]["graph"], r["case"]["feed"]): r for r in self.native["results"]}
        self.assertEqual(len(raw), 520)
        self.assertCountEqual((r["ort_key"] for r in self.report["cases"]), self.controls.keys())
        for row in self.report["cases"]:
            with self.subTest(suite=row["suite"], model=row["model"], batch=row["batch"]):
                result = raw.pop((row["graph_sha256"], row["input_sha256"]))
                control = self.controls[row["ort_key"]]
                measure = result["measurements"]["steelix-cuda"]
                steelix, ort = row["steelix"], row["ort"]
                for field in ("model", "batch"):
                    self.assertEqual(row[field], result["case"][field])
                    self.assertEqual(row[field], control["check"][field])
                self.assertEqual(row["suite"], result["case"]["study"])
                self.assertEqual(steelix["accuracy"], "DIFF" if result["different"] else "PASS")
                self.assertEqual(ort["accuracy"], "PASS" if control["check"]["outputs_valid"] else "DIFF")
                cpu = result["checks"]["ort-cpu"]
                version = cpu.get("version") or cpu["ort_build"].split("rel-")[1].split(",")[0]
                self.assertEqual(steelix["cpu_reference"], version)
                self.assertEqual(ort["cpu_reference"], "1.27.0")
                self.assertEqual(steelix["accepted_trials"], len(measure["timing"]))
                self.assertEqual(ort["accepted_trials"], len(control["trials"]))
                for field, source in ((study.RATE, "inputs_per_second"), ("median_ms", "warm_median_ms"),
                                      ("load_first_ms", "first_including_load_ms"), ("load_ms", "load_ms"),
                                      ("p95_ms", "p95_ms"), ("p99_ms", "p99_ms")):
                    self.assertAlmostEqual(steelix[field], measure["summary"][source])
                self.assertAlmostEqual(ort[study.RATE], median(
                    len(t["latency_ns"]) * row["batch"] * 1e9 / t["elapsed_ns"] for t in control["trials"]))
                counts = control["allocations"]["counters"]
                for side, memory, rust, heap in (
                    (steelix, measure["memory"]["memory"], measure["allocations"]["allocation_counters"],
                     measure["heap"]["allocation_counters"]["heap"]),
                    (ort, control["memory"]["counters"], counts, counts["heap"]),
                ):
                    self.assertEqual(side["memory_runs"], control["memory"]["runs"])
                    self.assertEqual(side["allocation_runs"], heap["runs"])
                    self.assertEqual(side["ram"], memory["peak_rss_bytes"] / 2**20)
                    self.assertEqual(side["vram"], memory["peak_dedicated_vram_bytes"] / 2**20)
                    requests = rust["allocations"] + rust["reallocations"]
                    self.assertEqual(side["alloc"][study.RUST], requests / side["allocation_runs"])
                    self.assertEqual(side["alloc"][study.HEAP], heap["requests"] / heap["runs"])
