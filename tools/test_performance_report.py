"""Check published artifacts against the raw trials with `python -m unittest discover tools`."""

import csv
import gzip
import json
import os
import re
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from statistics import median
from unittest.mock import patch

from performance_gate import audit, batch_gains, matrix, outcome
from performance_gate import chart as metric_chart
from performance_report import (
    MODELS,
    STEM,
    backend_name,
    document,
    overview,
    percentile,
    plots,
    provenance,
    publish,
    summarize,
    trial_row,
)

DOCS = Path(__file__).resolve().parents[1] / "docs"


def overview_rates(model, backend, batch):
    """Reconstruct each displayed series directly from its own timed calls."""
    series = [("steelix", backend, model)]
    if backend == "wgpu" and "cuda" in model:
        series.append(("steelix", "cuda", model["cuda"]))
    series.append(("ort", backend, model))
    if backend == "wgpu" and "windows_webgpu" in model:
        series.append(("ort", backend, model["windows_webgpu"]))
    if backend == "wgpu" and "ort_cuda" in model:
        series.append(("ort", "cuda", model["ort_cuda"]))
    for runtime, path, source in series:
        values = [
            batch * len(t["latency_ns"]) * 1e9 / t["elapsed_ns"]
            for t in source["trials"]
            if (t["mode"], t["runtime"], t["backend"], t["batch"])
            == ("timing", runtime, path, batch)
        ]
        if values:
            yield runtime, values


class RecordedComparisonTests(unittest.TestCase):
    def setUp(self):
        import benchmark_performance as bench

        self.main = bench.main
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(bench, "BUILD_CACHE", self.root / "missing-target"))
        self.enterContext(patch.object(bench, "CACHE", self.root / "missing-data"))
        self.enterContext(patch.object(bench, "RAW", bench.CACHE / "measurements.json"))
        self.enterContext(patch("benchmark_ort_cuda.DEFAULT", bench.CACHE / "with-ort-cuda.json"))
        self.enterContext(patch.dict(os.environ, clear=True))
        self.enterContext(patch("sys.stdout"))
        self.publish = self.enterContext(patch("performance_report.publish"))
        for target in ("benchmark_performance.collect_measurements", "benchmark_performance.build",
                       "benchmark_performance.stage", "benchmark_performance.host_identity",
                       "benchmark_performance.measure", "benchmark_performance.launch",
                       "benchmark_ort_cuda.device_zero", "benchmark_ort_cuda.measure",
                       "other.prepare", "study.stage", "urllib.request.urlopen", "subprocess.run"):
            self.enterContext(patch(target, side_effect=AssertionError(f"Unexpected {target}")))

    def test_published_comparisons_and_explicit_render_are_offline(self):
        original = {name: (DOCS / name).read_bytes() for name in
                    (f"{STEM}.json", f"{STEM}.csv", "other.json.gz", "other.csv")}
        suite = json.loads(original[f"{STEM}.json"])
        other = json.loads(gzip.decompress(original["other.json.gz"]))
        explicit = self.root / "comparison.json"
        supplied = json.loads(original[f"{STEM}.json"])
        for model in supplied["models"]:
            model["revision"] = "a" * 40
        explicit.write_bytes(json.dumps(supplied).encode())
        for args, expected in (([], suite), (["--cuda", "--windows-control"], suite),
                               (["--study", "other"], other), (["--render", str(explicit)], supplied)):
            with self.subTest(args=args):
                self.publish.reset_mock()
                self.assertEqual(self.main(args), 0)
                self.publish.assert_called_once_with(expected, DOCS, other=expected is other, pinned=True)
                self.assertEqual(dict(os.environ), {})
                if expected is suite:
                    for model in self.publish.call_args.args[0]["models"]:
                        for batch in (1, 4, 8):
                            runs = [len(v) for device in ("cpu", "wgpu")
                                    for _, v in overview_rates(model, device, batch)]
                            self.assertEqual(runs, [3] * 7)
        for name, contents in original.items():
            self.assertEqual((DOCS / name).read_bytes(), contents)

    def test_conflicting_controls_render_locally_without_overwriting_the_publication(self):
        source = DOCS / f"{STEM}.json"
        original = source.read_bytes()
        data = json.loads(original)
        model = data["models"][0]
        explicit = self.root / "different.json"
        for backend, group in (("cpu", model), ("wgpu", model), ("d3d12", model["windows_webgpu"]),
                               ("cuda", model["ort_cuda"])):
            trial = next(t for t in group["trials"] if t["runtime"] == "ort" and t["mode"] == "timing"
                         and (backend == "d3d12" or t["backend"] == backend))
            with self.subTest(backend=backend), patch.dict(trial, elapsed_ns=trial["elapsed_ns"] + 1):
                explicit.write_bytes(json.dumps(data).encode())
                self.publish.reset_mock()
                self.assertEqual(self.main(["--render", str(explicit)]), 0)
                self.publish.assert_called_once_with(data, self.root / "missing-data/report", other=False, pinned=False)
        self.assertEqual(source.read_bytes(), original)

    def test_steelix_rebuild_preserves_ort_sources_and_protects_their_metadata(self):
        from benchmark_performance import preserves_ort_controls

        old = json.loads((DOCS / f"{STEM}.json").read_bytes())["models"][0]
        fresh = deepcopy(old)
        fresh["ort_control"] = provenance(old, "ort")
        fresh.update(revision="a" * 40, created_utc="2027-01-02T00:00:00+00:00")
        fresh["host"]["rust"] = "new compiler"
        fresh["binaries"]["steelix-timing"] = "b" * 64
        fresh["cuda"]["binaries"]["steelix-timing"] = "c" * 64
        self.assertTrue(preserves_ort_controls(old, fresh))
        check = next(c for c in fresh["checks"] if c["runtime"] == "ort")
        for target, key, value in (
            (check, "outputs", []), (fresh["host"], "display_drivers", []),
            (fresh["inputs"]["1"], "input_sha256", "d" * 64),
            (fresh["binaries"], "ort-timing", "e" * 64), (fresh["ort_cuda"], "binary_sha256", "f" * 64),
            (fresh["ort_control"], "revision", fresh["revision"]),
            (fresh["ort_control"], "created_utc", fresh["created_utc"]),
        ):
            with self.subTest(key=key), patch.dict(target, {key: value}):
                self.assertFalse(preserves_ort_controls(old, fresh))

    def test_render_and_live_operations_are_mutually_exclusive(self):
        for flags in (["--measure", "--render", "study.json"], ["--render", "study.json", "--probe"],
                      ["--probe", "--measure"]):
            with self.subTest(flags=flags), patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                self.main(flags)
            self.assertEqual(error.exception.code, 2)
        self.publish.assert_not_called()


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((DOCS / f"{STEM}.json").read_bytes())
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for target in ("performance_report.plots", "performance_report.overview", "performance_gate.chart",
                       "batch_scaling.suite_chart", "latency_plot.paired", "cuda_report.chart"):
            self.enterContext(patch(target))

    def test_redraw_leaves_unchanged_data_files_untouched(self):
        other = json.loads(gzip.decompress((DOCS / "other.json.gz").read_bytes()))

        def redraw():
            publish(self.data, self.out, pinned=True)
            publish(other, self.out, other=True, pinned=True)

        redraw()
        archive = self.out / "other.json.gz"
        original = archive.read_bytes()
        alternate = gzip.compress(gzip.decompress(original), compresslevel=1, mtime=123)
        self.assertNotEqual(alternate, original)
        archive.write_bytes(alternate)
        paths = (self.out / f"{STEM}.json", self.out / f"{STEM}.csv", self.out / "other.csv", archive)
        stamp = 1_600_000_000
        for path in paths:
            os.utime(path, (stamp, stamp))
        redraw()
        for path in paths:
            self.assertEqual(path.stat().st_mtime, stamp, path.name)
        self.assertEqual(archive.read_bytes(), alternate)

    def test_paired_study_keeps_the_published_reports_and_csv(self):
        publish(self.data, self.out, pinned=True)
        for filename in (f"{STEM}.csv", f"{STEM}.md", "cuda.md"):
            self.assertEqual((self.out / filename).read_bytes(), (DOCS / filename).read_bytes().replace(b"\r\n", b"\n"))

    def test_method_pairs_each_steelix_revision_with_its_device(self):
        from performance_report import collect

        _, results = collect(self.data)
        first = self.data["models"][0]
        for pinned in (False, True):
            for model, _ in results:
                date = model["created_utc"]
                model["steelix_control"] = dict(revision="b" * 40, created_utc=date)
                if pinned:
                    model["cuda"].update(revision="c" * 40, created_utc=date)
                else:
                    model["cuda"].pop("revision", None)
            lines = document(results).splitlines()
            wgpu, = [line for line in lines if line.startswith("| Steelix CPU and WGPU ")]
            cuda, = [line for line in lines if line.startswith("| Steelix CUDA ")]
            self.assertIn("b" * 40, wgpu)
            self.assertIn(first["host"]["steelix_gpu"], wgpu)
            self.assertIn("c" * 40 if pinned else first["revision"], cuda)
            self.assertIn(first["cuda"]["trials"][0]["device"], cuda)
            self.assertNotIn("Vulkan", cuda)
            self.assertNotIn("command replay", cuda)

    def test_separate_series_keep_their_sources_in_both_csv_files_and_reports(self):
        from performance_report import compare_models

        ort = dict(revision="a" * 40, created_utc="2026-12-01T04:05:06+00:00")
        steelix = dict(revision="b" * 40, created_utc="2026-12-02T04:05:06+00:00")
        cuda = dict(revision="c" * 40, created_utc="2026-12-03T04:05:06+00:00")
        models = {m["model"]: m for m in self.data["models"]}
        for model in models.values():
            model.update(ort_control=ort, steelix_control=steelix)
            model["cuda"].update(cuda)
        publish(self.data, self.out, pinned=True)
        summary = self.out / "comparison.csv"
        with patch("sys.stdout"):
            compare_models(self.data, models, (1, 4, 8), summary)

        for path in (summary, self.out / f"{STEM}.csv"):
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            seen = set()
            for row in rows:
                is_ort = row.get("runtime") == "ort" or row["backend"].startswith("ONNX Runtime")
                if row["backend"].endswith("CUDA"):
                    source = models[row["model"]]["ort_cuda"] if is_ort else cuda
                else:
                    source = ort if is_ort else steelix
                for field in ("revision", "created_utc"):
                    self.assertEqual(row[field], source[field], (path, row["model"], row["backend"]))
                seen.add((row.get("runtime"), row["backend"], row.get("webgpu_api")))
            self.assertEqual(len(seen), 7)
        for path in (self.out / f"{STEM}.md", self.out / "cuda.md"):
            report = path.read_text(encoding="utf-8")
            for source in (ort, steelix, cuda):
                self.assertIn(source["revision"], report)
                self.assertIn(source["created_utc"][:10], report)
            self.assertIn("reused from separate runs", report)
            self.assertNotIn("rotating", report)
            self.assertNotIn("six other series are unchanged", report)

    def test_other_groups_shared_controls_once_and_preserves_partial_model_scope(self):
        import other

        data = json.loads(gzip.decompress((DOCS / "other.json.gz").read_bytes()))
        publish(data, self.out, other=True, pinned=True)
        for filename in ("other.csv", "other.md"):
            self.assertEqual((self.out / filename).read_bytes(), (DOCS / filename).read_bytes().replace(b"\r\n", b"\n"))
        origin = dict(revision="d" * 40, created_utc="2026-12-07T04:05:06+00:00")
        for model in data["models"]:
            model["ort_control"] = origin
        first = data["models"][0]
        first["steelix_control"] = dict(origin, created_utc="2026-12-07T05:30:00+00:00")
        publish(data, self.out, other=True, pinned=True)
        report = (self.out / "other.md").read_text(encoding="utf-8")
        self.assertEqual(report.count(origin["revision"]), 1)
        self.assertIn("2026-12-07", report)
        self.assertIn("ONNX Runtime CPU and WebGPU", report)
        self.assertIn(f"Steelix CPU and WGPU ({other.MODELS[first['model']]['label']})", report)


class ReportTests(unittest.TestCase):
    def test_readme_uses_the_published_cuda_overview(self):
        model = self.raw["models"][0]
        if "cuda" not in model:
            return
        readme = (DOCS.parent / "README.md").read_text(encoding="utf-8")
        chart = "docs/assets/performance-overview.png"
        self.assertEqual(readme.count(chart), 1)
        # Use the same branch for the plot and its report, including on crates.io and docs.rs.
        github = "https://github.com/boquila/steelix"
        raw = "https://raw.githubusercontent.com/boquila/steelix"
        self.assertRegex(readme, (
            rf"\[!\[[^\]\n]*\bCUDA\b[^\]\n]*\]\({re.escape(raw)}/(main)/{re.escape(chart)}\)\]"
            rf"\({re.escape(github)}/blob/\1/docs/{STEM}\.md\)"
        ))
        report = (DOCS / f"{STEM}.md").read_text(encoding="utf-8")
        for key in ("steelix", "ort", "cuda", "ort_cuda"):
            source = provenance(model, key)
            self.assertIn(f"]({github}/commit/{source['revision']})", report)
            self.assertIn(source["created_utc"][:10], report)

    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads((DOCS / f"{STEM}.json").read_bytes())
        cls.trials = [
            t for model in cls.raw["models"]
            for group in (
                model, model.get("windows_webgpu", {}), model.get("cuda", {}), model.get("ort_cuda", {}),
            )
            for t in group.get("trials", [])
        ]

    def test_windows_webgpu_has_its_own_library_and_rotates_through_every_position(self):
        from benchmark_performance import routes

        default = {}
        data = {"host": {"ort_webgpu": "Vulkan"}, "windows_webgpu": default}
        main, stock = {"version": "Vulkan"}, {"version": "Windows"}
        trials = [routes(data, main, stock, "wgpu", i) for i in range(3)]
        self.assertEqual(trials[0], [
            ("steelix", main, None, data), ("ort", main, "vulkan", data),
            ("ort", stock, "d3d12", default),
        ])
        for column in zip(*trials, strict=True):
            self.assertCountEqual(column, trials[0])
        for device, windows in [("cpu", stock), ("wgpu", None)]:
            first, second = [routes(data, main, windows, device, i) for i in (0, 1)]
            self.assertEqual([x[0] for x in first], ["steelix", "ort"])
            self.assertEqual(second, first[::-1])
            self.assertTrue(all(x[1] is main for x in first))

    def test_cuda_interleaves_with_graphics_without_changing_other_routes(self):
        from benchmark_performance import BATCHES, TRIALS, routes, suite_routes

        data = {"host": {"ort_webgpu": "Vulkan"}, "windows_webgpu": {}, "cuda": {}}
        main, cuda = {"build": "ordinary"}, {"build": "cuda"}
        extra = ("cuda", "steelix", cuda, None, data["cuda"])
        for stock in (None, {"build": "packaged"}):
            checks = suite_routes(data, main, stock, cuda, "wgpu")
            self.assertEqual((checks[0][0], checks[-1]), ("wgpu", extra))
            seen = set()
            for b in range(len(BATCHES)):
                positions = []
                for trial in range(TRIALS):
                    for group in ("cpu", "wgpu"):
                        regular = [(group, *p) for p in routes(data, main, stock, group, trial)]
                        self.assertEqual(suite_routes(data, main, stock, None, group, trial, b), regular)
                        paths = suite_routes(data, main, stock, cuda, group, trial, b)
                        if group == "wgpu":
                            positions.append(paths.index(extra))
                            paths.remove(extra)
                        self.assertEqual(paths, regular)
                self.assertEqual(len(set(positions)), TRIALS)
                seen.update(positions)
            self.assertEqual(seen, set(range(len(checks))))

    def test_cuda_must_match_the_steelix_wgpu_adapter(self):
        from benchmark_performance import verify_device

        host = {}
        verify_device(host, "steelix", "wgpu", "GPU (mobile) (Vulkan HAL)")
        verify_device(host, "steelix", "cuda", "GPU (mobile) (CUDA)")
        self.assertEqual(host, {"steelix_gpu": "GPU (mobile) (Vulkan HAL)"})
        for backend, name in (("cuda", "CPU"), ("cuda", "GPU (CUDA)"), ("wgpu", "Other GPU (Vulkan)")):
            with self.assertRaisesRegex(ValueError, "Selected GPU changed"):
                verify_device(host, "steelix", backend, name)

    def test_final_windows_audit_requires_both_apis_and_real_webgpu_compute(self):
        import webgpu_trace
        from performance_gate import validate_series
        from performance_report import collect

        suite = {"models": [{"model": name, "host": {"platform": "Windows-11"}} for name in MODELS]}
        validate_series(suite)
        with self.assertRaisesRegex(ValueError, "windows-control"):
            collect(suite, pinned=True)

        row = dict(cpu_ops={}, cpu_fallback_allowed=False)
        for count in (0, -1, True, 1.5):
            row["provider_nodes"] = {"WebGpuExecutionProvider": count}
            with self.assertRaisesRegex(ValueError, "compute trace"):
                webgpu_trace.validate(row, "invalid count")
        row.update(provider_nodes={"WebGpuExecutionProvider": 5, "CPUExecutionProvider": 1},
                   cpu_ops={"Shape": 1})
        with self.assertRaisesRegex(ValueError, "compute trace"):
            webgpu_trace.validate(row, "unexpected fallback")
        del row["cpu_fallback_allowed"]
        with self.assertRaisesRegex(ValueError, "compute trace"):
            webgpu_trace.validate(row, "unrecorded policy")
        row["cpu_fallback_allowed"] = True
        webgpu_trace.validate(row, "recorded WebGPU session")
        row["cpu_ops"]["Shape"] = 2
        with self.assertRaisesRegex(ValueError, "compute trace"):
            webgpu_trace.validate(row, "inconsistent CPU count")
        row.update(cpu_ops={}, provider_nodes={"WebGpuExecutionProvider": 5})
        webgpu_trace.validate(row, "only WebGPU nodes")

    def test_webgpu_results_stay_separate_in_the_gate_and_come_from_both_libraries(self):
        import latency_plot
        from performance_gate import validate_series, valid_checks

        pair = {k: {"samples_per_second": v, "alloc": {}} for k, v in
                (("steelix", 100), ("ort", 70), ("windows", 120))}
        self.assertEqual(latency_plot.best_ort_rate(pair), 120)
        scores = list(matrix([({"model": "sample"}, [("GPU", 1, pair)])]))
        self.assertEqual([(d, s["samples_per_second"]) for _, d, _, s in scores],
                         [("GPU", "steelix"), ("D3D12", "ort")])

        if "windows_webgpu" not in self.raw["models"][0]:
            return
        data = deepcopy(self.raw)
        validate_series(data)
        for model in data["models"]:
            extra = model["windows_webgpu"]
            self.assertEqual(len(extra["trials"]), 5 * sum("error" not in c for c in extra["checks"]))
            self.assertEqual(len(extra["checks"]), 3)
            self.assertTrue(valid_checks(model))
            rows = list(map(trial_row, model["trials"]))
            groups = summarize(model, rows)
            self.assertEqual(sum("windows" in pair for _, _, pair in groups), 3)
            with patch.dict(extra["checks"][0], webgpu_api="vulkan"):
                with self.assertRaisesRegex(ValueError, "Mislabeled WebGPU"):
                    summarize(model, rows)
            extra["checks"].pop()
            self.assertFalse(valid_checks(model))
            if extra["trials"]:
                extra["trials"][0]["webgpu_api"] = "vulkan"
                with self.assertRaisesRegex(ValueError, "mixed WebGPU"):
                    summarize(model, rows)
        data["models"][0].pop("windows_webgpu")
        with self.assertRaisesRegex(ValueError, "Windows WebGPU"):
            validate_series(data)

    def test_unavailable_graphics_path_is_never_scored(self):
        from performance_gate import valid_checks
        from webgpu_trace import UNSUPPORTED

        model = deepcopy(self.raw["models"][0])
        series = model["windows_webgpu"]
        row = series["checks"][0]
        batch = row["batch"]
        row.clear()
        row.update(backend="wgpu", runtime="ort", batch=batch, webgpu_api="d3d12", error=UNSUPPORTED)
        series["trials"] = [t for t in series["trials"] if t["batch"] != batch]
        self.assertTrue(valid_checks(model))
        groups = summarize(model, [trial_row(t) for t in model["trials"]])
        scores = {(dev, b): result for _, dev, b, result in matrix([(model, groups)])}
        self.assertEqual(set(scores["D3D12", batch].values()), {"missing"})
        self.assertNotEqual(scores["GPU", batch]["samples_per_second"], "missing")

    def test_gate_requires_full_catalog_and_matching_binaries(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        urls = [f"{name}.onnx" for name in hub]
        with self.assertRaises(ValueError):
            list(audit(self.raw, hub, urls + ["missing.onnx"]))
        first = next(iter(hub.values()))
        first["binaries"] = {}
        with self.assertRaisesRegex(ValueError, "executables"):
            list(audit(self.raw, hub, urls))
        for row in hub.values():
            row["binaries"] = {"steelix": "a" * 64, "ort": "b" * 64}
        first["steelix-cpu-1"]["outputs"] = []
        gaps = list(audit(self.raw, hub, urls))
        self.assertIn(("Study", "benchmark executables", "different build"), gaps)
        self.assertIn((next(iter(hub)), "Study output check", "failed"), gaps)

    def test_archive_exception_requires_the_exact_paired_hub_snapshot(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        urls = [f"{name}.onnx" for name in hub]
        suite = deepcopy(self.raw)
        for model in suite["models"]:
            model["revision"] = "c" * 40
            model["binaries"].update({"steelix-timing": "a" * 64, "ort-timing": "b" * 64})
        mismatch = ("Study", "benchmark executables", "different build")
        self.assertNotIn(mismatch, list(audit(suite, hub, urls)))
        first = next(iter(hub.values()))
        with patch.dict(first["input_sha256"], {"1": "c" * 64}):
            self.assertIn(mismatch, list(audit(suite, hub, urls)))
        for row in hub.values():
            row["host"]["libraries"]["webgpu_dawn.dll"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "Host or runtime"):
            list(audit(suite, hub, urls))

    def test_gate_rejects_missing_or_changed_suite_feeds(self):
        from performance_gate import validate_inputs

        for data in self.raw["models"]:
            name, sources = data["model"], data["inputs"]
            for keys in ({}, {"1": sources["1"]}, dict(sources, extra=sources["8"])):
                with (
                    self.subTest(model=name),
                    self.assertRaisesRegex(ValueError, "inputs"),
                ):
                    validate_inputs(name, keys)
            for field, value in (
                ("input_sha256", "0" * 64),
                ("shape", [4, 3]),
                ("samples", sources["4"]["samples"][::-1]),
            ):
                with (
                    self.subTest(model=name, field=field),
                    patch.dict(sources["4"], {field: value}),
                    self.assertRaises(ValueError),
                ):
                    validate_inputs(name, sources)

    def test_yolo_metadata_changes_need_graph_version_feed_and_output_evidence(self):
        from study import MANIFEST

        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        urls = [f"{name}.onnx" for name in hub]
        suite = deepcopy(self.raw)
        data = suite["models"][0]
        pin = MANIFEST["suite"][data["model"]]
        source = data["inputs"]["4"]
        source.update(
            model_sha256="a" * 64,
            graph_sha256=pin["graph_sha256"]["4"],
            ir_version=pin["ir_version"],
            opsets=pin["opsets"],
        )
        data.setdefault(
            "graph_validation", dict.fromkeys(data["inputs"], "file_sha256")
        )
        for check in data["checks"]:
            check.setdefault("cpu_fallback_allowed", False)
        with patch.dict(data["graph_validation"], {"4": "file_sha256"}):
            with self.assertRaisesRegex(ValueError, "validation method"):
                list(audit(suite, hub, urls))
        data["graph_validation"]["4"] = "graph_sha256_ir_opsets"
        failed = (data["model"], "output check", "missing or failed")
        self.assertNotIn(failed, list(audit(suite, hub, urls)))
        for field, value in (
            ("model_sha256", ""),
            ("graph_sha256", "0" * 64),
            ("ir_version", pin["ir_version"] + 1),
            ("opsets", [["", 20]]),
            ("input_sha256", "0" * 64),
        ):
            with (
                self.subTest(field=field),
                patch.dict(source, {field: value}),
                self.assertRaisesRegex(ValueError, "differs from study.json"),
            ):
                list(audit(suite, hub, urls))
        # A uniformly omitted output cannot be caught by comparing the
        # signatures across trials alone.
        for check in data["checks"]:
            check["outputs"].pop()
        self.assertIn(failed, list(audit(suite, hub, urls)))

    def test_export_signature_ignores_only_model_metadata(self):
        try:
            import onnx
        except ModuleNotFoundError:
            self.skipTest("ONNX is optional for rendering")
        from benchmark_performance import export_signature

        model = onnx.ModelProto(ir_version=9)
        model.opset_import.add(domain="", version=19)
        model.graph.name = "before"
        signature = export_signature(model.SerializeToString())
        model.metadata_props.add(key="date", value="later")
        self.assertEqual(export_signature(model.SerializeToString()), signature)
        model.graph.name = "after"
        self.assertNotEqual(export_signature(model.SerializeToString()), signature)
        model.functions.add(name="custom")
        with self.assertRaisesRegex(ValueError, "outside GraphProto"):
            export_signature(model.SerializeToString())

    def test_gate_pins_suite_protocol_even_with_internally_consistent_trials(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        urls = [f"{name}.onnx" for name in hub]
        suite = deepcopy(self.raw)
        data = suite["models"][0]
        for field, value in (
            ("warmup", 1),
            ("threads", 1),
            ("precision", "FP16"),
            ("percentile", "mean"),
        ):
            with (
                self.subTest(field=field),
                patch.dict(data["methodology"], {field: value}),
                self.assertRaisesRegex(ValueError, "methodology"),
            ):
                list(audit(suite, hub, urls))
        data["methodology"].update(repeats=1, runs=1)
        data["trials"] = [t for t in data["trials"] if t["trial"] == 1]
        for t in data["trials"]:
            if t["mode"] == "timing":
                t["latency_ns"] = t["latency_ns"][:1]
        with self.assertRaisesRegex(ValueError, "methodology"):
            list(audit(suite, hub, urls))

    def test_gate_rejects_provider_changes_in_both_directions(self):
        from performance_gate import validate_protocol

        for model in self.raw["models"]:
            check = next(
                c
                for c in model["checks"]
                if c["runtime"] == "ort" and c["backend"] == "wgpu"
            )
            with (
                patch.dict(check, cpu_fallback_allowed=None),
                self.assertRaisesRegex(ValueError, "provider policy"),
            ):
                validate_protocol(model)
            if not any(t["runtime"] == "ort" and t["backend"] == "wgpu" for t in model["trials"]):
                continue
            for mode in ("timing", "memory", "allocations"):
                record = next(
                    r
                    for r in model["trials"]
                    if r["mode"] == mode
                    and r["runtime"] == "ort"
                    and r["backend"] == "wgpu"
                )
                with (
                    self.subTest(model=model["model"], mode=mode),
                    patch.dict(
                        record, cpu_fallback_allowed=not record.get("cpu_fallback_allowed", False)
                    ),
                    self.assertRaisesRegex(ValueError, "provider policy"),
                ):
                    validate_protocol(model)

    def test_gate_catches_stale_models_and_marginal_leads(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        urls = [f"{name}.onnx" for name in hub]
        model = "dinov3-vits16"
        row = hub[model]
        row["ort-cpu-1"]["outputs"] = []
        for rt, time in (("ort", 109), ("steelix", 100)):
            for trial in row[f"{rt}-cpu-1"]["trials"]:
                trial["latency_ns"] = [time] * 5
        findings = list(audit(self.raw, hub, urls))
        self.assertIn((model, "ORT output check", "failed"), findings)
        self.assertIn(
            (model + " CPU batch 1", "Study latency", "small or inconsistent lead"),
            findings,
        )
        suite = deepcopy(self.raw)
        next(m for m in suite["models"] if m["model"] == model)["inputs"]["1"][
            "model_sha256"
        ] = "changed"
        with self.assertRaisesRegex(ValueError, "graph differs"):
            list(audit(suite, hub, urls))

    def test_gate_requires_eight_and_only_exempts_zero_allocation_ties(self):
        suite = deepcopy(self.raw)
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        urls = [f"{name}.onnx" for name in hub]
        model = suite["models"][0]
        counters = [
            t["allocation_counters"]
            for t in model["trials"]
            if t["mode"] == "allocations" and t["batch"] == 8 and t["backend"] == "cpu"
        ]
        self.assertEqual(len(counters), 2)
        for calls, reason in [(0, "both zero"), (1, "tie")]:
            for counter in counters:
                counter["reallocations"] = calls
            self.assertIn(
                (
                    f"{model['model']} CPU vs CPU batch 8",
                    "rust_reallocations_per_call",
                    reason,
                ),
                list(audit(suite, hub, urls)),
            )
        model["checks"] = [check for check in model["checks"] if check["batch"] != 8]
        self.assertIn(
            (model["model"], "output check", "missing or failed"),
            list(audit(suite, hub, urls)),
        )
        model["methodology"]["batch_sizes"].remove(8)
        with self.assertRaisesRegex(ValueError, "Missing benchmark batch"):
            list(audit(suite, hub, urls))

    def test_matching_synthetic_outputs_cannot_hide_a_photo_error(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        name = "cai_uk_mammals_yolo10x_v1.0.0"
        for dev in ("cpu", "wgpu"):
            for batch in (1, 2, 4, 8):
                out = hub[name][f"steelix-{dev}-{batch}"]["outputs"][0]
                out.update(outside=0, outside_rows=0, highest_affected_score=0)
        hub[name]["photo_checks"]["steelix"]["wgpu"]["outputs"][0][
            "threshold_crossings"
        ] = 1
        self.assertIn(
            (name, "Study output check", "failed"),
            list(audit(self.raw, hub, [f"{n}.onnx" for n in hub])),
        )

    def test_reference_provider_cannot_borrow_steelix_photo_evidence(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        name = "cai_uk_mammals_yolo10x_v1.0.0"
        hub[name]["photo_checks"]["ort"]["cpu"]["outputs"][0]["threshold_crossings"] = 1
        gaps = list(audit(self.raw, hub, [f"{n}.onnx" for n in hub]))
        self.assertIn((name, "ORT output check", "failed"), gaps)
        self.assertNotIn((name, "Study output check", "failed"), gaps)

    def test_gate_compares_rate_even_when_median_latency_wins(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        name = "dinov3-vits16"
        for batch in (2, 4, 8):
            for rt, times in (("steelix", [1, 1, 1, 1, 100]), ("ort", [2] * 5)):
                for trial in hub[name][f"{rt}-cpu-{batch}"]["trials"]:
                    trial.update(latency_ns=times, elapsed_ns=sum(times))
        gaps = list(audit(self.raw, hub, [f"{n}.onnx" for n in hub]))
        for batch in (2, 4, 8):
            case = f"{name} CPU batch {batch}"
            self.assertIn((case, "Study throughput", "ort"), gaps)
            self.assertFalse(any(g[:2] == (case, "Study latency") for g in gaps))

    def test_study_gate_separates_absolute_speed_from_batch_gain(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        name = "dinov3-vits16"
        # Steelix is faster at every batch. ORT gains more vs its slower batch 1.
        for batch in (1, 2, 4, 8):
            for rt, t in (("steelix", 100), ("ort", 120 if batch == 1 else 109)):
                for trial in hub[name][f"{rt}-cpu-{batch}"]["trials"]:
                    trial.update(latency_ns=[t] * 5, elapsed_ns=t * 5)
        gaps = list(audit(self.raw, hub, [f"{n}.onnx" for n in hub]))
        for batch in (2, 4, 8):
            self.assertIn(
                (f"{name} CPU batch 1 to {batch}", "throughput gain", "ort"), gaps
            )
            self.assertIn(
                (
                    f"{name} CPU batch {batch}",
                    "Study latency",
                    "small or inconsistent lead",
                ),
                gaps,
            )

    def test_gate_counts_sequential_costs_and_labels_each_runtime(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        name = "dinov3-vits16"
        row = hub[name]
        labels = {2: "Steelix", 4: "ORT", 8: "both"}
        for batch in (1, 2, 4, 8):
            for rt in ("ort", "steelix"):
                case = row[f"{rt}-cpu-{batch}"]
                case["execution_batch"] = batch
                case.pop("native_error", None)
                if batch > 1 and labels[batch].lower() in (rt, "both"):
                    case["execution_batch"] = 1
                    if rt == "ort":
                        case["native_error"] = "right operand cannot broadcast on dim 0"
                t = 100 if rt == "ort" or batch == 1 else 120
                for trial in case["trials"]:
                    trial.update(latency_ns=[t] * 5, elapsed_ns=t * 5)
        gaps = list(audit(self.raw, hub, [f"{n}.onnx" for n in hub]))
        for batch, who in labels.items():
            end = f"{batch} ({who} sequential)"
            self.assertIn(
                (f"{name} CPU batch 1 to {end}", "throughput gain", "ort"), gaps
            )
            for metric in ("Study latency", "Study throughput"):
                self.assertIn((f"{name} CPU batch {end}", metric, "ort"), gaps)

    def test_gate_rejects_duplicate_and_missing_outputs(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        for duplicate in (True, False):
            suite = deepcopy(self.raw)
            data = suite["models"][0]
            check = data["checks"][0]
            if duplicate:
                extra = deepcopy(check)
                extra["outputs"][0]["outside_tolerance"] = 1
                data["checks"].append(extra)
            else:
                check["outputs"].pop()
            self.assertIn(
                (data["model"], "output check", "missing or failed"),
                list(audit(suite, hub, [f"{n}.onnx" for n in hub])),
            )

    def test_heap_counts_require_a_distinct_verified_build(self):
        for model in self.raw["models"]:
            for trial in model["trials"]:
                if trial["mode"] == "allocations":
                    self.assertIn("heap", trial["allocation_counters"])
                    self.assertEqual(
                        trial["allocation_counters"]["heap"]["runtime_sha256"],
                        model["binaries"]["msvc-asan"],
                    )
        for bad in ("runtime_sha256", "binary"):
            model = deepcopy(self.raw["models"][0])
            t = next(t for t in model["trials"] if t["mode"] == "allocations")
            if bad == "binary":
                rt = t["runtime"]
                model["binaries"][rt + "-heap"] = model["binaries"][rt + "-timing"]
            else:
                t["allocation_counters"]["heap"][bad] = "changed"
            with self.assertRaisesRegex(ValueError, "heap build"):
                summarize(model, [trial_row(t) for t in model["trials"]])

    def test_strict_comparisons(self):
        self.assertEqual(outcome(1, 2), "steelix")
        self.assertEqual(outcome(1, 2, higher=True), "ort")
        self.assertEqual(outcome(0, 0), "tie")
        self.assertEqual(outcome(None, 2), "missing")
        self.assertEqual(outcome(float("nan"), 2), "missing")
        for model in self.raw["models"]:
            groups = summarize(model, [trial_row(t) for t in model["trials"]])
            for _, device, _, scores in matrix([(model, groups)]):
                self.assertEqual(len(scores), 15 if device == "CPU" else 16)
                self.assertEqual("vram" in scores, device != "CPU")

    def test_rate_and_batch_gain_have_independent_winners(self):
        results = [
            (m, summarize(m, list(map(trial_row, m["trials"]))))
            for m in self.raw["models"]
        ]
        for _, groups in results:
            for _, batch, pair in groups:
                pair["steelix"]["samples_per_second"] = 10
                for name in pair.keys() - {"steelix"}:
                    pair[name]["samples_per_second"] = batch
        self.assertEqual(set(batch_gains(results, MODELS).values()), {"ort"})
        self.assertIn("ONNX Runtime gained more", document(results))
        for _, _, _, scores in matrix(results):
            self.assertEqual(scores["samples_per_second"], "steelix")
        for _, groups in results:
            for _, batch, pair in groups:
                pair["steelix"]["samples_per_second"] = 10 * batch
        self.assertEqual(set(batch_gains(results, MODELS).values()), {"tie"})
        self.assertNotIn("ONNX Runtime gained more", document(results))

    def test_cuda_headline_uses_the_best_webgpu_rate_and_keeps_batch_scores_separate(self):
        from performance_report import throughput_summary

        def rates(**values):
            return {key: {"samples_per_second": v} for key, v in values.items()}

        groups = [
            ("CPU", 1, rates(steelix=90, ort=70)),
            ("GPU", 1, rates(steelix=90, ort=80, windows=100)),
            ("GPU", 4, rates(steelix=150, ort=150, windows=120)),
        ]
        results = [({"cuda": {}}, groups)]
        cuda = {1: {"samples_per_second": 120}, 4: {"samples_per_second": 140}}
        with patch("cuda_report.cuda_metrics", return_value=cuda), patch(
            "performance_gate.batch_gains", return_value={1: "ort", 2: "tie"}
        ) as scaling:
            summary = throughput_summary(results, MODELS)
            scaling.assert_called_once_with(results, MODELS)
            self.assertIn("1/1 CPU cases, 0/2 WGPU cases and 1/2 CUDA cases", summary)
            self.assertIn("batching in 1/2 CPU and WGPU comparisons", summary)
            legacy = throughput_summary([({}, groups)], MODELS)
            self.assertIn("Steelix led 1/3 median throughput comparisons.", legacy)
            self.assertNotIn("CUDA", legacy)

    def test_token_note_distinguishes_individual_values_and_vectors(self):
        results = [
            (m, summarize(m, list(map(trial_row, m["trials"]))))
            for m in deepcopy(self.raw["models"])
        ]
        checks = next(m for m, _ in results if m["model"] == "embeddinggemma-300m")[
            "checks"
        ]
        for check in checks:
            if "error" not in check:
                check["outputs"][0]["outside_tolerance"] = int(check["runtime"] == "ort")
        note = "Every token vector passed the error and similarity checks."
        self.assertIn("exceeded tolerance in ONNX Runtime.", document(results))
        self.assertIn(note, document(results))
        checks[0]["outputs"][0]["min_cosine"] = 0.9
        self.assertNotIn(note, document(results))

    def test_nearest_rank(self):
        self.assertEqual(percentile(range(1, 201), 95), 190)
        self.assertEqual(percentile(range(1, 201), 99), 198)

    def test_backend_labels(self):
        self.assertEqual(
            backend_name("steelix", "wgpu", "Adapter (Vulkan)"), "WGPU (Vulkan)"
        )
        self.assertEqual(
            backend_name("steelix", "wgpu", "Adapter (Metal)"), "WGPU (Metal)"
        )
        self.assertEqual(backend_name("steelix", "wgpu", "Adapter"), "WGPU")
        self.assertEqual(backend_name("ort", "wgpu", "Adapter"), "WebGPU")
        for record in self.trials:
            label = trial_row(record)["backend"]
            if record["backend"] == "cpu":
                self.assertEqual(label, "CPU")
            elif record["backend"] == "cuda":
                self.assertIn(record["runtime"], ("steelix", "ort"))
                self.assertEqual(label, "CUDA")
            elif record["runtime"] == "ort":
                self.assertEqual(label, "WebGPU")
            else:
                self.assertTrue(label.startswith("WGPU"))

    def test_missing_gpu_runs_have_no_speedup(self):
        import latency_plot

        for model in self.raw["models"]:
            groups = summarize(model, list(map(trial_row, model["trials"])))
            for device, batch, pair in groups:
                if device != "GPU":
                    continue
                for rt in pair:
                    source = model["windows_webgpu"] if rt == "windows" else model
                    check, = (c for c in source["checks"] if c["backend"] == "wgpu"
                              and c["batch"] == batch and c["runtime"] == ("ort" if rt == "windows" else rt))
                    self.assertEqual("samples_per_second" not in pair[rt], "error" in check)
                if all("samples_per_second" not in row for rt, row in pair.items() if rt != "steelix"):
                    self.assertIsNone(latency_plot.best_ort_rate(pair))

    def test_measured_webgpu_sessions_include_host_operations(self):
        for model in self.raw["models"]:
            groups = summarize(model, list(map(trial_row, model["trials"])))
            for device, batch, pair in groups:
                if device != "GPU":
                    continue
                for route, series in (("ort", model), ("windows", model["windows_webgpu"])):
                    if any(c.get("cpu_ops") and c["batch"] == batch for c in series["checks"]):
                        self.assertGreater(pair[route]["samples_per_second"], 0)
                        self.assertGreater(pair["steelix"]["samples_per_second"], 0)

    def test_reference_matrix(self):
        expected = {
            (b, d, r)
            for b in (1, 4, 8)
            for d in ("cpu", "wgpu")
            for r in ("steelix", "ort")
        }
        outputs = {
            "yolo26n-seg": {"output0": [116, 8400], "output1": [32, 160, 160]},
            "SpeciesNetv4.0.0a": {"Identity:0": [2498]},
            "dinov3-vits16": {"image_embeds": [384]},
            "perch-v2": {
                "embedding": [1536],
                "spatial_embedding": [16, 4, 1536],
                "spectrogram": [500, 128],
                "label": [14795],
            },
            "embeddinggemma-300m": {
                "last_hidden_state": [128, 768],
                "sentence_embedding": [768],
            },
        }
        from performance_gate import valid_checks

        self.assertEqual([m["model"] for m in self.raw["models"]], list(outputs))
        hosts = [m["host"] for m in self.raw["models"]]
        self.assertLessEqual(len({h["ort_gpu"] for h in hosts if "ort_gpu" in h}), 1)
        self.assertTrue(all(dict(h, ort_gpu=None) == dict(hosts[0], ort_gpu=None) for h in hosts))
        for model in self.raw["models"]:
            name = model["model"]
            self.assertTrue(valid_checks(model))
            self.assertEqual(len(model["trials"]), 5 * sum("error" not in c for c in model["checks"]))
            gpu = any(t["runtime"] == "ort" and t["backend"] == "wgpu"
                      for series in (model, model.get("windows_webgpu", {}))
                      for t in series.get("trials", []))
            self.assertEqual("ort_gpu" in model["host"], gpu)
            self.assertEqual(model["methodology"]["batch_sizes"], [1, 4, 8])
            self.assertEqual(model["methodology"]["repeats"], 3)
            self.assertGreaterEqual(model["methodology"]["runs"], 100)
            samples = model["inputs"]["8"]["samples"]
            self.assertEqual(len(set(samples)), 8)
            for batch in (1, 4, 8):
                inputs = model["inputs"][str(batch)]
                self.assertEqual(samples[:batch], inputs["samples"])
                self.assertEqual(inputs["shape"][0], batch)
                if name == "embeddinggemma-300m":
                    self.assertEqual(inputs["shape"], [batch, 128])
                self.assertEqual(len(inputs["samples"]), batch)
                self.assertRegex(inputs["input_sha256"], r"^[0-9a-f]{64}$")
            for key in ("binaries", "methodology", "revision", "ort_build"):
                self.assertEqual(model[key], self.raw["models"][0][key])
            checks = model["checks"]
            self.assertEqual(len(checks), len(expected))
            self.assertEqual(
                expected, {(x["batch"], x["backend"], x["runtime"]) for x in checks}
            )
            self.assertEqual({t["model"] for t in model["trials"]}, {name})
            if name != "yolo26n-seg":
                for batch in ("4", "8"):
                    self.assertEqual(
                        model["inputs"]["1"]["model_sha256"],
                        model["inputs"][batch]["model_sha256"],
                    )
            for check in checks:
                if "error" in check:
                    self.assertNotIn("outputs", check)
                    continue
                batch = check["batch"]
                self.assertEqual(
                    [(x["name"], x["shape"]) for x in check["outputs"]],
                    [(key, [batch, *dims]) for key, dims in outputs[name].items()],
                )
                from performance_gate import valid_outputs

                self.assertTrue(valid_outputs(name, batch, check["outputs"]))

    def test_dense_detection_checks_include_decisions_within_pointwise_tolerance(self):
        import benchmark_performance as bench
        import numpy as np
        from performance_gate import valid_outputs

        model = "yolo26n-seg"
        ref = np.zeros((1, 116, 8400), dtype=np.float32)
        ref[0, 4, :3] = [.00099, .00101, .5]
        ref[0, 5, 2] = .49999
        actual = ref.copy()
        actual[0, 4, :2] = [.00101, .00099]
        actual[0, 5, 2] = .50001
        options = bench.check_options(model, 1, None, {}, ["output0"])
        with patch.object(bench, "checked_outputs", return_value=[(("output0", ref), actual)]):
            boxes, = bench.check(1, {1: [ref]}, ["output0"], **options)
        self.assertEqual(boxes["outside_tolerance"], 0)
        self.assertEqual(boxes["threshold_crossings"], 2)
        self.assertEqual(boxes["changed_decisions"], 1)
        self.assertEqual(boxes["unmatched_anchors"], 3)
        masks = dict(name="output1", shape=[1, 32, 160, 160], outside_tolerance=0)
        self.assertFalse(valid_outputs(model, 1, [boxes, masks]))
        boxes.update(threshold_crossings=0, changed_decisions=0, unmatched_anchors=0)
        self.assertTrue(valid_outputs(model, 1, [boxes, masks]))
        del boxes["threshold_crossings"]
        self.assertFalse(valid_outputs(model, 1, [boxes, masks]))
        archived = dict(name="output0", shape=list(ref.shape), outside_tolerance=0)
        self.assertTrue(valid_outputs(model, 1, [archived, masks]))

    def test_binary_decisions_use_the_first_output_only(self):
        import benchmark_performance as bench
        import numpy as np

        x = np.array([[.49], [.5]], dtype=np.float32)
        y = x[::-1]
        names = ["score", "state"]
        options = bench.check_options("silero-vad", 2, None, {}, names)
        with patch.object(bench, "checked_outputs", return_value=[(("score", x), y), (("state", x), y)]):
            score, state = bench.check(2, {2: [x, x]}, names, **options)
        self.assertEqual(score["changed_labels"], 2)
        self.assertNotIn("changed_labels", state)

    def test_other_similarity_metrics_keep_raw_differences(self):
        import benchmark_performance as bench
        import numpy as np

        x = np.array([[[1, 0], [0, 1], [1, 1]]], dtype=np.float32)
        y = x.copy()
        y[:, -1] *= -1
        wave = np.array([[1, 2, 4]], dtype=np.float32)
        outputs = [(("last_hidden_state", x), y), (("waveform", wave), 2 * wave + 1)]
        with patch.object(bench, "checked_outputs", return_value=outputs):
            text, audio = bench.check(1, {1: [x, wave]}, ["last_hidden_state", "waveform"],
                                      mask=np.array([[1, 1, 0]]))
        self.assertAlmostEqual(text["min_pooled_cosine"], 1.)
        self.assertAlmostEqual(text["min_cosine"], -1.)
        self.assertAlmostEqual(audio["correlation"], 1.)
        self.assertEqual((text["outside_tolerance"], audio["outside_tolerance"]), (2, 3))

    def test_batch_labels_follow_each_runtimes_execution_size(self):
        from batch_scaling import suite_scaling

        model = deepcopy(self.raw["models"][0])
        groups = summarize(model, list(map(trial_row, model["trials"])))
        for check in model["checks"]:
            sequential = check["runtime"] == "ort" or check["backend"] == "cpu"
            check["execution_batch"] = 1 if sequential else check["batch"]
        row, = suite_scaling([(model, groups)], MODELS, 4)
        self.assertEqual(row.sequential, ("cpu",))
        self.assertCountEqual(row.baseline_sequential, ("cpu", "wgpu"))

    def test_other_gate_checks_decisions_batches_and_controls(self):
        import other
        from performance_gate import audit_other

        data = deepcopy(self.raw["models"][0])
        data["model"] = "magika"
        data["methodology"]["precision"] = "as exported"
        spec = other.MODELS["magika"].copy()
        shapes = {}
        for key, source in data["inputs"].items():
            source.update(model_sha256=spec["sha256"], feeds=[["bytes", "i32", [int(key), 2]]])
            shapes[int(key)] = [("target_label", [int(key), 2])]
        spec["case_sha256"] = other.signature(data["inputs"], shapes)
        for series in (data, data["windows_webgpu"]):
            for row in series["checks"] + series["trials"]:
                row["execution_batch"] = row["batch"]
                if row["runtime"] == "ort" and row["backend"] == "wgpu":
                    row["cpu_fallback_allowed"] = True
                if "outputs" in row:
                    name, shape = shapes[row["batch"]][0]
                    row["outputs"] = [dict(name=name, shape=shape, outside_tolerance=0,
                                           changed_labels=0, mean_abs=0., max_abs=0.)]
                else:
                    row["model"] = data["model"]
        check = data["checks"][0]
        data["graph_validation"] = dict.fromkeys(data["inputs"], "file_sha256")
        check["outputs"][0].update(changed_labels=1, max_abs=1e-5)
        with patch.dict(other.MODELS, {"magika": spec}, clear=True):
            with self.assertRaisesRegex(ValueError, "control"):
                other.validate(data, data)
            data["ort_cpu_no_opt"] = {str(check["batch"]): deepcopy(check["outputs"])}
            statuses = {s for _, _, s in audit_other({"models": [data]})}
            self.assertIn("decision changes", statuses)
            self.assertNotIn("raw differences", statuses)
            with patch.dict(data["trials"][-1], execution_batch=1), self.assertRaisesRegex(ValueError, "batch"):
                other.validate(data, data)
            with patch.dict(data["inputs"]["1"], input_sha256="d" * 64), self.assertRaisesRegex(ValueError, "feeds"):
                other.validate(data, data, pinned=True)

    def test_speciesnet_must_match_the_top_class_as_well_as_each_score(self):
        import benchmark_performance
        import numpy as np
        from study import SPECIESNET

        expected = np.zeros((1, 2498), np.float32)
        expected[0, :2] = [0.50001, 0.49999]
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            benchmark_performance, "CACHE", Path(tmp)
        ):
            folder = Path(tmp) / "1"
            folder.mkdir()
            (folder / "outputs.json").write_text('[["Identity:0", [1, 2498]]]')
            actual = expected.copy()
            actual[0, :2] = expected[0, 1::-1]
            actual.tofile(folder / "out0.bin")
            checks = benchmark_performance.check(
                1, {1: [expected]}, ["Identity:0"], classification=True
            )
            self.assertEqual(checks[0]["outside_tolerance"], 0)
            self.assertEqual(checks[0]["changed_labels"], 1)
            raw = deepcopy(self.raw)
            data = next(m for m in raw["models"] if m["model"] == SPECIESNET)
            row = next(c for c in data["checks"] if c["batch"] == 1)
            row["outputs"] = checks
            with self.assertRaisesRegex(ValueError, SPECIESNET):
                publish(raw, Path(tmp))
            del checks[0]["changed_labels"]
            with self.assertRaisesRegex(ValueError, SPECIESNET):
                publish(raw, Path(tmp))

    def test_trials_distinguish_calls_from_inputs(self):
        for trial in self.trials:
            row = trial_row(trial)
            count = len(trial["latency_ns"])
            self.assertEqual(row["calls"], count)
            self.assertEqual(row["inputs_processed"], trial["batch"] * count)

    def test_placement_note_follows_host_settings(self):
        from performance_report import cpu_setup

        host = {"platform": "Windows", "affinity_disabled": False}
        self.assertIn("separate cores", cpu_setup(host))
        host["affinity_disabled"] = True
        self.assertNotIn("separate cores", cpu_setup(host))

    def test_gate_requires_each_output_name_and_shape(self):
        from performance_gate import valid_outputs

        for data in self.raw["models"]:
            check = data["checks"][0]
            name = data["model"]
            batch = check["batch"]
            outputs = check["outputs"]
            for i, out in enumerate(outputs):
                with self.subTest(model=name, output=out["name"]):
                    rows = deepcopy(outputs)
                    rows.pop(i)
                    self.assertFalse(valid_outputs(name, batch, rows))
                    rows = deepcopy(outputs)
                    rows[i]["name"] += "_different"
                    self.assertFalse(valid_outputs(name, batch, rows))
                    rows = deepcopy(outputs)
                    rows[i]["shape"][-1] += 1
                    self.assertFalse(valid_outputs(name, batch, rows))

    def test_text_validation_rejects_bad_tokens_and_sentence_values(self):
        from performance_gate import valid_outputs

        for data in self.raw["models"]:
            if data["model"] != "embeddinggemma-300m":
                continue
            check = data["checks"][0]
            for i, key, bad in (
                (0, "vectors", 0),
                (0, "outside_vector_tolerance", 1),
                (0, "max_vector_error_fraction", 1.01),
                (0, "min_cosine", 0.9),
                (1, "outside_tolerance", 1),
            ):
                rows = [dict(x) for x in check["outputs"]]
                rows[i][key] = bad
                self.assertFalse(valid_outputs(data["model"], check["batch"], rows))

    def test_webgpu_live_buffers_are_not_request_counts(self):
        record = next(t for t in self.trials if t["mode"] == "allocations")
        counters = dict(
            record["allocation_counters"],
            native_before={"webgpu": {"NumAllocs": 31}},
            native_after={"webgpu": {"NumAllocs": 28}},
        )
        row = trial_row(dict(record, allocation_counters=counters))
        self.assertNotIn("ort_webgpu_NumAllocs_per_call", row)

    def test_heap_census_requires_matching_controls_and_run_count(self):
        import heap_counts

        record = next(t for t in self.trials if t["mode"] == "allocations")
        sample = dict(
            collector=heap_counts.COLLECTOR,
            controls=heap_counts.CONTROLS,
            runs=100,
            requests=20,
            frees=17,
            bytes=4500,
            rust_requests=5,
            rust_frees=3,
        )

        def row(heap):
            a = dict(record["allocation_counters"], heap=heap)
            return trial_row(dict(record, allocation_counters=a))

        self.assertNotIn("asan_requests_per_call", row(None))
        self.assertEqual(row(sample)["asan_requests_per_call"], 0.2)
        self.assertEqual(row(sample)["asan_frees_per_call"], 0.17)
        self.assertEqual(row(sample)["asan_requested_bytes_per_call"], 45)
        for change in (
            dict(collector="unknown"),
            dict(runs=99),
            dict(controls={}),
            dict(controls=dict(heap_counts.CONTROLS, private=[0, 0, 0])),
            dict(bytes=-1),
            dict(requests=4),
            dict(frees=2),
            dict(bytes=1.5),
            dict(rust_requests=False),
            dict(requests=0, rust_requests=0),
        ):
            with self.assertRaisesRegex(ValueError, "heap calibration"):
                row(dict(sample, **change))

    def test_missing_heap_evidence_blocks_a_win(self):
        suite = deepcopy(self.raw)
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        urls = [f"{name}.onnx" for name in hub]
        model = suite["models"][0]
        record = next(
            t
            for t in model["trials"]
            if t["mode"] == "allocations" and t["batch"] == 1 and t["backend"] == "cpu"
        )
        record["allocation_counters"].pop("heap", None)
        self.assertIn(
            (
                f"{model['model']} CPU vs CPU batch 1",
                "asan_requests_per_call",
                "missing",
            ),
            list(audit(suite, hub, urls)),
        )

    def test_unverified_allocation_total_is_rejected(self):
        record = next(t for t in self.trials if t["mode"] == "allocations")
        counters = dict(record["allocation_counters"], total_allocations=0)
        with self.assertRaisesRegex(ValueError, "Unverified process allocation"):
            trial_row(dict(record, allocation_counters=counters))

    def test_saved_trials_keep_their_device_order_and_measurements(self):
        model = deepcopy(self.raw["models"][0])
        gpu = next(
            t
            for t in model["trials"]
            if t["backend"] == "wgpu" and t["mode"] == "timing" and t["trial"] == 2
        )
        for key, bad in [
            ("trial", 1),
            ("device", "another adapter"),
            ("elapsed_ns", sum(gpu["latency_ns"]) - 1),
            ("latency_ns", [0] * len(gpu["latency_ns"])),
        ]:
            with (
                self.subTest(key=key),
                patch.dict(gpu, {key: bad}),
                self.assertRaises(ValueError),
            ):
                summarize(model, list(map(trial_row, model["trials"])))

    def test_text_inputs_are_pinned_to_passages_and_token_ids(self):
        hub = json.loads((DOCS / "hub-results.json").read_bytes())
        urls = [f"{name}.onnx" for name in hub]
        data = next(
            m for m in self.raw["models"] if m["model"] == "embeddinggemma-300m"
        )
        for key, bad in [("samples", ["unknown"]), ("input_sha256", "0" * 64)]:
            with (
                self.subTest(key=key),
                patch.dict(data["inputs"]["1"], {key: bad}),
                self.assertRaisesRegex(ValueError, "Text benchmark"),
            ):
                list(audit(self.raw, hub, urls))

    def test_measurement_scopes(self):
        for trial in self.trials:
            row = trial_row(trial)
            if trial["mode"] == "timing":
                self.assertIsNone(trial["memory"])
                self.assertIsNone(trial["allocation_counters"])
                self.assertGreater(row["load_ms"], 0)
                self.assertGreaterEqual(row["load_first_ms"], row["load_ms"])
                self.assertGreaterEqual(row["p99_ms"], row["p95_ms"])
                self.assertGreaterEqual(row["p95_ms"], row["median_ms"])
            elif trial["mode"] == "allocations":
                self.assertIsNone(trial["memory"])
                self.assertGreaterEqual(row["rust_allocations_per_call"], 0)
                self.assertNotIn("median_ms", row)
            else:
                self.assertEqual(trial["mode"], "memory")
                self.assertIsNone(trial["allocation_counters"])
                self.assertNotIn("median_ms", row)

    def test_optional_cuda_keeps_both_webgpu_baselines_separate(self):
        from latency_plot import best_ort_rate
        from performance_report import throughput_rows

        cpu = {"steelix": {"samples_per_second": 30}}
        gpu = {
            "steelix": {"samples_per_second": 90},
            "ort": {"samples_per_second": 80},
            "windows": {"samples_per_second": 100},
        }
        groups = [("CPU", 1, cpu), ("GPU", 1, gpu)]
        legacy = [({}, groups)]
        self.assertEqual(throughput_rows(legacy), legacy)
        paired = [({"cuda": {}}, groups)]
        with self.assertRaisesRegex(ValueError, "complete"):
            throughput_rows(legacy + paired)
        cuda = {"samples_per_second": 200, "range": [125, 250]}
        with patch("cuda_report.cuda_metrics", return_value={1: cuda}):
            (_, plotted), = throughput_rows(paired)
        (_, _, host), (_, _, graphics) = plotted
        self.assertEqual(host, cpu)
        self.assertNotIn("cuda", cpu)
        self.assertNotIn("cuda", gpu)
        self.assertEqual(graphics, dict(gpu, cuda=cuda))
        self.assertEqual(best_ort_rate(graphics), 100)
        graphics["ort"] = {"samples_per_second": 150}
        self.assertEqual(best_ort_rate(graphics), 150)
        graphics["ort_cuda"] = {"samples_per_second": 175}
        self.assertEqual(best_ort_rate(graphics), 150)
        self.assertEqual(best_ort_rate(graphics, ort_cuda=True), 175)
        graphics["ort_cuda"] = {"samples_per_second": 90}
        self.assertEqual(best_ort_rate(graphics, ort_cuda=True), 150)
        graphics["ort_cuda"] = {"status": "missing"}
        self.assertEqual(best_ort_rate(graphics, ort_cuda=True), 150)

    def test_ort_cuda_overview_uses_one_timing_binary_across_all_models(self):
        from benchmark_ort_cuda import digest
        from performance_gate import valid_outputs

        models = self.raw["models"]
        if not any("ort_cuda" in model for model in models):
            return
        binaries = set()
        for model in models:
            with self.subTest(model=model["model"]):
                series = model["ort_cuda"]
                binaries.add(series["binary_sha256"])
                self.assertEqual(series["device"], model["host"]["ort_gpu"])
                self.assertCountEqual([c["batch"] for c in series["checks"]], [1, 4, 8])
                for check in series["checks"]:
                    batch = check["batch"]
                    self.assertGreater(check["provider_nodes"]["CUDAExecutionProvider"], 0)
                    self.assertEqual(check["source_sha256"], digest(model["inputs"][str(batch)]))
                    self.assertTrue(check["outputs"])
                    self.assertIs(check["outputs_valid"], valid_outputs(model["model"], batch, check["outputs"]))
                self.assertCountEqual(
                    [(t["batch"], t["trial"]) for t in series["trials"]],
                    [(b, i) for b in (1, 4, 8) for i in (1, 2, 3)],
                )
                for t in series["trials"]:
                    self.assertEqual((t["runtime"], t["backend"], t["mode"]), ("ort", "cuda", "timing"))
                    self.assertEqual(t["model"], model["model"])
                    self.assertEqual(len(t["latency_ns"]), model["methodology"]["runs"])
        self.assertEqual(len(binaries), 1)
        self.assertRegex(binaries.pop(), r"^[0-9a-f]{64}$")

    def test_ort_cuda_lead_shows_both_steelix_losses_in_the_overview(self):
        from latency_plot import paired
        from matplotlib.figure import Figure

        def rate(backend, value):
            return dict(backend=backend, samples_per_second=value, range=(value - 1, value + 1))

        host = dict(cpu="CPU", steelix_gpu="GPU (Vulkan)", ort_webgpu="Vulkan")
        model = dict(model=next(iter(MODELS)), host=host)
        groups = [
            ("CPU", 1, dict(steelix=rate("CPU", 100), ort=rate("CPU", 50))),
            ("GPU", 1, dict(
                steelix=rate("WGPU (Vulkan)", 120), cuda=rate("CUDA", 150),
                ort=rate("WebGPU", 90), windows=rate("WebGPU", 100), ort_cuda=dict(rate("CUDA", 200), outputs_valid=False),
            )),
        ]
        with patch.object(Figure, "savefig", autospec=True) as save:
            paired([(model, groups)], MODELS, None, throughput=True)
        cpu, gpu = save.call_args.args[0].axes
        self.assertEqual([p.get_width() for p in gpu.patches], [120, 150, 90, 100, 200])
        self.assertEqual([p.get_facecolor() for p in gpu.patches],
                         [p.get_facecolor() for p in gpu.get_legend().get_patches()])
        for left, right in zip(gpu.patches, gpu.patches[1:]):
            self.assertLess(left.get_y() + left.get_height(), right.get_y())
        self.assertEqual([t.get_text() for t in gpu.texts if "%" in t.get_text()], ["-40.0%", "-25.0%"])
        self.assertEqual([t.get_text() for t in cpu.texts if "%" in t.get_text()], ["+100.0%"])
        self.assertEqual([t.get_text() for t in gpu.texts if t.get_text().endswith("*")], ["200.0*"])
        marker, = [t for t in gpu.figure.texts if t.get_text().startswith("*")]
        hardware = gpu.figure.texts[-1]
        self.assertIn("Gains include their timings.", marker.get_text())
        self.assertEqual(marker.get_color(), hardware.get_color())
        self.assertLess(hardware.get_position()[1], marker.get_position()[1])
        self.assertLess(marker.get_position()[1], gpu.get_position().y0)
        groups[1][2]["ort_cuda"]["outputs_valid"] = True
        with patch.object(Figure, "savefig", autospec=True) as save:
            paired([(model, groups)], MODELS, None, throughput=True)
        fig = save.call_args.args[0]
        self.assertFalse(any("*" in t.get_text() for t in [*fig.texts, *fig.axes[1].texts]))

    def test_cpu_placement_notes_keep_api_and_batch_exceptions(self):
        from latency_plot import cpu_placement_notes

        def check(batch, used):
            return dict(runtime="ort", backend="wgpu", batch=batch, cpu_ops={"Shape": 1} if used else {})

        data = dict(model="perch-v2", checks=[check(1, False), check(4, True)],
                    windows_webgpu=dict(checks=[check(1, False), check(4, False)]))
        notes = cpu_placement_notes([(data, [])], MODELS)
        self.assertIn("WebGPU/Vulkan", notes[0])
        self.assertIn("Perch at batch 4 (1/2)", notes[0])
        self.assertIn("WebGPU/D3D12 ran no model operations on the CPU", notes[1])
        data["windows_webgpu"]["checks"][1] = check(4, True)
        combined, = cpu_placement_notes([(data, [])], MODELS)
        self.assertIn("Perch at batch 4 (1/2 for each API)", combined)

    def test_overview_bars_match_trials(self):
        from matplotlib.figure import Figure

        results = [
            (model, summarize(model, list(map(trial_row, model["trials"]))))
            for model in self.raw["models"]
        ]
        original = deepcopy(results)
        for startup in (False, True):
            with patch.object(Figure, "savefig", autospec=True) as save:
                overview(results, None, startup=startup)
            self.assertEqual(results, original)
            fig = save.call_args.args[0]
            axes = fig.axes
            legends = fig.legends if startup else [ax.get_legend() for ax in axes]
            entries = [p for key in legends for p in key.get_patches()]
            labels = [
                "Steelix CPU", "ONNX Runtime CPU", "Steelix WGPU/Vulkan",
                "ONNX Runtime WebGPU/Vulkan", "ONNX Runtime WebGPU/D3D12",
            ]
            if not startup and "cuda" in results[0][0]:
                labels.insert(3, "Steelix CUDA")
            if not startup and "ort_cuda" in results[0][0]:
                labels.append("ONNX Runtime CUDA")
                hardware = fig.texts[-1]
                notes = [t for t in fig.texts if "operations on the CPU" in t.get_text()]
                self.assertEqual(len(notes), 2)
                for note in notes:
                    self.assertLess(note.get_position()[1], axes[0].get_position().y0)
                    self.assertEqual(note.get_color(), hardware.get_color())
                    self.assertIn("batches 1, 4 and 8", note.get_text())
                self.assertIn("WebGPU", notes[0].get_text())
                self.assertIn("DINOv3 and EmbeddingGemma", notes[0].get_text())
                self.assertIn("CUDA", notes[1].get_text())
                self.assertIn("DINOv3, Perch and EmbeddingGemma", notes[1].get_text())
            self.assertEqual([p.get_label() for p in entries], labels)
            self.assertEqual(len({p.get_facecolor() for p in entries}), len(labels))
            fields = (
                ("load_ms", "load_first_ms", "median_ms")
                if startup
                else ("samples_per_second", "samples_per_second")
            )
            self.assertEqual(len(axes), len(fields))
            for column, (ax, field) in enumerate(zip(axes, fields, strict=True)):
                if startup:
                    expected = [
                        row[field] for _, groups in results for _, _, pair in groups
                        for row in pair.values() if field in row
                    ]
                else:
                    expected = [
                        median(values) for model, _ in results for batch in (1, 4, 8)
                        for _, values in overview_rates(model, ("cpu", "wgpu")[column], batch)
                    ]
                self.assertEqual([bar.get_width() for bar in ax.patches], expected)
                self.assertTrue(all(bar.get_x() == 0 for bar in ax.patches))
                self.assertEqual(ax.get_xlim()[0], 0)
                if startup:
                    self.assertIn("ms", ax.get_title(loc="left"))
            if startup:
                self.assertEqual(axes[0].get_xlim(), axes[1].get_xlim())
                self.assertIn("Warm result", axes[2].get_title(loc="left"))
                self.assertNotEqual(axes[1].get_xlim(), axes[2].get_xlim())

    def test_trial_ranges_and_gains(self):
        from matplotlib.figure import Figure

        results = [
            (m, summarize(m, list(map(trial_row, m["trials"]))))
            for m in self.raw["models"]
        ]
        with patch.object(Figure, "savefig", autospec=True) as save:
            overview(results, None)
        for ax, backend in zip(
            save.call_args.args[0].axes, ("cpu", "wgpu"), strict=True
        ):
            labels = []
            for model, _ in results:
                for batch in (1, 4, 8):
                    rows = list(overview_rates(model, backend, batch))
                    best = max((median(v) for rt, v in rows if rt == "ort"), default=None)
                    for rt, values in rows:
                        labels.append(f"{min(values):.1f}–{max(values):.1f}")
                        if rt == "steelix" and best:
                            labels.append(f"{median(values) / best - 1:+.1%}")
            self.assertEqual(
                [
                    t.get_text()
                    for t in ax.texts
                    if "–" in t.get_text() or "%" in t.get_text()
                ],
                labels,
            )

    def test_detail_charts_keep_all_measurements(self):
        from matplotlib.figure import Figure

        results = [
            (m, summarize(m, list(map(trial_row, m["trials"]))))
            for m in self.raw["models"]
        ]
        with patch.object(Figure, "savefig", autospec=True) as save:
            plots(results, Path("."))
        charts = {path.stem: fig for (fig, path), _ in save.call_args_list}
        for metric, fields in [
            ("memory", ("ram", "vram")),
            (
                "heap",
                (
                    "asan_requests_per_call",
                    "asan_frees_per_call",
                    "asan_requested_bytes_per_call",
                ),
            ),
            (
                "allocations",
                tuple(
                    f"rust_{k}_per_call"
                    for k in (
                        "allocations",
                        "reallocations",
                        "deallocations",
                        "bytes_allocated",
                    )
                ),
            ),
            (
                "arena",
                ("ort_cpu_NumAllocs_per_call", "ort_cpu_backing_allocations_per_call"),
            ),
            ("accuracy", ("max_error", "max_mean", "outside")),
        ]:
            chart = charts[f"performance-{metric}"]
            axes = iter(chart.axes)
            for field in fields:
                values = []
                for model, groups in results:
                    labels = [None]
                    if metric == "accuracy" and model["model"] == "embeddinggemma-300m":
                        labels = ["last_hidden_state", "sentence_embedding"]
                    for label in labels:
                        start = len(values)
                        for device, batch, pair in groups:
                            for rt, row in pair.items():
                                if metric == "arena" and rt == "steelix":
                                    continue
                                if row.get("status") == "missing":
                                    values.append(None)
                                elif metric == "memory":
                                    values.append(row[field])
                                elif metric == "accuracy":
                                    source = model["windows_webgpu"] if rt == "windows" else model
                                    (outputs,) = [
                                        c["outputs"]
                                        for c in source["checks"]
                                        if c["backend"]
                                        == ("cpu" if device == "CPU" else "wgpu")
                                        and c["batch"] == batch
                                        and c["runtime"] == ("ort" if rt == "windows" else rt)
                                    ]
                                    if label:
                                        outputs = [
                                            o for o in outputs if o["name"] == label
                                        ]
                                    values.append(
                                        {
                                            "max_error": max(
                                                o["max_abs"] for o in outputs
                                            ),
                                            "max_mean": max(
                                                o["mean_abs"] for o in outputs
                                            ),
                                            "outside": sum(
                                                o["outside_tolerance"] for o in outputs
                                            ),
                                        }[field]
                                    )
                                else:
                                    values.append(row["alloc"].get(field))
                        if metric == "accuracy":
                            current = values[start:]
                            scale = max(filter(None, current), default=1)
                            values[start:] = [v / scale if v is not None else None for v in current]
                if len(chart.axes) < len(fields) and all(v == 0 for v in values):
                    label = {
                        "outside": "values outside tolerance",
                        "asan_requests_per_call": "requests including resizes",
                        "asan_frees_per_call": "frees",
                        "asan_requested_bytes_per_call": "bytes requested",
                        "rust_reallocations_per_call": "resizes",
                        "ort_cpu_backing_allocations_per_call": "new backing allocations",
                    }[field]
                    self.assertTrue(
                        any(
                            f"0 {label} in every case" in t.get_text()
                            for t in chart.texts
                        )
                    )
                    continue
                combined = field == "rust_deallocations_per_call" and chart.axes[0].get_title(loc="left") == "Allocations = frees"
                ax = chart.axes[0] if combined else next(axes)
                self.assertEqual(
                    [bar.get_width() for bar in ax.patches],
                    [v for v in values if v is not None],
                )
                self.assertEqual(
                    sum(t.get_text() == "—" for t in ax.texts), values.count(None)
                )
                if metric == "heap":
                    from matplotlib.text import Annotation

                    self.assertEqual(
                        [t.get_text() for t in ax.texts if isinstance(t, Annotation)],
                        [
                            "—" if v is None else f"{v:,.2f}".rstrip("0").rstrip(".")
                            for v in values
                        ],
                    )
            self.assertIsNone(next(axes, None))

    def test_ort_backing_requests_include_reserves_and_regions_freed(self):
        trial = deepcopy(
            next(
                t
                for t in self.trials
                if t["runtime"] == "ort" and t["mode"] == "allocations"
            )
        )
        counters = trial["allocation_counters"]
        start, end = [counters["native_" + side]["cpu"] for side in ("before", "after")]
        for field, delta in {
            "NumReserves": 2,
            "NumArenaExtensions": -1,
            "NumArenaShrinkages": 4,
        }.items():
            end[field] = str(int(start[field]) + delta)
        key = "ort_cpu_backing_allocations_per_call"
        self.assertEqual(trial_row(trial)[key], 5 / len(trial["latency_ns"]))
        end["NumArenaShrinkages"] = start["NumArenaShrinkages"]
        with self.assertRaisesRegex(ValueError, "arena deltas"):
            trial_row(trial)
        del end["NumArenaShrinkages"]
        self.assertNotIn(key, trial_row(trial))

    def check_csv(self, path, trials, data):
        from performance_report import measurement_sources

        models = {m["model"]: m for m in data["models"]}
        separate = any(measurement_sources(model) for model in models.values())
        observed = {}
        with path.open(encoding="utf-8") as file:
            for row, trial in zip(csv.DictReader(file), trials, strict=True):
                expected = trial_row(trial, model=models[trial["model"]] if separate else None)
                self.assertEqual(
                    {k: v for k, v in row.items() if v},
                    {k: str(v) for k, v in expected.items() if v is not None},
                )
                if row["runtime"] == "steelix" and row["measurement"] == "allocations":
                    for metric in ("rust_allocations_per_call", "rust_reallocations_per_call"):
                        self.assertEqual(float(row[metric]), 0, (row["model"], row["backend"], row["batch"], metric))
                    sample = trial["allocation_counters"]["heap"]
                    self.assertEqual(float(row["asan_requests_per_call"]), sample["requests"] / sample["runs"])
                    if sample["requests"]:
                        observed[row["model"], trial["backend"], trial["batch"]] = tuple(
                            sample[k] for k in ("requests", "frees", "bytes", "rust_requests", "rust_frees")
                        )
        # The calibrated ASan runs are separate from the Rust allocator runs.
        # Pin their nonzero observations to the exact snapshot. Require zero
        # on all other revisions and continue to score every observed count.
        expected = {}
        if (path.name == f"{STEM}.csv" and provenance(models["perch-v2"], "steelix")["revision"]
                == "6100b837b3fd51c5490d706bbddaac833b181b1a"):
            expected = {
                ("perch-v2", "wgpu", 4): (49, 1, 21_770, 0, 0),
                ("perch-v2", "wgpu", 8): (500, 20, 290_480, 40, 20),
            }
        self.assertEqual(observed, expected)

    def check_plots(self, report, out, prefix):
        expected = {
            f"{prefix}-{metric}.png"
            for metric in (
                "overview",
                "load-times",
                "latency",
                "batching",
                "by-metric",
                "memory",
                "allocations",
                "heap",
                "arena",
                "accuracy",
            )
        }
        pattern = f"{prefix}-*.png" if out == DOCS or (out / "cuda.md").exists() else "*.png"
        self.assertEqual({p.name for p in (out / "assets").glob(pattern)}, expected)
        for name in expected:
            self.assertEqual(report.count(f"](assets/{name})"), 1)
            self.assertTrue((DOCS / "assets" / name).is_file())
        for metric in ("overview", "load-times", "latency", "batching"):
            self.assertIn(
                f"assets/{prefix}-{metric}.png", report.split("<details>")[0]
            )

    def test_published_other_report(self):
        import other
        from performance_report import collect

        raw = json.loads(gzip.decompress((DOCS / "other.json.gz").read_bytes()))
        models, results = collect(raw, other=True, pinned=True)
        report = (DOCS / "other.md").read_text(encoding="utf-8")
        self.assertEqual(report, other.document(results, models))
        self.check_plots(report, DOCS, "other")
        self.check_csv(DOCS / "other.csv", (t for data, _ in results
                                           for group in (data, data.get("windows_webgpu", {}))
                                           for t in group.get("trials", [])), raw)

    def test_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "docs"
            publish(self.raw, out)
            for ext in ("csv", "md"):
                file = f"{STEM}.{ext}"
                self.assertEqual(
                    (DOCS / file).read_text(encoding="utf-8"),
                    (out / file).read_text(encoding="utf-8"),
                )
            self.assertEqual(json.loads((out / f"{STEM}.json").read_bytes()), self.raw)
            self.check_csv(out / f"{STEM}.csv", self.trials, self.raw)
            if "cuda" in self.raw["models"][0]:
                self.assertEqual((DOCS / "cuda.md").read_bytes().replace(b"\r\n", b"\n"),
                                 (out / "cuda.md").read_bytes())
                names = {"cuda-overview.png", "cuda-latency.png", "cuda-resources.png", "cuda-batching.png"}
                for path in (out, DOCS):
                    self.assertEqual({p.name for p in (path / "assets").glob("cuda-*.png")}, names)
                    for name in names:
                        self.assertIn(f"](assets/{name})", (path / "cuda.md").read_text(encoding="utf-8"))
            report = (out / f"{STEM}.md").read_text(encoding="utf-8")
            self.check_plots(report, out, "performance")
            self.assertIn("[BoquilaHub](hub.md)", report)
            self.assertIn("uv run tools/plot_bench.py", report)
            self.assertIn("## Reproduce", report)
            self.assertIn("## Output differences", report)
            for source in ("../tools/study.json", f"{STEM}.json", f"{STEM}.csv", "cuda-five.json.gz",
                           "cuda-measurements.csv.gz"):
                self.assertIn(f"]({source})", report)
            self.assertIn("47c3d6e4fe4c8d1d8ddd3dfd98ff3264285dde95/docs/performance-comparison.md", report)
            readme = (DOCS.parent / "README.md").read_text(encoding="utf-8")
            self.assertIn("docs/assets/performance-overview.png", readme)
