"""Exercise the published catalog without fetching model weights in CI."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from statistics import median
from unittest.mock import patch

from batch_scaling import hub_scaling
from benchmark_models import detection_errors, failed, reusable
import point_cloud_report as profiles
import webgpu_trace
from study import MANIFEST, PROFILE_MODELS
from study_report import (
    BACKENDS,
    BATCHES,
    DATA,
    MODELS,
    chart,
    clear_lead,
    cuda_summary,
    hub_api,
    latency,
    low_score_only,
    matches,
    paired_snapshot,
    profile_rows,
    render,
    validate_coverage,
    win_count,
)


class StudyReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads(DATA.read_bytes())

    def test_backend_accuracy_requires_every_batch(self):
        row = deepcopy(self.rows["dinov3-vits16"])
        self.assertTrue(matches(row, "ort"))
        row["ort-wgpu-8"]["outputs"][0]["outside"] = 1
        self.assertFalse(matches(row, "ort"))
        self.assertTrue(matches(row, "ort", backends=("cpu",)))
        self.assertFalse(matches(row, "ort", backends=("wgpu",)))

    def test_published_comparisons(self):
        self.assertTrue(self.rows)
        self.assertEqual(BATCHES, (1, 2, 4, 8))
        for name, row in self.rows.items():
            with self.subTest(model=name):
                self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(row["ops"])
                self.assertEqual(set(row["input_sha256"]), {"1", "2", "4", "8"})
                self.assertEqual(set(row["binaries"]), {"ort", "steelix"})
                if name == "dinov3-vits16":
                    self.assertTrue(row["ort-wgpu-1"]["cpu_fallback_allowed"])
                base = row["steelix-cpu-1"]["outputs"]
                self.assertTrue(base)
                for backend in BACKENDS:
                    for b in BATCHES:
                        case = row[f"steelix-{backend}-{b}"]
                        self.assertIn(case["execution_batch"], (1, b))
                        self.assertEqual(len(case["trials"]), 5)
                        for trial in case["trials"]:
                            self.assertEqual(len(trial["latency_ns"]), 5)
                        ort = row[f"ort-{backend}-{b}"]
                        if "error" not in ort:
                            self.assertIn(ort["execution_batch"], (1, b))
                            self.assertTrue(ort["outputs"])
                            for a, v in zip(base, ort["outputs"], strict=True):
                                self.assertEqual(a["name"], v["name"])
                                self.assertEqual(v["shape"], [b, *a["shape"][1:]])
                                self.assertGreaterEqual(v["outside"], 0)
                            self.assertEqual(len(ort["trials"]), 5)
                            if b > 1 and ort["execution_batch"] == 1 and row["native"]:
                                self.assertIn("native_error", ort)
                        self.assertGreater(latency(case), 0)
                        for a, v in zip(base, case["outputs"], strict=True):
                            self.assertEqual(a["name"], v["name"])
                            self.assertEqual(v["shape"], [b, *a["shape"][1:]])
                            self.assertGreaterEqual(v["outside"], 0)
                            self.assertGreaterEqual(v["max_abs"], 0)
                        if not matches(row):
                            self.assertIn("max_score_error", case["outputs"][0])
                            self.assertLess(case["outputs"][0]["max_score_error"], 1e-4)

    def test_partially_missing_output_is_not_a_match(self):
        row = deepcopy(self.rows["perch-v2"])
        self.assertTrue(matches(row))
        row["steelix-wgpu-2"]["outputs"].pop()
        self.assertFalse(matches(row))

    def test_threshold_crossing_inside_float_tolerance(self):
        import numpy as np

        a = np.zeros((1, 2, 6), np.float32)
        a[0, :, 4] = [0.000999, 0.001001]
        stats = detection_errors(a, a[:, ::-1])
        self.assertEqual(stats["outside_rows"], 0)
        self.assertEqual(stats["threshold_crossings"], 2)
        self.assertTrue(failed({"outputs": [dict(stats, outside=0)]}))

    def test_cai_photos(self):
        for version in ("10x", "26x"):
            row = self.rows[f"cai_uk_mammals_yolo{version}_v1.0.0"]
            name = f"cai_uk_mammals_yolo{version}_v1.0.0"
            self.assertTrue(low_score_only(name, row))
            self.assertFalse(low_score_only("another model", row))
            self.assertFalse(low_score_only(name, dict(row, photo_checks={})))

            for key, value in [
                ("rows_outside_above_0.001", 1),
                ("highest_affected_score", 0.001),
                ("max_score_error", 0.01),
            ]:
                bad = deepcopy(row)
                bad["steelix-wgpu-2"]["outputs"][0][key] = value
                self.assertFalse(low_score_only(name, bad))
            bad = deepcopy(row)
            del bad["photo_checks"]["steelix"]["cpu"]["outputs"][0]["ort_cpu_control"]
            self.assertFalse(low_score_only(name, bad))
            bad = deepcopy(row)
            control = bad["photo_checks"]["steelix"]["cpu"]["outputs"][0][
                "ort_cpu_control"
            ]
            control["version"] = "unrelated build"
            self.assertFalse(low_score_only(name, bad))
            bad = deepcopy(row)
            bad["photo_checks"]["ort"]["wgpu"]["outputs"][0]["threshold_crossings"] = 1
            self.assertTrue(low_score_only(name, bad))
            self.assertFalse(low_score_only(name, bad, "ort"))
            # Clean photo evidence cannot stand in for the synthetic batch of four.
            for b in (4, 8):
                for runtime in ("ort", "steelix"):
                    bad = deepcopy(row)
                    out = bad[f"{runtime}-wgpu-{b}"]["outputs"][0]
                    out["threshold_crossings"] = 1
                    self.assertFalse(low_score_only(name, bad, runtime))
            photos = row["photo_checks"]["steelix"]
            bad = deepcopy(row)
            for backend in BACKENDS:
                bad["photo_checks"]["steelix"][backend]["input_sha256"] = row[
                    "input_sha256"
                ]["4"]
            self.assertFalse(low_score_only(name, bad))
            with self.assertRaisesRegex(ValueError, "Photo inputs differ"):
                validate_coverage({name: bad}, [f"{name}.onnx"])
            self.assertEqual(
                photos["cpu"]["input_sha256"], photos["wgpu"]["input_sha256"]
            )
            for backend in BACKENDS:
                out = photos[backend]["outputs"][0]
                self.assertEqual(out["shape"], [4, 300, 6])
                self.assertGreater(out["rows_above_0.001"], 0)
                self.assertEqual(out["rows_outside_above_0.001"], 0)

    def test_unavailable_baseline_never_counts_as_a_win(self):
        cases = {
            "a": {
                "steelix-cpu-1": {"trials": [{"latency_ns": [1]}]},
                "ort-cpu-1": {"error": "unavailable"},
            }
        }
        self.assertEqual(win_count(cases, "cpu", 1), (0, 0))
        cases["a"]["ort-cpu-1"] = {"trials": [{"latency_ns": [2]}]}
        self.assertEqual(win_count(cases, "cpu", 1), (0, 1))
        case = deepcopy(self.rows["dinov3-vits16"])
        for runtime, t in (("steelix", 100), ("ort", 120)):
            case[f"{runtime}-cpu-1"]["trials"] = [{"latency_ns": [t]}] * 5
        self.assertEqual(win_count({"a": case}, "cpu", 1), (1, 1))
        case["ort-cpu-1"]["outputs"][0]["outside"] = 1
        self.assertEqual(win_count({"a": case}, "cpu", 1), (0, 1))

    def test_failing_cases_do_not_pass_on_resume(self):
        self.assertTrue(failed({"runtime": "steelix", "outputs": [{"outside": 1}]}))
        self.assertTrue(failed({"runtime": "steelix", "error": "missing output"}))
        self.assertFalse(failed({"runtime": "steelix", "outputs": [{"outside": 0}]}))

    def test_reject_incomplete_trials_and_other_devices(self):
        names = [f"{n}.onnx" for n in MODELS]
        validate_coverage(self.rows, names)
        for key, value in [
            ("trials", []),
            ("warmup", 0),
            ("device", "another adapter"),
            ("execution_batch", 4),
        ]:
            with self.subTest(key=key):
                row = deepcopy(self.rows)
                row["dinov3-vits16"]["ort-wgpu-2"][key] = value
                with self.assertRaises(ValueError):
                    validate_coverage(row, names)
        row = deepcopy(self.rows)
        row["dinov3-vits16"]["steelix-cpu-1"]["trials"][1]["latency_ns"].pop()
        with self.assertRaises(ValueError):
            validate_coverage(row, names)
        row = deepcopy(self.rows)
        row["dinov3-vits16"]["host"]["cpu"] = "another CPU"
        with self.assertRaises(ValueError):
            validate_coverage(row, names)

    def test_partial_catalog_and_stale_results(self):
        with self.assertRaises(ValueError):
            validate_coverage({"a": {}}, ["a.onnx", "b.onnx"])
        case = {
            "sha256": "abc",
            "input_sha256": "xyz",
            "warmup": 2,
            "runs": 5,
            "binary_sha256": "bin",
        }
        self.assertTrue(reusable({**case, "outputs": []}, case))
        for key in case:
            self.assertFalse(reusable({**case, key: None}, case))

    def test_partial_batch_coverage_is_rejected(self):
        names = [f"{n}.onnx" for n in MODELS]
        for batch in (4, 8):
            records = deepcopy(self.rows)
            row = records["dinov3-vits16"]
            values = row["input_sha256"]
            saved = values.pop(str(batch))
            with self.assertRaisesRegex(ValueError, "input hashes"):
                validate_coverage(records, names)
            values[str(batch)] = values["2"]
            with self.assertRaisesRegex(ValueError, "input hashes"):
                validate_coverage(records, names)
            values[str(batch)] = saved
            del row[f"ort-wgpu-{batch}"]
            with self.assertRaisesRegex(ValueError, f"ort-wgpu-{batch}"):
                validate_coverage(records, names)

    def test_graph_batch_dimension_is_pinned(self):
        for name, value in (("OWL", False), ("OWL", 1), ("batdetect2-uk", True)):
            with self.subTest(model=name, native=value):
                row = dict(self.rows[name], native=value)
                with self.assertRaisesRegex(ValueError, "study.json"):
                    validate_coverage({name: row}, [f"{name}.onnx"])

    def test_explicit_execution_policy_and_serial_retry_reason(self):
        reason = "right operand cannot broadcast on dim 0"
        for name, label, key, value in (
            ("dinov3-vits16", "ort-wgpu-8", "cpu_fallback_allowed", 1),
            ("dinov3-vits16", "steelix-wgpu-4", "cpu_fallback_allowed", True),
            ("dinov3-vits16", "ort-cpu-1", "execution_batch", True),
            ("dinov3-vits16", "ort-cpu-1", "native_error", reason),
            ("dinov3-vits16", "steelix-cpu-8", "native_error", reason),
            ("dinov3-vits16", "ort-cpu-4", "native_error", reason),
            ("batdetect2-uk", "ort-cpu-4", "native_error", reason),
            ("batdetect2-uk", "ort-cpu-8", "execution_batch", 8),
            ("OWL", "ort-cpu-4", "native_error", None),
            ("OWL", "ort-wgpu-8", "native_error", "unrelated error"),
        ):
            with self.subTest(model=name, case=label, key=key, value=value):
                row = deepcopy(self.rows[name])
                if value is None:
                    del row[label][key]
                else:
                    row[label][key] = value
                with self.assertRaisesRegex(ValueError, label):
                    validate_coverage({name: row}, [f"{name}.onnx"])

    def test_photo_control_must_match_synthetic_execution_policy(self):
        name = "cai_uk_mammals_yolo26x_v1.0.0"
        for runtime, key in (
            ("steelix", "execution_batch"),
            ("ort", "cpu_fallback_allowed"),
        ):
            with self.subTest(runtime=runtime):
                row = deepcopy(self.rows[name])
                check = row["photo_checks"][runtime]["wgpu"]
                if key == "execution_batch":
                    check[key] = 4 if check[key] == 1 else 1
                else:
                    check[key] = not check[key]
                self.assertFalse(low_score_only(name, row, runtime))
                with self.assertRaisesRegex(ValueError, "execution changed"):
                    validate_coverage({name: row}, [f"{name}.onnx"])

    def test_render_requires_consistent_executable_hashes(self):
        first, second = "OWL", "dinov3-vits16"
        rows = {name: deepcopy(self.rows[name]) for name in (first, second)}
        urls = [f"{name}.onnx" for name in rows]
        rows[second]["binaries"]["ort"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "executables"):
            validate_coverage(rows, urls)
        for row in rows.values():
            row["binaries"]["ort"] = "malformed"
        with self.assertRaisesRegex(ValueError, "executables"):
            validate_coverage(rows, urls)

    def test_sequential_execution_with_no_baseline(self):
        row = {"native": True}
        for device in BACKENDS:
            run = {
                "trials": [{"elapsed_ns": 10, "latency_ns": [10]}],
                "execution_batch": 1,
            }
            row[f"steelix-{device}-1"] = row[f"ort-{device}-1"] = run
            row[f"steelix-{device}-2"] = dict(
                run, trials=[{"elapsed_ns": 20, "latency_ns": [20]}]
            )
            row[f"ort-{device}-2"] = {"error": "unsupported"}
        (case,) = hub_scaling({"example": row}, 2)
        self.assertEqual(case.sequential, BACKENDS)
        self.assertEqual(case.cpu, (1.0, None))
        self.assertEqual(case.wgpu, (1.0, None))

    def test_clear_lead_needs_both_margin_and_consistent_trials(self):
        def case(*times):
            return {"trials": [{"latency_ns": [t]} for t in times]}

        base = case(120, 120, 120, 120, 120)
        self.assertTrue(clear_lead(case(100, 100, 100, 100, 100), base))
        self.assertTrue(clear_lead(case(*[100] * 5), case(*[110] * 5)))
        self.assertFalse(clear_lead(case(*[100] * 5), {"error": "unavailable"}))
        self.assertFalse(clear_lead(case(100, 100, 100, 100, 121), base))
        self.assertFalse(clear_lead(case(115, 115, 115, 115, 115), base))

    def test_profile_checks_are_backend_specific_for_the_baseline(self):
        from test_point_cloud_report import fixture

        raw, models = fixture()
        results, _ = profiles.collect(raw, models)
        model = raw["models"][0]
        baseline = dict(model, **{"steelix-wgpu-1": {"device": "GPU (Vulkan)"}})
        case = profile_rows(results, {"other": baseline})["instance"]
        for key in ("steelix-cpu-1", "steelix-wgpu-1", "ort-cpu-1", "ort-wgpu-1"):
            row = case[key]
            row["status"] = "different" if key == "ort-wgpu-1" else "matched"
            row["trials"] = [{"latency_ns": [1 if key.startswith("steelix") else 2]}] * row["repeats"]
        self.assertEqual(win_count({"instance": case}, "cpu", 1), (1, 1))
        self.assertEqual(win_count({"instance": case}, "wgpu", 1), (0, 1))
        case["steelix-cpu-1"]["trials"].pop()
        self.assertEqual(win_count({"instance": case}, "cpu", 1), (0, 1))

    def test_vulkan_paths_on_same_adapter_are_labelled_and_other_devices_rejected(self):
        rows = deepcopy(self.rows)
        row = next(iter(rows.values()))
        adapter = row["ort-wgpu-1"]["device"]
        row["steelix-wgpu-8"]["device"] = f"{adapter} (Vulkan)"
        row["steelix-wgpu-2"]["device"] = f"{adapter} (Vulkan HAL)"
        validate_coverage(rows, [f"{n}.onnx" for n in MODELS])
        self.assertEqual(hub_api(rows), "WGPU (Vulkan)")
        self.assertEqual(hub_api({"example": row}, (2,)), "WGPU (Vulkan HAL)")
        for other in (f"{adapter} (Dx12)", "another adapter (Vulkan)"):
            row["steelix-wgpu-8"]["device"] = other
            with self.assertRaisesRegex(ValueError, "Device changed"):
                validate_coverage(rows, [f"{n}.onnx" for n in MODELS])

    def test_gpu_rejection_keeps_cpu_and_photo_controls(self):
        name = "cai_uk_mammals_yolo10x_v1.0.0"
        row = deepcopy(self.rows[name])
        for batch in BATCHES:
            row[f"ort-wgpu-{batch}"] = {"error": webgpu_trace.UNSUPPORTED}
        row["photo_checks"]["ort"]["wgpu"] = {"error": webgpu_trace.UNSUPPORTED}
        validate_coverage({name: row}, [name + ".onnx"])
        self.assertEqual(win_count({name: row}, "wgpu", 1), (0, 0))
        self.assertEqual(win_count({name: row}, "cpu", 1), (1, 1))
        row["photo_checks"]["ort"]["cpu"]["outputs"][0]["threshold_crossings"] = 1
        self.assertEqual(win_count({name: row}, "cpu", 1), (0, 1))

    def test_stable_different_adapters_are_rejected(self):
        rows = deepcopy(self.rows)
        for row in rows.values():
            for batch in BATCHES:
                row[f"ort-wgpu-{batch}"]["device"] = "unrelated adapter"
        with self.assertRaisesRegex(ValueError, "different adapters"):
            validate_coverage(rows, [f"{n}.onnx" for n in MODELS])

    def test_adapter_name_parentheses_are_significant(self):
        rows = deepcopy(self.rows)
        for row in rows.values():
            for batch in BATCHES:
                row[f"ort-wgpu-{batch}"]["device"] = "Example"
                row[f"steelix-wgpu-{batch}"]["device"] = "Example (Mobile) (Vulkan)"
        with self.assertRaisesRegex(ValueError, "different adapters"):
            validate_coverage(rows, [f"{n}.onnx" for n in MODELS])

    def test_batch_gain(self):
        for batch in (2, 4, 8):
            rows = {r.model: r for r in hub_scaling(self.rows, batch)}
            self.assertEqual(
                set(rows), {name for name, r in self.rows.items() if r["native"]}
            )
            for name, result in rows.items():
                for device in BACKENDS:
                    for rt, value in zip(
                        ("steelix", "ort"), getattr(result, device), strict=True
                    ):
                        pair = [
                            self.rows[name][f"{rt}-{device}-{b}"] for b in (1, batch)
                        ]
                        if any("error" in run for run in pair):
                            self.assertIsNone(value)
                            continue
                        one, larger = (
                            median(t["elapsed_ns"] for t in run["trials"])
                            for run in pair
                        )
                        self.assertAlmostEqual(value, batch * one / larger)

    def test_hub_legend_identifies_each_backend_and_its_bars(self):
        from matplotlib.colors import to_hex
        from latency_plot import bar_keys

        records = {"perch-v2": self.rows["perch-v2"]}
        with patch("matplotlib.figure.Figure.savefig", autospec=True) as save:
            chart(records, 1, None)
        ax = save.call_args.args[0].axes[0]
        keys = bar_keys("WGPU (Vulkan)", "WebGPU (Vulkan)", windows=False)
        entries = [item for panel in keys.values() for item in panel.values()]
        self.assertTrue({name for name, _ in entries} <= {t.get_text() for t in ax.texts})
        expected = [to_hex(color) for _, color in entries]
        self.assertEqual(len(set(expected)), 4)
        colors = [to_hex(p.get_facecolor()) for p in ax.patches]
        self.assertEqual(colors[:4], expected)
        self.assertEqual(colors[-4:], expected)

    def test_webgpu_sessions_are_shown_but_mixed_steelix_runs_are_excluded(self):
        row = deepcopy(self.rows["dinov3-vits16"])
        row["steelix-wgpu-1"]["device"] = row["ort-wgpu-1"]["device"] + " (Vulkan HAL)"
        for hybrid in (True, False):
            extra = deepcopy(row)
            device = row["ort-wgpu-1"]["device"] + " (Vulkan)"
            extra["steelix-wgpu-1"]["device"] = device + (" + CPU" if hybrid else "")
            records = {"original": row, "extra": extra}
            with patch("matplotlib.figure.Figure.savefig", autospec=True) as saved:
                chart(records, 1, None)
            labels = [t.get_text() for t in saved.call_args.args[0].axes[0].texts]
            self.assertEqual(any("§" in t for t in labels), not hybrid)
            self.assertTrue(any("WebGPU may use CPU" in t for t in labels))
            self.assertEqual(win_count(records, "wgpu", 1), (1, 1) if hybrid else (2, 2))
            self.assertEqual(labels.count("—"), 2 if hybrid else 0)

    def test_snapshot_requires_one_matching_pair_of_executables(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            suite = json.loads((DATA.parent / "performance-comparison.json").read_bytes())
            models = suite["models"]
            row = next(iter(self.rows.values()))
            pin = MANIFEST["batch_snapshot"]
            self.assertEqual(paired_snapshot(self.rows, out), dict(pin, binaries=row["binaries"]))
            with patch.dict(row["steelix-cpu-1"]["trials"][0], elapsed_ns=12345):
                self.assertIsNone(paired_snapshot(self.rows, out))

            # A new run can use the current suite's provenance only if both binaries match.
            for model in models:
                for rt in ("ort", "steelix"):
                    model["binaries"][rt + "-timing"] = row["binaries"][rt]

            def snapshot():
                (out / "performance-comparison.json").write_text(json.dumps(suite))
                return paired_snapshot(self.rows, out)

            with patch.dict(pin, hub_sha256="0" * 64):
                self.assertEqual(snapshot()["revision"], models[0]["revision"])
                with patch.dict(models[-1], revision="a" * 40):
                    self.assertIsNone(snapshot())
                with patch.dict(models[-1]["binaries"], {"ort-timing": "f" * 64}):
                    self.assertIsNone(snapshot())
                with patch.dict(row["binaries"], steelix="0" * 64):
                    self.assertIsNone(snapshot())

    def test_separate_cuda_timings_keep_failed_checks_and_split_batches(self):
        run = dict(execution_batch=4, median_ms=2, outputs_valid=True, cpu_nodes=0)
        pairs = {4: {
            "faster": dict(cuda=run, ort_cuda=dict(run, median_ms=3, outputs_valid=False)),
            "slower": dict(cuda=dict(run, execution_batch=2), ort_cuda=dict(run, median_ms=1, cpu_nodes=1)),
            "missing": dict(cuda=run),
        }}
        headline, checks, batching = cuda_summary(pairs)
        self.assertIn("1/2 cases, timed separately", headline)
        self.assertIn("passed output checks in 1/2", headline)
        self.assertIn("ONNX Runtime CUDA was faster on slower (batch 4)", checks)
        self.assertIn("used CPU operations in 1", checks)
        self.assertIn("Steelix CUDA split 1", batching)
        self.assertIn("0 ran whole batches", batching)

    def test_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            file = DATA.parent / "performance-comparison.json"
            (out / file.name).write_bytes(file.read_bytes())
            render(self.rows, out)
            self.assertTrue((out / "assets/hub-batching.png").is_file())
            markdown = (out / "hub.md").read_text(encoding="utf-8")
            self.assertEqual(
                markdown,
                (DATA.parent / "hub.md").read_text(encoding="utf-8"),
            )
            results, _ = profiles.collect(json.loads(profiles.DATA.read_bytes()))
            singles = profile_rows(results, self.rows)
            self.assertEqual(singles.keys(), PROFILE_MODELS.keys())
            intro = markdown.split("![")[0]
            for device, label in (("cpu", "Steelix CPU"), ("wgpu", "Steelix WGPU (Vulkan)")):
                counts = [win_count(self.rows, device, b) for b in BATCHES]
                counts.append(win_count(singles, device, 1))
                wins, compared = map(sum, zip(*counts))
                line = next(line for line in intro.splitlines() if f"**{label}**" in line)
                self.assertIn(f"{wins}/{compared} paired cases", line)
            self.assertIn("**Steelix CUDA**", intro)
            self.assertIn("timed separately", intro)
            self.assertIn("passed output checks", intro)
            self.assertIn("detections scoring ≥0.001", intro)
            self.assertIn("uv run tools/plot_bench.py", markdown)
            for archive in ("hub-results.json", "steelix-cuda.json.gz", "ort-cuda.json.gz", "cuda-measurements.csv.gz"):
                self.assertIn(f"]({archive})", markdown)
            models = MANIFEST["models"]
            self.assertEqual(self.rows.keys() | PROFILE_MODELS.keys(), set(models))
            self.assertIn(f"{len(models)} ONNX models", intro)
            readme = (DATA.parents[1] / "README.md").read_text(encoding="utf-8")
            self.assertIn(f"[BoquilaHub · {len(models)} models](https://github.com/boquila/steelix/blob/main/docs/hub.md)", readme)
            batching = markdown.split("## Batching")[1].split("## Point clouds")[0]
            self.assertIn("fixed-size models", batching)
            gains = [
                pair
                for batch in BATCHES[1:]
                for case in hub_scaling(self.rows, batch)
                for pair in (case.cpu, case.wgpu)
                if None not in pair
            ]
            wins = sum(a > b for a, b in gains if a is not None and b is not None)
            self.assertIn(f"batching in {wins}/{len(gains)} CPU and Vulkan comparisons", batching)
            if any(
                "native_error" in r[f"ort-{dev}-{b}"]
                for r in self.rows.values()
                for dev in BACKENDS
                for b in BATCHES[1:]
            ):
                self.assertIn("after a batch error", batching)
            self.assertIn("assets/hub-batching.png", batching)
            for batch in BATCHES:
                for asset in (f"assets/hub-batch-{batch}.png", f"assets/hub-cuda-details-{batch}.svg"):
                    self.assertTrue((out / asset).is_file())
                    self.assertTrue((DATA.parent / asset).is_file())
                    self.assertEqual(markdown.count(asset), 1)
                    self.assertIn(asset, markdown.split("## Batching")[0])
