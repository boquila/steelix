"""Verify whole-cloud comparison rules offline, without model weights."""

import json
import os
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from iteration_cache import ENVIRONMENT, HOST_FIELDS
import point_cloud_report as report
import point_clouds
import webgpu_trace
from study import MANIFEST, PROFILE_MODELS


def fixture():
    model = "instance"
    graph = PROFILE_MODELS[model]
    sample = MANIFEST["samples"][graph["sample"]]
    inputs = {
        "model_sha256": graph["sha256"],
        "input_sha256": sample["input_sha256"],
        "shape": sample["shape"],
        "samples": [sample["file"]],
    }
    host = {
        "cpu": "CPU",
        "threads": 8,
        "ort_webgpu": "Vulkan",
        "ort_gpu": "GPU",
        "steelix_gpu": "GPU (Vulkan)",
        "libraries": {"webgpu_dawn.dll": "a" * 64},
    }
    method = {
        "batch_sizes": [1],
        "threads": 8,
        "precision": "FP32",
        "repeats": 3,
        "runs": 10,
        "samples": 5,
        "warmup": 2,
        "backends": ["cpu", "wgpu"],
        "probe": False,
        "windows_control": True,
    }
    windows = {"api": "D3D12", "libraries": {"webgpu_dawn.dll": "b" * 64}, "trials": [], "checks": []}
    data = {
        "model": model,
        "inputs": {"1": inputs},
        "revision": "f" * 40,
        "ort_build": "test",
        "host": host,
        "methodology": method,
        "windows_webgpu": windows,
        "checks": [],
        "trials": [],
        "binaries": {},
    }
    for runtime in ("ort", "steelix"):
        for mode in ("timing", "allocations"):
            data["binaries"][runtime + "-" + mode] = "0" * 64
        for backend in ("cpu", "wgpu"):
            info = {
                "runtime": runtime,
                "batch": 1,
                "backend": backend,
                "device": "CPU" if backend == "cpu" else host[runtime + "_gpu"],
            }
            outputs = [
                {"name": k, "shape": v, "max_abs": 0, "mean_abs": 0, "outside_tolerance": 0}
                for k, v in graph["outputs"].items()
            ]
            if backend == "wgpu" and runtime == "ort":
                info.update(webgpu_api="vulkan", provider_nodes={"WebGpuExecutionProvider": 3})
            data["checks"].append(dict(info, outputs=outputs))
            for mode in ("timing", "memory", "allocations"):
                count = 10 if mode == "timing" else 5
                ns = 1000000 if runtime == "steelix" else 2000000
                for i in range(3 if mode == "timing" else 1):
                    data["trials"].append(
                        dict(
                            info,
                            model=model,
                            trial=i + 1,
                            mode=mode,
                            load_ns=100,
                            load_first_ns=ns + 100,
                            elapsed_ns=ns * count,
                            latency_ns=[ns] * count,
                            memory={"peak_rss_bytes": 1000000, "peak_dedicated_vram_bytes": 1200000},
                            allocation_counters={
                                "allocations": 0,
                                "reallocations": 0,
                                "deallocations": 0,
                                "bytes_allocated": 0,
                                "native_before": {},
                                "native_after": {},
                            },
                        )
                    )
    for key in ("trials", "checks"):
        windows[key] = [
            dict(deepcopy(t), webgpu_api="d3d12") for t in data[key] if t.get("webgpu_api") == "vulkan"
        ]
    return ({"schema": "steelix-point-clouds-v1", "models": [data]}, {model: graph})


class PointCloudReportTests(unittest.TestCase):
    def setUp(self):
        self.raw, self.models = fixture()
        self.model = self.raw["models"][0]

    def read(self):
        return report.collect(self.raw, self.models)[0]

    def test_graph_shape_and_input_are_bound_to_the_manifest(self):
        for key in ("model_sha256", "input_sha256", "shape", "samples"):
            with (
                patch.dict(self.model["inputs"]["1"], {key: None}),
                self.assertRaisesRegex(ValueError, "study.json"),
            ):
                self.read()

    def test_faster_control_and_all_outputs_count(self):
        self.assertEqual("", report.notes(self.read()))
        win = self.model["windows_webgpu"]
        for trial in win["trials"]:
            trial["elapsed_ns"] //= 4
            trial["latency_ns"] = [t // 4 for t in trial["latency_ns"]]
        self.assertIn("ONNX Runtime WebGPU/D3D12 faster", report.notes(self.read()))
        win["checks"][0]["outputs"][1]["outside_tolerance"] = 1
        results = self.read()
        findings = list(report.audit(results))
        self.assertTrue(any("D3D12" in name and status == "different" for name, _, status in findings))
        self.assertTrue(any(status == "both zero" for _, _, status in findings))
        self.assertIn("D3D12 output differences", report.notes(results))

    def test_no_incomplete_timing_pair(self):
        self.model["trials"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.read()

    def test_resume_requires_all_paired_passes(self):
        win = self.model["windows_webgpu"]
        self.assertTrue(point_clouds.complete(self.model))
        for series in (self.model, win):
            for key in ("checks", "trials"):
                with patch.dict(series[key][0], error="failed"):
                    self.assertFalse(point_clouds.complete(self.model))
                with patch.dict(series, {key: series[key][1:]}):
                    self.assertFalse(point_clouds.complete(self.model))
        win["trials"][1] = win["trials"][0]
        self.assertFalse(point_clouds.complete(self.model))

    def test_resume_cpu_probe_needs_only_both_checks(self):
        self.model["methodology"].update(probe=True, backends=["cpu"], windows_control=False)
        self.model.pop("windows_webgpu")
        self.model["checks"] = [c for c in self.model["checks"] if c["backend"] == "cpu"]
        self.model["trials"] = []
        self.assertTrue(point_clouds.complete(self.model))
        self.model["checks"].pop()
        self.assertFalse(point_clouds.complete(self.model))

    def test_graphics_memory_loss_visible_alongside_speed(self):
        memory = next(t for t in self.model["windows_webgpu"]["trials"] if t["mode"] == "memory")
        memory["memory"]["peak_rss_bytes"] //= 2
        lead = report.notes(self.read())
        self.assertIn("used more system RAM", lead)

    def test_graphics_controls_cannot_share_a_library_or_swap_apis(self):
        windows = self.model["windows_webgpu"]
        with (
            patch.dict(windows, libraries=self.model["host"]["libraries"]),
            self.assertRaisesRegex(ValueError, "Direct3D 12"),
        ):
            self.read()
        with (
            patch.dict(windows["checks"][0], webgpu_api="vulkan"),
            self.assertRaisesRegex(ValueError, "Direct3D 12"),
        ):
            self.read()

    def test_one_changed_label_disqualifies_an_otherwise_close_result(self):
        output = {"name": "logits", "shape": [33], "max_abs": 1e-6, "mean_abs": 1e-7, "outside_tolerance": 0}
        check = {"outputs": [output]}
        with self.assertRaisesRegex(ValueError, "output errors"):
            report.check_outputs(check, {"logits": [33]})
        output["changed_labels"] = 1
        self.assertEqual(report.check_outputs(check, {"logits": [33]}), "different")

    def test_chart_names_all_backends(self):
        with patch("matplotlib.figure.Figure.savefig", autospec=True) as saved:
            report.plots(self.read(), Path("."))
        figure = saved.call_args_list[0].args[0]
        self.assertEqual(
            [x.get_text() for x in figure.legends[0].get_texts()],
            [
                "Steelix CPU",
                "ONNX Runtime CPU",
                "Steelix WGPU/Vulkan",
                "ONNX Runtime WebGPU/Vulkan",
                "ONNX Runtime WebGPU/D3D12",
            ],
        )

    def test_explicit_error_keeps_a_missing_bar(self):
        self.model["windows_webgpu"]["checks"][0]["error"] = "check failed"
        self.model["windows_webgpu"]["trials"] = []
        results = self.read()
        self.assertIn("D3D12 unavailable", report.notes(results))
        self.assertTrue(
            any("D3D12" in name and status == "missing" for name, _, status in report.audit(results))
        )

    def test_unsupported_webgpu_is_complete_but_never_a_win(self):
        self.model["host"].pop("ort_gpu")
        for series in (self.model, self.model["windows_webgpu"]):
            check = next(c for c in series["checks"] if "webgpu_api" in c)
            for key in ("device", "outputs", "provider_nodes"):
                check.pop(key)
            check["error"] = webgpu_trace.UNSUPPORTED
            series["trials"] = [t for t in series["trials"] if "webgpu_api" not in t]
        self.assertTrue(point_clouds.complete(self.model))
        results, rows = report.collect(self.raw, self.models)
        pair = results[0][1][1][2]
        self.assertIn("samples_per_second", pair["steelix"])
        for route in ("ort", "windows"):
            self.assertEqual(pair[route]["status"], "missing")
            self.assertNotIn("samples_per_second", pair[route])
        self.assertFalse(any("samples_per_second" in r and r.get("webgpu_api") for r in rows))

    def test_archived_device_mixing_never_produces_a_gpu_bar(self):
        win = self.model["windows_webgpu"]
        win["checks"][0].update(cpu_ops={"Shape": 1})
        win["checks"][0]["provider_nodes"]["CPUExecutionProvider"] = 1
        gpu = self.read()[0][1][1][2]
        self.assertNotIn("samples_per_second", gpu["windows"])
        self.assertIn("samples_per_second", gpu["ort"])

    def test_published_results(self):
        if report.DATA.exists():
            results, _ = report.collect(json.loads(report.DATA.read_bytes()))
            page = (report.DATA.parent / "hub.md").read_text(encoding="utf-8")
            self.assertIn(report.summary(results), page)
            self.assertIn(report.notes(results), page)
            self.assertIn(report.sources(results), page)
            self.assertIn("ONNX Runtime CUDA flagged", report.summary(results))
            for chart in ("speed", "latency", "memory", "heap", "allocations", "errors"):
                self.assertIn(f"](assets/hub-profiles-{chart}.png)", page)
            for archive in ("hub-profiles.json", "hub-profiles.csv", "hub-profiles-audit.csv"):
                self.assertIn(f"]({archive})", page)


class WebGPUReuseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(point_clouds, "CLOUDS", self.root))
        self.enterContext(patch("builtins.print"))
        environment = self.enterContext(patch.dict(os.environ))
        for key in ENVIRONMENT["wgpu"]:
            environment.pop(key, None)
        self.published = {m["model"]: m for m in json.loads(report.DATA.read_bytes())["models"]}

    def test_isolated_build_reuses_only_verified_runners_without_copying(self):
        primary, cache = self.root / "benchmark", self.root / "benchmark-webgpu"
        suffix = ".exe" if os.name == "nt" else ""
        archived = primary / "release" / f"ort-timing{suffix}"
        archived.parent.mkdir(parents=True)
        archived.touch()
        args = SimpleNamespace(probe=True, build_dir=primary, windows_control=True, dawn_vulkan=self.root / "dawn.dll")
        known = self.published["instance"]["binaries"]["ort-timing"]
        for fingerprint in (known, "0" * 64):
            runners = {("steelix", "timing"): cache / "release" / "steelix-timing"}
            if fingerprint != known:
                runners["ort", "timing"] = cache / "release" / archived.name
            with (self.subTest(verified=fingerprint == known),
                  patch.multiple(point_clouds.native, BUILD_CACHE=primary, WEBGPU_BUILD_CACHE=cache),
                  patch.object(point_clouds.native, "build", return_value=runners) as build,
                  patch.object(point_clouds.native, "command", return_value="rustc"),
                  patch.object(point_clouds, "digest", return_value=fingerprint),
                  patch.object(point_clouds, "host_identity", return_value={})):
                main, stock, _, _ = point_clouds.executables(args, stage_webgpu=False)
                build.assert_called_once_with(cache, timing_only=True, steelix_only=fingerprint == known)
                self.assertEqual(main["ort", "timing"] == archived, fingerprint == known)
                self.assertEqual(main, stock)
                self.assertFalse((self.root / "vulkan").exists())

    def test_published_unsupported_routes_survive_a_steelix_probe(self):
        history = point_clouds.webgpu_history(self.root / "probe.json", self.published)
        args = SimpleNamespace(probe=True, backends=["cpu", "wgpu"], warmup=2)
        for name, old in self.published.items():
            data = deepcopy(old)
            data["methodology"]["probe"] = True
            data["revision"] = "b" * 40
            for record in (data, data["windows_webgpu"]):
                record.update(checks=[], trials=[])
            point_clouds.restore_webgpu(data, history[name])
            with patch.object(point_clouds, "run_route") as run:
                point_clouds.measure(data, args, {}, {"windows": True})
            self.assertEqual([(c.args[1]["backend"], c.args[1]["runtime"]) for c in run.call_args_list],
                             [("cpu", "ort"), ("cpu", "steelix"), ("wgpu", "steelix")])
            self.assertTrue(point_clouds.complete(data))
            self.assertEqual(data["ort_webgpu_control"]["revision"], old["revision"])
            for row in data["checks"] + data["windows_webgpu"]["checks"]:
                if "webgpu_api" in row:
                    self.assertEqual(row["error"], webgpu_trace.UNSUPPORTED)

    def test_timed_controls_and_report_keep_the_original_measurements(self):
        raw, models = fixture()
        data = raw["models"][0]
        data["created_utc"] = "2026-01-03T00:00:00+00:00"
        data["host"].update({k: self.published["instance"]["host"][k] for k in HOST_FIELDS})
        old = deepcopy(point_clouds.webgpu_record(data))
        data.update(revision="b" * 40, created_utc="2026-02-01T00:00:00+00:00")
        for record in (data, data["windows_webgpu"]):
            for key in ("checks", "trials"):
                record[key] = [row for row in record[key] if "webgpu_api" not in row]
        point_clouds.restore_webgpu(data, [old])
        self.assertEqual(data["windows_webgpu"], old["windows_webgpu"])
        self.assertEqual(point_clouds.webgpu_record(data)["trials"], old["trials"])
        results, rows = report.collect(raw, models)
        self.assertIn("2026-01-03", report.summary(results))
        for row in rows:
            source = old if row.get("webgpu_api") else data
            self.assertEqual(row["revision"], source["revision"])
            self.assertEqual(row["created_utc"], source["created_utc"])

    def test_incompatible_controls_cannot_be_substituted(self):
        data = deepcopy(self.published["instance"])
        old = point_clouds.webgpu_record(self.published["instance"])
        for d, key, value in ((data["host"], "display_drivers", []),
                              (data["host"]["libraries"], "webgpu_dawn.dll", "0" * 64),
                              (data["inputs"]["1"], "input_sha256", "0" * 64),
                              (data["methodology"], "threads", 1),
                              (old["checks"][0], "error", "interrupted")):
            with self.subTest(key=key), patch.dict(d, {key: value}), self.assertRaises(ValueError):
                point_clouds.restore_webgpu(data, [old])

    def test_probe_then_interrupted_timings_then_new_windows_control(self):
        raw, models = fixture()
        original = raw["models"][0]
        original["host"].update({k: self.published["instance"]["host"][k] for k in HOST_FIELDS})
        folder = self.root / original["model"]
        folder.mkdir()
        path = folder / "webgpu.json"
        accepted = []

        def route(data, row, runners, mode, *args):
            api = row.get("webgpu_api")
            source = original["windows_webgpu"] if api == "d3d12" else original
            records = source["checks" if mode == "check" else "trials"]
            if api:
                key = (api, mode, row.get("trial"))
                if key == ("vulkan", "timing", 3) and data["revision"] == "2" * 40:
                    raise InterruptedError()
                self.assertNotIn(key, accepted)
                accepted.append(key)
            row.update(next(t for t in records if all(t[k] == v for k, v in row.items()
                                                       if k not in ("created_utc", "revision"))))

        def run(build, *, probe=False, windows=False):
            data = deepcopy(original)
            data.update(checks=[], trials=[], revision=str(build) * 40, created_utc=f"2026-01-0{build}T00:00:00+00:00")
            if build == 5:
                data["binaries"]["ort-timing"] = "e" * 64
            method = data["methodology"]
            method.update(probe=probe, windows_control=windows)
            if windows:
                data["windows_webgpu"].update(checks=[], trials=[])
            else:
                del data["windows_webgpu"]
            if path.exists():
                point_clouds.restore_webgpu(data, point_clouds.native.read_study(path)["models"])
            with patch.object(point_clouds, "run_route", route):
                args = SimpleNamespace(**method, trials=method["repeats"])
                point_clouds.measure(data, args, {}, {"windows": True} if windows else None)
            self.assertTrue(point_clouds.complete(data))
            return data

        run(1, probe=True)
        with self.assertRaises(InterruptedError):
            run(2)
        self.assertEqual([r["trial"] for r in point_clouds.native.read_study(path)["models"][0]["trials"]], [1, 2])
        with self.assertRaisesRegex(ValueError, "original ONNX Runtime"):
            run(5)
        run(3, windows=True)
        data = run(4, windows=True)
        self.assertEqual(len(accepted), 12)
        _, rows = report.collect(dict(raw, models=[data]), models)
        for row in rows:
            if row.get("webgpu_api") == "vulkan":
                build = 1 if row["measurement"] == "check" else 2 if (
                    row["measurement"] == "timing" and row["trial"] < 3) else 3
            else:
                build = 3 if row.get("webgpu_api") == "d3d12" else 4
            self.assertEqual(row["revision"], str(build) * 40)

    def test_canonical_output_and_resume_with_adapter_override_fail_before_staging(self):
        with (patch("sys.stderr"), patch.object(point_clouds, "prepare", side_effect=AssertionError("staging"))):
            with self.assertRaises(SystemExit):
                point_clouds.main(["--output", str(report.DATA), "--cpu-only"])
            with patch.dict(os.environ, {ENVIRONMENT["wgpu"][0]: "override"}), self.assertRaises(SystemExit):
                point_clouds.main(["--resume", "--dawn-vulkan", "dawn.dll"])

    def test_only_a_new_cloud_calls_webgpu_and_repeated_selections_keep_it(self):
        published = self.root / "published.json"
        known, new = "instance", "species"
        point_clouds.save(published, [self.published[known]])
        host = deepcopy(self.published[known]["host"])
        binaries = self.published[known]["binaries"]
        calls = []

        def prepare(source, name):
            (self.root / name).mkdir(exist_ok=True)
            return self.published[name]["inputs"]["1"]

        def route(data, row, *args):
            if row["runtime"] == "ort" and row["backend"] == "wgpu":
                calls.append(data["model"])
                raise point_clouds.native.UnsupportedGpu(webgpu_trace.UNSUPPORTED)
            data["ort_build"] = self.published[known]["ort_build"]

        def probe(*names):
            point_clouds.main(["--probe", "--dawn-vulkan", "dawn.dll", "--models", *names])

        save = point_clouds.save

        def interrupt_after_unsupported(path, records):
            if path.name == "probe.json" and len(records) == 2:
                raise InterruptedError()
            save(path, records)

        with (patch.object(report, "DATA", published),
              patch.object(point_clouds.native, "command", return_value=""),
              patch.object(point_clouds, "executables", return_value=({}, None, host, binaries)),
              patch.object(point_clouds, "prepare", prepare), patch.object(point_clouds, "run_route", route)):
            with patch.object(point_clouds, "save", interrupt_after_unsupported), self.assertRaises(InterruptedError):
                probe(known, new)
            probe(known)
            probe(new)
        self.assertEqual(calls, [new])
