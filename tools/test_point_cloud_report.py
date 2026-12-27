"""Verify whole-cloud comparison rules offline, without model weights."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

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
        from pathlib import Path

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
