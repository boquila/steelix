"""Verify CUDA scoring with synthetic records, without GPU access."""

import unittest
from unittest.mock import patch

import cuda_gate as gate
from test_cuda_report import fixture

KEYS = [(name, "") for name in (
    "Steelix CUDA", "Steelix WGPU (Vulkan)", "Steelix CPU",
    "ONNX Runtime WebGPU/Vulkan", "ONNX Runtime WebGPU/D3D12",
)]


def case(rate, latency=3):
    return {
        "samples_per_second": rate,
        "median_ms": latency,
        "alloc": {"rust_allocations_per_call": 0, "asan_requests_per_call": 1},
    }


class CudaGate(unittest.TestCase):
    def test_independent_paths_and_zero_ties(self):
        cases = [case(100), case(90, 4), case(999), case(100), case(110, 2)]
        findings = list(gate.findings(KEYS, [("Model", 1, cases)]))
        wgpu, cpu, vk, dx = [f"Model Steelix CUDA vs {key} batch 1" for key, _ in KEYS[1:]]
        self.assertEqual({name for name, _, _ in findings}, {wgpu, cpu, vk, dx})
        self.assertEqual([(name, status) for name, metric, status in findings
                          if metric == "samples_per_second"], [(cpu, "loss"), (vk, "tie"), (dx, "loss")])
        self.assertEqual([(name, status) for name, metric, status in findings
                          if metric == "median_ms"], [(cpu, "tie"), (vk, "tie"), (dx, "loss")])
        for name in (wgpu, cpu, vk, dx):
            self.assertIn((name, "rust_allocations_per_call", "both zero"), findings)
            self.assertIn((name, "asan_requests_per_call", "tie"), findings)
        self.assertFalse(any(name == cpu and metric == "vram" for name, metric, _ in findings))
        for name in (wgpu, vk, dx):
            self.assertIn((name, "vram", "missing"), findings)

    def test_scaling_uses_own_denominator_and_keeps_missing_routes(self):
        missing = {"alloc": {}, "status": "missing"}
        rows = [
            ("Model", 1, [case(100), case(40), case(2), case(80), missing]),
            ("Model", 4, [case(200), case(120), case(8), case(160), case(150)]),
            ("Model", 8, [case(300), case(100), case(2), missing, case(280)]),
        ]
        findings = list(gate.findings(KEYS, rows))
        wgpu, cpu, vk, dx = [f"Model Steelix CUDA vs {key}" for key, _ in KEYS[1:]]
        self.assertEqual([(name, status) for name, metric, status in findings
                          if metric == "throughput gain"], [
            (f"{wgpu} batch 1 to 4", "loss"),
            (f"{cpu} batch 1 to 4", "loss"),
            (f"{vk} batch 1 to 4", "tie"),
            (f"{dx} batch 1 to 4", "missing"),
            (f"{vk} batch 1 to 8", "missing"),
            (f"{dx} batch 1 to 8", "missing"),
        ])
        self.assertEqual([(name, status) for name, metric, status in findings
                          if metric == "samples_per_second"], [
            (f"{dx} batch 1", "missing"), (f"{vk} batch 8", "missing"),
        ])

    def test_cuda_supplement_reports_missing_resources_and_failed_checks(self):
        data = fixture()
        checks = [c for m in data["models"] for c in m["ort_cuda"]["checks"]]
        rows = [r for r in gate.audit(data) if " vs ONNX Runtime CUDA batch " in r[0]]
        self.assertEqual(len(checks), 15)
        self.assertEqual(sum(status == "missing" for _, _, status in rows), 9 * len(checks))
        self.assertEqual(sum(status == "raw differences" for _, _, status in rows),
                         sum(not c["outputs_valid"] for c in checks))
        for model in data["models"]:
            del model["ort_cuda"]
        self.assertFalse(any(" vs ONNX Runtime CUDA " in r[0] for r in gate.audit(data)))

    def test_audit_validates_measurements_before_scoring(self):
        data = fixture()
        rows = list(gate.audit(data))
        self.assertTrue(any("Steelix WGPU (Vulkan)" in name for name, _, _ in rows))
        data["models"][0]["cuda"]["trials"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(gate.audit(data))
        del data["models"][0]["cuda"]
        with self.assertRaisesRegex(ValueError, "Missing CUDA"):
            list(gate.audit(data))

    def test_cli_prints_zero_ties_and_fails_only_on_other_findings(self):
        rows = [("case", "rust_allocations_per_call", "both zero")]
        with patch.object(gate, "audit", return_value=rows), patch("builtins.print") as output:
            gate.main()
            output.assert_called_once_with(*rows[0], sep="\t")
            rows.append(("case", "vram", "missing"))
            with self.assertRaisesRegex(SystemExit, "missing"):
                gate.main()
