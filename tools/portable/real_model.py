"""Run a pinned YOLO11n graph with the executable extracted from each distribution ZIP."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time
import unittest
import urllib.error

from integration import PackagedBinary, PLATFORM, ROOT

sys.path.insert(0, str(ROOT / "tools"))
from study import MODELS, stage

MODEL = "yolov11n"
SPEC = MODELS[MODEL]
TRIALS, RUNS = 3, 5
ARGS = ["--study", "hub", "--models", MODEL, "--batches", "1",
        "--threads", "2", "--trials", str(TRIALS), "--runs", str(RUNS), "--warmup", "2"]


def summary(text, *, log=True):
    if log:
        print(text, flush=True)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(path).open("a", encoding="utf-8") as file:
            file.write(text + "\n\n")


def show_pair(case, label, api):
    rates = {}
    for runtime, name in (("steelix", "Steelix"), ("ort", "ONNX Runtime")):
        backend = "CPU" if api == "cpu" else ("WGPU" if runtime == "steelix" else "WebGPU")
        side = f"{runtime}-{api}"
        rates[f"{name} {backend}"] = case["measurements"][side]["summary"]["inputs_per_second"]
    lines = [f"### {label}", "Inputs per second, higher is faster. Short CI runs check functionality only.", "~~~"]
    for name, rate in rates.items():
        bar = "█" * max(1, round(28 * rate / max(rates.values())))
        lines.append(f"{name:23} {bar:28} {rate:.3f}")
    lines.append("~~~")
    if api != "cpu":
        check = case["checks"][f"ort-{api}"]
        lines.append(f"ONNX Runtime assigned {check['provider_nodes']['WebGpuExecutionProvider']} compute nodes "
                     f"to WebGPU and {check['provider_nodes'].get('CPUExecutionProvider', 0)} to CPU.")
    summary("\n".join(lines))


class RealModel(PackagedBinary):
    def run_model(self, backend, *extra, status=0):
        name = f"yolo11n-{backend}.json"
        try:
            return self.invoke(*ARGS, "--backend", backend, *extra, output=name, status=status, timeout=600)
        finally:
            # Keep the actual binary output reviewable even if a comparison fails.
            path = self.root / name
            if path.exists():
                raw = path.read_text(encoding="utf-8")
                if os.environ.get("GITHUB_STEP_SUMMARY"):
                    summary(f"<details><summary>{name}</summary>\n\n~~~json\n{raw}~~~\n\n</details>", log=False)

    def verify_pair(self, report, api):
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["completed_cases"], 1)
        self.assertEqual(report["failed_cases"], 0)
        self.assertEqual(report["different_cases"], 0)
        if os.environ.get("GITHUB_SHA"):
            self.assertEqual(report["build"]["revision"], os.environ["GITHUB_SHA"])
        result, = report["results"]
        case = result["case"]
        self.assertEqual(report["selected"], [case])
        self.assertEqual((case["study"], case["model"], case["batch"]), ("hub", MODEL, 1))
        self.assertEqual(case["graph"], SPEC["sha256"])
        self.assertEqual(case["shape"], [1, 3, 640, 640])
        self.assertEqual(result["settings"], dict(threads=2, trials=TRIALS, runs=RUNS, warmup=2))
        sides = {f"steelix-{api}", f"ort-{api}"}
        self.assertEqual(set(result["measurements"]), sides)
        for side in sides:
            check = result["checks"][side]
            output, = check["outputs"]
            self.assertEqual(output["shape"], [1, 84, 8400])
            self.assertEqual(output["outside"], 0)
            data = result["measurements"][side]
            self.assertEqual(len(data["timing"]), TRIALS)
            for trial in data["timing"]:
                self.assertEqual(trial["device"], check["device"])
                self.assertEqual(trial["execution_batch"], 1)
                self.assertEqual(len(trial["latency_ns"]), RUNS)
                self.assertTrue(all(ns > 0 for ns in trial["latency_ns"]))
            self.assertGreater(data["summary"]["inputs_per_second"], 0)
            self.assertTrue(data["memory"]["memory"])
            self.assertIn("allocations", data["allocations"]["allocation_counters"])
        self.assertGreater(result["throughput_ratios"][f"steelix-{api}/ort-{api}"], 0)
        return result

    def test_yolo11n(self):
        summary(f"## {PLATFORM} · YOLO11n · batch 1\n\n{TRIALS} trials × {RUNS} timed calls per runtime, "
                "two warm-ups and two CPU threads. The detector receives a repeatable synthetic input.")
        mirror = self.root / "mirror"
        for attempt in range(3):
            try:
                stage(SPEC, mirror / SPEC["sha256"])
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        # Serve only the extracted, hash-verified ONNX graph. Exercise the binary's
        # downloader first and its offline cache on the second invocation.
        handler = partial(SimpleHTTPRequestHandler, directory=mirror)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                cpu = self.run_model("cpu", "--base-url", f"http://127.0.0.1:{server.server_port}")
            finally:
                server.shutdown()
        self.assertEqual(cpu["assets"]["downloaded_bytes"], SPEC["length"])
        hardware = cpu["hardware"]
        host = self.verify_pair(cpu, "cpu")
        show_pair(host, f"CPU · {hardware['cpu']}", "cpu")

        api = "Metal" if sys.platform == "darwin" else "Vulkan"
        devices = hardware["adapters"]
        if not devices:
            failure = self.run_model("gpu", status=2)
            self.assertIn(f"No {api} GPU", failure["error"])
            self.assertEqual(failure["results"], [])
            summary(f"**GPU unavailable.** No {api} device was exposed. CPU comparison passed.")
            return

        software = all(d["type"] == "cpu" for d in devices)
        gpu = self.run_model("gpu", *(["--allow-software"] if software else []))
        self.assertEqual(gpu["assets"]["downloaded_bytes"], 0)
        result = self.verify_pair(gpu, api.lower())
        self.assertEqual(result["case"], host["case"])
        self.assertIn(result["adapter"], devices)
        check = result["checks"][f"ort-{api.lower()}"]
        self.assertGreater(check["provider_nodes"]["WebGpuExecutionProvider"], 0)
        kind = "software rendering" if software else result["adapter"]["type"]
        show_pair(result, f"{api} · {result['adapter']['name']} ({kind})", api.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
