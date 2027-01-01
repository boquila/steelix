"""Exercise the actual one-file build from an empty directory with no source checkout."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
NAME = "steelix-bench" + (".exe" if os.name == "nt" else "")
PLATFORM = {"win32": "windows-x64", "linux": "linux-x64", "darwin": "macos-arm64"}[sys.platform]


COMPACT = os.environ.get("STEELIX_BENCH_COMPACT") == "1"
if COMPACT:
    PLATFORM += "-compact"


class PackagedBinary(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        with zipfile.ZipFile(ROOT / f".steelix-local/portable-dist/steelix-bench-{PLATFORM}.zip") as package:
            self.assertEqual(package.namelist(), [NAME])
            mode = package.getinfo(NAME).external_attr >> 16
            self.assertEqual(mode, 0o100755)
            self.exe = Path(package.extract(NAME, self.root))
            if os.name != "nt":
                # Python's extract() ignores the executable bit stored in the ZIP.
                self.exe.chmod(mode & 0o777)

    def launch(self, *args, status=0, env=None, timeout=180):
        # Do not let the build venv, SDKs or runner's cache mask missing dependencies.
        keep = ("SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL")
        variables = {key: os.environ[key] for key in keep if key in os.environ}
        variables.update(HOME=str(self.root), XDG_CACHE_HOME=str(self.root / "xdg-cache"),
                         XDG_STATE_HOME=str(self.root / "xdg-state"), PATH="/usr/bin:/bin",
                         HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1",
                         NO_PROXY="127.0.0.1,localhost")
        if os.name == "nt":
            system = Path(variables["SYSTEMROOT"])
            variables.update(USERPROFILE=str(self.root), LOCALAPPDATA=str(self.root / "local"),
                             APPDATA=str(self.root / "roaming"),
                             PATH=os.pathsep.join((str(system / "System32"), str(system))))
        proc = subprocess.run([self.exe, *args], cwd=self.root, capture_output=True,
                              timeout=timeout, env=variables | (env or {}))
        self.assertEqual(proc.returncode, status, proc.stderr.decode(errors="replace"))
        return proc

    def invoke(self, *args, status=0, output="-", env=None, timeout=180):
        proc = self.launch(*args, "--cache", "cache", "-o", output, status=status, env=env, timeout=timeout)
        if output != "-":
            self.assertFalse(proc.stdout)
        return json.loads(proc.stdout if output == "-" else (self.root / output).read_bytes())


class Distribution(PackagedBinary):
    def test_offline_launch_resume_and_skips(self):
        """Check strict and opt-in handling of unavailable GPUs against the same CPU study."""
        self.assertEqual(list(self.root.iterdir()), [self.exe])
        env = {"STEELIX_BENCH_URL": str(self.root / "unavailable-mirror"), "CUDA_VISIBLE_DEVICES": "-1"}
        missing = ["steelix-cuda"]
        if sys.platform == "linux":
            driver = str(self.root / "nonexistent-vulkan-driver.json")
            env.update(VK_DRIVER_FILES=driver, VK_ICD_FILENAMES=driver)
        if sys.platform in ("linux", "darwin"):
            # Apple has Metal only. A Windows runner may have a working Vulkan driver.
            missing.append("steelix-vulkan")
        cpu = ["ort-cpu", "steelix-cpu"]
        self.launch(env=env)
        path = self.root / "steelix-bench.json"
        report = json.loads(path.read_bytes())
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["assets"]["downloaded_bytes"], 0)
        self.assertEqual(report["backends"], cpu)
        case, = report["results"]
        self.assertEqual(case["case"]["model"], "linear")
        self.assertEqual(set(case["measurements"]), {"ort-cpu", "steelix-cpu"})
        for side, data in case["measurements"].items():
            self.assertEqual(case["checks"][side]["outputs"][0]["max_abs"], 0)
            self.assertIn("memory", data)
            self.assertIn("allocations", data)
        self.launch(env=env)
        resumed = json.loads(path.read_bytes())
        self.assertEqual(resumed["finished_utc"], report["finished_utc"])
        self.assertEqual(resumed["results"], report["results"])

        def request(*args, status=0):
            # Match the default cache and settings so adding a missing GPU cannot retime CPU.
            return json.loads(self.launch(*args, "-o", "-", status=status, env=env).stdout)

        mixed = ["--backend", "cpu", *missing]
        strict = request("--check", *mixed, status=2)
        self.assertEqual(strict["status"], "error")
        self.assertTrue(strict["error"].strip())
        if sys.platform == "linux":
            self.assertEqual(strict["hardware"]["adapters"], [])

        def assert_skips(result):
            self.assertEqual(set(result["skipped_backends"]), set(missing))
            for name in missing:
                self.assertTrue(result["skipped_backends"][name].strip())

        none = request("--check", "--skip-unavailable", "--backend", *missing, status=2)
        self.assertEqual(none["status"], "error")
        self.assertTrue(none["error"].strip())
        assert_skips(none)

        checked = request("--check", "--skip-unavailable", *mixed)
        self.assertEqual(checked["status"], "checked_with_skips")
        self.assertEqual(checked["results"], [])
        study = request("--skip-unavailable", *mixed)
        self.assertEqual(study["status"], "complete_with_skips")
        for result in (checked, study):
            self.assertEqual(result["requested_backends"], [*cpu, *missing])
            self.assertEqual(result["backends"], cpu)
            self.assertEqual(set(result["preflight"]["checks"]), set(cpu))
            assert_skips(result)
        reused, = study["results"]
        self.assertEqual(set(reused["checks"]), set(cpu))
        self.assertEqual(reused["measurements"], case["measurements"])
        self.assertEqual(study["passes"]["saved"], 0)

    @unittest.skipUnless(os.environ.get("STEELIX_BENCH_TEST_VULKAN"), "Requires software Vulkan in Linux CI")
    def test_vulkan_without_cuda(self):
        """Only CI may opt in to a software adapter. This is a correctness check without timing."""
        driver = os.environ["STEELIX_BENCH_TEST_VULKAN"]
        env = dict(VK_DRIVER_FILES=driver, VK_ICD_FILENAMES=driver, XDG_RUNTIME_DIR=str(self.root),
                   CUDA_VISIBLE_DEVICES="-1")
        requested = ["steelix-cuda", "steelix-vulkan"]
        args = ["--check", "--backend", *requested, "--skip-unavailable"]
        rejected = self.invoke(*args, status=2, env=env)
        self.assertEqual(rejected["backends"], [])
        self.assertEqual(set(rejected["skipped_backends"]), set(requested))

        report = self.invoke(*args, "--allow-software", "--expect-gpu", "llvmpipe", env=env)
        self.assertEqual(report["status"], "checked_with_skips")
        self.assertEqual(report["requested_backends"], requested)
        self.assertEqual(report["backends"], ["steelix-vulkan"])
        self.assertEqual(set(report["skipped_backends"]), {"steelix-cuda"})
        self.assertEqual(report["results"], [])
        check = report["preflight"]
        self.assertEqual(check["adapter"]["type"], "cpu")
        self.assertEqual(set(check["checks"]), {"ort-cpu", "steelix-vulkan"})
        self.assertEqual(check["checks"]["steelix-vulkan"]["outputs"][0]["max_abs"], 0)
        self.assertFalse(check["different"])

    def test_standalone(self):
        """Only the unzipped executable is needed to plan and check a single backend."""
        backend = "steelix-metal" if sys.platform == "darwin" else "steelix-cuda"
        plan = self.invoke("--plan", "--models", "linear", "--backend", backend)
        self.assertEqual(plan["backends"], [backend])
        self.assertEqual([case["model"] for case in plan["cases"]], ["linear"])
        self.assertEqual(list(self.root.iterdir()), [self.exe])

        report = self.invoke("--check", "--backend", "steelix-cpu")
        self.assertEqual(report["status"], "checked")
        if os.environ.get("GITHUB_SHA"):
            self.assertEqual(report["build"]["revision"], os.environ["GITHUB_SHA"])
        self.assertEqual(report["build"].get("compact", False), COMPACT)
        self.assertEqual(report["backends"], ["steelix-cpu"])
        self.assertEqual(report["results"], [])
        probe = report["preflight"]
        self.assertFalse(probe["different"])
        self.assertEqual(set(probe["checks"]), {"steelix-cpu", "ort-cpu"})
        self.assertEqual(probe["checks"]["steelix-cpu"]["outputs"][0]["max_abs"], 0)
        self.assertNotIn("measurements", probe)

        # Launch as a user would by double-clicking a configured executable.
        shutil.copyfile(ROOT / "tests/fixtures/linear.onnx", self.root / "example.onnx")
        settings = dict(onnx="example.onnx", shape=[1, 2], backend="steelix-cpu", cache="cache",
                        trials=1, runs=1, warmup=1, timing_only=True)
        (self.root / "steelix-bench.config.json").write_text(json.dumps(settings))
        self.launch()
        study = json.loads((self.root / "steelix-bench.json").read_bytes())
        case, = study["results"]
        self.assertEqual(case["case"]["study"], "local")
        self.assertEqual(list(case["measurements"]), ["steelix-cpu"])
        self.assertEqual(study["assets"]["downloaded_bytes"], 0)

    def test_scopes(self):
        plan = self.invoke("--plan", "--study", "all")
        self.assertEqual(len(plan["cases"]), 535)
        self.assertEqual(sum("app" in c for c in plan["cases"]), 0 if COMPACT else 276)
        self.assertEqual(sum("photo_feed" in c for c in plan["cases"]), 0 if COMPACT else 2)
        self.assertTrue(all(len(key) == 64 for key in plan["files"]))
        self.assertEqual(len(plan["files"]), 439 if COMPACT else 529)

    def test_explicit_scopes(self):
        self.assertEqual(len(self.invoke("--plan", "--group", "hub", "--batches", "2")["cases"]), 36)
        subset = self.invoke("--plan", "--study", "ultralytics", "--models", "yolo11n", "--batches", "4", "8")
        self.assertCountEqual([(c["model"], c["batch"]) for c in subset["cases"]],
                              [("yolo11n", 4), ("yolo11n", 8)])
        self.assertIn("No matching", self.invoke("--plan", "--models", "unknown", status=2)["error"])

    def test_explicit_run_settings_and_failure_json(self):
        args = ["--backend", "cpu", "--threads", "2", "--runs", "5", "--trials", "2", "--warmup", "3"]
        report = self.invoke(*args, "--study", "smoke", "--timing-only")
        self.assertEqual(report["status"], "complete")
        case, = report["results"]
        self.assertEqual(case["settings"], dict(threads=2, runs=5, trials=2, warmup=3))
        for side in ("ort-cpu", "steelix-cpu"):
            self.assertEqual([len(t["latency_ns"]) for t in case["measurements"][side]["timing"]], [5, 5])
        report = self.invoke(*args, "--study", "ultralytics", "--models", "yolo11n",
                             "--base-url", str(self.root / "missing"), status=2, output="failure.json")
        self.assertEqual(report["status"], "error")
        self.assertIn("cpu", report["hardware"])
        self.assertEqual(report["selected"][0]["model"], "yolo11n")
        self.assertEqual(report["results"], [])

    def test_cpu_and_resume(self):
        args = ["--study", "smoke", "--backend", "cpu", "--threads", "2"]
        report = self.invoke(*args, output="bench.json")
        self.assertEqual(report["status"], "complete")
        for field in ("os", "cpu", "ram_bytes", "logical_cpus", "architecture"):
            self.assertTrue(report["hardware"][field])
        self.assertIn("adapters", report["hardware"])
        self.assertEqual(len(report["build"]["revision"]), 40)
        case, = report["results"]
        self.assertEqual(set(case["measurements"]), {"ort-cpu", "steelix-cpu"})
        for side, data in case["measurements"].items():
            self.assertEqual(case["checks"][side]["outputs"][0]["max_abs"], 0)
            self.assertGreater(data["summary"]["inputs_per_second"], 0)
            self.assertEqual(len(data["timing"][0]["latency_ns"]), 3)
            self.assertIn("allocations", data)
            self.assertIn("memory", data)
        resumed = self.invoke(*args, "--resume", output="bench.json")
        self.assertEqual(resumed["resumed_cases"], 1)
        self.assertEqual(resumed["results"], report["results"])
        self.assertEqual(self.invoke(*args, "--resume", "--runs", "7", status=2,
                                     output="bench.json")["results"], report["results"])
        self.assertEqual(self.invoke("--plan", status=2, output="bench.json")["results"], report["results"])
        case["measurements"]["steelix-cpu"]["timing"] = []
        (self.root / "bench.json").write_text(json.dumps(report))
        repaired = self.invoke(*args, "--resume", output="bench.json")
        self.assertEqual(repaired["resumed_cases"], 0)
        for side in ("ort-cpu", "steelix-cpu"):
            self.assertEqual(len(repaired["results"][0]["measurements"][side]["timing"]), 1)
        report["hardware"]["cpu"] = "another computer"
        (self.root / "bench.json").write_text(json.dumps(report))
        self.assertEqual(self.invoke(*args, "--resume", status=2, output="bench.json"), report)

    def test_avx2_cap(self):
        args = ["--study", "smoke", "--cpu-isa", "avx2"]
        if sys.platform == "darwin":
            self.assertIn("AVX2 and FMA", self.invoke(*args, status=2)["error"])
            return
        out = "avx2.json"
        report = self.invoke(*args, output=out)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["preflight"]["checks"]["steelix-cpu"]["cpu_isa"], "avx2")
        case, = report["results"]
        self.assertEqual(set(case["measurements"]), {"ort-cpu", "steelix-cpu"})
        data = case["measurements"]["steelix-cpu"]
        for sample in [case["checks"]["steelix-cpu"], *data["timing"], data["memory"], data["allocations"]]:
            self.assertEqual(sample["cpu_isa"], "avx2")
        data["memory"]["cpu_isa"] = "avx512"
        (self.root / out).write_text(json.dumps(report))
        repaired = self.invoke(*args, "--resume", output=out)
        self.assertEqual(repaired["resumed_cases"], 0)
        self.assertEqual(repaired["status"], "complete")
        self.assertEqual(self.invoke("--study", "smoke", "--backend", "cpu", "--resume",
                                     output=out, status=2), repaired)

    def test_mirror(self):
        args = ["--study", "smoke", "--backend", "steelix-cpu", "--timing-only",
                "--trials", "1", "--runs", "1", "--warmup", "1"]
        case, = self.invoke(*args, "--plan")["cases"]
        host = self.root / "host"
        host.mkdir()
        shutil.copyfile(ROOT / "tests/fixtures/linear.onnx", host / case["graph"])
        feed = host / case["feed"]
        feed.write_bytes(b"corrupt")
        with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=host)) as server:
            url = f"http://127.0.0.1:{server.server_port}"
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                error = self.invoke(*args, "--base-url", url, status=2)
                self.assertIn("SHA-256 mismatch", error["error"])
                self.assertFalse((self.root / "cache" / feed.name).exists())
                feed.write_bytes(bytes.fromhex("0000803f00000040"))
                report = self.invoke(*args, "--base-url", url)
                self.assertGreater(report["assets"]["downloaded_bytes"], 0)
                self.assertNotIn("memory", report["results"][0]["measurements"]["steelix-cpu"])
            finally:
                server.shutdown()
        self.assertEqual(self.invoke(*args, "--base-url", url)["assets"]["downloaded_bytes"], 0)

    @unittest.skipUnless(sys.platform == "linux", "Linux Vulkan loader")
    def test_driver_missing(self):
        env = {"CUDA_VISIBLE_DEVICES": "-1", "VK_DRIVER_FILES": "/missing.json", "VK_ICD_FILENAMES": "/missing.json"}
        report = self.invoke("--check", "--backend", "vulkan", status=2, env=env)
        self.assertEqual(report["hardware"]["adapters"], [])
        self.assertIn("No Vulkan GPU", report["error"])
        auto = self.invoke("--study", "smoke", "--backend", "auto", env=env)
        self.assertIn("Vulkan", auto["gpu_skipped"])
        self.assertEqual(set(auto["results"][0]["measurements"]), {"ort-cpu", "steelix-cpu"})

    @unittest.skipUnless(sys.platform == "darwin", "Apple Silicon")
    def test_metal(self):
        cpu = self.invoke("--check", "--backend", "cpu")
        hardware = cpu["hardware"]
        self.assertEqual(hardware["architecture"], "arm64")
        self.assertEqual(hardware["os"], "macOS")
        self.assertFalse(hardware["warnings"], hardware)
        # Verify the packaged Python inventory independently using Apple's Swift API.
        swift = """import Foundation
import Metal
let names = MTLCopyAllDevices().map { $0.name }
FileHandle.standardOutput.write(try JSONEncoder().encode(names))
"""
        names = json.loads(subprocess.check_output(["xcrun", "swift", "-e", swift], timeout=120))
        self.assertCountEqual([a["name"] for a in hardware["adapters"]], names)
        if not names:
            report = self.invoke("--check", "--backend", "gpu", status=2)
            self.assertIn("No Metal GPU", report["error"])
            self.skipTest("Host exposes no MTLDevice. Confirmed explicit GPU failure.")
        report = self.invoke("--study", "smoke", "--backend", "auto")
        case, = report["results"]
        self.assertEqual(set(case["measurements"]), {"ort-cpu", "steelix-cpu", "ort-metal", "steelix-metal"})
        self.assertIn(case["adapter"], hardware["adapters"])
        self.assertIn("WebGpuExecutionProvider", case["checks"]["ort-metal"]["provider_nodes"])
        for side in ("ort-metal", "steelix-metal"):
            self.assertTrue(case["checks"][side]["device"].endswith(" (Metal)"))
            self.assertEqual(case["checks"][side]["outputs"][0]["max_abs"], 0)
        self.assertGreater(case["throughput_ratios"]["steelix-metal/ort-metal"], 0)
        if "paravirtual" in case["adapter"]["name"].casefold():
            self.assertEqual(case["adapter"]["type"], "virtual")
        print("Verified both Metal paths on", case["adapter"]["name"])
        gpu = self.invoke("--study", "smoke", "--backend", "gpu", "--timing-only", "--trials", "2")
        self.assertEqual(set(gpu["results"][0]["measurements"]), {"ort-metal", "steelix-metal"})
        self.assertEqual(gpu["results"][0]["adapter"], case["adapter"])
        self.assertIn("Expected", self.invoke("--check", "--expect-gpu", "wrong-device", status=2)["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
