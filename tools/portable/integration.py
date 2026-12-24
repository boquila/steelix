"""Exercise the actual one-file build from an empty directory with no source checkout."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
NAME = "steelix-bench" + (".exe" if os.name == "nt" else "")
PLATFORM = "windows" if os.name == "nt" else "linux"


class Distribution(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        with zipfile.ZipFile(ROOT / f"target/dist/steelix-bench-{PLATFORM}-x64.zip") as package:
            self.assertEqual(package.namelist(), [NAME])
            mode = package.getinfo(NAME).external_attr >> 16
            self.assertEqual(mode, 0o100755)
            self.exe = Path(package.extract(NAME, self.root))
            if os.name != "nt":
                # Python's extract() ignores the executable bit stored in the ZIP.
                self.exe.chmod(mode & 0o777)

    def invoke(self, *args, status=0, output="-", env=None):
        variables = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "STEELIX_BENCH_URL"):
            variables.pop(key, None)
        proc = subprocess.run([self.exe, *args, "--cache", "cache", "-o", output],
                              cwd=self.root, capture_output=True, timeout=180, env=variables | (env or {}))
        self.assertEqual(proc.returncode, status, proc.stderr.decode(errors="replace"))
        if output != "-":
            self.assertFalse(proc.stdout)
        return json.loads(proc.stdout if output == "-" else (self.root / output).read_bytes())

    def test_scopes(self):
        plan = self.invoke("--plan", "--study", "all", "--batches", "all")
        self.assertEqual(len(plan["cases"]), 489)
        self.assertEqual(sum("app" in c for c in plan["cases"]), 276)
        self.assertEqual(sum("photo_feed" in c for c in plan["cases"]), 2)
        self.assertTrue(all(len(key) == 64 for key in plan["files"]))
        self.assertEqual(len(self.invoke("--plan")["cases"]), 110)
        self.assertEqual(len(self.invoke("--plan", "--group", "hub", "--batches", "2")["cases"]), 36)
        self.assertIn("No matching", self.invoke("--plan", "--models", "unknown", status=2)["error"])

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
        self.assertEqual(self.invoke(*args, "--resume", output="bench.json")["results"], report["results"])
        self.assertEqual(self.invoke(*args, "--resume", "--runs", "7", status=2,
                                     output="bench.json")["results"], report["results"])
        self.assertEqual(self.invoke("--plan", status=2, output="bench.json")["results"], report["results"])
        report["hardware"]["cpu"] = "another computer"
        (self.root / "bench.json").write_text(json.dumps(report))
        self.assertEqual(self.invoke(*args, "--resume", status=2, output="bench.json"), report)

    def test_mirror(self):
        args = ["--study", "smoke", "--backend", "cpu", "--timing-only"]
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

    @unittest.skipIf(os.name == "nt", "Linux Vulkan loader")
    def test_driver_missing(self):
        report = self.invoke("--check", status=2, env={"VK_DRIVER_FILES": "/missing.json",
                                                      "VK_ICD_FILENAMES": "/missing.json"})
        self.assertEqual(report["hardware"]["adapters"], [])
        self.assertIn("No Vulkan GPU", report["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
