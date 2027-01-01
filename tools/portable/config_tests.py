"""Check portable study configuration without opening models or launching workers."""
from contextlib import chdir, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from cli import arguments
import config
import runner


class Configuration(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(chdir(self.root))
        self.folder = self.root / "shared study"
        self.folder.mkdir()
        self.path = self.folder / config.DEFAULT

    def configure(self, **settings):
        self.path.write_text(json.dumps(settings), encoding="utf-8-sig")
        return ["--config", str(self.path)]

    @patch.object(runner, "API", "Vulkan")
    def test_select_and_override(self):
        cli = self.configure(models=["one", "two"], batches=[1, 4], backend=["steelix-cuda", "ort-cuda"],
                             timing_only=True, skip_app=False, runs=3, study="hub", output="result.json")
        args = arguments(cli)
        self.assertEqual(args.models, ["one", "two"])
        self.assertEqual(args.batches, ["1", "4"])
        self.assertEqual(runner.routes({}, args), ["steelix-cuda", "ort-cuda"])
        self.assertTrue(args.timing_only)
        self.assertFalse(args.skip_app)
        self.assertFalse(args.resume)
        self.assertEqual(args.runs, 3)
        self.assertEqual(args.output, self.folder / "result.json")
        args = arguments(["--backend=cpu", *cli, "--models", "two", "--group", "five", "-o", "here.json"])
        self.assertEqual(args.models, ["two"])
        self.assertEqual(args.study, ["five"])
        self.assertEqual(args.backend, "cpu")
        self.assertEqual(args.output, Path("here.json"))

    def test_relative_files(self):
        self.configure(onnx=["one.onnx", "two.onnx"], shape=[1, 2], input="data.bin", cache="cache")
        args = arguments([f"--config={self.path}"])
        self.assertEqual(args.onnx, [self.folder / "one.onnx", self.folder / "two.onnx"])
        self.assertEqual(args.input, self.folder / "data.bin")
        self.assertEqual(args.cache, self.folder / "cache")
        self.assertFalse(args.cache.exists())
        self.assertEqual(arguments(self.configure(base_url="mirror")).base_url, str(self.folder / "mirror"))
        url = "https://example.org/files"
        self.assertEqual(arguments(self.configure(base_url=url)).base_url, url)

    def test_sidecar_discovery(self):
        self.configure(models="one")
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "executable", str(self.folder / "app")):
            args = arguments([])
            self.assertEqual(args.models, ["one"])
            self.assertTrue(args.resume)
            self.configure(models="one", resume=False)
            self.assertFalse(arguments([]).resume)
            (self.root / config.DEFAULT).write_text('{"models": "two", "output": "-"}')
            self.assertEqual(arguments([]).models, ["two"])
            self.assertFalse(arguments([]).resume)
            self.assertIsNone(arguments(["--plan"]).models)

    def test_preview_keeps_results(self):
        cli = self.configure(models="one", resume=True, output="saved.json")
        for mode in ("--plan", "--list", "--check"):
            args = arguments([*cli, mode])
            self.assertFalse(args.resume)
            self.assertEqual(args.output, Path("-"))

    def test_invalid_settings(self):
        for data in ("[]", "{", '{"models":"one","models":"two"}', '{"models":[]}', '{"study":"bad"}',
                     '{"trials":0}', '{"models":["one","--list"]}', '{"timing_only":"false"}',
                     '{"backend":null}', '{"study":"five","group":"five"}', '{"models":{"name":"x"}}',
                     '{"config":"another.json"}', '{"asan":"library.dll"}', '{"modles":"one"}',
                     '{"output":"steelix-bench.config.json"}', '{"onnx":"m.onnx","output":"m.onnx"}'):
            self.path.write_text(data)
            with self.subTest(data=data), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments(["--config", str(self.path)])
            self.assertEqual(self.path.read_text(), data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
