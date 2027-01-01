"""Exercise public model downloads without credentials, network or inference."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import assets
from catalog import catalog
from sources import graph_sources


def response(data, content_range=None):
    stream = BytesIO(data)
    stream.status = 206 if content_range else 200
    stream.headers = {"Content-Length": str(len(data))}
    if content_range:
        stream.headers["Content-Range"] = content_range
    return stream


class PublicGraphs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.sha = sha256(b"graph").hexdigest()
        self.spec = dict(source="https://example.org/package", offset=3, length=5)
        mapping = patch.dict(graph_sources(), {self.sha: self.spec})
        mapping.start()
        self.addCleanup(mapping.stop)

    @patch("urllib.request.urlopen")
    def test_select_download_and_reuse(self, request):
        rows = [case for case in catalog() if case["study"] == "hub"]
        self.assertFalse({c["graph"] for c in rows} - graph_sources().keys())
        case = next(c for c in rows if c["model"] == "yolov11n" and c["batch"] == 1)
        case["graph"] = self.sha
        request.return_value = response(b"graph", "bytes 3-7/12")
        self.assertEqual(assets.download([case, case], "", self.cache), dict(files=1, downloaded_bytes=5))
        req = request.call_args.args[0]
        self.assertEqual(req.full_url, self.spec["source"])
        self.assertEqual(req.get_header("Range"), "bytes=3-7")
        self.assertEqual(assets.download([case], None, self.cache)["downloaded_bytes"], 0)
        request.assert_called_once()
        work = self.cache / "run"
        assets.stage(case, self.cache, work)
        self.assertEqual((work / "model.onnx").read_bytes(), b"graph")
        self.assertEqual(assets.digest(work / "input.bin"), case["feed"])

    @patch("urllib.request.urlopen")
    def test_server_ignores_range(self, request):
        request.return_value = response(b"hdrgraphtrailer")
        self.assertEqual(assets.fetch("", self.cache, self.sha), 8)
        self.assertEqual((self.cache / self.sha).read_bytes(), b"graph")

    @patch("time.sleep")
    @patch("urllib.request.urlopen")
    def test_resume_uses_absolute_position(self, request, sleep):
        request.side_effect = [response(b"gr", "bytes 3-7/12"), response(b"aph", "bytes 5-7/12")]
        self.assertEqual(assets.fetch("", self.cache, self.sha), 5)
        self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=5-7")
        sleep.assert_called_once()

    @patch("urllib.request.urlopen")
    def test_no_damaged_or_misaligned_graph_in_cache(self, request):
        request.return_value = response(b"wrong", "bytes 3-7/12")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            assets.fetch("", self.cache, self.sha)
        request.return_value = response(b"graph", "bytes 4-8/12")
        with self.assertRaisesRegex(ValueError, "Unexpected download range"):
            assets.fetch("", self.cache, self.sha)
        self.assertEqual(list(self.cache.iterdir()), [])

    @patch("urllib.request.urlopen")
    def test_explicit_mirror_takes_priority(self, request):
        request.return_value = response(b"graph")
        self.assertEqual(assets.fetch("https://mirror.example", self.cache, self.sha), 5)
        req = request.call_args.args[0]
        self.assertEqual(req.full_url, f"https://mirror.example/{self.sha}")
        self.assertIsNone(req.get_header("Range"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
