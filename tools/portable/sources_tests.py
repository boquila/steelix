"""Exercise public model downloads without credentials, network or inference."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import assets
from catalog import catalog
from sources import copy_object, graph_sources, retry_delay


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

    @patch("ssl.create_default_context")
    @patch("urllib.request.urlopen")
    def test_signed_directory_and_host_trust(self, request, context):
        request.return_value = response(b"graph")
        assets.fetch("https://mirror.example/models/?sig=a%2Bb", self.cache, self.sha)
        req = request.call_args.args[0]
        self.assertEqual(req.full_url, f"https://mirror.example/models/{self.sha}?sig=a%2Bb")
        context.assert_called_once_with()
        context.return_value.load_verify_locations.assert_called_once()

    @patch("urllib.request.urlopen")
    def test_mirror_must_match_known_length(self, request):
        request.return_value = response(b"graph-trailer")
        with self.assertRaisesRegex(ValueError, "Oversized mirror"):
            assets.fetch("https://mirror.example/models", self.cache, self.sha)
        self.assertFalse(list(self.cache.iterdir()))

    @patch("time.sleep")
    @patch("urllib.request.urlopen")
    def test_backoff_respects_retry_after(self, request, sleep):
        request.side_effect = [HTTPError("https://example.org/", 429, "slow down", {"Retry-After": "30"}, None),
                               response(b"graph", "bytes 3-7/12")]
        self.assertEqual(assets.fetch("", self.cache, self.sha), 5)
        delay, = sleep.call_args.args
        self.assertTrue(30 <= delay <= 40)
        with patch("time.time", return_value=0):
            exc = HTTPError("https://example.org/", 503, "", {"Retry-After": "Thu, 01 Jan 1970 00:01:00 GMT"}, None)
            self.assertTrue(60 <= retry_delay(exc, 1) <= 70)
            exc.headers["Retry-After"] = "900"
            self.assertIsNone(retry_delay(exc, 1))
            exc.close()

    @patch("urllib.request.urlopen")
    def test_recover_stale_download_only(self, request):
        stale = self.cache / f".steelix-download-{self.sha}-example.part"
        unrelated = self.cache / "my-other-file.part"
        for path in (stale, unrelated):
            path.write_bytes(b"partial")
        request.return_value = response(b"graph", "bytes 3-7/12")
        assets.download([dict(study="hub", graph=self.sha)], "", self.cache)
        self.assertFalse(stale.exists())
        self.assertEqual(unrelated.read_bytes(), b"partial")
        self.assertEqual((self.cache / self.sha).read_bytes(), b"graph")

    @patch("shutil.disk_usage", return_value=SimpleNamespace(free=1024))
    @patch("urllib.request.urlopen")
    def test_low_disk_and_slow_stream(self, request, usage):
        request.return_value = response(b"graph", "bytes 3-7/12")
        with self.assertRaisesRegex(OSError, "free space"):
            assets.fetch("", self.cache, self.sha)
        self.assertFalse(list(self.cache.iterdir()))
        with self.assertRaisesRegex(RuntimeError, "transfer limit"):
            copy_object(BytesIO(b"graph"), BytesIO(), deadline=-1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
