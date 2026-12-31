"""Verify offline planning, mirror integrity and the native workers' input files."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import assets
from catalog import catalog, fixture
import mirror


class Assets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()

    def store(self, raw):
        key = sha256(raw).hexdigest()
        (self.cache / key).write_bytes(raw)
        return key

    def test_published_cases(self):
        rows = catalog()
        self.assertEqual(Counter(row["study"] for row in rows),
                         dict(five=15, hub=144, clouds=18, other=28, ultralytics=330))
        for case in rows:
            files = assets.required(case)
            self.assertIn(case["graph"], files)
            self.assertEqual(case["feed"] in files, case["study"] != "hub")
            for key in ("photo_feed", "external", "app"):
                if key in case:
                    self.assertIn(case[key], files)

    @patch("urllib.request.urlopen", side_effect=AssertionError("network access"))
    def test_no_default_network_source(self, request):
        case = dict(fixture(), study="hub", model="yolov11n")
        with self.assertRaisesRegex(ValueError, "--base-url"):
            assets.download([case], "", self.cache)
        case["graph"] = self.store(b"graph")
        self.assertEqual(assets.download([case], None, self.cache), dict(files=1, downloaded_bytes=0))
        (self.cache / case["graph"]).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            assets.download([case], "", self.cache)
        request.assert_not_called()

    def test_local_mirror_and_cache_repair(self):
        case = dict(fixture(), study="clouds", graph=self.store(b"graph"))
        self.assertEqual(self.store(bytes.fromhex("0000803f00000040")), case["feed"])
        dest = self.root / "copy"
        dest.mkdir()
        (dest / case["graph"]).write_bytes(b"damaged")
        self.assertEqual(assets.download([case], str(self.cache), dest)["downloaded_bytes"], 13)
        self.assertEqual(assets.download([case], "", dest)["downloaded_bytes"], 0)
        work = self.root / "inputs"
        assets.stage(case, dest, work)
        self.assertEqual((work / "model.onnx").read_bytes(), b"graph")
        self.assertTrue((work / "unbatched").is_file())
        self.assertEqual(json.loads((work / "input-shape.json").read_bytes()), case["shape"])

    def test_named_inputs(self):
        feeds = [["ids", "i64", [1, 2]], ["empty", "f32", [1, 0]], ["branch", "bool", []]]
        parts = [bytes(range(16)), b"", b"\x01"]
        raw = json.dumps(feeds).encode() + b"".join(parts)
        case = dict(study="other", graph=self.store(b"graph"), feed=self.store(raw), feeds=feeds)
        work = self.root / "inputs"
        assets.stage(case, self.cache, work)
        self.assertEqual(json.loads((work / "inputs.json").read_bytes()), feeds)
        for i, part in enumerate(parts):
            self.assertEqual((work / f"in{i}.bin").read_bytes(), part)
        for altered in (raw[:-1], raw + b"extra", b"[]" + raw):
            case["feed"] = self.store(altered)
            with self.assertRaises(ValueError):
                assets.stage(case, self.cache, self.root / case["feed"])

    def test_smoke_mirror(self):
        case = fixture()
        source = self.root / "source"
        mirror.populate([case], source, None, None, None)
        assets.download([case], str(source), self.cache)
        work = self.root / "inputs"
        assets.stage(case, self.cache, work)
        self.assertEqual(assets.digest(work / "model.onnx"), case["graph"])
        self.assertEqual(assets.digest(work / "input.bin"), case["feed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
