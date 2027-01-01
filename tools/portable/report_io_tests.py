"""Output ownership and recovery without inference."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import report_io


class ReportIO(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "study.json"

    def test_only_one_writer_and_no_leftover_lock(self):
        with report_io.lock(self.output):
            with self.assertRaises(report_io.OutputError), report_io.lock(self.output):
                self.fail("A second writer acquired the output")
            report_io.write(self.output, {"status": "running"})
            report_io.write(self.output, {"status": "complete"})
        self.assertEqual(list(self.root.iterdir()), [self.output])
        self.assertEqual(json.loads(self.output.read_bytes()), {"status": "complete"})
        with report_io.lock(self.output):
            report_io.write(self.output, {"resumed": True})
        self.assertEqual(json.loads(self.output.read_bytes()), {"resumed": True})

    def test_unrelated_file_appears_before_first_checkpoint(self):
        with report_io.lock(self.output):
            self.output.write_bytes(b"other")
            with self.assertRaises(report_io.OutputError):
                report_io.write(self.output, {})
        self.assertEqual(self.output.read_bytes(), b"other")
        self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_changed_checkpoint_and_existing_archive_are_preserved(self):
        archive = self.root / "archive.json"
        with report_io.lock(self.output):
            report_io.write(self.output, {"a": 1})
            self.output.write_bytes(b"changed by another process")
            with self.assertRaises(report_io.OutputError):
                report_io.write(self.output, {})
            report_io.write(archive, {"old": True})
            with self.assertRaises(report_io.OutputError):
                report_io.write(archive, {})
        self.assertEqual(self.output.read_bytes(), b"changed by another process")
        self.assertEqual(json.loads(archive.read_bytes()), {"old": True})

    def test_failed_flush_and_interruption_preserve_checkpoint(self):
        self.output.write_bytes(b"prior report")
        for error, expected in ((OSError("disk full"), report_io.OutputError),
                                (KeyboardInterrupt(), KeyboardInterrupt)):
            with self.assertRaises(expected), report_io.lock(self.output), patch.object(
                    report_io.os, "fsync", side_effect=error):
                report_io.write(self.output, {"large": True})
            self.assertEqual(list(self.root.iterdir()), [self.output])
            self.assertEqual(self.output.read_bytes(), b"prior report")

    def test_invalid_destination_fails_before_workers(self):
        self.output.mkdir()
        with self.assertRaises(report_io.OutputError), report_io.lock(self.output):
            self.fail("A directory was accepted as an output file")
        self.assertEqual(list(self.root.iterdir()), [self.output])

    @unittest.skipIf(os.name == "nt", "Windows deletes the lock at last close")
    def test_recover_stale_lock_but_preserve_unrecognized_file(self):
        with report_io.lock(self.output):
            sidecar, = self.root.iterdir()
            marker = sidecar.read_bytes()
        sidecar.write_bytes(marker)
        with report_io.lock(self.output):
            pass
        self.assertFalse(sidecar.exists())
        sidecar.write_bytes(b"unrelated")
        with self.assertRaises(report_io.OutputError), report_io.lock(self.output):
            self.fail("An unrelated file was treated as a stale lock")
        self.assertEqual(sidecar.read_bytes(), b"unrelated")

    def test_stdout(self):
        with redirect_stdout(StringIO()) as output, report_io.lock(Path("-")):
            report_io.write(Path("-"), {"ok": True})
        self.assertEqual(json.loads(output.getvalue()), {"ok": True})


if __name__ == "__main__":
    unittest.main()
