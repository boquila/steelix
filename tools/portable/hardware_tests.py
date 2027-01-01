"""Verify the cache identity without probing the test host or writing user state."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import hardware


class Identity(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.key = self.root / "install.key"
        self.enterContext(patch.object(hardware, "_state_path", return_value=self.key))

    def test_hostname_and_local_secret_scope_reports(self):
        name = self.enterContext(patch.object(hardware.socket, "gethostname", return_value="private-node"))
        first = hardware._host_id()
        self.assertRegex(first, "^[0-9a-f]{64}$")
        self.assertEqual(self.key.stat().st_size, 32)
        self.assertEqual(hardware._host_id(), first)
        name.return_value = "other-node"
        self.assertNotEqual(hardware._host_id(), first)
        name.return_value = "private-node"
        self.key.write_bytes(b"b" * 32)
        self.assertNotEqual(hardware._host_id(), first)
        self.key.write_bytes(b"short")
        with self.assertRaisesRegex(RuntimeError, "Cannot verify benchmark host"):
            hardware._host_id()
        self.assertEqual(self.key.read_bytes(), b"short")

    def test_interrupted_first_launch_does_not_publish_partial_key(self):
        with patch.object(hardware.os, "fsync", side_effect=OSError("private-path")):
            with self.assertRaises(RuntimeError) as exc:
                hardware._host_id()
        self.assertNotIn("private-path", str(exc.exception))
        self.assertFalse(list(self.root.iterdir()))
        self.assertTrue(hardware._host_id())

    def test_cuda_ordinal_remapping_changes_cache_identity(self):
        loader = "WinDLL" if os.name == "nt" else "CDLL"
        driver = self.enterContext(patch.object(hardware.c, loader)).return_value
        driver.cuInit.return_value = driver.cuDeviceGet.return_value = 0
        driver.cuDeviceGetName.return_value = driver.cuDriverGetVersion.return_value = 0
        driver.cuDeviceGetAttribute.return_value = 0
        def locate(buffer, length, device):
            buffer.value = location
            return 0
        driver.cuDeviceGetPCIBusId.side_effect = locate
        def uuid(buffer, device):
            buffer.raw = partition
            return 0
        partition = b"a" * 16
        driver.cuDeviceGetUuid_v2.side_effect = uuid
        location = b"0000:01:00.0"
        first = hardware.cuda()
        self.assertEqual(first["pci_bus_id"], location.decode())
        partition = b"b" * 16
        self.assertNotEqual(first, hardware.cuda())
        partition = b"a" * 16
        location = b"0000:02:00.0"
        self.assertNotEqual(first, hardware.cuda())
        location = b""
        with self.assertRaisesRegex(OSError, "PCI location"):
            hardware.cuda()

    def test_headless_linux_driver(self):
        files = {path: MagicMock() for path in ("/proc/cpuinfo", "/sys/class/drm", "/sys/module/nvidia/version")}
        files["/proc/cpuinfo"].read_text.return_value = "model name: test"
        files["/sys/class/drm"].glob.return_value = []
        files["/sys/module/nvidia/version"].read_text.return_value = "610.88\n"
        with patch.object(hardware, "Path", side_effect=files.__getitem__), patch.object(hardware, "platform"):
            self.assertEqual(hardware._linux(), ("test", [{"module": "nvidia", "version": "610.88"}]))

    def test_affinity_masks_with_identical_counts_differ(self):
        self.enterContext(patch.object(hardware, "sys", platform="linux"))
        self.enterContext(patch.object(hardware, "platform"))
        self.enterContext(patch.object(hardware, "_host_id", return_value="opaque"))
        self.enterContext(patch.object(hardware, "cuda", return_value={}))
        self.enterContext(patch.object(hardware, "vulkan", return_value=[]))
        for name in ("_linux", "_windows"):
            self.enterContext(patch.object(hardware, name, return_value=("test", [])))
        system = self.enterContext(patch.object(hardware, "psutil"))
        system.Process.return_value.cpu_affinity.side_effect = [[3, 0], [1, 2]]
        first, second = hardware.snapshot(), hardware.snapshot()
        self.assertEqual(first["available_cpus"], second["available_cpus"])
        self.assertEqual(first["cpu_affinity"], [0, 3])
        self.assertEqual(second["cpu_affinity"], [1, 2])


if __name__ == "__main__":
    unittest.main()
