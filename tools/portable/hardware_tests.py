"""Verify the cache identity without probing the test host or writing user state."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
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
        probe = self.enterContext(patch.object(hardware, "_probe", side_effect=[{}, [], {}, []]))
        for name in ("_linux", "_windows"):
            self.enterContext(patch.object(hardware, name, return_value=("test", [])))
        system = self.enterContext(patch.object(hardware, "psutil"))
        system.Process.return_value.cpu_affinity.side_effect = [[3, 0], [1, 2]]
        first, second = hardware.snapshot(), hardware.snapshot()
        self.assertEqual([call.args[0] for call in probe.call_args_list], ["cuda", "vulkan"] * 2)
        self.assertEqual(first["available_cpus"], second["available_cpus"])
        self.assertEqual(first["cpu_affinity"], [0, 3])
        self.assertEqual(second["cpu_affinity"], [1, 2])


class IsolatedProbes(unittest.TestCase):
    def setUp(self):
        self.launch = self.enterContext(patch.object(hardware.subprocess, "run"))
        self.launch.return_value.returncode = 0

    def inventory(self, api):
        data = {"warnings": [], "adapters": []}
        hardware._inventory(data, api)
        return data

    def child(self, name):
        with redirect_stdout(StringIO()) as stream:
            self.assertEqual(hardware.probe_main(name), 0)
        self.launch.return_value.stdout = stream.getvalue().encode()

    def test_python_and_frozen_workers_preserve_inventory(self):
        gpu = dict(name="Test", type="discrete", ordinal=0, driver_api=12000,
                   logical_device_id="a" * 64, compute_capability=[7, 5], pci_bus_id="0000:01:00.0")
        for frozen in (False, True):
            with patch.object(hardware.sys, "frozen", frozen, create=True), \
                    patch.dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1", _PYI_PARENT_PROCESS_LEVEL="1"):
                for api in ("CUDA", "Vulkan", "Metal"):
                    result = gpu if api == "CUDA" else [dict(name="Test", type="discrete")]
                    with patch.object(hardware, api.lower(), return_value=result):
                        self.child(api.lower())
                    data = self.inventory(api)
                    self.assertEqual(data["cuda" if api == "CUDA" else "adapters"], result)
                    self.assertEqual(data["warnings"], [])
                    self.assertNotIn("probe_errors", data)
                    cmd, = self.launch.call_args.args
                    self.assertEqual(cmd[-2:], ["--_probe", api.lower()])
                    self.assertEqual(len(cmd), 3 if frozen else 4)
                    env = self.launch.call_args.kwargs["env"]
                    self.assertEqual(env["_PYI_PARENT_PROCESS_LEVEL"], "1")
                    self.assertNotIn("PYINSTALLER_RESET_ENVIRONMENT", env)
        self.assertEqual(hardware.probe_main("snapshot"), 2)

    def test_crash_timeout_invalid_and_missing_executable(self):
        for api in ("CUDA", "Vulkan", "Metal"):
            for error, code, output, message in (
                (subprocess.TimeoutExpired("private", 20), 0, b"", "timed out"),
                (PermissionError("private"), 0, b"", "cannot start"),
                (None, -11, b"private", "code -11"),
                (None, 0, b"private", "invalid"),
                (None, 0, b'{"result":{}}', "invalid"),
            ):
                with self.subTest(api=api, message=message):
                    self.launch.side_effect = error
                    self.launch.return_value.returncode = code
                    self.launch.return_value.stdout = output
                    data = self.inventory(api)
                    self.assertEqual(self.launch.call_args.kwargs["timeout"], 20)
                    self.assertIn(message, data["probe_errors"][api.lower()])
                    self.assertEqual(data["adapters"], [])
                    self.assertNotIn("cuda", data)
                    self.assertNotIn("private", json.dumps(data))

    def test_missing_loader_preserves_public_warning(self):
        windows = os.name == "nt"
        message = ("Could not find module 'nvcuda.dll' (or one of its dependencies). "
                   "Try using the full path with constructor syntax." if windows else
                   "libcuda.so.1: cannot open shared object file: No such file or directory")
        loader = "WinDLL" if windows else "CDLL"
        wrapped = OSError("PyInstaller could not load the driver")
        wrapped.__cause__ = OSError(message)
        for error in (OSError(message), wrapped):
            with patch.object(hardware.c, loader, side_effect=error):
                self.child("cuda")
            data = self.inventory("CUDA")
            self.assertNotIn("probe_errors", data)
            self.assertEqual(data["warnings"], ["CUDA unavailable: " + message])
        wrapped.__cause__ = PermissionError("private-path")
        with patch.object(hardware.c, loader, side_effect=wrapped):
            self.child("cuda")
        self.assertIn("cannot load", self.inventory("CUDA")["probe_errors"]["cuda"])

    def test_cuda_discovery_status_and_identity_failures(self):
        driver = self.enterContext(patch.object(hardware, "_driver")).return_value
        for code in (35, 100, 101, 803, 999):
            driver.cuInit.return_value = code
            self.child("cuda")
            data = self.inventory("CUDA")
            self.assertEqual(data["warnings"], [f"CUDA unavailable: cuInit failed ({code})"])
            self.assertEqual("probe_errors" in data, code == 999)
        driver.cuInit.return_value = driver.cuDeviceGet.return_value = 0
        driver.cuDeviceGetName.return_value = driver.cuDriverGetVersion.return_value = 0
        driver.cuDeviceGetAttribute.return_value = 0
        driver.cuDeviceGetPCIBusId.return_value = 101
        self.child("cuda")
        data = self.inventory("CUDA")
        self.assertEqual(data["probe_errors"]["cuda"], "cuDeviceGetPCIBusId failed (101)")
        with patch.object(hardware, "cuda", side_effect=RuntimeError("private-path")):
            self.child("cuda")
        self.assertEqual(self.inventory("CUDA")["probe_errors"]["cuda"], "cannot verify device inventory")

    def test_vulkan_incompatible_driver_is_distinct_from_failed_probe(self):
        driver = self.enterContext(patch.object(hardware, "_driver")).return_value
        for code in (-9, -4):
            driver.vkCreateInstance.return_value = code
            self.child("vulkan")
            data = self.inventory("Vulkan")
            self.assertEqual(data["warnings"], [f"Vulkan unavailable: vkCreateInstance failed ({code})"])
            self.assertEqual("probe_errors" in data, code == -4)


if __name__ == "__main__":
    unittest.main()
