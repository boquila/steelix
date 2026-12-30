"""A Cargo clean must leave study inputs, reference answers and results intact."""
import tempfile
import unittest
from pathlib import Path

import quick


class StudyStorage(unittest.TestCase):
    def test_vulkan_copies_only_selected_runners(self):
        with tempfile.TemporaryDirectory() as folder:
            release = Path(folder) / "release"
            release.mkdir()
            names = {"ort-timing.exe", "steelix-timing.exe"}
            dawn = release / "webgpu_dawn.dll"
            dawn.touch()
            for file in names | {"steelix-cuda-timing.exe", "steelix-experiment.exe", "ort-bench.exe"}:
                (release / file).touch()
            copied = quick.study.vulkan_runners(release, dawn, (release / name for name in names))
            self.assertEqual({p.name for p in copied.iterdir()}, names | {dawn.name})
            for name in names:
                # The next build can replace the original executable in place.
                self.assertFalse((copied / name).samefile(release / name))
            # A caller can use the installed Vulkan library after the original build directory is gone.
            from unittest.mock import patch
            with patch("shutil.copy2", side_effect=AssertionError("replaced an unchanged runner")):
                self.assertEqual(quick.study.vulkan_runners(
                    release, copied / dawn.name, (release / name for name in names)
                ), copied)

    def test_new_model_uses_verified_webgpu_runner_after_cargo_clean(self):
        import os
        from types import SimpleNamespace
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            release = data / "ort-webgpu/release"
            release.mkdir(parents=True)
            runner = release / ("ort-timing.exe" if os.name == "nt" else "ort-timing")
            runner.write_bytes(b"pinned")
            before = {"binaries": {"ort-timing": quick.study.digest(runner)}, "host": {}}
            args = SimpleNamespace(windows_control=False, dawn_vulkan=None)
            binaries = {("steelix", "timing"): data / "steelix"}
            study = {"models": [before]}
            with (patch.multiple(quick.suite, CACHE=data, BUILD_CACHE=data / "missing",
                                 WEBGPU_BUILD_CACHE=data / "cleaned"),
                  patch.object(quick.suite, "read_study", return_value=study)):
                runners, _ = quick.suite.new_model_runners(args, binaries, before)
                self.assertEqual(runners["ort", "timing"], runner)
                self.assertEqual(quick.point_clouds.verified_runners(data, True)["ort", "timing"], runner)
                runner.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "original ONNX Runtime"):
                    quick.suite.new_model_runners(args, binaries, before)
                self.assertFalse(quick.point_clouds.verified_runners(data, True))

    def test_builds_and_data_have_separate_roots(self):
        root = quick.study.ROOT
        self.assertNotEqual(quick.suite.BUILD_CACHE, quick.suite.WEBGPU_BUILD_CACHE)
        for build in quick.BUILD_CACHE, quick.suite.BUILD_CACHE, quick.suite.WEBGPU_BUILD_CACHE, quick.hub.BIN:
            with self.subTest(build=build):
                self.assertTrue(build.is_relative_to(root / "target"))
        for path in (
            quick.study.DIRECTORY, quick.study.CACHE, quick.study.SUITE, quick.study.GEMMA_DIR,
            quick.CACHE, quick.suite.CACHE, quick.suite.RAW, quick.suite.ASSETS,
            quick.catalog.CACHE, quick.other.ROOT, quick.point_clouds.CLOUDS,
        ):
            with self.subTest(data=path):
                self.assertTrue(path.is_relative_to(root / ".steelix-local/data"))
                self.assertNotIn("target", path.relative_to(root).parts)
