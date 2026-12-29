"""A Cargo clean must leave study inputs, reference answers and results intact."""
import unittest

import quick


class StudyStorage(unittest.TestCase):
    def test_builds_and_data_have_separate_roots(self):
        root = quick.study.ROOT
        for build in quick.BUILD_CACHE, quick.suite.BUILD_CACHE, quick.hub.BIN:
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
