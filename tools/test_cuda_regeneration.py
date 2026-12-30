"""Verify the bundled instructions with a tiny synthetic device crate."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

# Load the local script even if NVIDIA's Python package owns the name cuda.
spec = importlib.util.spec_from_file_location("regenerate", Path(__file__).parent / "cuda/regenerate.py")
regenerate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regenerate)


class CudaRegeneration(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "src").mkdir()
        self.opcodes = root / "src/dynamic.rs"
        self.opcodes.write_bytes(b"mod op { pub(super) const ADD: u32 = 0; }")
        (root / "src/dynamic").mkdir()
        (root / "src/dynamic/encoding.rs").write_bytes(b'const OPS: &[&str] = &["Add"];')
        self.enterContext(patch.object(regenerate, "BUNDLES", root / "src/cuda"))
        self.source = root / "src/lib.rs"
        self.source.write_bytes(b"#![no_std]\n")
        for name in ("Cargo.toml", "Cargo.lock"):
            (root / name).touch()
        self.enterContext(patch.object(regenerate, "HERE", root))
        self.targets = tuple((root / p.name, a, flags) for p, a, flags in regenerate.TARGETS)
        self.enterContext(patch.object(regenerate, "TARGETS", self.targets))
        self.path = self.targets[0][0]
        self.run_command = self.enterContext(patch.object(regenerate.subprocess, "run"))
        with patch.object(regenerate, "build", side_effect=self.fake_build), patch("builtins.print"):
            self.invoke()
        self.run_command.reset_mock()

    @staticmethod
    def fake_build(arch, *flags):
        return f".version 7.0\n.target {arch}\n.address_size 64\n.visible .entry test() {{ ret; }}\n"

    def invoke(self, *args):
        with patch.object(sys, "argv", ["regenerate.py", *args]):
            regenerate.main()

    def verify(self):
        self.invoke("--verify-sources")
        self.run_command.assert_not_called()

    def test_normalizes_source_and_ptx_line_endings(self):
        self.verify()
        for path in (self.source, self.path):
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        self.verify()

    def test_wrong_device_opcode(self):
        self.opcodes.write_bytes(b"mod op { pub(super) const ADD: u32 = 1; }")
        with self.assertRaisesRegex(SystemExit, "opcodes differ"):
            self.verify()

    def test_missing_bundle(self):
        self.path.unlink()
        with self.assertRaisesRegex(SystemExit, "Cannot read"):
            self.verify()

    def test_stale_source(self):
        self.source.write_bytes(b"// changed\n")
        with self.assertRaisesRegex(SystemExit, "Stale"):
            self.verify()

    def test_truncation_and_instruction_changes(self):
        original = self.path.read_bytes()
        for damaged in (original.splitlines(True)[0], original[:-2], original.replace(b"ret;", b"exit;")):
            with self.subTest(damaged=damaged), self.assertRaisesRegex(SystemExit, "incomplete"):
                self.path.write_bytes(damaged)
                self.verify()

    def test_incompatible_headers_even_with_valid_checksums(self):
        for path, arch, _ in self.targets:
            original = path.read_bytes()
            for old, new in (
                (".version 7.0", ".version 9.0"),
                (f".target {arch}", ".target sm_90"),
                (".address_size 64", ".address_size 32"),
                (".version 7.0", ""),
            ):
                with self.subTest(arch=arch, old=old, new=new):
                    body = self.fake_build(arch).replace(old, new)
                    stamped = regenerate.source_stamp() + regenerate.ptx_stamp(body) + body
                    path.write_bytes(stamped.encode())
                    with self.assertRaisesRegex(SystemExit, "Incompatible PTX"):
                        self.verify()
            path.write_bytes(original)

    def test_incompatible_compiler_output_preserves_existing_bundles(self):
        originals = {path: path.read_bytes() for path, _, _ in self.targets}
        generated = regenerate.HERE / "steelix_kernels.ptx"

        def compile_ptx(command, **kwargs):
            if "--arch" in command:
                arch = command[command.index("--arch") + 1]
                body = "// fresh compiler output\n" + self.fake_build(arch)
                if arch == self.targets[1][1]:
                    body = body.replace(".version 7.0", ".version 9.0")
                generated.write_bytes(body.encode())

        self.run_command.side_effect = compile_ptx
        with self.assertRaisesRegex(SystemExit, "Incompatible PTX"):
            self.invoke()
        for path, original in originals.items():
            self.assertEqual(path.read_bytes(), original)
