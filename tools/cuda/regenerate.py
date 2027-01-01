"""Rebuild the CUDA kernels bundled with Steelix."""

import argparse
import hashlib
import os
import re
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BUNDLES = HERE.parents[1] / "src/cuda"
CARGO = ["cargo", "+1.99.1"]
TARGETS = (
    (BUNDLES / "kernels.ptx", "sm_75", ()),
    (BUNDLES / "tensor.ptx", "sm_80", ("--features", "tensor")),
    (BUNDLES / "dynamic.ptx", "sm_75", ("--features", "dynamic")),
)


def check_opcodes():
    """Catch drift between the host instruction table and the CUDA constants."""
    host = (BUNDLES.parent / "dynamic/encoding.rs").read_text(encoding="utf-8")
    table = host.split("const OPS:", 1)[1].split(";", 1)[0]
    names = re.findall(r'"(\w+)"', table)
    device = (HERE / "src/dynamic.rs").read_text(encoding="utf-8")
    module = device.split("mod op {", 1)[1].split("}", 1)[0]
    codes = re.findall(r"const (\w+): u32 = (\d+);", module)
    if not names or codes != [(op.upper(), str(i)) for i, op in enumerate(names)]:
        raise SystemExit("CUDA dynamic opcodes differ from src/dynamic/encoding.rs")


def source_stamp():
    """Track changes to the complete device crate, independent of checkout line endings."""
    digest = hashlib.sha256()
    files = [HERE / "Cargo.toml", HERE / "Cargo.lock", *sorted((HERE / "src").rglob("*.rs"))]
    for path in files:
        digest.update(path.relative_to(HERE).as_posix().encode() + b"\0")
        digest.update(path.read_text(encoding="utf-8").encode() + b"\0")
    return "// Steelix device crate SHA-256 " + digest.hexdigest() + "\n"


def ptx_stamp(text):
    """Hash the instructions after Python normalizes line endings on read."""
    return "// Steelix PTX SHA-256 " + hashlib.sha256(text.encode("utf-8")).hexdigest() + "\n"


def check_kernels(text, arch, path):
    # Review compiler changes that could raise the minimum driver version
    # or change the 64-bit pointer arguments used by the host.
    expected = [".version 7.0", f".target {arch}", ".address_size 64"]
    header = [
        line.strip() for line in text.splitlines()
        if line.lstrip().startswith((".version", ".target", ".address_size"))
    ]
    if header != expected:
        raise SystemExit(f"Incompatible PTX in {path}. Expected {', '.join(expected)}.")
    if ".visible .entry " not in text:
        raise SystemExit(f"No CUDA kernels in {path}.")


def verify_bundle(path, stamp, arch):
    try:
        with path.open(encoding="utf-8") as ptx:
            source, expected, body = ptx.readline(), ptx.readline(), ptx.read()
    except (OSError, UnicodeError) as error:
        raise SystemExit(f"Cannot read {path}. Run python tools/cuda/regenerate.py.") from error
    if source != stamp or expected != ptx_stamp(body):
        raise SystemExit(f"Stale or incomplete {path}. Run python tools/cuda/regenerate.py.")
    check_kernels(body, arch, path)


def build(arch, *flags):
    # In passthrough mode Cargo may reuse a compiled library even if the
    # separate PTX file has been removed. Force the device crate to rebuild.
    source = HERE / "src/lib.rs"
    os.utime(source)
    subprocess.run(
        [*CARGO, "oxide", "build", "--arch", arch, "--", "--release", "--locked", *flags],
        cwd=HERE, check=True,
    )
    generated = HERE / "steelix_kernels.ptx"
    text = generated.read_text(encoding="utf-8")
    if generated.stat().st_mtime_ns < source.stat().st_mtime_ns:
        raise SystemExit(f"Expected freshly generated {arch} kernels in {generated}")
    check_kernels(text, arch, generated)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="rebuild and fail if the bundled PTX differs")
    mode.add_argument("--verify-sources", action="store_true", help="verify sources and PTX without compiling")
    args = parser.parse_args()
    check_opcodes()
    stamp = source_stamp()
    if args.verify_sources:
        for path, arch, _ in TARGETS:
            verify_bundle(path, stamp, arch)
        return
    # Check the lockfile before cargo-oxide's initial metadata query.
    subprocess.run(
        [*CARGO, "metadata", "--format-version", "1", "--locked"],
        cwd=HERE, check=True, stdout=subprocess.DEVNULL,
    )
    # All builds write the same intermediate. Read each immediately and
    # finish all builds before changing the bundled files.
    outputs = {}
    for path, arch, flags in TARGETS:
        body = build(arch, *flags)
        outputs[path] = stamp + ptx_stamp(body) + body
    for path, text in outputs.items():
        if path.exists() and path.read_text(encoding="utf-8") == text:
            print(f"{path} is up to date")
        elif args.check:
            raise SystemExit(f"{path} differs. Run python tools/cuda/regenerate.py and review the diff.")
        else:
            path.write_bytes(text.encode("utf-8"))
            print(f"Updated {path}")


if __name__ == "__main__":
    main()
