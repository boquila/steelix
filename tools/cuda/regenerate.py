"""Rebuild the CUDA kernels bundled with Steelix."""

import argparse
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BUNDLES = HERE.parents[1] / "src/cuda"
CARGO = ["cargo", "+1.99.1"]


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
    if (
        generated.stat().st_mtime_ns < source.stat().st_mtime_ns
        or f".target {arch}" not in text.splitlines()
        or ".visible .entry " not in text
    ):
        raise SystemExit(f"Expected freshly generated {arch} kernels in {generated}")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the bundled PTX differs")
    args = parser.parse_args()
    # Check the lockfile before cargo-oxide's initial metadata query.
    subprocess.run(
        [*CARGO, "metadata", "--format-version", "1", "--locked"],
        cwd=HERE, check=True, stdout=subprocess.DEVNULL,
    )
    # Both builds write the same intermediate. Read each immediately and
    # finish both builds before changing either bundled file.
    outputs = {
        BUNDLES / "kernels.ptx": build("sm_75"),
        BUNDLES / "tensor.ptx": build("sm_80", "--features", "tensor"),
    }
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
