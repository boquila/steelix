"""Separate, calibrated Windows heap pass, including native ONNX Runtime calls."""

import os
import platform
import subprocess
from pathlib import Path

COLLECTOR = "MSVC AddressSanitizer"
# Requests, frees, bytes requested. ASan reports a resize as a new block.
CONTROLS = {
    "empty": [0, 0, 0],
    "rust": [1, 1, 1597],
    "crt": [2, 2, 2146],
    "process": [2, 2, 2146],
    "private": [2, 2, 2146],
}


def runtime():
    """Locate a matched x64 MSVC ASan runtime and import library, if installed."""
    if os.name != "nt" or platform.machine().lower() not in ("amd64", "x86_64"):
        return None
    target = os.environ.get("CARGO_BUILD_TARGET")
    if target is None:
        rustc = subprocess.check_output(["rustc", "-vV"], text=True)
        target = next((s[6:] for s in rustc.splitlines() if s.startswith("host: ")), "")
    if target != "x86_64-pc-windows-msvc":
        return None
    root = os.environ.get("ProgramFiles(x86)")
    if not root:
        return None
    finder = Path(root) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not finder.is_file():
        return None
    pattern = r"VC\Tools\MSVC\*\bin\Hostx64\x64\clang_rt.asan_dynamic-x86_64.dll"
    candidates = subprocess.check_output(
        [finder, "-utf8", "-products", "*", "-find", pattern], encoding="utf-8-sig"
    )
    # vswhere also returns older side-by-side toolsets. Their /LIBPATH can
    # shadow the C++ standard library required by the pinned ORT build.
    for dll in sorted(map(Path, candidates.splitlines()), key=lambda p: p.parents[3].name, reverse=True):
        lib = library_dir(dll)
        if dll.is_file() and (lib / dll.with_suffix(".lib").name).is_file():
            return dll
    return None


def library_dir(dll):
    return dll.parents[3] / "lib/x64"


def counts(sample, runs):
    if sample is None:
        return {}
    if (
        not isinstance(sample, dict)
        or sample.get("collector") != COLLECTOR
        or sample.get("controls") != CONTROLS
        or any(
            type(n) is not int
            for control in sample["controls"].values()
            for n in control
        )
        or type(sample.get("runs")) is not int
        or sample["runs"] != runs
        or any(
            type(sample.get(k)) is not int or sample[k] < 0
            for k in ("requests", "frees", "bytes", "rust_requests", "rust_frees")
        )
        or sample["requests"] < sample["rust_requests"]
        or sample["frees"] < sample["rust_frees"]
        or (not sample["requests"] and sample["bytes"])
    ):
        raise ValueError("Invalid Windows heap calibration or totals")
    return {
        "asan_requests_per_call": sample["requests"] / runs,
        "asan_frees_per_call": sample["frees"] / runs,
        "asan_requested_bytes_per_call": sample["bytes"] / runs,
    }
