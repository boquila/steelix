"""Stage the pinned ONNX graphs and media before measuring either runtime."""

import argparse
import hashlib
import json
import os
import platform
import re
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The WebGPU and CUDA packages both install a binary named ort-bench.
WEBGPU_BUILD_CACHE = ROOT / "target/benchmark-webgpu"
# Cargo can remove its entire target directory at any time.
DATA = ROOT / ".steelix-local/data"
DIRECTORY = DATA / "study"
CACHE = DIRECTORY / "runs"
RUNTIMES = ("steelix", "ort")
BACKENDS = ("cpu", "wgpu")
BATCHES = (1, 2, 4, 8)
REPEATS = 5
THREADS = 8
PROTOCOL = 7
BROADCAST_ERROR = re.compile(
    r'(?:Attempting to broadcast an axis by a dimension other than 1\.|(?:left|right) operand cannot broadcast on dim )[^"\n\x1b]+'
)
PHOTOS = ("img.jpg", "embed/2.jpg", "embed/3.jpg", "embed/4.jpg")
MANIFEST = json.loads(Path(__file__).with_suffix(".json").read_bytes())
# A prepared sample is one input. Only the remaining graphs use the batch sweep.
MODELS = {name: spec for name, spec in MANIFEST["models"].items() if "sample" not in spec}
PROFILE_MODELS = {name: spec for name, spec in MANIFEST["models"].items() if "sample" in spec}
PHOTO_MODELS = {name for name, spec in MODELS.items() if spec.get("photos")}
SPECIESNET = "SpeciesNetv4.0.0a"
GEMMA = "embeddinggemma-300m"
SUITE = DATA / "suite"
GEMMA_DIR = SUITE / GEMMA
GEMMA_FILES = MANIFEST["suite"][GEMMA]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_assets(directory, names, specs=MANIFEST["assets"]):
    for name in names:
        if digest(directory / name) != specs[name]["sha256"]:
            raise ValueError(f"{name} differs from study.json")


def verify_gemma(directory):
    """Verify the graph and its external weights before opening the session."""
    verify_assets(directory, ("model.onnx", "model.onnx_data"), GEMMA_FILES)


def hardware_name(device):
    # Only the final parenthesis is the API. Adapter names may include parentheses.
    name, sep, api = device.rpartition(" (")
    return name if sep and api.endswith(")") else device


def host_identity(binaries):
    """Identify the host, Python reference and libraries used by both runners."""
    import onnxruntime as ort

    cpu = platform.processor() or platform.machine()
    drivers = []
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        # Windows display adapter setup class. Do not query or wake a GPU
        # before measuring first-result latency.
        display = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, display) as adapters:
            for i in range(winreg.QueryInfoKey(adapters)[0]):
                name = winreg.EnumKey(adapters, i)
                if name.isdecimal():
                    with winreg.OpenKey(adapters, name) as key:
                        drivers.append(
                            [
                                winreg.QueryValueEx(key, k)[0]
                                for k in ("DriverDesc", "DriverVersion")
                            ]
                        )
    return {
        "cpu": cpu,
        "platform": platform.platform(),
        "reference": ort.__version__,
        "threads": THREADS,
        "logical_cpus": os.cpu_count(),
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS"),
        "rayon_rs_num_cpus": os.environ.get("RAYON_RS_NUM_CPUS"),
        "wgpu_backend": os.environ.get("WGPU_BACKEND"),
        "affinity_disabled": "STEELIX_NO_AFFINITY" in os.environ,
        "display_drivers": sorted(drivers),
        "libraries": {
            path.name: digest(path)
            for path in (sorted(binaries.iterdir()) if binaries is not None else ())
            if path.is_file() and path.suffix in (".dll", ".so", ".dylib")
        },
    }


def vulkan_runners(release, dawn, executables):
    """Keep the Windows package untouched and use the exact same executables."""
    import shutil

    dest = release.parent / "vulkan"
    dest.mkdir(exist_ok=True)

    def stage_runner(source, target):
        if target.is_file() and (target.samefile(source) or digest(target) == digest(source)):
            return
        shutil.copy2(source, target)

    for path in executables:
        stage_runner(path, dest / path.name)
    stage_runner(dawn, dest / "webgpu_dawn.dll")
    return dest


def ort_build(stderr):
    """Ignore provider warnings while retaining the actual linked ORT version."""
    for line in stderr.splitlines():
        if line.startswith("ORT Build Info:"):
            return line.strip()
    raise ValueError("Missing ORT build information")


def stage(spec, dest, sources=()):
    """Copy a whole file or a byte range. Never install a partial or changed graph."""
    expected = spec["sha256"]
    if dest.exists():
        if digest(dest) == expected:
            return
        raise ValueError(
            f"{dest} differs from the study. Move it before preparing this case."
        )
    url = spec["source"]
    local = next(
        (p for folder in sources if (p := folder / Path(url).name).is_file()), None
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        pending = Path(tmp) / "download"
        offset = spec.get("offset", 0)
        remaining = spec.get("length")
        with (
            (
                local.open("rb") if local else urllib.request.urlopen(url, timeout=180)
            ) as src,
            pending.open("wb") as out,
        ):
            while offset:
                data = src.read(min(offset, 1 << 20))
                if not data:
                    raise ValueError(f"Truncated source for {dest}")
                offset -= len(data)
            while remaining != 0:
                data = src.read(
                    1 << 20 if remaining is None else min(remaining, 1 << 20)
                )
                if not data:
                    break
                out.write(data)
                if remaining is not None:
                    remaining -= len(data)
        if remaining or digest(pending) != expected:
            raise ValueError(f"Unexpected data for {dest}")
        pending.replace(dest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--suite",
        action="store_true",
        help="Prepare the detailed benchmarks, including YOLO weights for ONNX export",
    )
    selection.add_argument(
        "--only",
        nargs="+",
        choices=MODELS,
        help="Prepare selected graphs and the input media",
    )
    parser.add_argument(
        "--source",
        type=Path,
        action="append",
        default=[],
        help="Optional local source directory, repeatable",
    )
    parser.add_argument(
        "--no-media", action="store_true", help="Skip benchmark photos and audio"
    )
    args = parser.parse_args(argv)
    models = args.only or MODELS
    if args.suite:
        models = [name for name in MANIFEST["suite"] if name in MODELS]
    for name in models:
        print(name, flush=True)
        stage(MODELS[name], DIRECTORY / "models" / f"{name}.onnx", args.source)
    if args.suite:
        print("yolo26n-seg", flush=True)
        weights = MANIFEST["suite"]["yolo26n-seg"]["weights"]
        stage(weights, SUITE / "yolo26n-seg.pt", args.source)
        print(GEMMA, flush=True)
        for name, spec in GEMMA_FILES.items():
            stage(spec, GEMMA_DIR / name, args.source)
    if not args.no_media:
        for name, spec in MANIFEST["assets"].items():
            stage(spec, DIRECTORY / "assets" / name, args.source)


if __name__ == "__main__":
    main()
