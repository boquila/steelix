"""Stage the pinned ONNX graphs and media before measuring either runtime."""

import argparse
import hashlib
import json
import os
import platform
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "target/study"
CACHE = DIRECTORY / "runs"
RUNTIMES = ("steelix", "ort")
BACKENDS = ("cpu", "wgpu")
BATCHES = (1, 2)
REPEATS = 5
THREADS = 8
PROTOCOL = 7
PHOTOS = ("img.jpg", "embed/2.jpg", "embed/3.jpg", "embed/4.jpg")
MANIFEST = json.loads(Path(__file__).with_suffix(".json").read_bytes())
MODELS = MANIFEST["models"]
PHOTO_MODELS = {name for name, spec in MODELS.items() if spec.get("photos")}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_assets(directory, names):
    for name in names:
        if digest(directory / name) != MANIFEST["assets"][name]["sha256"]:
            raise ValueError(f"{name} differs from study.json")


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
        "wgpu_backend": os.environ.get("WGPU_BACKEND"),
        "affinity_disabled": "STEELIX_NO_AFFINITY" in os.environ,
        "display_drivers": sorted(drivers),
        "libraries": {
            path.name: digest(path)
            for path in sorted(binaries.iterdir())
            if path.is_file() and path.suffix in (".dll", ".so", ".dylib")
        },
    }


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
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
    args = parser.parse_args()
    for name in args.only or MODELS:
        print(name, flush=True)
        stage(MODELS[name], DIRECTORY / "models" / f"{name}.onnx", args.source)
    if not args.no_media:
        for name, spec in MANIFEST["assets"].items():
            stage(spec, DIRECTORY / "assets" / name, args.source)
