"""Stage the pinned native components for the single-file distribution."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

TOOLS = Path(__file__).resolve().parents[1]
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
OUT = ROOT / "target/portable"
SUFFIX = ".exe" if os.name == "nt" else ""


def runners(dest):
    from benchmark_performance import build, CACHE

    for (runtime, mode), path in build().items():
        if runtime != "msvc":
            shutil.copy2(path, dest / f"{runtime}-{mode}{SUFFIX}")
    for path in (CACHE / "release").iterdir():
        if path.name.endswith((".dll", ".dylib")) or ".so" in path.name:
            shutil.copy2(path, dest / path.name)
    if sys.platform == "darwin":
        if not (dest / "libwebgpu_dawn.dylib").is_file():
            raise RuntimeError("Missing Dawn Metal library")
        subprocess.run(["otool", "-L", dest / "ort-timing"], check=True)
    elif os.name == "posix":
        subprocess.run(["ldd", dest / "ort-timing"], check=True)


def applications(dest):
    sys.path.insert(0, str(TOOLS / "ultralytics"))
    import verify_app

    work = ROOT / "target/app"
    work.mkdir(parents=True, exist_ok=True)
    verify_app.build(work)
    for name in ("stock", "adapter"):
        shutil.copy2(work / "build-cpu/release" / (name + SUFFIX), dest)
    for lib in (work / "build-cpu/release").iterdir():
        if lib.name.endswith((".dll", ".dylib")) or ".so" in lib.name:
            shutil.copy2(lib, dest / lib.name)
    for name in ("bus", "zidane", "boats"):
        shutil.copy2(work / "stock/assets" / (name + ".jpg"), dest)


def dawn(dest):
    subprocess.run([sys.executable, TOOLS / "ultralytics/dawn.py"], check=True)
    shutil.copy2(ROOT / "target/ultralytics/dawn/build/webgpu_dawn.dll", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parts = {f.__name__: f for f in (runners, applications, dawn)}
    parser.add_argument("part", choices=parts)
    part = parser.parse_args().part
    folder = OUT / part
    folder.mkdir(parents=True, exist_ok=True)
    parts[part](folder)
    for file in sorted(folder.iterdir()):
        print(file.name, file.stat().st_size)
