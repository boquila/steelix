"""Freeze both runtimes into a single executable and put it at the root of one ZIP."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from assets import digest
from catalog import PUBLIC_MIRROR, ROOT, catalog, fixture
from native import OUT as native, SUFFIX, WORK, check_cuda

COMPACT = os.environ.get("STEELIX_BENCH_COMPACT") == "1"
work = WORK / "freeze"
dist = ROOT / ".steelix-local/portable-dist"


def stage(payload):
    runners = payload / "runners"
    workers = [(runners, "ort"), (runners, "steelix")]
    if COMPACT:
        if any((payload / name).exists() for name in ("applications", "cuda", "dawn")):
            raise ValueError("Use a clean staging directory for a compact build")
    elif sys.platform != "darwin":
        check_cuda(payload / "cuda")
        workers.append((payload / "cuda", "ort"))
    for folder, runtime in workers:
        for mode in ("timing", "allocations"):
            path = folder / f"{runtime}-{mode}{SUFFIX}"
            if not path.is_file():
                raise FileNotFoundError(f"Missing benchmark worker {path}")
    for name in ("stock" + SUFFIX, "adapter" + SUFFIX, "bus.jpg", "zidane.jpg", "boats.jpg"):
        if not COMPACT and not (payload / "applications" / name).is_file():
            raise FileNotFoundError(f"Missing application asset {name}")
    shutil.copyfile(ROOT / "tests/fixtures/linear.onnx", payload / "linear.onnx")
    if os.name == "nt" and not COMPACT:
        dawn = payload / "dawn"
        if digest(dawn / "webgpu_dawn.dll") == digest(runners / "webgpu_dawn.dll"):
            raise ValueError("Both Dawn DLLs are identical")
        for worker in runners.glob("ort-*.exe"):
            shutil.copyfile(worker, dawn / worker.name)
    if os.name == "nt":
        crt = max(Path(os.environ["ProgramFiles"]).glob(
            "Microsoft Visual Studio/*/*/VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT"),
            key=lambda d: tuple(map(int, d.parents[1].name.split("."))))
        for dll in crt.glob("*.dll"):
            for folder in payload.iterdir():
                if not folder.is_dir():
                    continue
                shutil.copyfile(dll, folder / dll.name)
    files = {f.relative_to(payload).as_posix(): digest(f)
             for f in payload.rglob("*") if f.is_file() and f.name != "build.json"}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = dict(revision=revision, files_sha256=files, cases=[fixture(), *catalog()],
                    public_mirror=os.environ.get("STEELIX_BENCH_PUBLIC_URL") or PUBLIC_MIRROR)
    if COMPACT:
        manifest["compact"] = True
    (payload / "build.json").write_text(json.dumps(manifest), encoding="utf-8")


def archive():
    platform = {"win32": "windows-x64", "linux": "linux-x64", "darwin": "macos-arm64"}[sys.platform]
    if COMPACT:
        platform += "-compact"
    executable = dist / ("steelix-bench.exe" if os.name == "nt" else "steelix-bench")
    entry = zipfile.ZipInfo.from_file(executable, executable.name)
    entry.create_system = 3
    entry.external_attr = 0o100755 << 16
    with zipfile.ZipFile(dist / f"steelix-bench-{platform}.zip", "w") as package:
        with executable.open("rb") as src, package.open(entry, "w") as dst:
            shutil.copyfileobj(src, dst)


def build():
    work.mkdir(parents=True, exist_ok=True)
    # Freeze in place so the CUDA libraries never need a second staging tree.
    stage(native)
    subprocess.run([sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm",
                    "--workpath", work, "--distpath", dist, ROOT / "tools/portable/steelix-bench.spec"],
                   cwd=ROOT, check=True)
    archive()


if __name__ == "__main__":
    if "--stage-only" in sys.argv:
        stage(native)
    else:
        build()
