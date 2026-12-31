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

work = WORK / "freeze"
dist = ROOT / ".steelix-local/portable-dist"


def stage(payload):
    runners = payload / "runners"
    workers = [(runners, "ort"), (runners, "steelix")]
    if sys.platform != "darwin":
        check_cuda(payload / "cuda")
        workers.append((payload / "cuda", "ort"))
    for folder, runtime in workers:
        for mode in ("timing", "allocations"):
            path = folder / f"{runtime}-{mode}{SUFFIX}"
            if not path.is_file():
                raise FileNotFoundError(f"Missing benchmark worker {path}")
    for name in ("stock" + SUFFIX, "adapter" + SUFFIX, "bus.jpg", "zidane.jpg", "boats.jpg"):
        if not (payload / "applications" / name).is_file():
            raise FileNotFoundError(f"Missing application asset {name}")
    shutil.copyfile(ROOT / "tests/fixtures/linear.onnx", payload / "linear.onnx")
    if os.name == "nt":
        dawn = payload / "dawn"
        if digest(dawn / "webgpu_dawn.dll") == digest(runners / "webgpu_dawn.dll"):
            raise ValueError("Both Dawn DLLs are identical")
        for worker in runners.glob("ort-*.exe"):
            shutil.copyfile(worker, dawn / worker.name)
        crt = max(Path(os.environ["ProgramFiles"]).glob(
            "Microsoft Visual Studio/*/*/VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT"),
            key=lambda d: tuple(map(int, d.parents[1].name.split("."))))
        for dll in crt.glob("*.dll"):
            for folder in (dawn, runners, payload / "cuda", payload / "applications"):
                shutil.copyfile(dll, folder / dll.name)
    files = {f.relative_to(payload).as_posix(): digest(f)
             for f in payload.rglob("*") if f.is_file() and f.name != "build.json"}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = dict(revision=revision, files_sha256=files, cases=[fixture(), *catalog()],
                    public_mirror=os.environ.get("STEELIX_BENCH_PUBLIC_URL") or PUBLIC_MIRROR)
    (payload / "build.json").write_text(json.dumps(manifest), encoding="utf-8")


def archive():
    platform = {"win32": "windows-x64", "linux": "linux-x64", "darwin": "macos-arm64"}[sys.platform]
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
    subprocess.run([sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm", "--onefile",
                    "--name", "steelix-bench", "--noupx", "--specpath", work, "--workpath", work,
                    "--distpath", dist, "--paths", ROOT / "tools",
                    "--add-data", f"{native}:payload", "--add-data", f"{ROOT / 'tools/study.json'}:.",
                    "--add-data", f"{ROOT / 'tools/passages.json'}:.",
                    "--exclude-module", "onnx", "--exclude-module", "onnxruntime",
                    "--exclude-module", "matplotlib", "--exclude-module", "torch",
                    "--exclude-module", "cv2", "--exclude-module", "PIL", ROOT / "tools/portable/cli.py"],
                   cwd=ROOT, check=True)
    archive()


if __name__ == "__main__":
    if "--stage-only" in sys.argv:
        stage(native)
    else:
        build()
