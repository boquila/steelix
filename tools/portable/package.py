"""Freeze both runtimes into a single executable and put it at the root of one ZIP."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from assets import digest
from catalog import ROOT, catalog, fixture

native = ROOT / "target/portable"
work = ROOT / "target/freeze"
dist = ROOT / "target/dist"


def stage(payload):
    runners = payload / "runners"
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
            for folder in (dawn, runners, payload / "applications"):
                shutil.copyfile(dll, folder / dll.name)
    files = {f.relative_to(payload).as_posix(): digest(f)
             for f in payload.rglob("*") if f.is_file() and f.name != "build.json"}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = dict(revision=revision, files_sha256=files, cases=[fixture(), *catalog()],
                    public_mirror=os.environ.get("STEELIX_BENCH_PUBLIC_URL", ""))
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
    # Keep the native build caches independent of one another and of packaging.
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        payload = Path(tmp) / "payload"
        shutil.copytree(native, payload)
        stage(payload)
        subprocess.run([sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm", "--onefile",
                        "--name", "steelix-bench", "--noupx", "--specpath", work, "--workpath", work,
                        "--distpath", dist, "--paths", ROOT / "tools",
                        "--add-data", f"{payload}:payload", "--add-data", f"{ROOT / 'tools/study.json'}:.",
                        "--exclude-module", "onnx", "--exclude-module", "matplotlib", "--exclude-module", "torch",
                        "--exclude-module", "cv2", "--exclude-module", "PIL", ROOT / "tools/portable/cli.py"],
                       cwd=ROOT, check=True)
    archive()


if __name__ == "__main__":
    if "--stage-only" in sys.argv:
        stage(native)
    else:
        build()
