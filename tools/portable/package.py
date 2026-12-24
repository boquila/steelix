"""Freeze the native CI artifacts and the Python supervisor into a single executable."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from assets import digest
from catalog import ROOT, catalog, fixture

payload = ROOT / "target/portable"
runners = payload / "runners"
work = ROOT / "target/freeze"


def stage():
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


if __name__ == "__main__":
    stage()
    if "--stage-only" not in sys.argv:
        work.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm", "--onefile",
                        "--name", "steelix-bench", "--noupx", "--specpath", work, "--workpath", work,
                        "--distpath", ROOT / "target/dist", "--paths", ROOT / "tools",
                        "--add-data", f"{payload}:payload", "--add-data", f"{ROOT / 'tools/study.json'}:.",
                        "--exclude-module", "onnx", "--exclude-module", "matplotlib", "--exclude-module", "torch",
                        "--exclude-module", "cv2", "--exclude-module", "PIL", ROOT / "tools/portable/cli.py"],
                       cwd=ROOT, check=True)
