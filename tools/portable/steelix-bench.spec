"""Freeze the launcher and keep the native worker directories isolated."""
from pathlib import Path
import sys

tools = Path(SPECPATH).parent
payload = tools.parent / ".steelix-local/portable"
data = [(str(tools / name), ".") for name in ("study.json", "passages.json")]
if sys.platform == "darwin":
    # PyInstaller must rewrite load paths and sign the macOS workers.
    data.append((str(payload), "payload"))

analysis = Analysis(
    [str(tools / "portable/cli.py")],
    pathex=[str(tools)],
    datas=data,
    excludes=["onnx", "onnxruntime", "matplotlib", "torch", "cv2", "PIL"],
)
if sys.platform != "darwin":
    # Each worker loads its own verified libraries. Scanning them as Python
    # dependencies also places duplicate cuBLAS and cuDNN files at the root.
    analysis.datas += Tree(str(payload), prefix="payload")

exe = EXE(
    PYZ(analysis.pure),
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    [],
    name="steelix-bench",
    console=True,
    upx=False,
)
