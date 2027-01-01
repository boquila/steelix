"""Pin every v8.4.0 ONNX asset and make comparable static FP32 batch exports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = REPO / ".steelix-local/data/ultralytics"
REVISION = "8dae36952d506a974f9b4def561de247bb23df83"
URL = "https://github.com/ultralytics/inference.git"
WEIGHTS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
FILES = {name: sha for sha, name in (s.split() for s in (HERE / "models.sha256").read_text().splitlines())}
MODELS = sorted({Path(name).stem for name in FILES})
IMAGES = [name for name in MODELS if name + ".pt" in FILES]
BATCHES = (1, 4, 8)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def text_digest(path):
    # Preserve the same proof across checkouts with LF or CRLF line endings.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def runtime_digest():
    """Identify the Steelix sources used by both application and timing builds."""
    files = [REPO / "Cargo.toml", *sorted((REPO / "src").rglob("*.rs"), key=Path.as_posix)]
    sources = hashlib.sha256()
    for path in files:
        sources.update(path.relative_to(REPO).as_posix().encode())
        sources.update(bytes.fromhex(text_digest(path)))
    return sources.hexdigest()


def sources(root):
    path = root / "stock"
    git = ["git", "-C", str(path)]
    if not path.exists():
        sp.run(["git", "init", "-q", path], check=True)
        sp.run([*git, "fetch", "--depth=1", URL, REVISION], check=True)
        sp.run([*git, "checkout", "--detach", REVISION], check=True)
    if sp.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError(f"Expected {REVISION} in {path}")
    sp.run([*git, "diff", "--quiet", "HEAD"], check=True)
    return path


def fetch(root, names):
    models = root / "models"
    models.mkdir(exist_ok=True)

    def download(name):
        dest = models / name
        if dest.exists() and digest(dest) == FILES[name]:
            return
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(WEIGHTS + name, timeout=120) as response, tmp.open("wb") as file:
            shutil.copyfileobj(response, file)
        if digest(tmp) != FILES[name]:
            raise ValueError(f"Wrong SHA-256 for {name}")
        tmp.replace(dest)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, [p for p in FILES if Path(p).stem in names]))


def shape(value):
    return [d.dim_value for d in value.type.tensor_type.shape.dim]


def export(root, name, batches):
    import onnx
    from ultralytics import RTDETR, YOLO, __version__

    pt = root / "models" / (name + ".pt")
    if digest(pt) != FILES[pt.name]:
        raise ValueError(f"Unverified weights {pt.name}")
    # Reproduce the released input resolution and output head. RT-DETR is
    # distributed as weights only, with the standard 640 px detection head.
    original = pt.with_suffix(".onnx")
    if original.name in FILES:
        if digest(original) != FILES[original.name]:
            raise ValueError(f"Unverified graph {original.name}")
        g = onnx.load(original, load_external_data=False)
        meta = {p.key: p.value for p in g.metadata_props}
        h, w = shape(g.graph.input[0])[2:]
        if not h or not w:
            h, w = json.loads(meta["imgsz"])
        expected = [shape(x)[1:] for x in g.graph.output]
        del g
    else:
        meta, h, w, expected = {"task": "detect"}, 640, 640, [[300, 6]]
    for b in batches:
        dst = root / "fixed" / str(b) / pt.name
        dst.parent.mkdir(exist_ok=True, parents=True)
        graph, stamp = dst.with_suffix(".onnx"), dst.with_suffix(".json")
        spec = dict(name=name, task=meta["task"], exporter=__version__, pt=FILES[pt.name], shape=[b, 3, h, w])
        if stamp.exists() and graph.exists():
            old = json.loads(stamp.read_bytes())
            if old.items() >= spec.items() and digest(graph) == old["sha256"]:
                continue
        dst.unlink(missing_ok=True)
        shutil.copyfile(pt, dst)
        model = (RTDETR if name.startswith("rtdetr-") else YOLO)(str(dst))
        options = {"nms": False} if meta.get("end2end") == "True" else {}
        model.export(format="onnx", imgsz=[h, w], batch=b, dynamic=False, simplify=True,
                     device="cpu", opset=20, **options)
        g = onnx.load(graph, load_external_data=False)
        outputs = [shape(x) for x in g.graph.output]
        if len(g.graph.input) != 1 or shape(g.graph.input[0]) != spec["shape"]:
            raise ValueError(f"Unexpected inputs in {graph}")
        for ref, actual in zip(expected, outputs, strict=True):
            if actual[0] != b or any(d and d != v for d, v in zip(ref, actual[1:], strict=True)):
                raise ValueError(f"Output shape changed in {graph}")
        stamp.write_text(json.dumps(dict(**spec, outputs=outputs, sha256=digest(graph))))
        del g, model
        dst.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=CACHE)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--batches", nargs="+", type=int, choices=BATCHES, default=BATCHES)
    args = parser.parse_args()
    root = args.dir.resolve()
    root.mkdir(exist_ok=True, parents=True)
    sources(root)
    fetch(root, args.models)
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(root / "config"))
    import torch

    torch.set_num_threads(8)
    for name in args.models:
        if name in IMAGES:
            export(root, name, args.batches)


if __name__ == "__main__":
    main()
