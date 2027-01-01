# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "numpy==2.4.4", "pillow==12.2.0"]
# ///
"""Plot all published studies from the recorded measurements, or verify the saved plots."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile

import cuda_plots

DOCS = cuda_plots.DOCS
ROOT = DOCS.parent
PAGES = ("performance-comparison", "hub", "other", "ultralytics")
CSV = "cuda-measurements.csv.gz"
INDEX = "benchmark-plots.json"
INPUTS = ("cuda-five.json.gz", "steelix-cuda.json.gz", "ort-cuda.json.gz", "performance-comparison.json",
          "hub-results.json", "hub-profiles.json", "other.json.gz", "ultralytics.json.gz")
PLOTTERS = ("plot_bench.py", "cuda_plots.py", "cuda_sources.py", "hub_cuda_plot.py", "performance_report.py",
            "latency_plot.py", "batch_scaling.py", "performance_gate.py", "other.py", "point_cloud_report.py",
            "study_report.py", "cuda_report.py", "ultralytics/figures.py", "ultralytics/report.py",
            "ultralytics/summary.py")


def draw(out):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "steelix"
    import other
    import performance_report as performance
    import study_report
    from tools.ultralytics import report

    assets = out / "assets"
    # Hub checks the paired build in this file. Never write into a source archive.
    shutil.copyfile(DOCS / "performance-comparison.json", out / "performance-comparison.json")
    for name in ("performance-comparison", "other"):
        print(f"Plotting {name}", flush=True)
        extra = name == "other"
        data = json.loads(gzip.decompress((DOCS / "other.json.gz").read_bytes()) if extra
                          else (DOCS / "performance-comparison.json").read_bytes())
        models, results = performance.collect(data, other=extra, pinned=True)
        performance.draw(results, models, assets, other=extra)
        page = other.document(results, models) if extra else performance.document(results)
        (out / f"{name}.md").write_text(page, encoding="utf-8", newline="\n")
    print("Plotting hub", flush=True)
    hub = json.loads((DOCS / "hub-results.json").read_bytes())
    study_report.render(hub, out)
    print("Plotting ultralytics", flush=True)
    results, labels, comparison, cases = report.study(json.loads(gzip.decompress(report.DATA.read_bytes())), hub)
    report.figures.render(results, labels, comparison, cases, assets)
    page = report.document(results, cases, hub)
    (out / "ultralytics.md").write_text(page, encoding="utf-8", newline="\n")


def digest(path):
    data = path.read_bytes()
    if path.suffix in (".json", ".md", ".svg", ".py"):
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def verify(out, figures):
    from PIL import Image
    if gzip.decompress((out / CSV).read_bytes()) != cuda_plots.csv_bytes():
        raise ValueError(f"{CSV} is stale")
    pages = []
    for page in PAGES:
        text = (out / f"{page}.md").read_text(encoding="utf-8")
        pages.append(text)
        for marker in ("Steelix CUDA", "ONNX Runtime CUDA", CSV):
            if marker not in text:
                raise ValueError(f"Missing {marker} in {page}.md")
    for path in figures:
        if not any(f"assets/{path.name}" in page for page in pages):
            raise ValueError(f"No report links to {path.name}")
        if path.suffix == ".svg":
            svg = path.read_text(encoding="utf-8").lower()
            for name, color in (("Steelix CUDA", "#b85400"), ("ONNX Runtime CUDA", "#a72d69")):
                if name.lower() not in svg or color not in svg:
                    raise ValueError(f"Missing {name} in {path.name}")
        else:
            with Image.open(path) as image:
                pixels = image.convert("RGB").tobytes()
                # Arena charts describe ONNX Runtime alone. Win counts may have zero losses.
                if not path.stem.endswith("-arena") and pixels.count(bytes.fromhex("b85400")) < 50:
                    raise ValueError(f"Missing Steelix CUDA in {path.name}")
                if not path.stem.endswith("-by-metric") and pixels.count(bytes.fromhex("a72d69")) < 50:
                    raise ValueError(f"Missing ONNX Runtime CUDA in {path.name}")


def snapshot(out):
    figures = sorted(p for p in (out / "assets").iterdir()
                     if p.name.startswith(("performance-", "ultralytics-", "hub-", "other-"))
                     and p.suffix in (".svg", ".png"))
    if len(figures) != 65:
        raise ValueError(f"Expected 65 figures, found {len(figures)}")
    verify(out, figures)
    files = [out / f"{name}.md" for name in PAGES] + figures
    return {"sources": {name: digest(DOCS / name) for name in INPUTS},
            "plotters": {name: digest(ROOT / "tools" / name) for name in PLOTTERS},
            "reports": {p.relative_to(out).as_posix(): digest(p) for p in files}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the published files without changing them")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    count = len(cuda_plots.registry())
    if args.check:
        if snapshot(DOCS) != json.loads((DOCS / INDEX).read_bytes()):
            raise ValueError("Saved reports do not match the recorded run. Run uv run tools/plot_bench.py")
    else:
        scratch = ROOT / ".steelix-local"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="plot-bench-", dir=scratch) as temporary:
            out = Path(temporary)
            draw(out)
            with (out / CSV).open("wb") as file, gzip.GzipFile("", "wb", fileobj=file, mtime=0) as stream:
                stream.write(cuda_plots.csv_bytes())
            index = snapshot(out)
            (out / INDEX).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n")
            for name in [*index["reports"], CSV, INDEX]:
                (out / name).replace(DOCS / name)
    print(f"Verified {count} Steelix CUDA and {count} ONNX Runtime CUDA cases across all four reports.")


if __name__ == "__main__":
    main()
