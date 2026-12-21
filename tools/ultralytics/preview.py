"""Refresh the exploratory timing chart from recorded trials."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from statistics import median

from latency_plot import paired
from performance_report import backend_name

DOCS = Path(__file__).resolve().parents[2] / "docs"
DATA = DOCS / "ultralytics-preview.json"
NAMES = {
    "yolo26n": "YOLO26n",
    "yolo26n-seg": "YOLO26n-seg",
    "yolo26n-obb": "YOLO26n-obb",
    "yolo26n-text": "YOLO26n-text",
    "yolo26n-pose": "YOLO26n-pose",
    "yolo26n-cls": "YOLO26n-cls",
    "yolo26n-sem": "YOLO26n-sem",
    "yolo26n-depth": "YOLO26n-depth",
    "rtdetr-l": "RT-DETR L",
    "yolo11n": "YOLO11n",
    "yolov8n": "YOLOv8n",
    "yolo26n-reid": "YOLO26n-reid",
    "PP-OCRv6_medium_rec": "PP-OCRv6 Medium recognizer",
    "te_PP-OCRv5_mobile_rec": "PP-OCRv5 Telugu recognizer",
    "PP-LCNet_x0_25_textline_ori": "PP-LCNet Text orientation",
}
BATCHES = (1, 4, 8)
DEVICES = ("cpu", "vulkan")
LABELS = {
    "detect": "Detection", "segment": "Instance masks", "pose": "Pose",
    "semantic": "Semantic masks", "classify": "Classification", "depth": "Depth",
    "obb": "Rotated boxes", "reid": "Re-identification",
}


def collect(root):
    rows = []
    for name in NAMES:
        for batch in BATCHES:
            for dev in DEVICES:
                for rt in ("ort", "steelix"):
                    file = root / name / str(batch) / f"{rt}-{dev}-timing-1.json"
                    rows.append(json.loads(file.read_bytes()))
    return dict(host=json.loads((root / "host.json").read_bytes()), rows=rows)


def chart(data):
    common, builds, times, models = {}, {}, {}, {}
    host = data["host"]
    valid = {hashlib.sha256((json.dumps(host)+eol).encode()).hexdigest() for eol in ("\r\n", "\n")}
    if host["wgpu_backend"] != "vulkan" or host["threads"] != 8 or not host["vulkan"]:
        raise ValueError("Unexpected benchmark setup")
    for row in data["rows"]:
        c, r = row["case"], row["result"]
        rt, dev = c["backend"].split("-")
        name, b = c["model"], c["batch"]
        key = name, b, rt, dev
        proof = c["graph"], c["input"], c["shape"]
        if dev == "vulkan":
            gpu = r["device"].removesuffix(" (Vulkan HAL)")
            if (gpu != builds.setdefault("gpu", gpu)
                    or (rt == "steelix" and "Vulkan HAL" not in r["device"])):
                raise ValueError("Vulkan adapter mismatch")
        if rt == "ort" and r["ort_build"] != builds.setdefault("version", r["ort_build"]):
            raise ValueError("ONNX Runtime build mismatch")
        if (key in times or c["mode"] != "timing" or c["trial"] != 1
                or c["warmup"] != 2 or c["runs"] != len(r["latency_ns"]) or c["runs"] != 5
                or c["host"] not in valid or min(r["latency_ns"]) <= 0
                or b != r["execution_batch"] or c["threads"] != 8
                or common.setdefault((name, b), proof) != proof
                or builds.setdefault(rt, c["binary"]) != c["binary"]
                or builds.setdefault("host", c["host"]) != c["host"]):
            raise ValueError(f"Inconsistent pilot data for {key}")
        label = NAMES[name]
        models[name] = (
            label.split()[0] if name.startswith(("PP-", "te_PP")) else label,
            LABELS.get(c["task"], label.partition(" ")[-1]),
        )
        backend = backend_name(rt, "cpu" if dev == "cpu" else "wgpu", r["device"])
        times[key] = dict(samples_per_second=b * 5e9 / r["elapsed_ns"],
                          median_ms=median(r["latency_ns"]) / 1e6,
                          backend=backend + (" + CPU" if r["cpu_fallback_allowed"] else ""))
    host = dict(host, ort_webgpu="Vulkan", steelix_gpu=builds["gpu"])
    results = []
    for name in NAMES:
        groups = [(device, b, {rt: times[name, b, rt, dev] for rt in ("ort", "steelix")})
                  for dev, device in (("cpu", "CPU"), ("vulkan", "GPU")) for b in BATCHES]
        results.append((dict(model=name, host=host), groups))
    paired(results, models, DOCS / "assets/ultralytics-overview.png",
           throughput=True, study="Ultralytics preview")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    folder = parser.parse_args().collect
    data = collect(folder) if folder else json.loads(DATA.read_bytes())
    chart(data)
    if folder:
        DATA.write_text(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")
