"""Refresh the exploratory timing chart from recorded trials."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from plots import speed_chart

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
    "PP-OCRv6_medium_rec": "PP-OCRv6 medium",
    "te_PP-OCRv5_mobile_rec": "PP-OCRv5 Telugu",
    "PP-LCNet_x0_25_textline_ori": "PP-LCNet orientation",
}
BATCHES = (1, 4, 8)
DEVICES = ("cpu", "vulkan")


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
    common, builds, times, ratios = {}, {}, {}, {}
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
        times[key] = median(r["latency_ns"])
    for model, label in NAMES.items():
        for dev in DEVICES:
            for b in BATCHES:
                ratios[label, dev, b] = times[model, b, "ort", dev] / times[model, b, "steelix", dev]
    cpu = data["host"]["cpu"].removesuffix(" 16-Core Processor").removeprefix("AMD ")
    gpu = builds["gpu"].removeprefix("NVIDIA ")
    speed_chart(
        list(NAMES.values()), ratios, DOCS / "assets/ultralytics-preview.png",
        title="Ultralytics   /   Steelix vs ONNX Runtime",
        subtitle="Warm ONNX inference only   ·   Higher is better   ·   1× means equal time   ·   B1, B4 and B8 process 1, 4 and 8 inputs together",
        note=f"Preview   ·   One trial, median of 5 calls   ·   {cpu}   ·   {gpu}   ·   WebGPU can run some operations on CPU.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    folder = parser.parse_args().collect
    data = collect(folder) if folder else json.loads(DATA.read_bytes())
    chart(data)
    if folder:
        DATA.write_text(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")
