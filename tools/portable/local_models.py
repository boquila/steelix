"""Plan and stage standalone ONNX graphs sharing one batched FP32 input."""

import json
import math
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import psutil
from assets import digest


def input_bytes(shape):
    size = 4 * math.prod(shape)
    # The native workers hold both the source bytes and decoded floats while loading.
    available = psutil.virtual_memory().available
    if 2 * size > available:
        raise ValueError(
            f"--shape needs at least {2 * size} bytes to load the input, "
            f"only {available} bytes of RAM available"
        )
    return size


def generated(shape):
    """Keep planning read-only and bound memory even for large image batches."""
    rng = np.random.default_rng(42)
    remaining = math.prod(shape)
    while remaining:
        count = min(remaining, 1 << 20)
        yield rng.random(count, dtype=np.float32).astype("<f4", copy=False)
        remaining -= count


def cases(args):
    shape = args.shape
    if not shape or any(type(d) is not int or d < 1 for d in shape):
        raise ValueError("--onnx needs a positive --shape starting with the batch size")
    size = input_bytes(shape)
    graphs = {}
    for path in map(Path, args.onnx):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"--onnx needs a nonempty standalone ONNX file: {path}")
        key = digest(path)
        if key in graphs:
            raise ValueError(f"Duplicate ONNX graph: {graphs[key]} and {path}")
        graphs[key] = path

    if args.input is not None:
        source = Path(args.input)
        if not source.is_file() or source.stat().st_size != size:
            raise ValueError(
                f"--input must contain {size} bytes of raw little-endian FP32 data for {shape}"
            )
        feed = digest(source)
    else:
        h = sha256()
        for chunk in generated(shape):
            h.update(chunk)
        feed = h.hexdigest()

    # Keep paths out of reports and cache keys, even for two exports named model.onnx.
    args.local_graphs = graphs
    counts = Counter(path.stem for path in graphs.values())
    return [
        {
            "study": "local",
            "model": path.stem if counts[path.stem] == 1 else f"{path.stem}-{key[:8]}",
            "batch": shape[0],
            "shape": shape,
            "graph": key,
            "feed": feed,
        }
        for key, path in graphs.items()
    ]


def snapshot(source, dest, size, label):
    """Isolate all workers from in-place edits, even if the source keeps growing."""
    with source.open("rb") as src, dest.open("xb") as out:
        remaining = size
        while remaining:
            chunk = src.read(min(remaining, 1 << 20))
            if not chunk:
                raise ValueError(f"{label} changed after planning")
            out.write(chunk)
            remaining -= len(chunk)
        if src.read(1):
            raise ValueError(f"{label} changed after planning")


def stage(case, args, work):
    size = input_bytes(case["shape"])
    source = args.local_graphs[case["graph"]]
    graph_size = source.stat().st_size
    shape_json = json.dumps(case["shape"])
    work.mkdir(parents=True)
    required = graph_size + size + len(shape_json)
    free = shutil.disk_usage(work).free
    if required > free:
        raise ValueError(
            f"Local graph and input need {required} bytes of scratch space, "
            f"only {free} bytes available"
        )
    graph = work / "model.onnx"
    snapshot(source, graph, graph_size, "Local ONNX graph")
    if digest(graph) != case["graph"]:
        raise ValueError(f"Local ONNX graph changed after planning: {case['model']}")
    data = work / "input.bin"
    if args.input is not None:
        snapshot(Path(args.input), data, size, "Local FP32 input")
    else:
        with data.open("wb") as stream:
            for chunk in generated(case["shape"]):
                stream.write(chunk)
    if digest(data) != case["feed"]:
        raise ValueError("Local FP32 input changed after planning")
    (work / "input-shape.json").write_text(shape_json, encoding="ascii")
