"""Shared file formats for the benchmark runners and reports."""

import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def runner_env():
    env = os.environ.copy()
    for key in ("SAVE_OUTPUTS", "ORT_SEQUENTIAL", "ORT_WEBGPU_API", "ORT_PROFILE_PATH",
                "ORT_CPU_NO_OPT", "ORT_WEBGPU_DEFAULTS"):
        env.pop(key, None)
    return env


def valid_timing(record, runs=None):
    samples = record.get("latency_ns")
    elapsed = record.get("elapsed_ns")
    load = record.get("load_ns")
    first = record.get("load_first_ns")
    return (
        isinstance(samples, list)
        and len(samples) > 0
        and (runs is None or len(samples) == runs)
        and all(type(t) is int and t > 0 for t in samples)
        and type(elapsed) is int
        and elapsed >= sum(samples)
        and type(load) is int
        and type(first) is int
        and 0 < load <= first
    )


def read_outputs(folder):
    """Read one FP32 output at a time in the order written by the runner."""
    import numpy as np

    meta = json.loads((folder / "outputs.json").read_bytes())
    if not meta:
        raise ValueError("Missing outputs")
    seen = set()
    for i, (name, shape) in enumerate(meta):
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError(f"Invalid or repeated output name {name}")
        seen.add(name)
        path = folder / f"out{i}.bin"
        if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError(f"Invalid shape for {name}: {shape}")
        values = np.fromfile(path, "<f4").reshape(shape)
        if path.stat().st_size != values.nbytes or not np.isfinite(values).all():
            raise ValueError(f"Invalid FP32 output {name}")
        yield name, values


def checked_outputs(folder, references):
    """Match each (name, tensor, ...) reference to a runner output in order."""
    for ref, (name, actual) in zip(references, read_outputs(folder), strict=True):
        key, expected = ref[:2]
        if name != key or actual.shape != expected.shape:
            raise ValueError(f"{name} {actual.shape} != {key} {expected.shape}")
        yield ref, actual


def write_csv(out, rows):
    columns = dict.fromkeys(k for row in rows for k in row)
    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def save_csv(path, rows):
    """Keep the previous summary if writing its replacement fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False)
    try:
        with tmp:
            write_csv(tmp, rows)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return path
