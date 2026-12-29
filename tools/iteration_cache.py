"""Store small benchmark records by input, execution settings and runner digest."""
from datetime import UTC, datetime
import gzip
from hashlib import sha256
import json
from math import isfinite
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile
import zlib

from benchmark_io import valid_timing
from benchmark_load import validate_activity
from cuda_report import PRECISION, validate_counters
from performance_gate import valid_outputs, validate_inputs, validate_protocol
from study import hardware_name
import benchmark_performance as suite
import study

ROOT = study.DATA / "iterations"
PUBLISHED = study.ROOT / "docs/performance-comparison.json"
ENVIRONMENT = {
    "cpu": (),
    "cuda": ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE"),
    "wgpu": ("WGPU_ADAPTER_NAME", "DRI_PRIME", "VK_DRIVER_FILES", "VK_ADD_DRIVER_FILES", "VK_ICD_FILENAMES",
             "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE", "MESA_VK_DEVICE_SELECT",
             "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE", "__NV_PRIME_RENDER_OFFLOAD", "__VK_LAYER_NV_optimus"),
}


def key(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def read(path):
    if not path.exists():
        return None
    try:
        data = json.loads(gzip.decompress(path.read_bytes()))
        if data.pop("checksum") != key(data):
            raise ValueError("Checksum mismatch")
        return data
    except (AttributeError, EOFError, gzip.BadGzipFile, KeyError, TypeError, ValueError, zlib.error) as error:
        raise ValueError(f"Damaged iteration result {path}") from error


def write(path, data):
    raw = json.dumps(dict(data, checksum=key(data)), separators=(",", ":"), allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(gzip.compress(raw.encode(), mtime=0))
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _validate_rows(config, rows, *, partial=False):
    """A checkpoint follows the same protocol as a final result, starting at trial one."""
    try:
        mode, backend = config["mode"], config["backend"]
        if partial and mode != "timing":
            raise ValueError("Only timing trials can be checkpointed")
        if not re.fullmatch("[0-9a-f]{64}", config["binary"]):
            raise ValueError("Invalid iteration runner digest")
        if (not isinstance(rows, list) or not rows or len(rows) > config["repeats"]
                or (not partial and len(rows) != config["repeats"])):
            raise ValueError("Unexpected iteration trial count")
        device = rows[0]["device"]
        execution = rows[0]["execution_batch"]
        gpu = config.get("host", {}).get("steelix_gpu")
        if (not isinstance(device, str) or not device or (backend == "cpu" and device != "CPU")
                or (backend == "cuda" and gpu and device != f"{gpu} (CUDA)")):
            raise ValueError("Unexpected iteration device")
        if (type(execution) is not int or execution < 1
                or (config.get("study") in ("suite", "ultralytics") and execution != config["batch"])):
            raise ValueError("Unexpected iteration execution batch")
        for i, row in enumerate(rows, 1):
            validate_activity(row["activity"], gpu=backend != "cpu")
            validate_counters(row)
            if (not valid_timing(row, config["runs"])
                    or row["mode"] != mode or type(row["trial"]) is not int or row["trial"] != i
                    or row["model"] != config["model"] or row["batch"] != config["batch"]
                    or row["backend"] != backend or row["runtime"] != "steelix"
                    or row.get("binary_sha256", config["binary"]) != config["binary"]
                    or row["device"] != device or row["execution_batch"] != execution
                    or (row["memory"] is not None and mode != "memory")
                    or (row["allocation_counters"] is not None) != (mode == "allocations")):
                raise ValueError(f"Incomplete or conflicting iteration trial {i}")
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Malformed iteration result") from error


def _partial(folder, config):
    return folder / (key(config) + ".partial.json.gz")


def progress(folder, config):
    """Read accepted timings. Even a full prefix still needs final validation and publication."""
    if config["mode"] != "timing":
        return []
    data = read(_partial(folder, config))
    if data is None:
        return []
    if data.get("config") != config:
        raise ValueError(f"Unexpected iteration checkpoint for {folder}")
    rows = data.get("trials")
    _validate_rows(config, rows, partial=True)
    return rows


def _extends(folder, config, rows):
    previous = progress(folder, config)
    if previous != rows[:len(previous)]:
        raise ValueError("Accepted iteration trials changed")
    return len(rows) > len(previous)


def checkpoint(folder, config, rows):
    """Append accepted trials atomically. Repeating an identical write is safe."""
    _validate_rows(config, rows, partial=True)
    if final := cached(folder, config):
        if rows != final["trials"][:len(rows)]:
            raise ValueError("Timing trials already finalized")
        return
    if _extends(folder, config, rows):
        write(_partial(folder, config), dict(config=config, trials=rows))


def store(folder, config, revision, passed, outputs, rows):
    """Only keep numbers. Staging files can be discarded after each model."""
    _validate_rows(config, rows)
    _extends(folder, config, rows)
    if not outputs or type(passed) is not bool:
        raise ValueError("Missing iteration output check")
    result = dict(config=config, created_utc=datetime.now(UTC).isoformat(), revision=revision,
                  passed=passed, outputs=outputs, trials=rows)
    write(folder / (key(config) + ".json.gz"), result)
    _partial(folder, config).unlink(missing_ok=True)
    return result


def cached(folder, config):
    result = read(folder / (key(config) + ".json.gz"))
    if result is None:
        return None
    if result.get("config") != config or not result.get("outputs") or type(result.get("passed")) is not bool:
        raise ValueError(f"Unexpected iteration result for {folder}")
    _validate_rows(config, result.get("trials"))
    return result


def lookup(models, name, backend, batch, host, case, binary_sha256, mode):
    """Return one verified pass from the release study, or a cache miss."""
    try:
        model, = [m for m in models if m["model"] == name]
        series = model["cuda"] if backend == "cuda" else model
        build = "steelix-allocations" if mode == "allocations" else "steelix-timing"
        saved = model["host"]
        keys = ("cpu", "platform", "reference", "threads", "logical_cpus", "rayon_num_threads",
                "rayon_rs_num_cpus", "affinity_disabled", "display_drivers")
        if (series["binaries"][build] != binary_sha256 or not re.fullmatch("[0-9a-f]{64}", binary_sha256)
                or not re.fullmatch("[0-9a-f]{40}", model["revision"]) or model["inputs"][str(batch)] != case
                or any(host[k] != saved[k] for k in keys)):
            return None
        validate_protocol(model)
        validate_inputs(name, {str(batch): case}, batches=(batch,))
        gpu = hardware_name(saved["steelix_gpu"])
        device = {"cpu": "CPU", "cuda": f"{gpu} (CUDA)", "wgpu": saved["steelix_gpu"]}[backend]
        if backend != "cpu" and (gpu != saved["ort_gpu"] or [d[0] for d in host["display_drivers"]] != [gpu]
                                 or gpu != host.get("ort_gpu", gpu)
                                 or hardware_name(host.get("steelix_gpu", saved["steelix_gpu"])) != gpu):
            return None
        if any(k in os.environ or k in host.get("environment", {}) for k in ENVIRONMENT[backend]):
            return None
        if backend == "cuda" and series["precision"] != PRECISION:
            return None
        if backend == "wgpu" and host["wgpu_backend"] != saved["wgpu_backend"]:
            return None

        def matches(row):
            return (row["runtime"], row["backend"], row["batch"]) == ("steelix", backend, batch)

        check, = [c for c in series["checks"] if matches(c)]
        rows = [r for r in series["trials"] if matches(r) and r["mode"] == mode]
        calls, count = {"timing": (100, 3), "memory": (40, 1), "allocations": (100, 1)}[mode]
        if (sorted(r["trial"] for r in rows) != list(range(1, count + 1))
                or not valid_outputs(name, batch, check["outputs"])
                or any(not 0 <= o["mean_abs"] <= o["max_abs"] or not isfinite(o["max_abs"])
                       for o in check["outputs"])):
            return None
        if (check.get("device", None if backend == "cuda" else device) != device or any(
                r["execution_batch"] != batch or r.get("cpu_fallback_allowed") or "error" in r
                for r in [check, *rows])):
            return None
        for r in rows:
            if (r["model"] != name or r["device"] != device or not valid_timing(r, calls)
                    or (r["memory"] is not None) != (mode == "memory")
                    or (r["allocation_counters"] is not None) != (mode == "allocations")):
                return None
            validate_counters(r)
        return model["revision"], dict(check, device=device), rows
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None


def cached_suite(model, batches, references, probe):
    """Return all summaries or None. Probe(batch, case, reference_sha256) returns a row or None."""
    name, cases = model["model"], model["inputs"]
    validate_inputs(name, cases)
    pinned = {c["batch"]: c["reference_sha256"] for c in model.get("ort_cuda", {}).get("checks", [])}
    rows = []
    for batch in batches:
        if batch not in pinned:
            return None
        row = probe(batch, cases[str(batch)], pinned[batch])
        if row is None:
            return None  # The ordinary staging path will verify the whole model once.
        rows.append(row)

    import numpy as np
    import onnxruntime as ort

    build = [study.THREADS, ort.__version__, ort.get_build_info()]
    for batch in batches:
        path = references / str(batch) / f"{name}.ort-cpu.npz"
        try:
            if study.digest(path) != pinned[batch]:
                return None
            with np.load(path, allow_pickle=False) as data:
                if data["key"].item() != json.dumps([cases[str(batch)], *build], sort_keys=True):
                    return None
        except (BadZipFile, EOFError, KeyError, OSError, ValueError):
            return None

    # One verification per source. Only batch 1 is the unspecialized YOLO export.
    if name == study.GEMMA:
        from text_inputs import text_inputs

        # A passage can change without changing its name. Recreate the same
        # little-endian IDs and masks as staging before reading the large weights.
        ids, mask, _ = text_inputs(study.GEMMA_DIR, max(batches))
        for batch in batches:
            digest = sha256(ids[:batch].tobytes() + mask[:batch].tobytes()).hexdigest()
            if digest != cases[str(batch)]["input_sha256"]:
                return None
        study.verify_gemma(study.GEMMA_DIR)
    else:
        assets = {s.partition(" @ ")[0].removesuffix(" (horizontal flip)")
                  for s in cases[str(max(batches))]["samples"]}
        study.verify_assets(suite.ASSETS, assets)
        directory = study.SUITE if name == "yolo26n-seg" else study.DIRECTORY / "models"
        if study.digest(directory / f"{name}.onnx") != cases["1"]["model_sha256"]:
            return None  # A re-export may be equivalent. Let normal staging check its signature.
    return rows
