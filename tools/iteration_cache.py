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
from cuda_report import recorded_precision, validate_counters
from performance_gate import valid_outputs, validate_inputs, validate_protocol
from study import hardware_name
import benchmark_performance as suite
import study

ROOT = study.DATA / "iterations"
PUBLISHED = study.ROOT / "docs/performance-comparison.json"
HOST_FIELDS = ("cpu", "platform", "reference", "threads", "logical_cpus", "rayon_num_threads",
               "rayon_rs_num_cpus", "affinity_disabled", "display_drivers")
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


class ControlProgress:
    """Keep accepted ONNX Runtime passes while a new model is being measured."""

    def __init__(self, path, model):
        self.path = path
        self.model = model
        self.original = None
        # A probe has only a timing executable. A subsequent full run may add
        # the allocation and heap executables, but must keep the original ones.
        builds = {k: v for k, v in model["binaries"].items() if k.startswith("ort-") or k == "msvc-asan"}
        host = {k: v for k, v in model["host"].items() if k != "rust"}
        fields = ("model", "inputs", "graph_validation", "reference", "methodology", "onnx", "numpy", "pillow")
        identity = key([host, model.get("windows_webgpu", {}).get("libraries"), *[model[k] for k in fields]])
        previous = read(path)
        if previous is None:
            self.state = dict(identity=identity, binaries=builds, revision=model["revision"],
                              created_utc=model["created_utc"])
            return
        if (previous["identity"] != identity or any(previous["binaries"][k] != builds[k]
                                                    for k in previous["binaries"].keys() & builds.keys())):
            raise ValueError(f"{path} belongs to different inputs, hardware or ONNX Runtime binaries")
        self.state = previous
        previous["binaries"].update(builds)
        for field in ("ort_build", "ort_cpu_no_opt", "windows_webgpu", "checks", "trials"):
            if field in previous:
                model[field] = previous[field]
        if "ort_gpu" in previous:
            model["host"]["ort_gpu"] = previous["ort_gpu"]
        self.original = {k: previous[k] for k in ("revision", "created_utc")}

    def save(self):
        data = self.model
        for field in ("ort_build", "ort_cpu_no_opt", "windows_webgpu"):
            if field in data:
                self.state[field] = data[field]
        if "ort_gpu" in data["host"]:
            self.state["ort_gpu"] = data["host"]["ort_gpu"]
        for field in ("checks", "trials"):
            self.state[field] = [row for row in data[field] if row["runtime"] == "ort"]
        write(self.path, self.state)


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


def _same_host(saved, host, dawn_vulkan, *, frozen, cuda=False):
    (gpu, driver), = host["display_drivers"]
    overrides = ENVIRONMENT["wgpu"] + (ENVIRONMENT["cuda"] if cuda else ())
    if (not all((gpu, driver, host["cpu"], host["logical_cpus"], host["platform"]))
            or gpu != saved["ort_gpu"] or gpu != hardware_name(saved["steelix_gpu"])
            or any(host[k] != saved[k] for k in HOST_FIELDS)
            or any(k in os.environ or k in host.get("environment", {}) for k in overrides)):
        return False
    if dawn_vulkan:
        return (saved.get("ort_webgpu") == "Vulkan" and saved["wgpu_backend"] == "vulkan"
                and saved["libraries"]["webgpu_dawn.dll"] == study.digest(dawn_vulkan))
    if frozen:
        return not host["wgpu_backend"] or host["wgpu_backend"] == saved["wgpu_backend"]
    return not saved.get("ort_webgpu") and saved["wgpu_backend"] == host["wgpu_backend"]


def validate_control(saved, *, model, sources, host, dawn_vulkan, windows, other_study=False):
    """Verify recorded ONNX Runtime measurements independently of the new Steelix build."""
    import performance_gate as gate
    import performance_report as report

    try:
        inputs = {str(batch): case for batch, case in sources.items()}
        if (saved["model"] != model or len(inputs) != len(sources) or inputs != saved["inputs"]
                or not _same_host(saved["host"], host, dawn_vulkan, frozen=True)):
            raise ValueError(f"{model} control inputs, hardware or provider changed")
        if windows and "windows_webgpu" not in saved:
            raise ValueError(f"{model} is missing the Windows control")
        if not windows:
            saved = {k: v for k, v in saved.items() if k != "windows_webgpu"}
        build = saved["ort_build"]
        if (not build.startswith("ORT Build Info: ") or "git-commit-id=" not in build
                or "build type=Release" not in build
                or saved["binaries"]["ort-timing"] == saved["binaries"]["ort-allocations"]):
            raise ValueError(f"{model} has an invalid ONNX Runtime build")
        if other_study:
            import other

            other.validate(saved, saved, pinned=True)
        else:
            gate.validate_build(saved, saved)
            validate_protocol(saved)
            validate_inputs(model, inputs)
            if not gate.valid_checks(saved):
                raise ValueError(f"{model} has incomplete or failed control checks")
        report.summarize(saved, [report.trial_row(t) for t in saved["trials"]])
        for series in (saved, saved.get("windows_webgpu", {})):
            for row in series.get("checks", []) + series.get("trials", []):
                if row["runtime"] != "ort":
                    continue
                if "error" in row or not other_study and row["execution_batch"] != row["batch"]:
                    raise ValueError(f"{model} has an unsuccessful control or changed execution batch")
                if row["backend"] == "wgpu":
                    if row.get("cpu_fallback_allowed") is not True:
                        raise ValueError(f"{model} expected WebGPU defaults")
                    if "outputs" in row:
                        gate.webgpu_trace.validate(row, (model, row["batch"]))
                if "mode" in row:
                    validate_counters(row)
                    if ((row["memory"] is not None) != (row["mode"] == "memory")
                            or (row["allocation_counters"] is not None) != (row["mode"] == "allocations")):
                        raise ValueError(f"{model} has inconsistent control counters")
    except (AttributeError, IndexError, KeyError, OSError, OverflowError, TypeError) as error:
        raise ValueError(f"Invalid ONNX Runtime control for {model}") from error


def matches_comparison(data, *, binaries, windows, cuda, host, dawn_vulkan):
    """Match one complete paired suite before copying the release runners for Vulkan."""
    def hashes(runners):
        return {f"{rt}-{mode}": study.digest(path) for (rt, mode), path in runners.items()}

    try:
        models = data["models"]
        if tuple(m["model"] for m in models) != suite.MODELS:
            return False
        first = models[0]
        saved = first["host"]
        frozen = not any(rt == "ort" for rt, _ in binaries)
        if not _same_host(saved, host, dawn_vulkan, frozen=frozen, cuda=cuda is not None):
            return False

        # A shared release directory can also contain unrelated CUDA provider libraries.
        dll = "webgpu_dawn.dll"
        release = host["libraries"]
        primary = dict(release)
        if (dawn_vulkan or host["platform"].startswith("Windows")) and not saved["libraries"].get(dll):
            return False
        if dawn_vulkan:
            primary[dll] = saved["libraries"][dll]
        if not frozen and not saved["libraries"].items() <= primary.items():
            return False
        main = hashes(binaries)
        if windows is not None:
            stock = first["windows_webgpu"]["libraries"]
            if (not frozen and (not dawn_vulkan or stock[dll] == primary[dll] or not stock.items() <= release.items())
                    or (windows != binaries and hashes(windows) != main)):
                return False
        extra = hashes(cuda) if cuda is not None else None
        if frozen:
            main.update({k: v for k, v in first["binaries"].items() if k.startswith("ort-")})
        for model in models:
            if (model["binaries"] != main or model["host"] != saved
                    or model["revision"] != first["revision"] or model["ort_build"] != first["ort_build"]
                    or ("windows_webgpu" in model) != (windows is not None)
                    or ("cuda" in model) != (cuda is not None)):
                return False
            if windows is not None and model["windows_webgpu"]["libraries"] != stock:
                return False
            if extra is not None and (model["cuda"]["binaries"] != extra
                                      or recorded_precision(model["cuda"]) != recorded_precision(first["cuda"])):
                return False
        return True
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError):
        return False


def lookup(models, name, backend, batch, host, case, binary_sha256, mode):
    """Return one verified pass from the release study, or a cache miss."""
    from performance_report import provenance

    try:
        model, = [m for m in models if m["model"] == name]
        series = model["cuda"] if backend == "cuda" else model
        revision = provenance(model, "cuda" if backend == "cuda" else "steelix")["revision"]
        build = "steelix-allocations" if mode == "allocations" else "steelix-timing"
        saved = model["host"]
        if (series["binaries"][build] != binary_sha256 or not re.fullmatch("[0-9a-f]{64}", binary_sha256)
                or not re.fullmatch("[0-9a-f]{40}", revision) or model["inputs"][str(batch)] != case
                or any(host[k] != saved[k] for k in HOST_FIELDS)):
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
        if backend == "cuda":
            recorded_precision(series)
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
        return revision, dict(check, device=device), rows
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
