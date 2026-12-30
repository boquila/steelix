"""Add ONNX Runtime CUDA throughput to the README without rerunning existing backends."""
import argparse
import ctypes
from datetime import UTC, datetime
import hashlib
import json
from math import isfinite, prod
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import benchmark_load
import benchmark_performance as suite
import performance_gate as gate
import study
import webgpu_trace
from benchmark_io import save_study as save, valid_timing

PROVIDER = "CUDAExecutionProvider"
PROFILE = "FP32 inputs (CUDA defaults, TF32 allowed)"
# Match the other studies' memory passes. Ordinary Hub models use one timing-length pass.
MEMORY_RUNS = {"hub": 5, "ultralytics": 10, "other": 40}
CUDA_DLLS = ("cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll", "cudnn64_9.dll")
DEFAULT = suite.CACHE / "with-ort-cuda.json"
PUBLISHED = suite.ROOT / "docs/performance-comparison.json"
RUNNER = suite.CACHE / "ort-cuda" / ("ort-bench.exe" if os.name == "nt" else "ort-bench")
if not RUNNER.is_file():
    RUNNER = suite.BUILD_CACHE / "release" / RUNNER.name


def device_zero():
    """Use the same visible ordinal as the runner, without changing CUDA_VISIBLE_DEVICES."""
    lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    device, name = ctypes.c_int(), ctypes.create_string_buffer(256)
    if (lib.cuInit(0) or lib.cuDeviceGet(ctypes.byref(device), 0)
            or lib.cuDeviceGetName(name, len(name), device)):
        raise ValueError("Cannot identify CUDA device 0")
    return name.value.decode()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def identity(binary, base):
    if not binary.name.startswith("ort-"):
        raise ValueError("Use the ort-bench runner so profiling and build checks are enabled")
    for key in ("NVIDIA_TF32_OVERRIDE", "CUDA_LAUNCH_BLOCKING"):
        if key in os.environ:
            raise ValueError(f"Unset {key} to measure the provider defaults")
    host = study.host_identity(binary.parent)
    host.pop("wgpu_backend", None)  # Only the existing WebGPU runs use this setting.
    libs = host.pop("libraries")
    if any(v != base["host"].get(k) for k, v in host.items()) or device_zero() != base["host"]["ort_gpu"]:
        raise ValueError("Use the original host, driver, GPU and ONNX Runtime CPU reference")
    libraries = {k: v for k, v in libs.items() if "onnxruntime_providers" in k and ("cuda" in k or "shared" in k)}
    if os.name == "nt":
        for name in CUDA_DLLS:
            if name in libs:
                libraries[name] = libs[name]
                continue
            path = next((Path(p) / name for p in os.get_exec_path() if (Path(p) / name).is_file()), None)
            if path is None:
                raise ValueError(f"Missing CUDA dependency for ONNX Runtime: {name}")
            libraries[name] = study.digest(path)
    return dict(binary_sha256=study.digest(binary), libraries=libraries, device=base["host"]["ort_gpu"],
                precision=PROFILE, provider_options={}, revision=suite.command("git", "rev-parse", "HEAD"))


def validate_build(model, series):
    """Verify the runtime and return the build fields shared by all measured models."""
    libraries = series["libraries"]
    if model["host"]["platform"].startswith("Windows"):
        required = {"onnxruntime_providers_cuda.dll", "onnxruntime_providers_shared.dll", *CUDA_DLLS}
    else:
        required = {"libonnxruntime_providers_cuda.so", "libonnxruntime_providers_shared.so"}
    # CUDA and WebGPU packages can have different build options at the same ONNX Runtime revision.
    version = model["ort_build"].split(", ", 2)[:2]
    if (not required <= libraries.keys()
            or any(not re.fullmatch("[a-f0-9]{64}", h) for h in (series["binary_sha256"], *libraries.values()))
            or series["provider_options"] != {} or series["precision"] != PROFILE
            or series["device"] != model["host"]["ort_gpu"]
            or series["ort_build"].split(", ", 2)[:2] != version or "build type=Release" not in series["ort_build"]
            or not re.fullmatch("[a-f0-9]{40}", series["revision"])
            or datetime.fromisoformat(series["created_utc"]).tzinfo != UTC):
        raise ValueError(f"Changed ONNX Runtime CUDA build, device or precision for {model['model']}")
    return series["binary_sha256"], libraries, series["device"], series["ort_build"]


def validate_outputs(model, check):
    """Keep the original output contract even when CUDA exceeds FP32 tolerances."""
    name, batch = model["model"], check["batch"]
    expected, = [c["outputs"] for c in model["checks"]
                 if (c["runtime"], c["backend"], c["batch"]) == ("ort", "cpu", batch)]
    outputs = check["outputs"]
    if not outputs or not isinstance(outputs, list):
        raise ValueError(f"Missing CUDA outputs for {name} batch {batch}")
    for ref, out in zip(expected, outputs, strict=True):
        shape = out["shape"]
        if ref["name"] in ("image_embeds", "embedding"):
            ref = dict(ref, min_cosine=1.0)
        if ref["name"] == "label":
            ref = dict(ref, changed_labels=0)
        if (out.keys() != ref.keys() or out["name"] != ref["name"] or shape != ref["shape"]
                or any(type(n) is not int or n <= 0 for n in shape)):
            raise ValueError(f"Changed CUDA output or shape for {name} batch {batch}")
        for key in out.keys() - {"name", "shape"}:
            value = out[key]
            if type(ref[key]) is int:
                # Counts cover whole tensors, classifications, vectors or detector anchors.
                limit = {"outside_tolerance": prod(shape), "changed_labels": batch,
                         "vectors": prod(shape[:-1]), "outside_vector_tolerance": prod(shape[:-1])}
                if type(value) is not int or not 0 <= value <= limit.get(key, batch * shape[-1]):
                    raise ValueError(f"Invalid CUDA output count {key} for {name}")
            elif (type(value) not in (int, float) or not isfinite(value)
                  or (not -1 <= value <= 1 if key == "min_cosine" else value < 0)):
                raise ValueError(f"Invalid CUDA output metric {key} for {name}")
        if "unmatched_anchors" in out:
            affected = out["outside_rows"]
            parts = out["rows_outside_above_0.001"], out["threshold_crossings"], out["changed_decisions"]
            if (not affected <= out["outside_tolerance"] <= affected * shape[1] or parts[0] > affected
                    or not max(parts) <= out["unmatched_anchors"] <= min(out["rows_above_0.001"], sum(parts))):
                raise ValueError(f"Inconsistent CUDA detector counts for {name}")
        if out["mean_abs"] > out["max_abs"] or out.get("vectors") != ref.get("vectors"):
            raise ValueError(f"Inconsistent CUDA output metrics for {name}")
    if check["outputs_valid"] is not gate.valid_outputs(name, batch, outputs):
        raise ValueError(f"Incorrect CUDA tolerance status for {name} batch {batch}")


def validate(models, *, partial=False):
    """Accept only whole checked batches when resuming an interrupted CUDA pass."""
    _validate(models, partial=partial, repeats=suite.TRIALS)


def _validate(models, *, partial, repeats):
    first = None
    try:
        for model in models:
            if partial and "ort_cuda" not in model:
                continue
            name, series = model["model"], model["ort_cuda"]
            gate.validate_protocol(model)
            gate.validate_inputs(name, model["inputs"])
            build = validate_build(model, series)
            if first is None:
                first = build
            elif build != first:
                raise ValueError(f"Changed ONNX Runtime CUDA build for {name}")
            checks, trials = series["checks"], series["trials"]
            for row in checks + trials:
                if (row["model"] != name or row["runtime"] != "ort" or row["backend"] != "cuda"
                        or row["device"] != "CUDA device 0" or row["cpu_fallback_allowed"] is not True
                        or type(row["batch"]) is not int or row["batch"] not in suite.BATCHES
                        or "webgpu_api" in row or "error" in row):
                    raise ValueError(f"Invalid ONNX Runtime CUDA session for {name}")
            batches = {c["batch"] for c in checks}
            if not batches or len(checks) != len(batches) or not partial and batches != set(suite.BATCHES):
                raise ValueError(f"Incomplete or duplicate ONNX Runtime CUDA checks for {name}")
            for check in checks:
                batch = check["batch"]
                if (check["source_sha256"] != digest(model["inputs"][str(batch)])
                        or not re.fullmatch("[a-f0-9]{64}", check["reference_sha256"])):
                    raise ValueError(f"Changed CUDA input or reference for {name} batch {batch}")
                webgpu_trace.validate(check, (name, batch), gpu=PROVIDER)
                if (not isinstance(check["cpu_ops"], dict)
                        or any(k not in (PROVIDER, "CPUExecutionProvider") or type(n) is not int or n < 1
                               for k, n in check["transfer_nodes"].items())):
                    raise ValueError(f"Invalid CUDA trace for {name} batch {batch}")
                validate_outputs(model, check)
            for row in trials:
                benchmark_load.validate_activity(row["activity"])
                if (row["mode"] != "timing" or row["memory"] is not None
                        or row["allocation_counters"] is not None or "profile" in row
                        or type(row["trial"]) is not int or not valid_timing(row, suite.RUNS)):
                    raise ValueError(f"Invalid ONNX Runtime CUDA timing for {name}")
            if sorted((r["batch"], r["trial"]) for r in trials) != [
                    (b, i) for b in sorted(batches) for i in range(1, repeats + 1)]:
                raise ValueError(f"Incomplete or duplicate ONNX Runtime CUDA trials for {name}")
    except (AttributeError, KeyError, TypeError, OverflowError) as error:
        raise ValueError(f"Malformed ONNX Runtime CUDA measurement: {error}") from error


def check_case(model, batch, folder, expected, reference_sha256, info):
    name = model["model"]
    names, arrays = zip(*expected, strict=True)
    source = model["inputs"][str(batch)]
    opts = suite.check_options(name, batch, folder, source, names)
    outputs = suite.check(batch, {batch: arrays}, names, **opts)
    # Also report whether the top bird class or direction of an image/audio
    # embedding changed. Keep the original pass/fail criteria for all models.
    if "image_embeds" in names or "embedding" in names:
        for i, ((key, ref), actual) in enumerate(suite.checked_outputs(folder / str(batch), expected)):
            if key in ("image_embeds", "embedding"):
                outputs[i]["min_cosine"] = suite.min_cosine(actual.astype("float64"), ref.astype("float64"))
            if key == "label":
                outputs[i]["changed_labels"] = int((actual.argmax(-1) != ref.argmax(-1)).sum())
    check = dict(model=name, batch=batch, runtime="ort", backend="cuda", device=info["device"],
                 outputs_valid=gate.valid_outputs(name, batch, outputs),
                 cpu_fallback_allowed=True, source_sha256=digest(source),
                 reference_sha256=reference_sha256, outputs=outputs)
    webgpu_trace.consume(info["profile"], check, (name, batch), gpu=PROVIDER)
    print(name, batch, check["provider_nodes"], "outside tolerance",
          [o["outside_tolerance"] for o in outputs], flush=True)
    return check


def runner_stamp(binary):
    stat = binary.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def validate_memory(source, measurement, warmup):
    """Keep unavailable Windows counters missing and reject malformed peaks."""
    from cuda_report import validate_counters

    if (not isinstance(measurement, dict) or type(measurement.get("runs")) is not int
            or measurement["runs"] != MEMORY_RUNS[source] or type(measurement.get("warmup")) is not int
            or measurement["warmup"] != warmup or not isinstance(raw := measurement.get("counters"), dict)
            or not {"peak_rss_bytes", "peak_dedicated_vram_bytes"} <= raw.keys()
            or type(raw.get("gpu_samples")) is not int or raw["gpu_samples"] < 0):
        raise ValueError(f"Invalid ONNX Runtime CUDA memory pass for {source}")
    validate_counters(dict(memory=raw, allocation_counters=None))
    rss = raw.get("rss_bytes")
    if rss is not None and (type(rss) is not int or not 0 < rss <= (raw["peak_rss_bytes"] or 0)):
        raise ValueError(f"Invalid ONNX Runtime CUDA memory usage for {source}")


ALLOCATION_RUNS = {"hub": 5, "ultralytics": 10, "other": 100}


def allocation_runners(folder, anchor, runner):
    """Resolve the separate collectors only for a new non-suite CUDA case."""
    plain, heap = ((folder / f"ort-{mode}.exe").resolve(strict=True) for mode in ("allocations", "heap"))
    dll = suite.heap_counts.runtime()
    if not dll or plain.parent != heap.parent:
        raise ValueError("CUDA diagnostics need both runners together and the MSVC ASan runtime")
    stamps = {exe: runner_stamp(exe) for exe in (plain, heap)}
    # The timing runner already verified the (often large) provider libraries.
    if plain.parent == runner.parent:
        sha = study.digest(plain)
    else:
        live = identity(plain, anchor)
        if live["libraries"] != anchor["ort_cuda"]["libraries"]:
            raise ValueError("CUDA diagnostics changed the ONNX Runtime provider")
        sha = live["binary_sha256"]
    hashes = dict(allocation_binary_sha256=sha, heap_binary_sha256=study.digest(heap),
                  asan_runtime_sha256=study.digest(dll))
    return plain, heap, dll, hashes, stamps


def allocation_summary(source, measurement, warmup, timing_sha, *, pending=False):
    """Raw totals for each pass. Rust, arena and ASan requests overlap."""
    from cuda_report import validate_counters

    runs = ALLOCATION_RUNS[source]
    fields = ("allocation_binary_sha256", "heap_binary_sha256", "asan_runtime_sha256")
    if (not isinstance(measurement, dict) or type(measurement.get("runs")) is not int
            or measurement["runs"] != runs or type(measurement.get("warmup")) is not int
            or measurement["warmup"] != warmup or not isinstance(c := measurement.get("counters"), dict)
            or any(not isinstance(measurement.get(k), str) or not re.fullmatch("[0-9a-f]{64}", measurement[k])
                   for k in fields)
            or len({timing_sha, *(measurement[k] for k in fields)}) != 4 or c.get("total_allocations") is not None):
        raise ValueError("Invalid CUDA allocation diagnostic metadata")
    validate_counters(dict(memory=None, allocation_counters=c))
    totals = dict(allocation_runs=runs, allocation_warmup=warmup, **{k: measurement[k] for k in fields})
    for k in ("allocations", "reallocations", "deallocations", "bytes_allocated"):
        totals["rust_" + k] = c[k]
    keys = ("NumAllocs", "NumArenaExtensions", "NumArenaShrinkages", "NumReserves")
    snapshots = c.get("native_before"), c.get("native_after")
    if not all(isinstance(s, dict) and {"cpu", "cuda"} <= s.keys() for s in snapshots):
        raise ValueError("Missing CUDA diagnostic arena snapshot")
    for device in ("cpu", "cuda"):
        before, after = (s[device] for s in snapshots)
        if before in (None, {}) and after in (None, {}):
            continue
        if any(not isinstance(s, dict) or not re.fullmatch("[0-9]+", str(s.get(k)))
               for s in (before, after) for k in keys):
            raise ValueError("Invalid CUDA diagnostic arena snapshot")
        requests, extensions, shrinks, reserves = (int(after[k]) - int(before[k]) for k in keys)
        if min(requests, extensions + shrinks, shrinks, reserves) < 0:
            raise ValueError("Invalid CUDA diagnostic arena deltas")
        totals[f"ort_{device}_requests"] = requests
        totals[f"ort_{device}_backing_allocations"] = extensions + shrinks + reserves
    if pending and "heap" not in c:
        return totals
    heap = c.get("heap")
    if not isinstance(heap, dict) or heap.get("runtime_sha256") != measurement["asan_runtime_sha256"]:
        raise ValueError("Missing or changed CUDA diagnostic heap runtime")
    suite.heap_counts.counts(heap, runs)
    totals.update(asan_requests=heap["requests"], asan_frees=heap["frees"], asan_requested_bytes=heap["bytes"])
    return totals


def run_case(model, batch, binary, folder, expected, reference, pending, study_key,
             *, source="suite", stamp=None, diagnostics=None):
    import iteration_cache

    method = model["methodology"]
    runs, repeats = method["runs"], method["repeats"]
    sequential = method.get("execution_batch", batch) != batch

    def run(save=False, mode="timing", count=runs, *, runner=binary, asan=None):
        info, version = suite.launch(model["model"], runner, batch, "cuda", mode,
                                     1 if save else count, save=save, profile=save, cache=folder, asan=asan,
                                     warmup=method["warmup"], sequential=sequential)
        if mode == "allocations":
            if info["memory"] is not None or runner_stamp(runner) != stamps[runner]:
                raise ValueError("Mixed or changed CUDA allocation diagnostics")
        elif info.get("allocation_counters") is not None:
            raise ValueError("Allocation counters require a separate process")
        if info["device"] != "CUDA device 0":
            raise ValueError("ONNX Runtime did not select the expected CUDA device")
        if record.setdefault("ort_build", version) != version:
            raise ValueError("ONNX Runtime build changed during timing")
        info.update(model=model["model"], batch=batch, runtime="ort", backend="cuda", mode=mode,
                    cpu_fallback_allowed=True)
        if source != "suite":
            info["execution_batch"] = method["execution_batch"]
        return info

    record = model["ort_cuda"]
    name = model["model"]
    reference_sha256 = study.digest(reference)
    token = digest([study_key, name, batch, reference_sha256])

    def verify():
        # A sweep hashes the runner once, then checks for replacement or modification.
        changed = (runner_stamp(binary) != stamp if stamp is not None
                   else study.digest(binary) != record["binary_sha256"])
        if (check["batch"] != batch or check["reference_sha256"] != reference_sha256
                or len(rows) > repeats or changed):
            raise ValueError(f"Invalid pending CUDA batch for {name} batch {batch}")
        if source == "suite":
            series = dict(record, checks=[check], trials=rows)
            _validate([dict(model, ort_cuda=series)], partial=True, repeats=len(rows))

    def checkpoint():
        verify()
        result = dict(key=token, ort_build=record["ort_build"], revision=record["revision"],
                      created_utc=record["created_utc"], check=check, trials=rows)
        if source != "suite":
            result.update(study=source, inputs=model["inputs"][str(batch)], methodology=method,
                          binary_sha256=record["binary_sha256"], device=record["device"])
            if "memory" in record:
                result["memory"] = record["memory"]
            if "allocations" in record:
                allocation_summary(source, record["allocations"], method["warmup"], record["binary_sha256"],
                                   pending=not rows)
                result["allocations"] = record["allocations"]
        iteration_cache.write(pending, result)

    saved = iteration_cache.read(pending)
    if saved is None:
        info = run(True)
        if source == "suite":
            check = check_case(model, batch, folder, expected, reference_sha256, info)
        else:
            import quick

            inputs = model["inputs"][str(batch)]
            passed, outputs = quick.check(source, name, batch, folder, inputs, expected)
            check = dict(model=name, batch=batch, reference_sha256=reference_sha256, outputs=outputs,
                         execution_batch=method["execution_batch"], cpu_fallback_allowed=True, outputs_valid=passed)
            webgpu_trace.consume(info["profile"], check, (source, name, batch), gpu=PROVIDER)
        rows = []
        checkpoint()
    else:
        if saved.get("key") != token or record.setdefault("ort_build", saved["ort_build"]) != saved["ort_build"]:
            raise ValueError(f"Changed CUDA study or runner for {pending}")
        if not record["checks"]:
            record["created_utc"] = saved["created_utc"]
            record["revision"] = saved["revision"]
        check, rows = saved["check"], saved["trials"]
        verify()
        if source != "suite" and "memory" in saved:
            validate_memory(source, saved["memory"], method["warmup"])
            record["memory"] = saved["memory"]
        if source != "suite" and "allocations" in saved:
            record["allocations"] = saved["allocations"]

    # Never backfill an existing timing. The Windows sampler runs in its own process.
    if source != "suite" and os.name == "nt" and not rows and "memory" not in record:
        count = MEMORY_RUNS[source]
        info = run(mode="memory", count=count)
        measurement = dict(runs=count, warmup=method["warmup"], counters=info["memory"])
        validate_memory(source, measurement, method["warmup"])
        record["memory"] = measurement
        checkpoint()

    # No backfill. Resume a completed counter pass without collecting it twice.
    if source != "suite" and not rows and "heap" not in record.get("allocations", {}).get("counters", {}):
        if diagnostics:
            plain, heap, dll, hashes, stamps = diagnostics()
            count = ALLOCATION_RUNS[source]
            if "allocations" not in record:
                info = run(mode="allocations", count=count, runner=plain)
                counters = info["allocation_counters"]
                if not isinstance(counters, dict) or "heap" in counters:
                    raise ValueError("Expected the regular allocation runner")
                record["allocations"] = dict(runs=count, warmup=method["warmup"], counters=counters, **hashes)
                checkpoint()
            measurement = record["allocations"]
            if any(measurement[k] != h for k, h in hashes.items()):
                raise ValueError("Changed CUDA diagnostic binaries during resume")
            info = run(mode="allocations", count=count, runner=heap, asan=dll)
            measurement["counters"]["heap"] = info["allocation_counters"]["heap"]
            checkpoint()
        elif "allocations" in record:
            raise ValueError("Resume the interrupted heap pass with --diagnostics DIR")

    guard = {} if source == "suite" else {"quick": True}
    for trial in range(len(rows) + 1, repeats + 1):
        info, activity = benchmark_load.run(run, **guard)
        if activity["status"] == "possible_conflict":
            raise ValueError(f"Competing workload during {name} batch {batch}. Resume when quiet.")
        benchmark_load.validate_activity(activity)
        row = dict(info, trial=trial, activity=activity)
        rows.append(row)
        checkpoint()
        print(name, batch, trial, f"{batch * runs * 1e9 / row['elapsed_ns']:.2f} inputs/s", flush=True)
    record["checks"].append(check)
    record["trials"].extend(rows)


def complete(data):
    return all(len(m.get("ort_cuda", {}).get("checks", [])) == len(suite.BATCHES) for m in data["models"])


def compatible_study(left, right):
    """Use the more complete checkpoint only when it retains every accepted trial."""
    def count(study):
        return sum(len(m.get("ort_cuda", {}).get("checks", [])) for m in study["models"])

    if left is None:
        return right
    short, full = sorted((left, right), key=count)
    for old, new in zip(short["models"], full["models"], strict=True):
        if "ort_cuda" not in old:
            continue
        if "ort_cuda" not in new:
            raise ValueError("Disjoint CUDA checkpoints. Choose a separate --output.")
        for key, value in old["ort_cuda"].items():
            expected = new["ort_cuda"].get(key)
            if key in ("checks", "trials"):
                if all(row in expected for row in value):
                    continue
            elif value == expected:
                continue
            raise ValueError("Conflicting CUDA results. Choose a separate --output.")
    return full


def control_host(model):
    host = model["host"]
    machine = ("cpu", "platform", "logical_cpus", "threads", "reference", "ort_gpu", "display_drivers")
    if not host["display_drivers"] or host["reference"] != model["reference"]:
        raise ValueError("Missing driver or inconsistent reference package")
    return [host[k] for k in machine]


def _control_key(model):
    """Only inputs to the separate ONNX Runtime CUDA measurement."""
    fields = ("model", "inputs", "graph_validation", "methodology", "reference", "onnx", "numpy", "pillow")
    outputs = sorted((c["batch"], [(o["name"], o["shape"]) for o in c["outputs"]])
                     for c in model["checks"] if (c["runtime"], c["backend"]) == ("ort", "cpu"))
    return (control_host(model), [model[k] for k in fields],
            model["ort_build"].split(", ", 2)[:2], outputs)


def attach_controls(base, candidate):
    """Retain whole validated CUDA records when the paired benchmarks change."""
    from copy import deepcopy

    if not isinstance(candidate, dict) or not isinstance(candidate.get("models"), list):
        return base
    models = list(base["models"])
    matched = set()
    for i, current in enumerate(models):
        for saved in candidate["models"]:
            if not isinstance(saved, dict) or "ort_cuda" not in saved or saved.get("model") != current["model"]:
                continue
            try:
                if _control_key(saved) != _control_key(current):
                    continue
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
            if i in matched:
                raise ValueError(f"Duplicate CUDA controls for {current['model']}")
            matched.add(i)
            incoming = dict(current, ort_cuda=deepcopy(saved["ort_cuda"]))
            if "ort_cuda" in current:
                validate([current], partial=True)
                validate([incoming], partial=True)
                incoming = compatible_study({"models": [current]}, {"models": [incoming]})["models"][0]
            models[i] = incoming
    if not matched:
        return base
    validate(models, partial=True)
    return dict(base, models=models)


def restore_study(data, candidates):
    """Resolve recorded controls before deciding whether any new work is needed."""
    validate(data["models"], partial=True)
    if complete(data):
        return data
    for path in candidates:
        if path is None:
            continue
        try:
            candidate = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        data = attach_controls(data, candidate)
    return data


def complete_study(data, candidates):
    """Redraw only when every attached CUDA control has all measured batches."""
    data = restore_study(data, candidates)
    if not complete(data) and any("ort_cuda" in m for m in data["models"]):
        raise ValueError("Incomplete ONNX Runtime CUDA results. Supply a complete study to redraw.")
    return data


def covers(data, names, sizes):
    """Call after validation. A failed accuracy check still has real timing samples."""
    measured = {(m["model"], check["batch"])
                for m in data["models"] for check in m.get("ort_cuda", {}).get("checks", [])}
    return all((name, batch) in measured for name in names for batch in sizes)


def local_studies():
    return suite.RAW, suite.RAW.with_suffix(".dev.json"), DEFAULT


def recorded_controls(base, names, sizes, candidates):
    """Resolve existing results before checking the runner or scheduling any new trials."""
    validate(base["models"], partial=True)
    for path in candidates:
        if covers(base, names, sizes):
            break
        if not path.is_file():
            continue
        saved = suite.read_study(path)
        base = attach_controls(base, saved)
        for name in names:
            for batch in sizes:
                if covers(saved, [name], [batch]) and not covers(base, [name], [batch]):
                    raise ValueError(f"{name} batch {batch} already has an incompatible ONNX Runtime CUDA control")
    return base


def measure(base, binary, output, names=suite.MODELS, sizes=suite.BATCHES):
    """Treat verified CUDA controls as fixed, even when the Steelix build changes."""
    import cuda_report

    gate.validate_series(base, final=True)
    cuda_report.collect(base)
    previous = json.loads(output.read_bytes()) if output.exists() else None
    if previous is not None:
        if without_cuda(previous) != without_cuda(base):
            raise ValueError("Different source study in the saved comparison. Choose a separate --output.")
        validate(previous["models"], partial=True)
        base = attach_controls(base, previous)

    candidates = (path for path in (PUBLISHED, *local_studies()) if path != output)
    base = recorded_controls(base, names, sizes, candidates)
    covered = covers(base, names, sizes)
    records = [m["ort_cuda"] for m in base["models"] if "ort_cuda" in m]
    if binary is not None:
        binary = binary.resolve(strict=True)
        if records and study.digest(binary) != records[0]["binary_sha256"]:
            raise ValueError("The requested runner differs from the recorded ONNX Runtime CUDA build")
    output.parent.mkdir(exist_ok=True, parents=True)
    if covered:
        if previous != base:
            save(base, output)
        print(f"Reusing ONNX Runtime CUDA controls for {', '.join(names)} at batches {list(sizes)}")
        return base

    import quick

    binary = binary or RUNNER
    build = identity(binary, base["models"][0])
    config = {k: v for k, v in build.items() if k != "revision"}

    def matches_build(record):
        return all(record.get(k) == v for k, v in config.items())

    if any(not matches_build(r) for r in records):
        raise ValueError("ONNX Runtime CUDA build differs from the saved measurements")
    root = quick.CACHE / "suite"
    root.mkdir(exist_ok=True, parents=True)
    for model in base["models"]:
        name = model["model"]
        if name not in names:
            continue
        gate.validate_protocol(model)
        record = model.setdefault("ort_cuda", dict(**build, created_utc=datetime.now(UTC).isoformat(),
                                                  checks=[], trials=[]))
        done = {c["batch"] for c in record["checks"]}
        batches = [b for b in sizes if b not in done]
        if not batches:
            continue
        study_key = digest([_control_key(model), config])
        with TemporaryDirectory(prefix="ort-cuda-", dir=root) as tmp:
            folder = Path(tmp)
            inputs, answers = quick.prepare("suite", name, batches, folder, None)
            for batch in batches:
                if inputs[batch] != model["inputs"][str(batch)]:
                    raise ValueError(f"Graph or input changed for {name} batch {batch}")
                pending = output.with_name(f"{output.name}.{name}.{batch}.pending.gz")
                run_case(model, batch, binary, folder, answers[batch],
                         root / str(batch) / f"{name}.ort-cpu.npz", pending, study_key)
                validate(base["models"], partial=True)
                save(base, output)
                pending.unlink(missing_ok=True)
    finished = complete(base)
    validate(base["models"], partial=not finished)
    if not matches_build(identity(binary, base["models"][0])):
        raise ValueError("Host or binary changed during measurement")
    print(f"{'Complete' if finished else 'Partial'} · {output}")
    return base


def without_cuda(data):
    return dict(data, models=[{k: v for k, v in m.items() if k != "ort_cuda"} for m in data["models"]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="README models to add (default: all five)")
    parser.add_argument("--batches", nargs="+", type=int, choices=suite.BATCHES, default=suite.BATCHES)
    parser.add_argument("--base", type=Path, default=PUBLISHED)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--runner", type=Path, help="Runner for missing CUDA controls")
    args = parser.parse_args(argv)
    if args.output.resolve() in (args.base.resolve(), PUBLISHED.resolve()):
        parser.error("Choose a separate output file to preserve the original study")
    if unknown := set(args.models) - set(suite.MODELS):
        parser.error(f"Unknown README models: {sorted(unknown)}")
    measure(json.loads(args.base.read_bytes()), args.runner, args.output,
            args.models or suite.MODELS, tuple(dict.fromkeys(args.batches)))


if __name__ == "__main__":
    main()
