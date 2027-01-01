"""Launch the same instrumented and release workers as the repository studies."""
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import psutil

from assets import digest, link
from benchmark_io import valid_timing
from benchmark_performance import min_cosine, vector_errors
import heap_counts
import other
import reuse
from study import BROADCAST_ERROR, MODELS, PROFILE_MODELS, ort_build
from ultralytics import accuracy, compare
import webgpu_trace

EXE = ".exe" if os.name == "nt" else ""
API = "Metal" if sys.platform == "darwin" else "Vulkan"
# Fresh processes, timed calls, warm-ups, memory samples, allocation samples.
DEFAULTS = {"smoke": (1, 3, 1, 2, 2), "local": (1, 10, 2, 5, 5), "five": (3, 100, 10, 40, 100),
            "other": (3, 100, 10, 40, 100), "clouds": (3, 10, 2, 5, 5),
            "hub": (5, 5, 2, 10, 10), "ultralytics": (5, 20, 3, 10, 10)}
ENV_FLAGS = ("STEELIX_BENCH_CPU_ISA", "SAVE_OUTPUTS", "ORT_PROFILE_PATH", "ORT_WEBGPU_DEFAULTS", "ORT_CPU_NO_OPT",
             "NVIDIA_TF32_OVERRIDE", "CUDA_LAUNCH_BLOCKING",
             "ORT_SEQUENTIAL", "ORT_WEBGPU_API", "ASAN_OPTIONS", "ASAN_WIN_CONTINUE_ON_INTERCEPTION_FAILURE",
             "VK_LOADER_DEBUG", "BENCH_VERIFY_VULKAN_LOADER")
EXECUTION_FIELDS = ("device", "execution_batch", "ort_build", "cpu_isa", "cpu_fallback_allowed")


class Unsupported(RuntimeError):
    """This backend cannot run the graph. Other routes can still be measured."""


class BackendUnavailable(RuntimeError):
    """A requested device or driver cannot start the bundled verification graph."""


def expand_backend(backend, d3d12=False):
    """Expand a pair using the API named by the caller, even on a different OS."""
    sides = []
    if backend in ("cpu", "cpu-cuda", "both", "all"):
        sides.extend(["ort-cpu", "steelix-cpu"])
    if backend in ("gpu", "vulkan", "metal", "both", "all"):
        api = backend if backend in ("vulkan", "metal") else API.lower()
        sides.extend([f"steelix-{api}", f"ort-{api}"])
        if d3d12:
            sides.append("ort-d3d12")
    if backend in ("cuda", "cpu-cuda") or backend == "all" and API == "Vulkan":
        sides.extend(["steelix-cuda", "ort-cuda"])
    if not sides:
        raise ValueError(f"Unresolved backend selection: {backend}")
    return sides


def routes(case, args):
    if getattr(args, "sides", None) is not None:
        if not args.sides:
            raise ValueError("Select at least one benchmark backend")
        return list(args.sides)
    return expand_backend(args.backend, args.d3d12)


def order(sides, index):
    cpu = [s for s in sides if s.endswith("-cpu")]
    gpu = [s for s in sides if not s.endswith("-cpu")]
    if index % 2:
        cpu.reverse()
    if gpu:
        start = index % len(gpu)
        gpu = gpu[start:] + gpu[:start]
    return cpu + gpu


def canonical(name):
    return re.sub(r"\s+|\(tm\)|\(r\)|®|™", "", name.casefold())


def software_adapter(adapter):
    return adapter["type"] == "cpu" or bool(re.search(
        "swiftshader|llvmpipe|lavapipe|basic render", adapter["name"], re.I))


def check_adapter(devices, adapters, args):
    if "ort-cuda" in devices:
        if devices["ort-cuda"] != "CUDA device 0":
            raise ValueError("ONNX Runtime did not use CUDA device 0")
        # ORT reports the visible ordinal. Steelix reports the driver's device name.
        devices = devices | {"ort-cuda": args.hardware["cuda"]["name"]}
    names = {canonical(re.sub(r" \((?:Vulkan(?: HAL)?|Metal|CUDA)\)$", "", name)) for key, name in devices.items()
             if not key.endswith("-cpu")}
    if not names:
        return None
    if len(names) != 1:
        raise ValueError(f"Different GPU adapters: {devices}")
    graphics = any(k.endswith(("-vulkan", "-metal", "-d3d12")) for k in devices)
    if not graphics:
        adapters = [args.hardware["cuda"]]
    matches = [a for a in adapters if canonical(a["name"]) in names]
    if len(matches) != 1:
        raise ValueError(f"Cannot uniquely match the GPU to {API if graphics else 'CUDA'} inventory: {devices}")
    gpu = matches[0]
    if args.expect_gpu and args.expect_gpu.casefold() not in gpu["name"].casefold():
        raise ValueError(f"Expected {args.expect_gpu}, got {gpu['name']}")
    if software_adapter(gpu):
        if not args.allow_software:
            raise ValueError("Software Vulkan device rejected. Use --allow-software only for testing.")
    return gpu


def run_child(cmd, env, work, sample=False, timeout=600):
    # Sample process peak RSS on Linux and macOS only in the dedicated memory pass.
    if not sample or os.name == "nt":
        return subprocess.run(cmd, env=env, cwd=work, capture_output=True, timeout=timeout), None
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=out, stderr=err)
        peak = 0
        start = time.monotonic()
        try:
            p = psutil.Process(proc.pid)
            while proc.poll() is None:
                if time.monotonic() - start > timeout:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                try:
                    peak = max(peak, p.memory_info().rss)
                except psutil.NoSuchProcess:
                    break
                time.sleep(.005)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(cmd, proc.returncode, out.read(), err.read()), peak


def child_env(folder, side=None, cpu_isa="auto"):
    env = {k: v for k, v in os.environ.items() if k not in ENV_FLAGS}
    if side == "steelix-cpu" and cpu_isa == "avx2":
        env["STEELIX_BENCH_CPU_ISA"] = cpu_isa
    if side in ("ort-cuda", "steelix-cuda"):
        env.pop("WGPU_BACKEND", None)
        if os.name == "nt":
            env["PATH"] = os.pathsep.join(filter(None, (str(Path(folder).parent / "cuda"), env.get("PATH"))))
    else:
        env["WGPU_BACKEND"] = API.lower()
    if sys.platform == "darwin":
        env["DYLD_LIBRARY_PATH"] = str(folder)
    elif os.name != "nt":
        # NVIDIA's provider loads external CUDA and cuDNN libraries at run time.
        previous = "" if getattr(sys, "frozen", False) else env.get("LD_LIBRARY_PATH", "")
        paths = [str(folder)]
        if side == "steelix-cuda":
            paths.append(str(Path(folder).parent / "cuda"))
        paths.append(env.get("LD_LIBRARY_PATH_ORIG", previous))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, paths))
    return env


def check_cpu_isa(data, requested):
    if (data.get("cpu_isa") not in {"avx512", "avx2", "neon", "generic"}
            or requested == "avx2" and data["cpu_isa"] != requested):
        raise ValueError(f"Unexpected Steelix CPU instructions for --cpu-isa {requested}")


def worker(side, mode, args):
    variant = mode if mode in ("heap", "allocations") else "timing"
    folder = "cuda" if side == "ort-cuda" else "dawn" if os.name == "nt" and side == "ort-vulkan" else "runners"
    return args.bundle / folder / f"{side.split('-')[0]}-{variant}{EXE}"


def provider(side):
    return "CUDAExecutionProvider" if side == "ort-cuda" else "WebGpuExecutionProvider"


def validate_device(side, data, args):
    name = data["device"]
    if side == "steelix-cpu":
        check_cpu_isa(data, args.cpu_isa)
    if side.endswith("-cpu") and name != "CPU":
        raise ValueError(f"Unexpected CPU device: {name}")
    if side == "ort-cuda" and name != "CUDA device 0":
        raise ValueError("ONNX Runtime did not use CUDA device 0")
    if side == "steelix-cuda" and name != args.hardware["cuda"]["name"] + " (CUDA)":
        raise ValueError(f"Steelix did not use CUDA device 0: {name}")
    if side == f"steelix-{API.lower()}" and API not in name:
        raise ValueError(f"Steelix did not use {API}")
    if side == "ort-metal" and not name.endswith(" (Metal)"):
        raise ValueError("ONNX Runtime did not use Metal")


def run(case, side, mode, runs, warmup, work, args, policy, control=False, shader=None, verified=None,
        live_probe=False):
    data = reuse.run(_run, case, side, mode, runs, warmup, work, args, policy, control, shader,
                     verified, live_probe)
    validate_device(side, data, args)
    if mode == "verify" and side.startswith("ort-") and side != "ort-cpu":
        webgpu_trace.validate(data, side, gpu=provider(side))
    return data


def startup_issue(side, stderr):
    """Only recognize device acquisition errors, never operator, placement or output failures."""
    if side == "steelix-cuda":
        for marker in ("CUDA driver not found", "CUDA_ERROR_NO_DEVICE", "CUDA_ERROR_INSUFFICIENT_DRIVER",
                       "Steelix requires a CUDA 12 or newer driver",
                       "Steelix requires CUDA compute capability 7.5 or newer"):
            if marker in stderr:
                return marker
    if side == "ort-cuda":
        for marker in ("CUDA driver version is insufficient for CUDA runtime version",
                       "no CUDA-capable device is detected"):
            if marker in stderr:
                return marker
    if side in ("steelix-metal", "steelix-vulkan") and "requesting a WGPU adapter" in stderr:
        return f"Steelix could not acquire a {API} adapter"
    return None


def _run(case, side, mode, runs, warmup, work, args, policy, control=False, shader=None):
    runtime, device = side.split("-")
    verify = mode == "verify"
    backend = device if device in ("cpu", "cuda") else "wgpu"
    exe = worker(side, mode, args)
    env = child_env(exe.parent, side, args.cpu_isa)
    env["BENCH_WARMUP"] = str(warmup)
    env["__GL_SHADER_DISK_CACHE_PATH"] = str(shader or args.shaders)
    if mode == "heap":
        env["PATH"] = os.pathsep.join(filter(None, (str(args.asan.parent), env.get("PATH"))))
        env["ASAN_OPTIONS"] = "malloc_context_size=1"
    if verify:
        env["SAVE_OUTPUTS"] = "local-fp32" if runtime == "ort" and case["study"] == "local" else "1"
        (work / "outputs.json").unlink(missing_ok=True)
        # A missing tensor must never be supplied by a previous worker's answer.
        for path in work.glob("out[0-9]*.bin"):
            path.unlink()
    if control:
        env["ORT_CPU_NO_OPT"] = "1"
    if runtime == "ort":
        if policy.get("sequential"):
            env["ORT_SEQUENTIAL"] = "1"
        if backend == "wgpu":
            # Dawn selects Metal automatically. Its native worker verifies the
            # selected backend and device directly from the live ORT context.
            if device != "metal":
                env["ORT_WEBGPU_API"] = device
            if sys.platform == "linux":
                env["VK_LOADER_DEBUG"] = "driver"
                env["BENCH_VERIFY_VULKAN_LOADER"] = "1"
            if case["study"] in ("five", "other", "ultralytics"):
                env["ORT_WEBGPU_DEFAULTS"] = "1"
        if verify and backend != "cpu":
            env["ORT_PROFILE_PATH"] = "trace"
    worker_mode = {"heap": "allocations", "verify": "timing"}.get(mode, mode)
    cmd = [exe, work, backend, str(args.threads), str(runs), worker_mode]
    probe = verify and case["study"] == "smoke" and backend != "cpu"
    if probe:
        proc, peak = run_child(cmd, env, work, timeout=90)
    else:
        proc, peak = run_child(cmd, env, work, mode == "memory")
    stderr = proc.stderr.decode("utf-8", "replace")
    if proc.returncode:
        if verify and runtime == "ort" and backend == "wgpu":
            if webgpu_trace.ORT_CPU_REQUIRED in stderr:
                raise Unsupported(webgpu_trace.UNSUPPORTED)
            if "no input or output assigned to a GPU" in stderr:
                raise Unsupported("No input or output assigned to a GPU")
        if verify and runtime == "steelix" and any(marker in stderr for marker in (
                "CUDA does not support ", "backend does not support data-dependent shapes",
                "unsupported dynamic CUDA operation ", "unsupported CUDA operation ",
                "unsupported CUDA loop operation ", "unsupported operator ", "tensor exceeds storage limit")):
            raise Unsupported(stderr[-1800:].strip())
        if probe and proc.returncode == 1 and (reason := startup_issue(side, stderr)):
            raise BackendUnavailable(reason)
        # Only the known Hub broadcasting failure may switch to sample-at-a-time ORT.
        match = BROADCAST_ERROR.search(stderr)
        if (match and verify and runtime == "ort" and case["study"] == "hub"
                and case["batch"] > 1 and not policy.get("sequential") and not control):
            policy.update(sequential=True, native_error=match.group().strip())
            return _run(case, side, mode, runs, warmup, work, args, policy)
        raise RuntimeError(f"{side} {mode} exited {proc.returncode}: {stderr[-1800:]}")
    data = json.loads(proc.stdout)
    validate_device(side, data, args)
    if not valid_timing(data, runs):
        raise ValueError(f"Invalid timing from {side}")
    if peak is not None:
        data["memory"] = {"peak_rss_bytes": peak or None, "method": "sampled_5ms",
                          "peak_dedicated_vram_bytes": None}
    if runtime == "ort":
        if device == "metal":
            data["device_source"] = "Dawn wgpuDeviceGetAdapterInfo"
        if backend == "wgpu" and sys.platform == "linux":
            devices = set(re.findall(r'Using "([^"]+)" with driver:', stderr))
            if data["device"] != "Vulkan (verify loader)" or len(devices) != 1:
                raise ValueError(f"Vulkan loader did not identify one ORT device: {sorted(devices)}")
            data["device"] = devices.pop()
            data["device_source"] = "Vulkan loader device creation"
        data["ort_build"] = ort_build(stderr)
        data["execution_batch"] = 1 if policy.get("sequential") else case["batch"]
        data["cpu_fallback_allowed"] = backend == "cuda" or "ORT_WEBGPU_DEFAULTS" in env
        if backend != "cpu" and verify:
            filename, = [l[8:].strip() for l in stderr.splitlines() if l.startswith("profile=")]
            trace = work / Path(filename).name
            try:
                webgpu_trace.consume(trace, data, side, gpu=provider(side))
            except ValueError as exc:
                if str(exc).startswith("Trace has no "):
                    raise Unsupported(str(exc)) from exc
                raise
    else:
        batch, = [l.split("=")[1] for l in stderr.splitlines() if l.startswith("execution_batch=")]
        data["execution_batch"] = int(batch)
        size = data["execution_batch"]
        if size <= 0 or case["batch"] % size or (case.get("native", True) and size != case["batch"]):
            raise ValueError("Steelix did not execute the requested batch jointly")
    if mode == "heap":
        counts = data["allocation_counters"]["heap"]
        counts["runtime_sha256"] = digest(Path(counts.pop("module")))
        if counts["runtime_sha256"] != digest(args.asan):
            raise ValueError("Unexpected heap collector")
        counts["collector"] = heap_counts.COLLECTOR
        heap_counts.counts(counts, runs)
    return data


def profile_errors(case, actual, reference, work):
    """Named tensors may be empty decoder caches or have no batch dimension."""
    clouds = case["study"] == "clouds"
    if list(actual) != list(reference):
        raise ValueError("Output names or order changed")
    if clouds and {k: list(v.shape) for k, v in actual.items()} != PROFILE_MODELS[case["model"]]["outputs"]:
        raise ValueError("Unexpected point cloud outputs")
    rows = []
    for name, y in reference.items():
        x = actual[name]
        if x.shape != y.shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid output for {name}")
        errors = np.abs(x - y)
        exact = clouds and name in ("semantic", "tree_id", "grid", "inverse")
        outside = x != y if exact else ~np.isclose(x, y, rtol=1e-4, atol=1e-4)
        row = dict(name=name, shape=list(x.shape), max_abs=float(errors.max(initial=0)),
                   mean_abs=float(errors.mean(dtype=np.float64)) if errors.size else 0.,
                   outside=int(outside.sum()))
        rows.append(row)
        if case["study"] == "local":
            # Local filenames and output names carry no study-specific semantics.
            continue
        if name == "logits" or (clouds and name in ("masked_scores", "unmasked_scores")) or (
                len(rows) == 1 and case["model"] in ("silero-vad", "magika")):
            def labels(z):
                return z >= .5 if z.shape[-1] == 1 else z.argmax(-1)
            row["changed_decisions"] = int(np.count_nonzero(labels(x) != labels(y)))
        if name == "last_hidden_state":
            mask = other.pooling_mask(case, work)
            row.update(vector_errors(x, y))
            if mask is not None:
                pooled = (np.einsum("bs,bsh->bh", mask, z, dtype=np.float64) for z in (x, y))
                row["min_pooled_cosine"] = min_cosine(*pooled)
        if name == "waveform":
            centered = (z - z.mean(axis=-1, keepdims=True, dtype=np.float64) for z in (x, y))
            row["correlation"] = min_cosine(*centered)
    return rows


def hub_detector(case):
    if case["study"] == "hub":
        return MODELS.get(case["model"], {}).get("detector", {}).get("task")
    return None


def hub_dense_errors(task, actual, expected):
    from benchmark_models import dense_errors

    if task == "objectness":
        # Older heads have one row per anchor. Class confidence includes objectness.
        def decode(rows):
            scores = rows[:, :, 4:5] * rows[:, :, 5:]
            return np.concatenate((rows[:, :, :4], scores), axis=2).transpose(0, 2, 1)

        actual, expected = decode(actual), decode(expected)
        task = "detect"
    outside = ~np.isclose(actual, expected, rtol=1e-4, atol=1e-4)
    return dense_errors(task, actual, expected, outside)


def differences(case, actual, reference, work=None):
    if case["study"] in ("clouds", "other", "local"):
        return profile_errors(case, actual, reference, work)
    if case["study"] == "ultralytics" and any(v.shape[:1] != (case["batch"],) for v in actual.values()):
        raise ValueError("Unexpected Ultralytics batch size")
    task = "segment" if case["study"] == "five" and case["model"] == "yolo26n-seg" else case.get("task")
    results = accuracy.compare(task, actual, reference)
    detector = hub_detector(case)
    if detector:
        shape = (case["batch"], *MODELS[case["model"]]["detector"]["shape"])
        if "output0" not in reference or reference["output0"].shape != shape:
            raise ValueError(f"Expected Hub detector output0 with shape {shape}")
    for row in results:
        name = row["name"]
        x, y = actual[name], reference[name]
        row["mean_abs"] = float(np.mean(np.abs(x - y), dtype=np.float64))
        if "external" in case:
            row.update(vector_errors(x, y))
        if case["model"] == "SpeciesNetv4.0.0a" or name == "label":
            row["changed_decisions"] = int(np.count_nonzero(x.argmax(-1) != y.argmax(-1)))
        if detector and name == "output0":
            row.update(hub_dense_errors(detector, x, y))
        elif case["study"] == "hub" and x.shape[1:] == (300, 6):
            from benchmark_models import detection_errors
            row.update(detection_errors(x, y), **accuracy.detector_matches(x, y))
    return results


def differs(case, check):
    rows = check["outputs"]
    if "external" in case:
        # Match the five-model gate. Intermediate text activations use a
        # vector test. The final embedding must also pass element by element.
        if [r["name"] for r in rows] != ["last_hidden_state", "sentence_embedding"]:
            raise ValueError("Unexpected text outputs")
        return bool(rows[1]["outside"] or any(
            r["outside_vector_tolerance"] or r["min_cosine"] < .9999999 for r in rows))
    return any(row["outside"] or accuracy.decision_changes(row) or row.get("threshold_crossings")
               for row in rows)


def validate(case, work, args, policies, preflight=False):
    checks = {}
    devices = {}
    unsupported = {}
    unavailable = {}
    failures = {}
    reference = None
    args.trial = "verify"
    sides = list(dict.fromkeys(["ort-cpu", *policies]))
    cpu_policy = policies.get('ort-cpu', {})
    for side in sides:
        policy = policies.get(side, cpu_policy)
        if side.startswith("ort-") and case["batch"] > 1 and not case.get("native", True):
            policy["sequential"] = True
        try:
            live = preflight and args.skip_unavailable and not side.endswith("-cpu")
            data = run(case, side, "verify", 1, 1, work, args, policy, live_probe=live)
        except Unsupported as exc:
            if preflight and args.skip_unavailable and not side.endswith("-cpu"):
                failures[side] = str(exc)
                continue
            if case["study"] == "smoke" or side == "ort-cpu":
                raise
            unsupported[side] = str(exc)
            continue
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            if preflight and not side.endswith("-cpu"):
                if isinstance(exc, BackendUnavailable):
                    unavailable[side] = str(exc)
                    continue
                if args.skip_unavailable:
                    failures[side] = str(exc)
                    continue
            if case["study"] == "smoke" or side == "ort-cpu":
                raise
            failures[side] = str(exc)
            continue
        devices[side] = data["device"]
        if side == "ort-cpu":
            reference = reuse.outputs(work, args)
            if case["study"] == "smoke":
                np.testing.assert_allclose(reference["y"], [[10, 12, 14]])
            errors = differences(case, reference, reference, work)
        else:
            errors = reuse.errors(work, args, lambda values: differences(case, values, reference, work))
        checks[side] = {k: v for k, v in data.items() if k not in
                        ("elapsed_ns", "load_ns", "load_first_ns", "latency_ns", "memory", "allocation_counters")}
        checks[side]["outputs"] = errors
    adapter = check_adapter(devices, args.hardware["adapters"], args)
    if getattr(args, "checked", None) and adapter and canonical(adapter["name"]) != canonical(args.checked["name"]):
        raise ValueError("Adapter changed after preflight")
    different = any(differs(case, check) for check in checks.values())
    if different or case["study"] in ("five", "hub"):
        baseline = run(case, "ort-cpu", "verify", 1, 1, work, args, cpu_policy, control=True)
        control = {"source": baseline["source"],
                   "outputs": reuse.errors(work, args, lambda values: differences(case, values, reference, work))}
        control["different"] = differs(case, control)
        checks["ort-cpu-unoptimized"] = control
        different |= control["different"]
    result = dict(adapter=adapter, checks=checks, different=different, reference="ort-cpu",
                  unsupported=unsupported, failures=failures)
    if preflight:
        result["unavailable"] = unavailable
    return result


def application_sides(case, args):
    selected = routes(case, args)
    sides = []
    if "steelix-cpu" in selected:
        sides.append("steelix-cpu")
    if f"steelix-{API.lower()}" in selected:
        sides.append("steelix-wgpu")
    # The stock application supplies the reference for each selected adapter.
    return ["cpu", *sides] if sides else []


def application(case, cache, work, args):
    sides = application_sides(case, args)
    if not sides:
        return {}
    folder = args.bundle / "applications"
    graph = work / (case["model"] + ".onnx")
    link(cache / case["app"], graph)
    names = ("boats", "zidane", "bus") if case["model"].endswith("-obb") else ("bus", "zidane", "boats")
    photos = [folder / (names[i % 3] + ".jpg") for i in range(case["batch"])]
    result = {}
    for side in sides:
        exe = folder / (("stock" if side == "cpu" else "adapter") + EXE)
        binaries = reuse.identity(args, exe, side)
        images = [args.build["files_sha256"][f"applications/{p.name}"] for p in photos]
        key = reuse.fingerprint(dict(graph=case["app"], images=images, side=side, hardware=args.hardware,
                                     binaries=binaries, reference=result.get("cpu", {}).get("answers"),
                                     cpu_isa=args.cpu_isa if side == "steelix-cpu" else None))
        row = reuse.load(args, key)
        if row is None:
            if key in args.reported_passes:
                raise ValueError(f"Restore the missing application cache for {side} before continuing")
            proc, _ = run_child([exe, graph, side, work / side, "fixed", *photos],
                                child_env(folder, side, args.cpu_isa), work)
            if proc.returncode:
                raise RuntimeError(proc.stderr.decode("utf8", "replace")[-1200:])
            row = json.loads(proc.stdout.splitlines()[-1])
            row["source"] = dict(reuse.source(args, binaries), pass_id=key)
            if side == "steelix-cpu":
                check_cpu_isa(row, args.cpu_isa)
            if row["batch"] != case["batch"] or (side == "steelix-wgpu" and API not in row["provider"]):
                raise ValueError("Unexpected application device or batch")
            if side == "cpu":
                row["answers"] = reuse.save_app(args, key, work / side)
            else:
                row["errors"] = compare.compare(work / "cpu", work / side)
                row["different"] = any(v > compare.LIMITS[k] for k, v in row["errors"].items()
                                       if k in compare.LIMITS)
            reuse.save(args, key, row)
        elif side == "cpu":
            reuse.restore_app(args, key, work / side, row["answers"])
        result[side] = row
    return result


def summarize(trials, batch):
    def median(key):
        return statistics.median(t[key] for t in trials) / 1e6

    def percentile(p):
        return statistics.median(sorted(t["latency_ns"])[math.ceil(len(t["latency_ns"]) * p) - 1]
                                 for t in trials) / 1e6

    return dict(inputs_per_second=statistics.median(
                    batch * len(t["latency_ns"]) * 1e9 / t["elapsed_ns"] for t in trials),
                load_ms=median("load_ns"), first_including_load_ms=median("load_first_ns"),
                warm_median_ms=statistics.median(statistics.median(t["latency_ns"]) for t in trials) / 1e6,
                p95_ms=percentile(.95), p99_ms=percentile(.99))


def settings(case, args):
    trials, runs, warmup = DEFAULTS[case["study"]][:3]
    return dict(trials=args.trials or trials, runs=args.runs or runs,
                warmup=args.warmup or warmup, threads=args.threads)


def ratios_for(measurements, checks=None):
    # A provider trace with CPU computation is a mixed-device run.
    if checks:
        measurements = {side: data for side, data in measurements.items()
                        if not checks[side].get("cpu_ops")}
    ratios = {}
    for api in ("cpu", API.lower(), "cuda", "d3d12"):
        steelix = "steelix-vulkan" if api == "d3d12" else "steelix-" + api
        if steelix in measurements and "ort-" + api in measurements:
            ratios[f"{steelix}/ort-{api}"] = (measurements[steelix]["summary"]["inputs_per_second"] /
                                              measurements["ort-" + api]["summary"]["inputs_per_second"])
    if "steelix-vulkan/ort-d3d12" in ratios and "steelix-vulkan/ort-vulkan" in ratios:
        ratios["steelix-vulkan/faster-ort-gpu"] = min(v for k, v in ratios.items() if k.startswith("steelix-vulkan"))
    return ratios


def complete(result, args):
    """Only reuse the selected backends with all requested trials and separate passes."""
    case = result["case"]
    expected = settings(case, args)
    sides = set(routes(case, args))
    try:
        data = result["measurements"]
        if (result.get("unsupported") or result.get("failures") or set(data) != sides or result["settings"] != expected
                or type(result["different"]) is not bool
                or not result["checks"]["ort-cpu"]["outputs"]):
            return False
        devices = {s: result["checks"][s]["device"] for s in sides}
        if check_adapter(devices, args.hardware["adapters"], args) != result["adapter"]:
            return False
        if "app" in case:
            app = result["application"]
            if set(app) != set(application_sides(case, args)) or any(
                    row["batch"] != case["batch"] for row in app.values()):
                return False
            if "steelix-cpu" in app:
                check_cpu_isa(app["steelix-cpu"], args.cpu_isa)
        if "photo_feed" in case and not sides <= result["photo_check"]["checks"].keys():
            return False
        for side, values in data.items():
            check = result["checks"][side]
            validate_device(side, check, args)
            if side == "steelix-cpu" and "app" in case and result["application"][side]["cpu_isa"] != check["cpu_isa"]:
                return False
            trials = values["timing"]
            if not check["outputs"] or len(trials) != expected["trials"]:
                return False
            passes = [*trials, *values.get("cold", [])]
            passes.extend(values[k] for k in ("memory", "allocations", "heap") if k in values)
            if "photo_feed" in case:
                passes.append(result["photo_check"]["checks"][side])
            if any(row.get(k) != check.get(k) for row in passes for k in EXECUTION_FIELDS):
                return False
            if side.startswith("ort-") and side != "ort-cpu":
                webgpu_trace.validate(check, side, gpu=provider(side))
            if not all(valid_timing(trial, expected["runs"]) for trial in trials):
                return False
            if values["summary"] != summarize(trials, case["batch"]):
                return False
            if not args.timing_only:
                memory_runs, alloc_runs = DEFAULTS[case["study"]][3:]
                if not valid_timing(values["memory"], memory_runs) or not values["memory"]["memory"]:
                    return False
                counters = values["allocations"]["allocation_counters"]
                if not valid_timing(values["allocations"], alloc_runs) or any(
                        type(counters[k]) is not int or counters[k] < 0
                        for k in ("allocations", "deallocations", "reallocations", "bytes_allocated")):
                    return False
                if args.asan and not heap_counts.counts(values["heap"]["allocation_counters"]["heap"], alloc_runs):
                    return False
        return result["throughput_ratios"] == ratios_for(data, result["checks"])
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError):
        return False


def measure(case, work, args, index, verify_only=False, preflight=False):
    sides = routes(case, args)
    policies = {s: {} for s in sides}
    report = validate(case, work, args, policies, preflight)
    report["execution"] = policies
    if verify_only:
        return report
    failures = report["failures"]
    sides = [s for s in sides if s not in report["unsupported"] and s not in failures]
    defaults = DEFAULTS[case["study"]]
    config = report["settings"] = settings(case, args)
    report["missing"] = []
    measurements = report["measurements"] = {s: {"timing": []} for s in sides}

    def sample(side, mode, n, shader=None):
        count = (1 if mode == "timing" else 3) if shader else config["warmup"]
        if side in failures:
            return None
        try:
            return run(case, side, mode, n, count, work, args, policies[side], shader=shader,
                       verified=report["checks"][side])
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            failures[side] = str(exc)
            return None

    for trial in range(config["trials"]):
        for side in order(sides, index + trial):
            args.trial = f"timing-{trial}"
            if data := sample(side, "timing", config["runs"]):
                measurements[side]["timing"].append(data)
    if failures:
        # Keep every completed trial even if a later worker process fails.
        report["partial_trials"] = {s: measurements.pop(s)["timing"] for s in failures if s in measurements}
        sides = list(measurements)
    for side, data in measurements.items():
        data["summary"] = summarize(data["timing"], case["batch"])
    report["throughput_ratios"] = ratios_for(measurements, report["checks"])
    if args.timing_only:
        return report

    for mode, n in (("memory", defaults[3]), ("allocations", defaults[4]), ("heap", defaults[4])):
        if mode == "heap" and not args.asan:
            report["missing"].append("Windows heap: no matching MSVC AddressSanitizer runtime")
            continue
        for side in order(sides, index):
            args.trial = mode
            data = sample(side, mode, n)
            if data is None:
                continue
            measurements[side][mode] = data
            if mode == "memory":
                memory = data["memory"] or {}
                if not memory.get("peak_rss_bytes"):
                    report["missing"].append(f"{side} peak RAM")
                if not side.endswith("-cpu") and not memory.get("peak_dedicated_vram_bytes"):
                    report["missing"].append(f"{side} peak VRAM")
    if case["study"] == "ultralytics" and report["adapter"] and API == "Metal":
        report["missing"].append("Metal cold shader cache: no isolated driver cache")
    if case["study"] == "ultralytics" and report["adapter"] and API == "Vulkan":
        for side in (s for s in sides if s.endswith("-vulkan")):
            cold = []
            for i, mode in enumerate(("timing", "timing", "timing", "memory")):
                with tempfile.TemporaryDirectory(dir=work) as tmp:
                    args.trial = f"cold-{i}"
                    data = sample(side, mode, 1 if mode == "timing" else 10, Path(tmp))
                    if data is None:
                        break
                    if not data["shader_cache_bytes"]:
                        report["missing"].append(f"{side} empty shader cache: no verified writes")
                        break
                    cold.append(data)
            else:
                measurements[side]["cold"] = cold
    return report
