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
from benchmark_io import read_outputs, valid_timing
from benchmark_performance import vector_errors
import heap_counts
from study import BROADCAST_ERROR, GEMMA, ort_build
from ultralytics import accuracy, compare
import webgpu_trace

EXE = ".exe" if os.name == "nt" else ""
API = "Metal" if sys.platform == "darwin" else "Vulkan"
# Fresh processes, timed calls, warm-ups, memory samples, allocation samples.
DEFAULTS = {"smoke": (1, 3, 1, 2, 2), "five": (3, 100, 10, 40, 100),
            "hub": (5, 5, 2, 10, 10), "ultralytics": (5, 20, 3, 10, 10)}
ENV_FLAGS = ("STEELIX_BENCH_CPU_ISA", "SAVE_OUTPUTS", "ORT_PROFILE_PATH", "ORT_ALLOW_CPU_FALLBACK", "ORT_CPU_NO_OPT",
             "ORT_SEQUENTIAL", "ORT_WEBGPU_API", "ASAN_OPTIONS", "ASAN_WIN_CONTINUE_ON_INTERCEPTION_FAILURE",
             "VK_LOADER_DEBUG", "BENCH_VERIFY_VULKAN_LOADER")


def routes(case, args):
    sides = ["ort-cpu", "steelix-cpu"] if args.backend != "gpu" else []
    if args.backend != "cpu":
        sides.extend([f"steelix-{API.lower()}", f"ort-{API.lower()}"])
        if args.d3d12 or (os.name == "nt" and case["study"] == "five" and not args.vulkan_only):
            sides.append("ort-d3d12")
    return sides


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


def check_adapter(devices, adapters, args):
    names = {canonical(re.sub(r" \((?:Vulkan(?: HAL)?|Metal)\)$", "", name)) for key, name in devices.items()
             if not key.endswith("-cpu")}
    if not names:
        return None
    if len(names) != 1:
        raise ValueError(f"Different GPU adapters: {devices}")
    matches = [a for a in adapters if canonical(a["name"]) in names]
    if len(matches) != 1:
        raise ValueError(f"Cannot uniquely match the GPU to {API} inventory: {devices}")
    gpu = matches[0]
    if args.expect_gpu and args.expect_gpu.casefold() not in gpu["name"].casefold():
        raise ValueError(f"Expected {args.expect_gpu}, got {gpu['name']}")
    if gpu["type"] == "cpu" or re.search("swiftshader|llvmpipe|lavapipe|basic render", gpu["name"], re.I):
        if not args.allow_software:
            raise ValueError("Software Vulkan device rejected. Use --allow-software only for testing.")
    return gpu


def run_child(cmd, env, work, sample=False):
    # Sample process peak RSS on Linux and macOS only in the dedicated memory pass.
    if not sample or os.name == "nt":
        return subprocess.run(cmd, env=env, cwd=work, capture_output=True, timeout=600), None
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=out, stderr=err)
        peak = 0
        start = time.monotonic()
        try:
            p = psutil.Process(proc.pid)
            while proc.poll() is None:
                if time.monotonic() - start > 600:
                    raise subprocess.TimeoutExpired(cmd, 600)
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
    env["WGPU_BACKEND"] = API.lower()
    if sys.platform == "darwin":
        env["DYLD_LIBRARY_PATH"] = str(folder)
    elif os.name != "nt":
        env["LD_LIBRARY_PATH"] = str(folder) + os.pathsep + env.get("LD_LIBRARY_PATH_ORIG", "")
    return env


def check_cpu_isa(data, requested):
    if (data.get("cpu_isa") not in {"avx512", "avx2", "neon", "generic"}
            or requested == "avx2" and data["cpu_isa"] != requested):
        raise ValueError(f"Unexpected Steelix CPU instructions for --cpu-isa {requested}")


def run(case, side, mode, runs, warmup, work, args, policy, control=False, shader=None):
    runtime, device = side.split("-")
    gpu = device != "cpu"
    verify = mode == "verify"
    variant = mode if mode in ("heap", "allocations") else "timing"
    folder = args.bundle / ("dawn" if os.name == "nt" and side == "ort-vulkan" else "runners")
    exe = folder / f"{runtime}-{variant}{EXE}"
    env = child_env(folder, side, args.cpu_isa)
    env["BENCH_WARMUP"] = str(warmup)
    env["__GL_SHADER_DISK_CACHE_PATH"] = str(shader or args.shaders)
    if mode == "heap":
        env["PATH"] = str(args.asan.parent) + os.pathsep + env["PATH"]
        env["ASAN_OPTIONS"] = "malloc_context_size=1"
    if verify:
        env["SAVE_OUTPUTS"] = "1"
        (work / "outputs.json").unlink(missing_ok=True)
    if control:
        env["ORT_CPU_NO_OPT"] = "1"
    if runtime == "ort":
        if policy.get("sequential"):
            env["ORT_SEQUENTIAL"] = "1"
        if gpu:
            # Dawn selects Metal automatically. Its native worker verifies the
            # selected backend and device directly from the live ORT context.
            if device != "metal":
                env["ORT_WEBGPU_API"] = device
            if sys.platform == "linux":
                env["VK_LOADER_DEBUG"] = "driver"
                env["BENCH_VERIFY_VULKAN_LOADER"] = "1"
            if case["study"] == "ultralytics" or policy.get("allow_cpu") or (
                    case["study"] == "five" and case["model"] in ("dinov3-vits16", GEMMA)):
                env["ORT_ALLOW_CPU_FALLBACK"] = "1"
            if verify:
                env["ORT_PROFILE_PATH"] = "trace"
    worker_mode = {"heap": "allocations", "verify": "timing"}.get(mode, mode)
    cmd = [exe, work, "wgpu" if gpu else "cpu", str(args.threads), str(runs), worker_mode]
    proc, peak = run_child(cmd, env, work, mode == "memory")
    stderr = proc.stderr.decode("utf-8", "replace")
    if proc.returncode:
        if (case["study"] == "hub" and verify and runtime == "ort" and gpu and
                not policy.get("allow_cpu") and "fallback to CPU" in stderr):
            policy["allow_cpu"] = True
            return run(case, side, mode, runs, warmup, work, args, policy)
        # Only the known Hub broadcasting failure may switch to sample-at-a-time ORT.
        match = BROADCAST_ERROR.search(stderr)
        if (match and verify and runtime == "ort" and case["study"] == "hub"
                and case["batch"] > 1 and not policy.get("sequential") and not control):
            policy.update(sequential=True, native_error=match.group().strip())
            return run(case, side, mode, runs, warmup, work, args, policy)
        raise RuntimeError(f"{side} {mode} exited {proc.returncode}: {stderr[-1800:]}")
    data = json.loads(proc.stdout)
    if side == "steelix-cpu":
        check_cpu_isa(data, args.cpu_isa)
    if not valid_timing(data, runs):
        raise ValueError(f"Invalid timing from {side}")
    if peak is not None:
        data["memory"] = {"peak_rss_bytes": peak or None, "method": "sampled_5ms",
                          "peak_dedicated_vram_bytes": None}
    if runtime == "ort":
        if device == "metal":
            if not data["device"].endswith(" (Metal)"):
                raise ValueError("ONNX Runtime did not use Metal")
            data["device_source"] = "Dawn wgpuDeviceGetAdapterInfo"
        if gpu and sys.platform == "linux":
            devices = set(re.findall(r'Using "([^"]+)" with driver:', stderr))
            if data["device"] != "Vulkan (verify loader)" or len(devices) != 1:
                raise ValueError(f"Vulkan loader did not identify one ORT device: {sorted(devices)}")
            data["device"] = devices.pop()
            data["device_source"] = "Vulkan loader device creation"
        data["ort_build"] = ort_build(stderr)
        data["execution_batch"] = 1 if policy.get("sequential") else case["batch"]
        data["cpu_fallback_allowed"] = "ORT_ALLOW_CPU_FALLBACK" in env
        if gpu and verify:
            filename, = [l[8:].strip() for l in stderr.splitlines() if l.startswith("profile=")]
            trace = work / Path(filename).name
            data.update(webgpu_trace.summarize(json.loads(trace.read_bytes())))
            webgpu_trace.validate(data, side)
            trace.unlink()
    else:
        batch, = [l.split("=")[1] for l in stderr.splitlines() if l.startswith("execution_batch=")]
        data["execution_batch"] = int(batch)
        if data["execution_batch"] != case["batch"]:
            raise ValueError("Steelix did not execute the requested batch jointly")
        if gpu and API not in data["device"]:
            raise ValueError(f"Steelix did not use {API}")
    if not gpu and data["device"] != "CPU":
        raise ValueError(f"Unexpected CPU device: {data['device']}")
    if mode == "heap":
        counts = data["allocation_counters"]["heap"]
        counts["runtime_sha256"] = digest(Path(counts.pop("module")))
        if counts["runtime_sha256"] != digest(args.asan):
            raise ValueError("Unexpected heap collector")
        counts["collector"] = heap_counts.COLLECTOR
        heap_counts.counts(counts, runs)
    return data


def differences(case, actual, reference):
    results = accuracy.compare(case.get("task"), actual, reference)
    for row in results:
        name = row["name"]
        x, y = actual[name], reference[name]
        row["mean_abs"] = float(np.mean(np.abs(x - y), dtype=np.float64))
        if "external" in case:
            row.update(vector_errors(x, y))
        if case["model"] == "SpeciesNetv4.0.0a":
            row["changed_decisions"] = int(np.count_nonzero(x.argmax(-1) != y.argmax(-1)))
        if case["study"] == "hub" and x.shape[1:] == (300, 6):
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


def validate(case, work, args, policies):
    checks = {}
    devices = {}
    reference = None
    sides = list(dict.fromkeys(["ort-cpu", *policies]))
    cpu_policy = policies.get('ort-cpu', {})
    for side in sides:
        policy = policies.get(side, cpu_policy)
        if side.startswith("ort-") and case["batch"] > 1 and not case.get("native", True):
            policy["sequential"] = True
        data = run(case, side, "verify", 1, 1, work, args, policy)
        devices[side] = data["device"]
        values = dict(read_outputs(work))
        if case["study"] == "ultralytics" and any(v.shape[:1] != (case["batch"],) for v in values.values()):
            raise ValueError(f"{side} returned an unexpected batch size")
        if side == "ort-cpu":
            reference = values
            if case["study"] == "smoke":
                np.testing.assert_allclose(reference["y"], [[10, 12, 14]])
        errors = differences(case, values, reference)
        checks[side] = {k: v for k, v in data.items() if k not in
                        ("elapsed_ns", "load_ns", "load_first_ns", "latency_ns", "memory", "allocation_counters")}
        checks[side]["outputs"] = errors
    adapter = check_adapter(devices, args.hardware["adapters"], args)
    if getattr(args, "checked", None) and adapter != args.checked:
        raise ValueError("Adapter changed after preflight")
    different = any(differs(case, check) for check in checks.values())
    if different or case["study"] in ("five", "hub"):
        run(case, "ort-cpu", "verify", 1, 1, work, args, cpu_policy, control=True)
        control = {"outputs": differences(case, dict(read_outputs(work)), reference)}
        control["different"] = differs(case, control)
        checks["ort-cpu-unoptimized"] = control
        different |= control["different"]
    return dict(adapter=adapter, checks=checks, different=different, reference="ort-cpu")


def application(case, cache, work, args):
    folder = args.bundle / "applications"
    graph = work / (case["model"] + ".onnx")
    link(cache / case["app"], graph)
    names = ("boats", "zidane", "bus") if case["model"].endswith("-obb") else ("bus", "zidane", "boats")
    photos = [folder / (names[i % 3] + ".jpg") for i in range(case["batch"])]
    result = {}
    for side in ("cpu", "steelix-cpu", "steelix-wgpu"):
        if args.backend == "cpu" and side == "steelix-wgpu":
            continue
        exe = folder / (("stock" if side == "cpu" else "adapter") + EXE)
        proc, _ = run_child([exe, graph, side, work / side, "fixed", *photos],
                            child_env(folder, side, args.cpu_isa), work)
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode("utf8", "replace")[-1200:])
        row = json.loads(proc.stdout.splitlines()[-1])
        if side == "steelix-cpu":
            check_cpu_isa(row, args.cpu_isa)
        if row["batch"] != case["batch"] or (side == "steelix-wgpu" and API not in row["provider"]):
            raise ValueError("Unexpected application device or batch")
        if side != "cpu":
            row["errors"] = compare.compare(work / "cpu", work / side)
            row["different"] = any(v > compare.LIMITS[k] for k, v in row["errors"].items()
                                   if k in compare.LIMITS)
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


def ratios_for(measurements):
    ratios = {}
    for api in ("cpu", API.lower(), "d3d12"):
        if "ort-" + api in measurements:
            steelix = "steelix-cpu" if api == "cpu" else f"steelix-{API.lower()}"
            ratios[f"{steelix}/ort-{api}"] = (measurements[steelix]["summary"]["inputs_per_second"] /
                                              measurements["ort-" + api]["summary"]["inputs_per_second"])
    if "ort-d3d12" in measurements:
        ratios["steelix-vulkan/faster-ort-gpu"] = min(v for k, v in ratios.items() if k.startswith("steelix-vulkan"))
    return ratios


def complete(result, args):
    """Only reuse entire pairs with the requested raw trials and separate passes."""
    case = result["case"]
    expected = settings(case, args)
    sides = set(routes(case, args))
    try:
        data = result["measurements"]
        if (set(data) != sides or result["settings"] != expected or type(result["different"]) is not bool
                or not result["checks"]["ort-cpu"]["outputs"]):
            return False
        if "app" in case:
            app = result["application"]
            check_cpu_isa(app["steelix-cpu"], args.cpu_isa)
            if any(app[s]["batch"] != case["batch"] for s in
                   (["cpu", "steelix-cpu"] if args.backend == "cpu" else ["cpu", "steelix-cpu", "steelix-wgpu"])):
                return False
        if "photo_feed" in case and not result.get("photo_check", {}).get("checks"):
            return False
        for side, values in data.items():
            check = result["checks"][side]
            if side == "steelix-cpu":
                check_cpu_isa(check, args.cpu_isa)
                passes = [values[k] for k in ("memory", "allocations", "heap") if k in values]
                if "photo_feed" in case:
                    passes.append(result["photo_check"]["checks"][side])
                if "app" in case:
                    passes.append(result["application"][side])
                if any(p.get("cpu_isa") != check["cpu_isa"] for p in passes):
                    return False
            trials = values["timing"]
            if not check["outputs"] or len(trials) != expected["trials"]:
                return False
            if side in ("ort-vulkan", "ort-metal", "ort-d3d12"):
                webgpu_trace.validate(check, side)
            for trial in trials:
                if not valid_timing(trial, expected["runs"]) or any(
                        trial.get(k) != check.get(k) for k in ("device", "execution_batch", "ort_build", "cpu_isa")):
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
        return result["throughput_ratios"] == ratios_for(data)
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError):
        return False


def measure(case, work, args, index, verify_only=False):
    sides = routes(case, args)
    policies = {s: {} for s in sides}
    report = validate(case, work, args, policies)
    report["execution"] = policies
    if verify_only:
        return report
    defaults = DEFAULTS[case["study"]]
    config = report["settings"] = settings(case, args)
    report["missing"] = []
    measurements = report["measurements"] = {s: {"timing": []} for s in sides}

    def sample(side, mode, n, shader=None):
        count = (1 if mode == "timing" else 3) if shader else config["warmup"]
        data = run(case, side, mode, n, count, work, args, policies[side], shader=shader)
        for field in ("device", "execution_batch", "ort_build", "cpu_isa"):
            if data.get(field) != report["checks"][side].get(field):
                raise ValueError(f"{side}: {field} changed during measurement")
        return data

    for trial in range(config["trials"]):
        for side in order(sides, index + trial):
            measurements[side]["timing"].append(sample(side, "timing", config["runs"]))
    for side, data in measurements.items():
        data["summary"] = summarize(data["timing"], case["batch"])
    report["throughput_ratios"] = ratios_for(measurements)
    if args.timing_only:
        return report

    for mode, n in (("memory", defaults[3]), ("allocations", defaults[4]), ("heap", defaults[4])):
        if mode == "heap" and not args.asan:
            report["missing"].append("Windows heap: no matching MSVC AddressSanitizer runtime")
            continue
        for side in order(sides, index):
            data = measurements[side][mode] = sample(side, mode, n)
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
            for mode in ("timing", "timing", "timing", "memory"):
                with tempfile.TemporaryDirectory(dir=work) as tmp:
                    data = sample(side, mode, 1 if mode == "timing" else 10, Path(tmp))
                    written = sum(f.stat().st_size for f in Path(tmp).rglob("*") if f.is_file())
                    if not written:
                        report["missing"].append(f"{side} empty shader cache: no verified writes")
                        break
                    cold.append(dict(data, shader_cache_bytes=written))
            else:
                measurements[side]["cold"] = cold
    return report
