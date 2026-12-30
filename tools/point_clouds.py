"""Compare the standalone ONNX graphs on one verified point cloud per call."""

import argparse
import json
import os
import shutil
from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import benchmark_performance as native
import numpy as np
import webgpu_trace
from benchmark_io import checked_outputs, read_outputs
from study import DATA, DIRECTORY, MANIFEST, PROFILE_MODELS, THREADS, digest, hardware_name, host_identity

CLOUDS = DATA / "clouds"
SCHEMA = "steelix-point-clouds-v1"


def prepare(source, name, folder=None):
    spec = PROFILE_MODELS[name]
    sample = MANIFEST["samples"][spec["sample"]]
    graph, path = source / spec["source"], source / sample["file"]
    if digest(path) != sample["sha256"]:
        raise ValueError(f"{path.name} differs from study.json")
    if "array" in sample:
        with np.load(path) as arrays:
            xyz = arrays[sample["array"]][:: sample["stride"]]
    else:
        xyz = np.load(path)
    if (
        xyz.dtype != "<f4"
        or list(xyz.shape) != sample["shape"]
        or not np.isfinite(xyz).all()
    ):
        raise ValueError(f"Unexpected XYZ input in {path.name}")
    folder = folder or CLOUDS / name
    folder.mkdir(exist_ok=True, parents=True)
    native.link_or_copy(graph, folder / "model.onnx")
    xyz.tofile(folder / "input.bin")
    (folder / "input-shape.json").write_text(json.dumps(xyz.shape))
    (folder / "unbatched").touch()
    if (
        digest(folder / "model.onnx") != spec["sha256"]
        or digest(folder / "input.bin") != sample["input_sha256"]
    ):
        raise ValueError(f"Staged {name} graph or input differs from study.json")
    return {
        "model_sha256": spec["sha256"],
        "input_sha256": sample["input_sha256"],
        "shape": sample["shape"],
        "samples": [sample["file"]],
    }


def compare(folder, reference):
    checks = []
    for (name, expected), actual in checked_outputs(folder, reference.items()):
        diff = np.abs(actual - expected)
        if name in {"semantic", "tree_id", "grid", "inverse"}:
            outside = actual != expected
        else:
            outside = ~np.isclose(actual, expected, rtol=1e-4, atol=1e-4)
        check = {
            "name": name,
            "shape": list(actual.shape),
            "max_abs": float(diff.max()),
            "mean_abs": float(diff.mean()),
            "outside_tolerance": int(outside.sum()),
        }
        if name in {"logits", "masked_scores", "unmasked_scores"}:
            check["changed_labels"] = int(
                np.count_nonzero(actual.argmax(-1) != expected.argmax(-1))
            )
        checks.append(check)
    return checks


def verified_runners(cache, probe):
    """Only reuse a complete set of ONNX Runtime executables from one known build."""
    import point_cloud_report as report

    suffix = ".exe" if os.name == "nt" else ""
    modes = ["timing"] if probe else ["timing", "allocations"]
    if not probe and os.name == "nt":
        modes.append("heap")
    for folder in dict.fromkeys((cache, native.BUILD_CACHE, native.CACHE / "ort-webgpu")):
        paths = {("ort", m): folder / "release" / f"ort-{m}{suffix}" for m in modes}
        if not all(path.is_file() for path in paths.values()):
            continue
        hashes = {f"ort-{m}": digest(path) for (_, m), path in paths.items()}
        for path in (report.DATA, native.ROOT / "docs/performance-comparison.json", CLOUDS / "measurements.json"):
            if path.is_file() and any(hashes.items() <= m["binaries"].items() for m in native.read_study(path)["models"]):
                return paths
    return {}


def executables(args, *, stage_webgpu=True):
    os.environ["WGPU_BACKEND"] = "vulkan"
    cache = args.build_dir
    if cache.resolve() == native.BUILD_CACHE.resolve():
        cache = native.WEBGPU_BUILD_CACHE
    verified = verified_runners(cache, args.probe)
    stock = native.build(cache, timing_only=args.probe, steelix_only=bool(verified))
    stock.update({key: exe for key, exe in verified.items() if ("steelix", key[1]) in stock})
    binaries = stock.copy()
    host = host_identity(stock["ort", "timing"].parent)
    host["rust"] = native.command("rustc", "-V")
    if args.dawn_vulkan:
        host.update(ort_webgpu="Vulkan", libraries={"webgpu_dawn.dll": digest(args.dawn_vulkan)})
    if args.dawn_vulkan and stage_webgpu:
        # Only new models need a live WebGPU runner next to the Vulkan library.
        lib = CLOUDS / "vulkan"
        lib.mkdir(exist_ok=True)
        installed = shutil.copy2(args.dawn_vulkan, lib / "webgpu_dawn.dll")
        if digest(installed) != host["libraries"]["webgpu_dawn.dll"]:
            raise ValueError("The staged Vulkan Dawn library changed")
        for key, exe in stock.items():
            if key[0] == "ort":
                binaries[key] = shutil.copy2(exe, lib / exe.name)
                if digest(exe) != digest(binaries[key]):
                    raise ValueError("Different binaries for the two graphics APIs")
    hashes = {f"{rt}-{mode}": digest(path) for (rt, mode), path in binaries.items()}
    return binaries, stock if args.windows_control else None, host, hashes


def validate_device(data, runtime, backend, info, version):
    if runtime == "ort" and data.setdefault("ort_build", version) != version:
        raise ValueError("ORT build changed between passes")
    if info.get("execution_batch", 1) != 1:
        raise ValueError("Expected one cloud per call")
    if backend == "wgpu":
        if runtime == "steelix" and "Vulkan" not in info["device"]:
            raise ValueError("Expected Steelix WGPU Vulkan")
        if "ort_webgpu_control" in data and hardware_name(info["device"]) != data["ort_webgpu_control"]["gpu"]:
            raise ValueError("Steelix selected a different GPU from the archived WebGPU comparison")
        if data["host"].setdefault(runtime + "_gpu", info["device"]) != info["device"]:
            raise ValueError("Selected GPU changed between passes")


def run_route(data, row, runners, mode, count, warmup, reference):
    name = data["model"]
    folder = CLOUDS / name
    runtime, backend = row["runtime"], row["backend"]
    api = row.get("webgpu_api")
    verify = mode == "check"

    def run(kind):
        heap = kind == "heap"
        info, version = native.launch(
            name,
            runners[runtime, kind],
            name,
            backend,
            "timing" if verify else mode,
            count,
            verify,
            cache=CLOUDS,
            require_joint=False,
            warmup=warmup,
            webgpu=api,
            profile=verify and bool(api),
            asan=runners["msvc", "asan"] if heap else None,
        )
        validate_device(data, runtime, backend, info, version)
        return info

    info = run("allocations" if mode == "allocations" else "timing")
    if verify:
        row["device"] = info["device"]
        if api:
            webgpu_trace.consume(info["profile"], row, (name, api))
        if backend == "cpu" and runtime == "ort":
            reference = dict(read_outputs(folder))
            shapes = {k: list(v.shape) for k, v in reference.items()}
            if shapes != PROFILE_MODELS[name]["outputs"]:
                raise ValueError("Unexpected ONNX Runtime CPU outputs")
        row["outputs"] = compare(folder, reference)
        print(
            [(o["name"], o["outside_tolerance"]) for o in row["outputs"]],
            flush=True,
        )
    else:
        row.update(info)
        if mode == "allocations" and ("msvc", "asan") in runners:
            heap = run("heap")["allocation_counters"]["heap"]
            if heap["runtime_sha256"] != data["binaries"]["msvc-asan"]:
                raise ValueError("Unexpected Windows heap collector")
            row["allocation_counters"]["heap"] = heap
        print(round(info["elapsed_ns"] / count / 1e6, 3), "ms", flush=True)
    return reference


def measure(data, args, binaries, windows):
    name = data["model"]
    # Native launch looks up the folder by its final path component. Here
    # that component identifies a cloud, never a batch of independent points.
    reference = None
    for backend in args.backends:
        failed = set()
        passes = [("check", 1)]
        if not args.probe:
            passes += [("timing", args.runs)] * args.trials
            passes += [("memory", args.samples), ("allocations", args.samples)]
        for index, (mode, count) in enumerate(passes):
            verify = mode == "check"
            routes = native.routes(data, binaries, windows, backend, max(0, index - 1))
            if verify and backend == "cpu":
                routes.sort(key=lambda route: route[0] != "ort")
            for runtime, runners, api, dest in routes:
                if (runtime, api) in failed:
                    continue
                row = {"batch": 1, "backend": backend, "runtime": runtime}
                if api:
                    row["webgpu_api"] = api
                if not verify:
                    row.update(
                        model=name, mode=mode, trial=index if mode == "timing" else 1
                    )
                records = dest["checks" if verify else "trials"]
                if api:
                    old = next((r for r in records if row.items() <= r.items()), None)
                    if old is not None:
                        if "error" in old:
                            failed.add((runtime, api))
                        continue
                    if "ort_webgpu_control" in data:
                        recorded = data["ort_webgpu_control"]["binaries"]
                        current = ort_binaries(data)
                        if any(recorded[k] != current[k] for k in recorded.keys() & current.keys()):
                            raise ValueError(f"{name} needs the original ONNX Runtime executables to resume")
                        recorded.update(current)
                        row.update(revision=data["revision"], created_utc=data["created_utc"])
                print(
                    name,
                    backend,
                    runtime,
                    api or "",
                    mode,
                    row.get("trial", ""),
                    end=" ",
                    flush=True,
                )
                try:
                    reference = run_route(
                        data, row, runners, mode, count, args.warmup, reference
                    )
                except native.UnsupportedGpu as exc:
                    print(exc, flush=True)
                    row["error"] = str(exc)
                    failed.add((runtime, api))
                records.append(row)
                if api:
                    checkpoint_webgpu(data)


def complete(data):
    """Retry the whole model if any scheduled route or pass failed."""
    method = data["methodology"]
    passes = []
    if not method["probe"]:
        passes = [("timing", i + 1) for i in range(method["repeats"])]
        passes.extend([("memory", 1), ("allocations", 1)])
    primary = [(b, r) for b in method["backends"] for r in native.RUNTIMES]
    series = [(data, primary)]
    if method["windows_control"]:
        series.append((data["windows_webgpu"], [("wgpu", "ort")]))
    for record, routes in series:
        checks, trials = record["checks"], record["trials"]
        if Counter((c["backend"], c["runtime"]) for c in checks) != Counter(routes):
            return False
        for c in checks:
            if "error" in c:
                if c["error"] != webgpu_trace.UNSUPPORTED or (c["backend"], c["runtime"]) != ("wgpu", "ort"):
                    return False
                routes.remove(("wgpu", "ort"))
        if any("error" in t for t in trials):
            return False
        actual = Counter(
            (t["backend"], t["runtime"], t["mode"], t["trial"]) for t in trials
        )
        if actual != Counter((*route, *step) for route in routes for step in passes):
            return False
    return True


def ort_binaries(data):
    return {k: v for k, v in data["binaries"].items() if k.startswith("ort-") or k == "msvc-asan"}


def webgpu_record(data):
    """Keep the original WebGPU checks, including explicit unsupported results."""
    record = dict(data)
    for key in ("checks", "trials"):
        record[key] = [row for row in data[key] if (row["runtime"], row["backend"]) == ("ort", "wgpu")]
    return record


def webgpu_history(out, names):
    import point_cloud_report as report

    if not report.DATA.is_file():
        raise FileNotFoundError(f"Restore {report.DATA} before scheduling new WebGPU measurements")
    history = {name: [] for name in names}
    paths = [report.DATA, out, CLOUDS / "measurements.json", CLOUDS / "probe.json"]
    paths.extend(CLOUDS / name / "webgpu.json" for name in names)
    for path in dict.fromkeys(paths):
        if not path.is_file():
            continue
        raw = json.loads(path.read_bytes())
        models = raw["models"]
        if raw["schema"] != SCHEMA or len({m["model"] for m in models}) != len(models):
            raise ValueError(f"Invalid point cloud history in {path}")
        for model in models:
            if model["model"] in history and "wgpu" in model["methodology"]["backends"]:
                history[model["model"]].append(webgpu_record(model))
    return history


def restore_webgpu(data, candidates):
    """A changed Steelix build does not invalidate a measured WebGPU route."""
    import point_cloud_report as report
    from iteration_cache import ENVIRONMENT, HOST_FIELDS

    name, host, method = data["model"], data["host"], data["methodology"]
    dll = "webgpu_dawn.dll"
    outputs = report.check_inputs(data, PROFILE_MODELS[name])
    for api in ("vulkan", "d3d12") if method["windows_control"] else ("vulkan",):
        windows = api == "d3d12"
        target = data["windows_webgpu"] if windows else data
        available = [(old, old.get("windows_webgpu") if windows else old) for old in candidates]
        available = [(old, route) for old, route in available if route and route["checks"]]
        if windows and not available:
            continue
        # A completed study takes priority over a probe or interrupted local run.
        available.sort(key=lambda item: method["repeats"] + 2 if "error" in item[1]["checks"][0]
                       else len(item[1]["trials"]), reverse=True)
        for old, saved in available:
            prior = old["host"]
            if (old["model"] != name or old["inputs"] != data["inputs"]
                    or any(host[k] != prior[k] for k in HOST_FIELDS)
                    or any(k in os.environ for k in ENVIRONMENT["wgpu"])
                    or prior.get("ort_webgpu") != "Vulkan" or host.get("ort_webgpu") != "Vulkan"
                    or prior["libraries"][dll] != host["libraries"][dll]
                    or any(method[k] != old["methodology"][k] for k in ("batch_sizes", "precision", "threads", "warmup"))):
                continue
            if windows and (saved.get("api") != "D3D12" or any(
                saved["libraries"].get(k) != target["libraries"].get(k) for k in (dll, "dxcompiler.dll")
            )):
                continue
            break
        else:
            raise ValueError(f"{name} has no compatible {api} control. Check inputs, host, libraries and settings.")
        check, = saved["checks"]
        trials = saved["trials"]
        if (any(r.get("webgpu_api") != api or (r["runtime"], r["backend"]) != ("ort", "wgpu")
                for r in [check, *trials]) or any("error" in r for r in trials)
                or "error" in check and check["error"] != webgpu_trace.UNSUPPORTED):
            raise ValueError(f"Invalid {api} control for {name}")
        report.check_outputs(check, outputs)
        report.measurements(old, "windows" if windows else "ort", check, trials, [], partial=True)
        if trials and not method["probe"] and any(
            method[k] != old["methodology"][k] for k in ("repeats", "runs", "samples")
        ):
            raise ValueError(f"Changed WebGPU measurement settings for {name}")
        control = old.get("ort_webgpu_control") or {
            "created_utc": old["created_utc"], "revision": old["revision"],
            "gpu": hardware_name(prior["steelix_gpu"]),
            "binaries": ort_binaries(old),
        }
        data.setdefault("ort_webgpu_control", deepcopy(control))
        if data.setdefault("ort_build", old["ort_build"]) != old["ort_build"]:
            raise ValueError("Archived WebGPU builds differ")
        if "ort_gpu" in prior:
            host["ort_gpu"] = prior["ort_gpu"]
        target["checks"].append(deepcopy(check))
        if not method["probe"]:
            target["trials"].extend(deepcopy(trials))
    print(name, "reusing ONNX Runtime WebGPU from", data["ort_webgpu_control"]["created_utc"], flush=True)


def checkpoint_webgpu(data):
    """Keep accepted WebGPU passes even when the next invocation selects fewer routes."""
    path = CLOUDS / data["model"] / "webgpu.json"
    record = webgpu_record(data)
    if path.exists():
        old, = native.read_study(path)["models"]
        if "windows_webgpu" in old:
            record.setdefault("windows_webgpu", old["windows_webgpu"])
        if record["methodology"]["probe"] and not old["methodology"]["probe"]:
            record["methodology"] = old["methodology"]
            record["trials"] = old["trials"]
    save(path, [record])


def save(path, records):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"schema": SCHEMA, "models": list(records)}, allow_nan=False) + "\n")
    tmp.replace(path)


def main(argv=None):
    import point_cloud_report as report
    from iteration_cache import ENVIRONMENT

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, default=DIRECTORY / "models", help="ONNX graphs and samples"
    )
    p.add_argument("--models", nargs="+", choices=PROFILE_MODELS, default=list(PROFILE_MODELS))
    p.add_argument(
        "--prepare", action="store_true", help="Only stage graphs and inputs"
    )
    p.add_argument("--probe", action="store_true", help="Only check native outputs")
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--dawn-vulkan", type=Path)
    p.add_argument(
        "--windows-control",
        action="store_true",
        help="Include Direct3D 12 in the final study",
    )
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument(
        "--samples", type=int, default=5, help="Calls per memory or allocation pass"
    )
    p.add_argument("--build-dir", type=Path, default=native.WEBGPU_BUILD_CACHE)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--resume", action="store_true", help="Reuse complete paired models in --output"
    )
    args = p.parse_args(argv)
    if args.output and args.output.resolve() == report.DATA.resolve():
        p.error("Choose a local output to keep the published WebGPU controls intact")
    if not (args.prepare or args.cpu_only) and any(k in os.environ for k in ENVIRONMENT["wgpu"]):
        p.error("Unset graphics adapter overrides before comparing WebGPU controls")
    if min(args.runs, args.warmup, args.trials, args.samples) < 1:
        p.error("Counts must be positive")
    if not (args.prepare or args.cpu_only or args.dawn_vulkan):
        p.error("GPU measurements need --dawn-vulkan")
    if args.windows_control and (
        os.name != "nt" or args.cpu_only or not args.dawn_vulkan
    ):
        p.error("--windows-control needs Windows and matched Vulkan")
    args.backends = ["cpu"] if args.cpu_only else ["cpu", "wgpu"]
    args.build_dir = args.build_dir.resolve()
    inputs = {name: prepare(args.source, name) for name in args.models}
    if args.prepare:
        return
    out = args.output or CLOUDS / ("probe.json" if args.probe else "measurements.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    history = {} if args.cpu_only else webgpu_history(out, inputs)
    needs_vulkan = any(not records or any(
        not args.probe and old["checks"] and "error" not in old["checks"][0] and len(old["trials"]) < args.trials + 2
        for old in records
    ) for records in history.values())
    binaries, windows, host, hashes = executables(args, stage_webgpu=needs_vulkan)
    protocol = {
        "repeats": args.trials,
        "runs": args.runs,
        "warmup": args.warmup,
        "samples": args.samples,
        "threads": THREADS,
        "batch_sizes": [1],
        "precision": "FP32",
        "backends": args.backends,
        "probe": args.probe,
        "windows_control": bool(windows),
    }
    revision = native.command("git", "rev-parse", "HEAD")
    if native.command("git", "status", "--porcelain", "--", "src", "Cargo.toml"):
        revision = None
    common = {"binaries": hashes, "methodology": protocol, "revision": revision}
    if windows:
        libraries = host_identity(windows["ort", "timing"].parent)["libraries"]
        if libraries.get("webgpu_dawn.dll") == host["libraries"].get("webgpu_dawn.dll"):
            raise ValueError(
                "The Vulkan and D3D12 paths must use different Dawn libraries"
            )
    saved = {}
    if args.resume and out.exists():
        old = json.loads(out.read_bytes())
        if old["schema"] != SCHEMA:
            raise ValueError("Different measurement schema")
        for item in old["models"]:
            if (
                any(item[k] != v for k, v in common.items())
                or any(item["host"][k] != v for k, v in host.items())
                or windows
                and item["windows_webgpu"]["libraries"] != libraries
            ):
                if not args.cpu_only:
                    continue
                raise ValueError(
                    "Benchmark build, machine or protocol changed. Use a fresh --output."
                )
            saved[item["model"]] = item
    for name, case in inputs.items():
        previous = saved.get(name)
        if previous and previous["inputs"] == {"1": case} and complete(previous):
            print(name, "reused", flush=True)
            continue
        data = dict(
            **common,
            model=name,
            host=host.copy(),
            inputs={"1": case},
            created_utc=datetime.now(UTC).isoformat(),
            checks=[],
            trials=[],
        )
        if windows:
            data["windows_webgpu"] = {
                "libraries": libraries,
                "api": "D3D12",
                "checks": [],
                "trials": [],
            }
        if history.get(name):
            restore_webgpu(data, history[name])
        measure(data, args, binaries, windows)
        saved[name] = data
        save(out, saved.values())
    print(out)


if __name__ == "__main__":
    main()
