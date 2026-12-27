"""Compare the standalone ONNX graphs on one verified point cloud per call."""

import argparse
import json
import os
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import benchmark_performance as native
import numpy as np
import webgpu_trace
from benchmark_io import checked_outputs, read_outputs
from study import DIRECTORY, MANIFEST, PROFILE_MODELS, ROOT, THREADS, digest, host_identity

CLOUDS = ROOT / "target/clouds"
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


def executables(args):
    os.environ["WGPU_BACKEND"] = "vulkan"
    stock = native.build(args.build_dir, timing_only=args.probe)
    binaries = stock.copy()
    host = host_identity(args.build_dir / "release")
    host["rust"] = native.command("rustc", "-V")
    if args.dawn_vulkan:
        # A shared Cargo target may contain many unrelated development builds.
        lib = CLOUDS / "vulkan"
        lib.mkdir(exist_ok=True)
        shutil.copy2(args.dawn_vulkan, lib / "webgpu_dawn.dll")
        for key, exe in stock.items():
            if key[0] in native.RUNTIMES:
                binaries[key] = shutil.copy2(exe, lib / exe.name)
                if digest(exe) != digest(binaries[key]):
                    raise ValueError("Different binaries for the two graphics APIs")
        host.update(ort_webgpu="Vulkan", libraries=host_identity(lib)["libraries"])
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
            allow_cpu=True,
            asan=runners["msvc", "asan"] if heap else None,
        )
        validate_device(data, runtime, backend, info, version)
        return info

    info = run("allocations" if mode == "allocations" else "timing")
    if verify:
        row.update(
            device=info["device"],
            cpu_fallback_allowed=info["cpu_fallback_allowed"],
        )
        if api:
            trace = Path(info["profile"])
            row.update(webgpu_trace.summarize(json.loads(trace.read_bytes())))
            webgpu_trace.validate(row, (name, api))
            trace.unlink()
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
            if verify:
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
                except (ValueError, RuntimeError, OSError) as exc:
                    if verify and backend == "cpu" and runtime == "ort":
                        raise
                    # Preserve diagnostics locally. Native stderr may include host paths.
                    print(str(exc)[-500:], flush=True)
                    row["error"] = f"{mode} failed"
                    if verify:
                        failed.add((runtime, api))
                dest["checks" if verify else "trials"].append(row)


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
        if any("error" in row for row in checks + trials):
            return False
        if Counter((c["backend"], c["runtime"]) for c in checks) != Counter(routes):
            return False
        actual = Counter(
            (t["backend"], t["runtime"], t["mode"], t["trial"]) for t in trials
        )
        if actual != Counter((*route, *step) for route in routes for step in passes):
            return False
    return True


def main(argv=None):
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
    p.add_argument("--build-dir", type=Path, default=native.CACHE)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--resume", action="store_true", help="Reuse complete paired models in --output"
    )
    args = p.parse_args(argv)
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
    binaries, windows, host, hashes = executables(args)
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
        libraries = host_identity(args.build_dir / "release")["libraries"]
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
        measure(data, args, binaries, windows)
        saved[name] = data
        tmp = out.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"schema": SCHEMA, "models": list(saved.values())}, allow_nan=False
            )
            + "\n"
        )
        tmp.replace(out)
    print(out)


if __name__ == "__main__":
    main()
