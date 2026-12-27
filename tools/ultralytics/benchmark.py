"""Run one native process per pass. The two runtimes share a graph and FP32 input file."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

if __package__:
    from . import accuracy
    from .prepare import BATCHES, CACHE, HERE, MODELS, REVISION, digest, runtime_digest
    from .records import COLD, PASSES, SIDES, reusable, unsupported, validate_run
else:
    import accuracy
    from prepare import BATCHES, CACHE, HERE, MODELS, REVISION, digest, runtime_digest
    from records import COLD, PASSES, SIDES, reusable, unsupported, validate_run

sys.path.insert(0, str(HERE.parent))
import heap_counts
from benchmark_io import read_outputs
from benchmark_performance import CACHE as BUILD_CACHE, UnsupportedGpu, build, launch
from study import THREADS, host_identity
from webgpu_trace import summarize, validate

BACKENDS = (*SIDES, "ort-d3d12")
MODES = tuple(PASSES)
sha = lru_cache(None)(digest)


def runtime_revision():
    """Only credit a Git revision when the compiled runtime matches the checkout."""
    git = ["git", "-C", str(HERE.parents[1])]
    try:
        paths = ["--", "src", "Cargo.toml"]
        if subprocess.check_output([*git, "status", "--porcelain", *paths]):
            return None
        return subprocess.check_output(
            [*git, "log", "-1", "--format=%H", *paths], text=True
        ).strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def binaries(root, dawn):
    """Use one build for the stock and Vulkan variants. Isolate the loader DLLs."""
    source = runtime_digest()
    files = build()
    for kind in ("stock", "vulkan"):
        dest = root / ("raw-" + kind)
        dest.mkdir(parents=True, exist_ok=True)
        for (runtime, _), file in files.items():
            if runtime != "msvc":
                shutil.copy2(file, dest / file.name)
        if kind == "vulkan":
            shutil.copy2(dawn, dest / "webgpu_dawn.dll")
        else:
            for file in (BUILD_CACHE / "release").glob("*.dll"):
                shutil.copy2(file, dest / file.name)
    if source != runtime_digest():
        raise ValueError("Steelix changed during the benchmark build")
    write(root / "steelix-build.json", dict(runtime=source, revision=runtime_revision(), binaries={
        mode: digest(file) for (rt, mode), file in files.items() if rt == "steelix"
    }))


def write(file, data):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(file)


def measurement(args, case, side, mode, trial, folder):
    runtime = side.split("-")[0]
    kind = "vulkan" if side == "ort-vulkan" else "stock"
    lib = args.bin / ("raw-" + kind)
    variant = mode if mode in ("allocations", "heap") else "timing"
    binary = lib / f"{runtime}-{variant}.exe"
    runs, warmup = (args.runs, args.warmup) if mode == "timing" else (args.samples, args.warmup)
    verify = mode == "verify"
    if verify or mode in COLD:
        _, runs, warmup = PASSES[mode]
    dest = folder / f"{side}-{mode}-{trial}.json"
    key = dict(**case, backend=side, mode=mode, trial=trial, threads=THREADS, images=REVISION,
               runs=runs, warmup=warmup, binary=sha(binary))
    key["host"] = args.host
    if mode == "heap":
        key["asan"] = sha(args.asan)
    if verify:
        key["reference"] = sha(args.bin / "raw-stock/ort-timing.exe")
    return key, binary, dest


def skip_gpu(args, case, dest):
    # Cold-cache passes run separately. Only reuse a refusal from the same build and input.
    key, _, path = measurement(args, case, "ort-vulkan", "verify", 1, dest)
    if not path.is_file():
        return False
    row = json.loads(path.read_bytes())
    return row["case"] == key and unsupported(row)


def execute(args, key, binary, dest, ref):
    name, batch, side, mode = key["model"], key["batch"], key["backend"], key["mode"]
    runtime, device = side.split("-")
    gpu = device != "cpu"
    api = device if gpu and runtime == "ort" else None
    verify = mode == "verify"
    work = args.cache / str(batch)
    try:
        # A separate empty driver directory per process also keeps validation
        # and memory sampling from warming the first-use timing pass.
        with TemporaryDirectory(dir=args.cache) if mode in COLD else nullcontext() as empty:
            driver = Path(empty) if empty else None
            info, version = launch(
                name, binary, batch, "wgpu" if gpu else "cpu",
                "allocations" if mode == "heap" else COLD.get(mode, mode),
                key["runs"], verify, cache=args.cache, webgpu=api, profile=verify,
                asan=args.asan if mode == "heap" else None, warmup=key["warmup"],
                shader_cache=driver,
            )
            if driver:
                info["shader_cache_bytes"] = sum(f.stat().st_size for f in driver.rglob("*") if f.is_file())
        if runtime == "ort":
            info.update(ort_build=version, execution_batch=batch)
        validate_run(key, info)
        if verify:
            for k in ("elapsed_ns", "latency_ns", "load_ns", "load_first_ns", "memory", "allocation_counters"):
                del info[k]
            if api:
                trace = Path(info.pop("profile"))
                info.update(summarize(json.loads(trace.read_bytes())))
                validate(info, (name, batch, api))
                trace.unlink()
            got = dict(read_outputs(work))
            if side == "ort-cpu":
                ref = got
            if any(x.shape[0] != batch for x in got.values()):
                raise ValueError("Unexpected output batch")
            info["outputs"] = accuracy.compare(key["task"], got, ref)
        if gpu and runtime == "steelix" and "Vulkan" not in info["device"]:
            raise ValueError(f"Unexpected WGPU device {info['device']}")
    except (RuntimeError, ValueError, OSError) as exc:
        write(dest, dict(case=key, error=str(exc)[-2000:]))
        raise
    write(dest, dict(case=key, result=info, utc=datetime.now(timezone.utc).isoformat()))
    return info, ref


def main():
    if __package__:
        from .cases import prepare
    else:
        from cases import prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--bin", type=Path, help="directory containing raw-stock and raw-vulkan")
    parser.add_argument("--dawn", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--batches", nargs="+", type=int, choices=BATCHES, default=BATCHES)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=SIDES)
    parser.add_argument("--passes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--trials", type=int, default=PASSES["timing"][0])
    parser.add_argument("--runs", type=int, default=PASSES["timing"][1])
    parser.add_argument("--warmup", type=int, default=PASSES["timing"][2])
    parser.add_argument("--samples", type=int, default=PASSES["memory"][1])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if all(mode in COLD for mode in args.passes) and not any(s.endswith("-vulkan") for s in args.backends):
        parser.error("Empty shader cache passes need a Vulkan backend")
    args.dir = args.dir.resolve()
    args.bin = (args.bin or args.dir).resolve()
    if args.build:
        binaries(args.bin, args.dawn or args.dir / "dawn/build/webgpu_dawn.dll")
    if min(args.runs, args.warmup, args.trials, args.samples) < 1:
        parser.error("Use positive counts")
    if "heap" in args.passes:
        args.asan = heap_counts.runtime()
        if not args.asan:
            parser.error("Heap measurements need MSVC x64 AddressSanitizer")
    args.output = (args.output or args.dir / "results").resolve()
    args.cache = args.output / "work"
    os.environ["WGPU_BACKEND"] = "vulkan"
    host = host_identity(args.bin / "raw-stock")
    host["vulkan"] = sha(args.bin / "raw-vulkan/webgpu_dawn.dll")
    args.output.mkdir(exist_ok=True, parents=True)
    file = args.output / "host.json"
    if file.exists() and json.loads(file.read_bytes()) != host:
        raise ValueError("Hardware, drivers or libraries changed. Use a fresh output directory.")
    write(file, host)
    proof = args.bin / "steelix-build.json"
    if proof.is_file():
        write(args.output / proof.name, json.loads(proof.read_bytes()))
    args.host = digest(file)
    failures = 0
    start = time.monotonic()
    for name in args.models:
        i = MODELS.index(name)
        for batch in args.batches:
            case = prepare(args.dir, args.cache, name, batch)
            dest = args.output / name / str(batch)
            dest.mkdir(exist_ok=True, parents=True)
            devices = {}
            skipped = set()
            if "verify" not in args.passes and "ort-vulkan" in args.backends and skip_gpu(args, case, dest):
                skipped.add("ort-vulkan")
            for mode in args.passes:
                if mode == "verify":
                    (dest / "control.json").unlink(missing_ok=True)
                ref = None
                check_control = False
                plan = {}
                for trial in range(1, (args.trials if mode == "timing" else PASSES[mode][0]) + 1):
                    order = args.backends[::1 if (i + trial) % 2 else -1]
                    if mode == "verify":
                        order = list(dict.fromkeys(["ort-cpu", *order]))
                    for side in order:
                        if side in skipped or (mode in COLD and not side.endswith("-vulkan")):
                            continue
                        plan[trial, side] = measurement(args, case, side, mode, trial, dest)
                cached = reusable(plan) if args.resume and mode != "verify" else {}
                for (trial, side), job in plan.items():
                    print(f"{time.monotonic()-start:6.1f}s", name, batch, side, mode, trial, end=" ", flush=True)
                    try:
                        if cached:
                            info = cached[trial, side]
                        else:
                            info, ref = execute(args, *job, ref)
                        identity = (info["device"], info["execution_batch"], info.get("ort_build"))
                        if devices.setdefault(side, identity) != identity:
                            raise ValueError(f"{side} changed device, execution batch or runtime build")
                        if mode == "timing":
                            print(f"{statistics.median(info['latency_ns']) / 1e6:.3f} ms", flush=True)
                        elif mode == "verify":
                            diff = sum(o["outside"] for o in info["outputs"])
                            changes = sum(accuracy.decision_changes(o) for o in info["outputs"])
                            check_control |= bool(diff or changes)
                            failures += bool(diff or changes)
                            print(f"DIFF {diff}, decisions {changes}" if diff or changes else "ok", flush=True)
                        else:
                            print("ok", flush=True)
                    except UnsupportedGpu as exc:
                        print(exc, flush=True)
                        skipped.add(side)
                    except (RuntimeError, ValueError, OSError) as exc:
                        print("ERROR", str(exc)[-400:], flush=True)
                        failures += 1
                        if mode == "verify" and side == "ort-cpu":
                            break
                if check_control:
                    # Identical CPU binary, inputs and threads. Change only graph optimizations.
                    exe = args.bin / "raw-stock/ort-timing.exe"
                    key = dict(**case, host=args.host, binary=sha(exe), threads=THREADS, optimization="disabled")
                    try:
                        _, version = launch(name, exe, batch, "cpu", "timing", 1, True, control=True, cache=args.cache)
                        got = dict(read_outputs(args.cache / str(batch)))
                        checks = accuracy.compare(case["task"], got, ref)
                        write(dest / "control.json", dict(case=key, result=dict(ort_build=version, outputs=checks)))
                    except (RuntimeError, ValueError, OSError) as exc:
                        print(name, batch, "control ERROR", str(exc)[-400:], flush=True)
                        write(dest / "control.json", dict(case=key, error=str(exc)[-2000:]))
                        failures += 1
                del ref
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
