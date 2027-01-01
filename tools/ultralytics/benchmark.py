"""Run one native process per pass. The two runtimes share a graph and FP32 input file."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import lru_cache
import gzip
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
    from .prepare import BATCHES, CACHE, HERE, MODELS, REPO, REVISION, digest, runtime_digest
    from .records import COLD, PASSES, SIDES, reusable, unsupported, validate_outputs, validate_run
else:
    import accuracy
    from prepare import BATCHES, CACHE, HERE, MODELS, REPO, REVISION, digest, runtime_digest
    from records import COLD, PASSES, SIDES, reusable, unsupported, validate_outputs, validate_run

sys.path.insert(0, str(HERE.parent))
import heap_counts
from benchmark_io import read_outputs
from benchmark_performance import WEBGPU_BUILD_CACHE, UnsupportedGpu, build, launch
from study import THREADS, host_identity
import webgpu_trace

BACKENDS = (*SIDES, "ort-d3d12")
MODES = tuple(PASSES)
PUBLISHED = REPO / "docs/ultralytics.json.gz"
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


def binaries(root, dawn, *, need_vulkan=True):
    """Rebuild Steelix in isolation once the ONNX Runtime runners are installed."""
    stock, vulkan = root / "raw-stock", root / "raw-vulkan"
    for folder in (stock, vulkan):
        folder.mkdir(parents=True, exist_ok=True)
    existing = any(path.is_file() for folder in (stock, vulkan) for path in folder.glob("ort-*.exe"))
    source = runtime_digest()
    files = build(cache=WEBGPU_BUILD_CACHE, steelix_only=existing)
    for (runtime, _), file in files.items():
        if runtime != "msvc":
            shutil.copy2(file, stock / file.name)
    if not existing:
        for file in files["ort", "timing"].parent.glob("*.dll"):
            if not (stock / file.name).exists():
                shutil.copy2(file, stock / file.name)
    if need_vulkan:
        for file in stock.glob("ort-*.exe"):
            if not (vulkan / file.name).exists():
                shutil.copy2(file, vulkan / file.name)
    library = vulkan / "webgpu_dawn.dll"
    if not library.exists():
        shutil.copy2(dawn, library)
    elif dawn.is_file() and digest(library) != digest(dawn):
        raise ValueError("The Vulkan library changed. Keep the original --dawn or choose a separate --bin.")
    if source != runtime_digest():
        raise ValueError("Steelix changed during the benchmark build")
    write(root / "steelix-build.json", dict(runtime=source, revision=runtime_revision(), binaries={
        mode: digest(file) for (rt, mode), file in files.items() if rt == "steelix"
    }))


def write(file, data):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(file)


def runner_variant(mode):
    return mode if mode in ("allocations", "heap") else "timing"


def measurement(args, case, side, mode, trial, folder, *, recorded=None):
    runtime = side.split("-")[0]
    kind = "vulkan" if side == "ort-vulkan" else "stock"
    lib = args.bin / ("raw-" + kind)
    variant = runner_variant(mode)
    binary = lib / f"{runtime}-{variant}.exe"
    runs, warmup = (args.runs, args.warmup) if mode == "timing" else (args.samples, args.warmup)
    verify = mode == "verify"
    if verify or mode in COLD:
        _, runs, warmup = PASSES[mode]
    dest = folder / f"{side}-{mode}-{trial}.json"
    key = dict(**case, backend=side, mode=mode, trial=trial, threads=THREADS, images=REVISION,
               runs=runs, warmup=warmup, binary=recorded["case"]["binary"] if recorded else sha(binary))
    if runtime == "ort" and args.ort_binaries.get(variant, key["binary"]) != key["binary"]:
        raise ValueError(f"{side} {variant} differs from the recorded ONNX Runtime build")
    key["host"] = args.host
    if mode == "heap":
        key["asan"] = sha(args.asan)
    if verify:
        # The archived WebGPU check and its CPU reference used the same executable.
        key["reference"] = (key["binary"] if recorded and "verify" not in args.passes
                            else sha(args.bin / "raw-stock/ort-timing.exe"))
    return key, binary, dest


def vulkan_controls(path):
    """Keep archived WebGPU trials independent of the Steelix executable."""
    data = json.loads(gzip.decompress(path.read_bytes()))
    models = {}
    for row in data["rows"]:
        case = row["case"]
        if case["backend"] != "ort-vulkan":
            continue
        rows = models.setdefault(case["model"], {})
        key = case["batch"], case["mode"], case["trial"]
        if key in rows:
            raise ValueError(f"Duplicate WebGPU control for {case['model']} {key}")
        rows[key] = row
    if set(models) != {row["case"]["model"] for row in data["rows"]}:
        raise ValueError("Missing WebGPU controls in the published comparison")
    return models


def recorded_vulkan(args, case, dest, archive, mode, trial):
    """A missing or incompatible published pass is never permission to remeasure it."""
    name = case["model"]
    key = case["batch"], mode, trial
    path = dest / f"ort-vulkan-{mode}-{trial}.json"
    local = json.loads(path.read_bytes()) if path.exists() else None
    if name in archive:
        if key not in archive[name]:
            raise ValueError(f"Missing recorded WebGPU control for {name} {key}")
        row = archive[name][key]
    elif local is not None and ("result" in local or unsupported(local)):
        row = local
    else:
        return None

    planned, _, _ = measurement(args, case, "ort-vulkan", mode, trial, dest, recorded=row)
    if row["case"] != planned:
        raise ValueError(f"{name} {key} differs from the recorded WebGPU inputs, host or settings")
    if not unsupported(row):
        result = row["result"]
        validate_run(planned, result)
        if mode == "verify":
            validate_outputs(result["outputs"], case["batch"], case["task"])
            webgpu_trace.validate(result, (name, *key))
        if datetime.fromisoformat(row["utc"]).tzinfo is None:
            raise ValueError(f"Missing WebGPU control date for {name} {key}")
    frozen = dict(row, recorded_control=True)
    if local is not None and dict(local, recorded_control=True) != frozen:
        raise ValueError(f"Conflicting local and published WebGPU controls at {path}")
    if local != frozen:
        write(path, frozen)
    return frozen


def execute(args, key, binary, dest, ref, *, recorded_control=False):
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
                webgpu_trace.consume(info.pop("profile"), info, (name, batch, api))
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
    row = dict(case=key, result=info, utc=datetime.now(timezone.utc).isoformat())
    if recorded_control:
        row["recorded_control"] = True
    write(dest, row)
    return info, ref


def main():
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
    parser.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if __package__:
        from .cases import prepare
    else:
        from cases import prepare

    if all(mode in COLD for mode in args.passes) and not any(s.endswith("-vulkan") for s in args.backends):
        parser.error("Empty shader cache passes need a Vulkan backend")
    args.dir = args.dir.resolve()
    args.bin = (args.bin or args.dir).resolve()
    controls = vulkan_controls(PUBLISHED) if "ort-vulkan" in args.backends else {}
    args.ort_binaries = {}
    for rows in controls.values():
        for (_, mode, _), row in rows.items():
            fingerprint = row["case"]["binary"]
            if args.ort_binaries.setdefault(runner_variant(mode), fingerprint) != fingerprint:
                raise ValueError("Mixed ONNX Runtime builds in the published comparison")
    if args.build:
        need_vulkan = "ort-vulkan" in args.backends and any(name not in controls for name in args.models)
        binaries(args.bin, args.dawn or args.dir / "dawn/build/webgpu_dawn.dll", need_vulkan=need_vulkan)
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
            if "ort-vulkan" in args.backends:
                check = recorded_vulkan(args, case, dest, controls, "verify", 1)
                if check and unsupported(check):
                    print(name, batch, check["error"], flush=True)
                    skipped.add("ort-vulkan")
            for mode in args.passes:
                if mode == "verify":
                    (dest / "control.json").unlink(missing_ok=True)
                ref = None
                check_control = False
                plan = {}
                recorded = {}
                for trial in range(1, (args.trials if mode == "timing" else PASSES[mode][0]) + 1):
                    order = args.backends[::1 if (i + trial) % 2 else -1]
                    if mode == "verify":
                        order = list(dict.fromkeys(["ort-cpu", *order]))
                    for side in order:
                        if side in skipped or (mode in COLD and not side.endswith("-vulkan")):
                            continue
                        if side == "ort-vulkan":
                            row = check if mode == "verify" else recorded_vulkan(args, case, dest, controls, mode, trial)
                            if row is not None:
                                recorded[trial, side] = row["result"]
                                plan[trial, side] = None
                                continue
                        plan[trial, side] = measurement(args, case, side, mode, trial, dest)
                pending = {key: job for key, job in plan.items() if job is not None}
                cached = reusable(pending) if mode != "verify" else {}
                cached.update(recorded)
                for (trial, side), job in plan.items():
                    print(f"{time.monotonic()-start:6.1f}s", name, batch, side, mode, trial, end=" ", flush=True)
                    try:
                        if (trial, side) in cached:
                            info = cached[trial, side]
                        else:
                            # A resumed Vulkan pass has its own trial order, including its remaining calls.
                            separate = side == "ort-vulkan" and bool(recorded)
                            info, ref = execute(args, *job, ref, recorded_control=separate)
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
