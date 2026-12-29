"""Measure selected Steelix models and reuse results from unchanged runners."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import benchmark_load
import benchmark_ort_cuda as supplement
import benchmark_performance as suite
from benchmark_io import save_csv
import iteration_cache as cache
import performance_report as report
import quick
import study


def build(backend, allocations):
    """Build only Steelix. Use an existing executable for the external control."""
    name = "steelix-bench"
    release = suite.BUILD_CACHE / "release"
    exe = release / (name + (".exe" if os.name == "nt" else ""))
    builds = {}
    for mode in (["allocations", "timing"] if allocations else ["timing"]):
        features = [backend] if backend == "cuda" else []
        if mode == "allocations":
            features.append(mode)
        subprocess.run([
            "cargo", "build", "--release", "--locked", "--no-default-features",
            "--manifest-path", "tools/benchmark/Cargo.toml", "--target-dir", suite.BUILD_CACHE,
            "--bin", name, *(["--features", ",".join(features)] if features else []),
        ], cwd=study.ROOT, check=True)
        if mode == "allocations":
            # Cargo replaces the bin on the next build. Keep only the extra allocator build.
            builds[mode] = Path(shutil.copy2(exe, exe.with_name("steelix-iteration-alloc" + exe.suffix)))
        else:
            builds[mode] = exe
    return builds


def host_settings(backend):
    host = study.host_identity(None)
    host.pop("libraries")  # An unrelated provider in the shared build directory can change.
    if backend != "wgpu":
        host.pop("wgpu_backend", None)
    if backend == "cuda":
        host["steelix_gpu"] = supplement.device_zero()
    host["environment"] = {k: os.environ[k] for k in cache.ENVIRONMENT[backend] if k in os.environ}
    if backend != "cpu" and not host["display_drivers"]:
        # Outside Windows the host record has no adapter or driver version.
        command = None
        if backend == "cuda":
            command = ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"]
        elif host["wgpu_backend"] == "vulkan" or (not host["wgpu_backend"] and host["platform"].startswith("Linux")):
            command = ["vulkaninfo", "--summary"]
        try:
            info = subprocess.check_output(command, stderr=subprocess.DEVNULL, timeout=5) if command else b""
        except (OSError, subprocess.SubprocessError):
            info = b""
        if (b"GPU-" if backend == "cuda" else b"driverVersion") in info:
            host["driver_sha256"] = sha256(info).hexdigest()
        else:
            # Unknown drivers cannot establish a match with an earlier invocation.
            host["unverified_driver_run"] = os.urandom(16).hex()
    return host


def measure(job, config, binary, folder, path):
    source, name, batch, backend = job
    mode = config["mode"]
    rows = cache.progress(path, config)

    def run():
        info, _ = suite.launch(name, binary, batch, backend, mode, config["runs"],
                               save=mode == "memory", cache=folder,
                               require_joint=source not in ("hub", "other"))
        return info

    for trial in range(len(rows) + 1, config["repeats"] + 1):
        info, activity = benchmark_load.run(run, gpu=backend != "cpu", threads=study.THREADS)
        if activity["status"] == "possible_conflict":
            raise ValueError(f"{name} batch {batch} was busy twice. Resume when the machine is quiet.")
        rows.append(dict(info, runtime="steelix", backend=backend, model=name, batch=batch,
                         mode=mode, trial=trial, activity=activity))
        if study.digest(binary) != config["binary"]:
            raise ValueError(f"Runner changed while measuring {name}")
        if mode == "timing":
            cache.checkpoint(path, config, rows)
    return rows


def summary(job, results, reuse):
    source, name, batch, backend = job
    timing = results["timing"]
    timed = [report.trial_row(r) for r in timing["trials"]]
    memory = report.trial_row(results["memory"]["trials"][0])
    alloc = report.trial_row(results["allocations"]["trials"][0]) if "allocations" in results else {}
    metrics = report.metrics(timed, memory, alloc)
    low, high = metrics.pop("range")
    metrics.pop("alloc")
    row = timing["trials"][0]
    outputs = results["memory"]["outputs"]
    devices = {(r["device"], r["execution_batch"]) for res in results.values() for r in res["trials"]}
    if len(devices) != 1:
        raise ValueError(f"Device or execution batch changed between passes for {name}")
    return dict(model=name, study=source, batch=batch, runtime="steelix", backend=backend,
                device=row["device"], execution_batch=row["execution_batch"],
                revision=timing["revision"], created_utc=timing["created_utc"],
                binary_sha256=timing["config"]["binary"],
                outputs_passed=results["memory"]["passed"], reused=",".join(reuse),
                outside_tolerance=sum(o.get("outside_tolerance", o.get("outside", 0)) for o in outputs),
                max_abs=max((o["max_abs"] for o in outputs if "max_abs" in o), default=None),
                activity=",".join(sorted({t.get("activity", {}).get("status", "archived")
                                          for res in results.values() for t in res["trials"]})),
                low_inputs_s=low, high_inputs_s=high, rust_allocations_per_call=alloc.get("rust_allocations_per_call"),
                **metrics)


def execute(job, builds, host, revision, args, folder, case, answers, model, reference):
    """Probe only if folder is None. A missing pass then falls back to normal staging."""
    source, name, batch, backend = job
    settings = dict(schema=1, study=source, model=name, batch=batch, backend=backend,
                    host=host, inputs=cache.key(case), reference=reference)
    path = cache.ROOT / source / name / backend / str(batch)
    passes = [("memory", 40, 1), ("timing", args.runs, args.repeats)]
    if "allocations" in builds:
        passes.append(("allocations", 100, 1))
    checks = model.get("ort_cuda", {}).get("checks", [])
    published = any(c["batch"] == batch and c["reference_sha256"] == reference for c in checks)
    results, reuse = {}, []
    for mode, runs, repeats in passes:
        binary, sha = builds["allocations" if mode == "allocations" else "timing"]
        config = dict(settings, mode=mode, runs=runs, repeats=repeats, binary=sha,
                      warmup=suite.WARMUP)
        result = cache.cached(path, config)
        standard = mode != "timing" or (runs, repeats) == (suite.RUNS, suite.TRIALS)
        if not result and published and standard:
            hit = cache.lookup([model], name, backend, batch, host, case, sha, mode)
            if hit:
                _, check, rows = hit
                result = dict(**report.provenance(model, "cuda" if backend == "cuda" else "steelix"), config=config,
                              trials=rows, passed=True, outputs=check["outputs"])
        if result:
            reuse.append(mode)
        elif folder is None:
            return None
        else:
            print(f"{name} | batch {batch} | {backend.upper()} | {mode}", flush=True)
            rows = measure(job, config, binary, folder, path)
            if mode == "memory":
                passed, outputs = quick.check(source, name, batch, folder, case, answers)
            else:
                passed, outputs = results["memory"]["passed"], results["memory"]["outputs"]
            result = cache.store(path, config, revision, passed, outputs, rows)
        results[mode] = result
    return summary(job, results, reuse), results["timing"]["config"]


def run_model(name, source, assets, batches, model, builds, host, revision, args):
    references = quick.reference_dir(source, name)

    def run(batch, case, reference, folder=None, answers=None):
        job = (source, name, batch, args.backend)
        return execute(job, builds, host, revision, args, folder, case, answers, model, reference)

    if model and (hits := cache.cached_suite(model, batches, references, run)):
        yield from hits
        return
    with TemporaryDirectory(dir=cache.ROOT) as tmp:
        folder = Path(tmp)
        cases, answers = quick.prepare(source, name, batches, folder, assets, references=references)
        for batch in batches:
            reference = study.digest(references / str(batch) / f"{name}.ort-cpu.npz")
            yield run(batch, cases[batch], reference, folder, answers[batch])


def published_baseline(row, config, model):
    if (not model or (config["runs"], config["repeats"]) != (suite.RUNS, suite.TRIALS)
            or config["inputs"] != cache.key(model["inputs"][str(row["batch"])])
            or not any(c["batch"] == row["batch"] and c["reference_sha256"] == config["reference"]
                       for c in model.get("ort_cuda", {}).get("checks", []))):
        return None
    backend, batch = row["backend"], row["batch"]
    series = model.get("cuda", {}) if backend == "cuda" else model
    sha = series.get("binaries", {}).get("steelix-timing")
    if not sha or sha == row["binary_sha256"]:
        return None
    passes = []
    for mode in ("timing", "memory"):
        hit = cache.lookup([model], row["model"], backend, batch, config["host"],
                           model["inputs"][str(batch)], sha, mode)
        if not hit or hit[1]["device"] != row["device"]:
            return None
        passes.append([report.trial_row(t) for t in hit[2]])
    rates = report.metrics(passes[0], passes[1][0], {})
    return dict(**report.provenance(model, "cuda" if backend == "cuda" else "steelix"), binary_sha256=sha, **rates)


def compare(row, config, model):
    """Keep the previous passing build for this exact input, device and protocol."""
    comparison = dict(config, device=row["device"], execution_batch=row["execution_batch"])
    comparison.pop("binary")
    pointer = cache.ROOT / "baselines" / (cache.key(comparison) + ".json.gz")
    state = cache.read(pointer) or {}
    last = state.get("latest") or published_baseline(row, config, model)
    same = last and last["binary_sha256"] == row["binary_sha256"]
    prior = state.get("previous") if same else last
    if prior:
        row["previous_revision"] = prior["revision"]
        row["previous_binary_sha256"] = prior["binary_sha256"]
        for key in ("samples_per_second", "median_ms", "p95_ms", "p99_ms", "ram", "vram"):
            if row[key] is not None and prior[key]:
                row["change_" + key + "_pct"] = 100 * (row[key] / prior[key] - 1)
    newer = not last or row["created_utc"] > last.get("created_utc", "")
    if row["outputs_passed"] and not same and newer:
        keys = ("revision", "created_utc", "binary_sha256", "samples_per_second",
                "median_ms", "p95_ms", "p99_ms", "ram", "vram")
        cache.write(pointer, dict(previous=last, latest={key: row[key] for key in keys}))


def show(row):
    name = row["model"]
    status = "passed" if row["outputs_passed"] else "DIFF"
    reused = f" | reused {row['reused']}" if row.get("reused") else ""
    change = ""
    if "change_samples_per_second_pct" in row:
        change = f" ({row['change_samples_per_second_pct']:+.1f}% vs {row['previous_binary_sha256'][:8]})"
    print(f"{name} | {row['backend'].upper()} | batch {row['batch']} | "
          f"{row['samples_per_second']:.1f} inputs/s{change} | {row['median_ms']:.2f} ms median | "
          f"{row['p95_ms']:.2f} ms p95 | {row['p99_ms']:.2f} ms p99 | outputs {status} | "
          f"load check {row['activity']}{reused}", flush=True)


def ort_summary(data, selected, batches, archived):
    rows = []
    for model in data["models"]:
        if model["model"] not in selected:
            continue
        series = model["ort_cuda"]
        for check in series["checks"]:
            batch = check["batch"]
            if batch not in batches:
                continue
            trials = [t for t in series["trials"] if t["batch"] == batch]
            metrics = report.metrics([report.trial_row(t) for t in trials], {}, {})
            low, high = metrics.pop("range")
            metrics.pop("alloc")
            row = dict(model=model["model"], study="suite", batch=batch, runtime="ort", backend="ort-cuda",
                       device=series["device"], revision=series["revision"], created_utc=series["created_utc"],
                       binary_sha256=series["binary_sha256"],
                       reused="timing" if (model["model"], batch) in archived else "",
                       outputs_passed=check["outputs_valid"], outside_tolerance=sum(
                           o["outside_tolerance"] for o in check["outputs"]),
                       max_abs=max(o["max_abs"] for o in check["outputs"]),
                       activity=",".join(sorted({t["activity"]["status"] for t in trials})),
                       low_inputs_s=low, high_inputs_s=high, **metrics)
            rows.append(row)
            show(row)
    if rows:
        print(save_csv(cache.ROOT / "latest.csv", rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", help="Model names as in quick.py")
    parser.add_argument("--batches", nargs="+", type=int, choices=study.BATCHES, default=[1])
    parser.add_argument("--backend", choices=("cuda", "wgpu", "cpu", "ort-cuda"), default="cuda")
    parser.add_argument("--study", choices=quick.SOURCES)
    parser.add_argument("--dir", type=Path, help="Local Ultralytics or prepared Hub samples")
    parser.add_argument("--runs", type=int, default=suite.RUNS)
    parser.add_argument("--repeats", type=int, default=suite.TRIALS)
    parser.add_argument("--allocations", action="store_true", help="Count Rust requests in a separate build")
    parser.add_argument("--runner", type=Path, help="Use an already-built release runner")
    args = parser.parse_args(argv)
    if min(args.runs, args.repeats) < 1:
        parser.error("Use positive --runs and --repeats")
    if args.runner and args.allocations:
        parser.error("Omit --runner to build the separate allocation collector")
    batches = tuple(dict.fromkeys(args.batches))
    selected = {name: quick.select_model(parser, name, batches, args.study, args.dir) for name in args.models}
    ort = args.backend == "ort-cuda"
    if ort and (any(s != "suite" for s, _ in selected.values()) or args.allocations
                or (args.runs, args.repeats) != (suite.RUNS, suite.TRIALS)):
        parser.error("Use README models and the published timing protocol for this mode")
    base = json.loads(cache.PUBLISHED.read_bytes())
    if args.runner and not args.runner.name.startswith("ort-" if ort else "steelix-"):
        parser.error("Use a runner named ort-* or steelix-* matching the selected runtime")
    if ort:
        local = supplement.local_studies()
        if set(selected) - {m["model"] for m in base["models"]}:
            # A new model can have a complete paired study before it reaches the README.
            for path in local:
                if path.is_file():
                    candidate = suite.read_study(path)
                    if tuple(m["model"] for m in candidate["models"]) == suite.MODELS:
                        base = supplement.attach_controls(candidate, base)
                        break
            else:
                parser.error("Measure the paired suite before adding CUDA controls for new models")
        base = supplement.recorded_controls(base, selected, batches, local)
        covered = supplement.covers(base, selected, batches)
        archived = {(m["model"], c["batch"]) for m in base["models"]
                    for c in m.get("ort_cuda", {}).get("checks", [])}
        if args.runner or not covered:
            runner = args.runner or supplement.RUNNER
            if not runner.is_file():
                parser.error("Use --runner with an existing ONNX Runtime CUDA executable")
            expected = next((m["ort_cuda"]["binary_sha256"] for m in base["models"] if "ort_cuda" in m), None)
            if expected and study.digest(runner) != expected:
                parser.error("The runner differs from the published ONNX Runtime CUDA build")
            if not covered:
                base = supplement.measure(base, runner.resolve(), supplement.DEFAULT, selected, batches)
        ort_summary(base, selected, batches, archived)
        return 0
    binaries = ({"timing": args.runner.resolve(strict=True)} if args.runner else
                build(args.backend, args.allocations))
    revision = "external" if args.runner else suite.command("git", "rev-parse", "HEAD")
    host = host_settings(args.backend)
    builds = {mode: (exe, study.digest(exe)) for mode, exe in binaries.items()}
    cache.ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    models = {model["model"]: model for model in base["models"]}
    for name, (source, assets) in selected.items():
        model = models.get(name, {}) if source == "suite" else {}
        for result, config in run_model(name, source, assets, batches, model, builds, host, revision, args):
            compare(result, config, model)
            show(result)
            rows.append(result)
            summary_path = save_csv(cache.ROOT / "latest.csv", rows)
    print(summary_path)
    return int(any(not row["outputs_passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
