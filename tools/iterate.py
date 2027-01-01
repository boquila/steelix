"""Time selected models, check their outputs and resume from recorded trials."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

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


def checked_trial(job, mode, trial, run, *, quick=False):
    _, name, batch, backend = job
    info, activity = benchmark_load.run(run, gpu=backend != "cpu", threads=study.THREADS, quick=quick)
    if activity["status"] == "possible_conflict":
        raise ValueError(f"{name} batch {batch} was busy twice. Resume when the machine is quiet.")
    return dict(info, runtime="steelix", backend=backend, model=name, batch=batch,
                mode=mode, trial=trial, activity=activity)


def measure(job, config, binary, folder, path):
    source, name, batch, backend = job
    mode = config["mode"]
    short = config.get("quick", False)
    rows = [] if short else cache.progress(path, config)

    def run():
        info, _ = suite.launch(name, binary, batch, backend, mode, config["runs"],
                               save=short or mode == "memory", cache=folder, warmup=config["warmup"],
                               require_joint=source not in ("hub", "other"))
        return info

    for trial in range(len(rows) + 1, config["repeats"] + 1):
        rows.append(checked_trial(job, mode, trial, run, quick=short))
        if study.digest(binary) != config["binary"]:
            raise ValueError(f"Runner changed while measuring {name}")
        # A quick run saves its verification output after the timer stops.
        # It is reusable only once that output has been checked and stored.
        if mode == "timing" and not short:
            cache.checkpoint(path, config, rows)
    return rows


def summary(job, results, reuse):
    source, name, batch, backend = job
    timing = results["timing"]
    timed = [report.trial_row(r) for r in timing["trials"]]
    memory = report.trial_row(results["memory"]["trials"][0]) if "memory" in results else {}
    alloc = report.trial_row(results["allocations"]["trials"][0]) if "allocations" in results else {}
    metrics = report.metrics(timed, memory, alloc)
    low, high = metrics.pop("range")
    metrics.pop("alloc")
    row = timing["trials"][0]
    checked = results.get("memory", timing)
    outputs = checked["outputs"]
    config = timing["config"]
    if config.get("quick"):
        # Both tail percentiles would just repeat the slowest of ten calls.
        metrics.update(p95_ms=None, p99_ms=None)
    devices = {(r["device"], r["execution_batch"]) for res in results.values() for r in res["trials"]}
    if len(devices) != 1:
        raise ValueError(f"Device or execution batch changed between passes for {name}")
    return dict(model=name, study=source, batch=batch, runtime="steelix", backend=backend,
                device=row["device"], execution_batch=row["execution_batch"],
                revision=timing["revision"], created_utc=timing["created_utc"],
                binary_sha256=config["binary"], warmup=config["warmup"],
                runs=config["runs"], repeats=config["repeats"],
                outputs_passed=checked["passed"], reused=",".join(reuse),
                outside_tolerance=sum(o.get("outside_tolerance", o.get("outside", 0)) for o in outputs),
                max_abs=max((o["max_abs"] for o in outputs if "max_abs" in o), default=None),
                activity=",".join(sorted({t.get("activity", {}).get("status", "archived")
                                          for res in results.values() for t in res["trials"]})),
                low_inputs_s=low, high_inputs_s=high, rust_allocations_per_call=alloc.get("rust_allocations_per_call"),
                **metrics)


def execute(job, builds, host, revision, args, folder, case, answers, model, reference, *, short=False):
    """Probe only if folder is None. A missing pass then falls back to normal staging."""
    source, name, batch, backend = job
    settings = dict(schema=1, study=source, model=name, batch=batch, backend=backend,
                    host=host, inputs=cache.key(case), reference=reference)
    path = cache.ROOT / source / name / backend / str(batch)
    passes = ([("timing", quick.RUNS, 1)] if short else
              [("memory", 40, 1), ("timing", args.runs, args.repeats)])
    if "allocations" in builds:
        passes.append(("allocations", 100, 1))
    checks = model.get("ort_cuda", {}).get("checks", [])
    published = any(c["batch"] == batch and c["reference_sha256"] == reference for c in checks)
    results, reuse = {}, []
    for mode, runs, repeats in passes:
        binary, sha = builds["allocations" if mode == "allocations" else "timing"]
        config = dict(settings, mode=mode, runs=runs, repeats=repeats, binary=sha,
                      warmup=suite.WARMUP)
        if short:
            config.update(quick=True, warmup=1)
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
            if short or mode == "memory":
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
        if args.quick:
            # A complete matching study already answers the shorter request.
            full = execute(job, builds, host, revision, args, None, case, None, model, reference)
            if full is not None:
                return full
        return execute(job, builds, host, revision, args, folder, case, answers, model, reference, short=args.quick)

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
    tails = (f"{row['p95_ms']:.2f} ms p95 | {row['p99_ms']:.2f} ms p99" if row["p95_ms"] is not None
             else f"{row['runs']} timed calls")
    print(f"{row['study']}/{name} | {row['backend'].upper()} | batch {row['batch']} | "
          f"{row['samples_per_second']:.1f} inputs/s{change} | {row['median_ms']:.2f} ms median | "
          f"{tails} | outputs {status} | "
          f"load check {row['activity']}{reused}", flush=True)


def ort_summary(source, name, series, check, reused):
    batch = check["batch"]
    trials = [t for t in series["trials"] if t["batch"] == batch]
    memory = series.get("memory", {})
    if "allocations" in series:
        metrics_extra = supplement.allocation_summary(source, series["allocations"], series["warmup"],
                                                      series["binary_sha256"])
    else:
        metrics_extra = {}
    metrics = report.metrics([report.trial_row(t) for t in trials], memory.get("counters", {}), {})
    low, high = metrics.pop("range")
    metrics.pop("alloc")
    outputs = check["outputs"]
    return dict(model=name, study=source, batch=batch, runtime="ort", backend="ort-cuda",
                device=series["device"], revision=series["revision"], created_utc=series["created_utc"],
                binary_sha256=series["binary_sha256"], reused="timing" if reused else "",
                execution_batch=check.get("execution_batch", batch),
                warmup=series.get("warmup", suite.WARMUP), runs=len(trials[0]["latency_ns"]), repeats=len(trials),
                memory_runs=memory.get("runs"), memory_warmup=memory.get("warmup"),
                cuda_nodes=check["provider_nodes"][supplement.PROVIDER],
                cpu_nodes=check["provider_nodes"].get("CPUExecutionProvider", 0),
                outputs_passed=check["outputs_valid"], outside_tolerance=sum(
                    o.get("outside_tolerance", o.get("outside", 0)) for o in outputs),
                max_abs=max((o["max_abs"] for o in outputs if "max_abs" in o), default=None),
                activity=",".join(sorted({t["activity"]["status"] for t in trials})),
                low_inputs_s=low, high_inputs_s=high, **metrics, **metrics_extra)


def ort_rows(parser, args, selected, base):
    """Reuse the published README comparison before looking for a local runner."""
    names = [name for source, name in selected if source == "suite"]
    batches = selected["suite", names[0]][1] if names else ()
    local = supplement.local_studies()
    if set(names) - {m["model"] for m in base["models"]}:
        for path in local:
            if path.is_file():
                candidate = suite.read_study(path)
                if tuple(m["model"] for m in candidate["models"]) == suite.MODELS:
                    base = supplement.attach_controls(candidate, base)
                    break
        else:
            parser.error("Measure the paired suite before adding CUDA controls for new models")
    base = supplement.recorded_controls(base, names, batches, local)
    archived = {(m["model"], c["batch"]) for m in base["models"]
                for c in m.get("ort_cuda", {}).get("checks", [])}
    missing = sum((name, b) not in archived for name in names for b in batches)
    runner = args.runner or supplement.RUNNER
    if not args.plan and (args.runner or missing):
        if not runner.is_file():
            parser.error("Use --runner with an existing ONNX Runtime CUDA executable")
        expected = next((m["ort_cuda"]["binary_sha256"] for m in base["models"] if "ort_cuda" in m), None)
        if expected and study.digest(runner) != expected:
            parser.error("The runner differs from the published ONNX Runtime CUDA build")
        if missing:
            base = supplement.measure(base, runner.resolve(), supplement.DEFAULT, names, batches)
    if not args.plan:
        for model in base["models"]:
            if model["model"] in names:
                series = model["ort_cuda"]
                for check in series["checks"]:
                    batch = check["batch"]
                    if batch in batches:
                        yield ort_summary("suite", model["model"], series, check, (model["model"], batch) in archived)

    others = {key: value for key, value in selected.items() if key[0] != "suite"}
    if others:
        import iteration_cases

        base = supplement.restore_study(base, local)
        anchor = next((m for m in base["models"] if "ort_cuda" in m), None)
        if anchor is None:
            parser.error("Restore the README's ONNX Runtime CUDA results to verify the runner")
        for source, name, series, check, reused in iteration_cases.controls(
                others, anchor, runner, plan=args.plan, diagnostics=args.diagnostics):
            if reused and "memory" in series:
                supplement.validate_memory(source, series["memory"], series["warmup"])
            if args.plan:
                missing += not reused
            else:
                yield ort_summary(source, name, series, check, reused)
    if args.plan:
        total = sum(len(sizes) for _, sizes in selected.values())
        print(f"ONNX Runtime CUDA | {total} cases | {total - missing} recorded | {missing} pending")


def steelix_rows(args, selected, base):
    binaries = ({"timing": args.runner.resolve(strict=True)} if args.runner else
                build(args.backend, args.allocations))
    revision = "external" if args.runner else suite.command("git", "rev-parse", "HEAD")
    host = host_settings(args.backend)
    builds = {mode: (exe, study.digest(exe)) for mode, exe in binaries.items()}
    cache.ROOT.mkdir(parents=True, exist_ok=True)
    models = {model["model"]: model for model in base["models"]}
    for (source, name), (assets, batches) in selected.items():
        model = models.get(name, {}) if source == "suite" else {}
        for result, config in run_model(name, source, assets, batches, model, builds, host, revision, args):
            compare(result, config, model)
            yield result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Model names as in quick.py")
    parser.add_argument("--all", action="store_true", help="Select every supported model in the chosen studies")
    parser.add_argument("--plan", action="store_true", help="List CUDA study work without running anything")
    parser.add_argument("--matched", action="store_true", help="Time Steelix CUDA against recorded CUDA controls")
    parser.add_argument("--revision", help="Source commit of supplied Steelix CUDA runners")
    parser.add_argument("--publish", action="store_true", help="Verify and archive the complete saved CUDA study")
    parser.add_argument("--quick", action="store_true", help="Check Steelix outputs and time ten calls in one process")
    parser.add_argument("--batches", nargs="+", type=int, choices=study.BATCHES)
    parser.add_argument("--backend", choices=("cuda", "wgpu", "cpu", "ort-cuda"), default="cuda")
    parser.add_argument("--study", choices=quick.SOURCES)
    parser.add_argument("--dir", type=Path, help="Local Ultralytics or prepared Hub samples")
    parser.add_argument("--runs", type=int, default=suite.RUNS)
    parser.add_argument("--repeats", type=int, default=suite.TRIALS)
    parser.add_argument("--allocations", action="store_true", help="Count Rust requests in a separate build")
    parser.add_argument("--runner", type=Path, help="Use an already-built release runner")
    parser.add_argument("--diagnostics", type=Path, metavar="DIR",
                        help="Directory of CUDA allocation and Windows heap runners for the selected runtime")
    args = parser.parse_args(argv)
    if min(args.runs, args.repeats) < 1:
        parser.error("Use positive --runs and --repeats")
    if args.runner and args.allocations:
        parser.error("Omit --runner to build the separate allocation collector")
    ort = args.backend == "ort-cuda"
    if args.matched and (args.backend != "cuda" or args.runner or args.quick):
        parser.error("--matched uses Steelix CUDA with the study protocol and separate diagnostics")
    if args.revision and not (args.matched and args.diagnostics):
        parser.error("--revision requires --matched and --diagnostics")
    if (args.diagnostics or args.plan or args.publish) and not (ort or args.matched):
        parser.error("Choose --backend ort-cuda or --backend cuda --matched")
    if args.quick and ort:
        parser.error("--quick measures Steelix. ONNX Runtime CUDA uses each study's original timing settings.")
    if (ort or args.quick or args.matched) and (args.allocations or (args.runs, args.repeats) != (suite.RUNS, suite.TRIALS)):
        parser.error("Custom trial counts and allocation checks require a regular Steelix measurement")
    if args.runner and not args.runner.name.startswith("ort-" if ort else "steelix-"):
        parser.error("Use a runner named ort-* or steelix-* matching the selected runtime")

    if args.publish:
        if any((args.models, args.batches, args.study, args.runner, args.dir, args.diagnostics, args.plan)):
            parser.error("--publish verifies all saved cases without a model selection or runner")
        if ort:
            from iteration_cases import archive
        else:
            from iteration_cuda import archive
        count = archive()
        print(f"{count} CUDA cases verified and archived")
        return 0
    args.batches = args.batches or (study.BATCHES if args.matched and args.all else [1])
    start = time.monotonic()
    selected = quick.select_models(parser, args.models, args.batches, args.study, args.dir, include_all=args.all)
    base = json.loads(cache.PUBLISHED.read_bytes())
    if args.matched:
        import iteration_cuda

        if args.study == "suite" or not args.all and any(s == "suite" for s, _ in selected):
            parser.error("Use --matched for Hub, Other or Ultralytics. The README suite is already paired.")
        return iteration_cuda.run(args, selected, base["models"][0], host_settings, checked_trial)
    if ort:
        records = ort_rows(parser, args, selected, base)
    else:
        records = steelix_rows(args, selected, base)

    rows = []
    try:
        for row in records:
            show(row)
            rows.append(row)
    finally:
        # Individual trials are checkpointed immediately. Write the combined CSV once.
        if rows:
            print(save_csv(cache.ROOT / "latest.csv", rows))
    if rows:
        reused = sum("timing" in row["reused"] for row in rows)
        print(f"{len(rows)} results | {reused} reused timings | {time.monotonic() - start:.2f} s total")
    return int(not ort and any(not row["outputs_passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
