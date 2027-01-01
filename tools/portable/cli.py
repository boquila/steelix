"""Compare Steelix and ONNX Runtime on CPU, CUDA and Vulkan (Metal on Apple Silicon)."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
import backends
import config as study_config
import local_models
import hardware
import runner
import reuse

SCHEMA = "steelix-bench/v2"
GROUPS = ("five", "hub", "clouds", "other", "ultralytics")
ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2] / ".steelix-local/portable"))
BUNDLE = ROOT / "payload" if getattr(sys, "frozen", False) else ROOT


def positive(text):
    number = int(text)
    if not 1 <= number <= 1_000_000:
        raise argparse.ArgumentTypeError("expected an integer between 1 and 1000000")
    return number


def arguments(argv):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="steelix-bench", description=__doc__, allow_abbrev=False,
                                epilog="Try --models linear --backend steelix-cpu offline, or "
                                       "--models yolov11n yolo11n-seg --backend steelix-cuda on NVIDIA.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="offline hardware and output check")
    mode.add_argument("--list-models", action="store_true", help="show model names grouped by study")
    mode.add_argument("--list", action="store_true", help="print the embedded catalog as JSON")
    mode.add_argument("--plan", action="store_true", help="list selected cases and required SHA-256 files")
    p.add_argument("--config", type=Path, help="JSON settings, overridden by command-line options")
    p.add_argument("--study", "--group", nargs="+", choices=(*GROUPS, "all", "smoke"))
    p.add_argument("--models", nargs="+", help="one or more exact names (prefers hub, batch 1)")
    p.add_argument("--batches", nargs="+", help="batch sizes, or all supported sizes")
    p.add_argument("--onnx", type=Path, nargs="+", help="standalone ONNX files with one float32 input each")
    p.add_argument("--shape", type=positive, nargs="+", help="shared input dimensions, batch first")
    p.add_argument("--input", type=Path, help="raw little-endian float32 input instead of generated data")
    p.add_argument("--backend", nargs="+", metavar="NAME",
                   help="one or more workers (steelix-cpu, steelix-cuda, ort-cuda, "
                        f"steelix-{runner.API.lower()}, ort-{runner.API.lower()}, ort-cpu) or "
                        "pairs (cpu, cuda, gpu). Default auto selects available pairs")
    graphics = p.add_mutually_exclusive_group()
    graphics.add_argument("--d3d12", action="store_true", help="add the Windows ORT control for every group")
    graphics.add_argument("--vulkan-only", action="store_true", help="omit CUDA and D3D12 in auto mode")
    p.add_argument("--threads", type=positive, default=8)
    p.add_argument("--cpu-isa", choices=("auto", "avx2"), default="auto",
                   help="limit Steelix CPU to AVX2 + FMA. ONNX Runtime selects its own instructions")
    for name in ("trials", "runs", "warmup"):
        p.add_argument("--" + name, type=positive, help="override this study's count")
    p.add_argument("--timing-only", action="store_true", help="keep accuracy, skip memory and allocation passes")
    p.add_argument("--skip-app", action="store_true", help="omit separate application and photo checks")
    p.add_argument("--base-url",
                   help="HTTPS mirror or local directory of files named by SHA-256")
    p.add_argument("--cache", type=Path, default=Path(os.environ.get("LOCALAPPDATA",
                   os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))) / "steelix-bench")
    p.add_argument("--resume", action="store_true", help="reuse completed cases in a matching output JSON")
    p.add_argument("--output", "-o", type=Path, help="default: steelix-bench.json, or - for stdout")
    p.add_argument("--expect-gpu", help="fail if the measured adapter name lacks this substring")
    p.add_argument("--allow-software", action="store_true", help="allow software Vulkan for CI only")
    p.add_argument("--asan", type=Path, help="locally installed matching MSVC x64 ASan DLL for heap counts")
    argv = study_config.expand(argv, p)
    args = p.parse_args(argv)
    if args.list_models:
        args.list = True
    if args.onnx:
        if args.models or args.study or args.batches or args.check or args.list:
            p.error("--onnx cannot be combined with --models, --study, --batches, --check or --list")
        if not args.shape:
            p.error("--onnx requires --shape, for example --shape 1 3 224 224")
    elif args.shape or args.input:
        p.error("--shape and --input require --onnx")
    args.no_arguments = not argv or argv == ["--resume"]
    if args.cpu_isa == "avx2":
        args.no_arguments = all(arg in ("--cpu-isa", "avx2", "--cpu-isa=avx2", "--resume") for arg in argv)
    if not (args.models or args.onnx or args.study or args.batches or args.no_arguments or args.list):
        if not args.plan or args.backend:
            args.study = ["smoke"]
    args.batches = args.batches or (["1"] if args.models else ["all"])
    backends.configure(args, p)
    if args.threads > 1024:
        p.error("too many threads")
    if args.output is None:
        args.output = Path("-" if args.list or args.plan or args.check else "steelix-bench.json")
    if args.resume and (str(args.output) == "-" or args.list or args.plan or args.check):
        p.error("--resume requires a benchmark output file")
    if args.asan and (os.name != "nt" or not args.asan.is_file()
                      or args.asan.name.lower() != "clang_rt.asan_dynamic-x86_64.dll"):
        p.error("--asan requires a local clang_rt.asan_dynamic-x86_64.dll on Windows")
    args.resume |= args.no_arguments
    args.bundle = BUNDLE
    args.cache = args.cache.resolve()
    return args


def select(catalog, args):
    if args.list:
        return catalog
    if args.onnx:
        return local_models.cases(args)
    groups = set(args.study or ["all"])
    if "all" in groups:
        groups.update(GROUPS)
    models = set(args.models or ())
    if not args.study and models:
        groups.add("smoke")
        # Prefer the self-contained public study when a name occurs in several studies.
        hub = {c["model"] for c in catalog if c["study"] == "hub"}
        catalog = [c for c in catalog if c["model"] not in hub or c["study"] == "hub"]
    batches = None if args.batches == ["all"] else {positive(b) for b in args.batches}
    rows = [dict(row) for row in catalog if row["study"] in groups and
            (not models or row["model"] in models) and (batches is None or row["batch"] in batches)]
    for requested, field in ((models, "model"), (batches or set(), "batch")):
        if unknown := requested - {row[field] for row in rows}:
            raise ValueError(f"No matching {field}: {sorted(unknown)}")
    if not rows:
        raise ValueError("No matching cases")
    if args.skip_app or (args.backend != "auto" and not runner.application_sides({}, args)):
        for case in rows:
            case.pop("app", None)
            if args.skip_app:
                case.pop("photo_feed", None)
    return rows


def write(path, report):
    raw = json.dumps(report, allow_nan=False, ensure_ascii=True, separators=(",", ":")) + "\n"
    if str(path) == "-":
        print(raw, end="")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as file:
        tmp = Path(file.name)
        file.write(raw)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def utc():
    return datetime.now(timezone.utc).isoformat()


def print_result(result):
    rows = result["measurements"]
    if not rows:
        return
    fastest = max(row["summary"]["inputs_per_second"] for row in rows.values())
    print("Outputs differ" if result["different"] else "Outputs within tolerance", file=sys.stderr)
    print("Higher inputs/s and lower warm median are better.", file=sys.stderr)
    for side, row in rows.items():
        runtime, backend = side.split("-")
        name = "Steelix" if runtime == "steelix" else "ONNX Runtime"
        api = {"metal": "Metal", "vulkan": "Vulkan", "d3d12": "D3D12"}.get(backend)
        if api:
            name += (" WGPU " if runtime == "steelix" else " WebGPU ") + api
        else:
            name += " CUDA" if backend == "cuda" else " CPU"
        summary = row["summary"]
        rate = summary["inputs_per_second"]
        bar = "#" * max(1, round(18 * rate / fastest))
        print(f"{name:28} {bar:18} {rate:9.2f} inputs/s  {summary['warm_median_ms']:8.2f} ms", file=sys.stderr)


def execute(args, report):
    if str(args.output) != "-" and args.output.exists() and not args.resume:
        raise ValueError(f"{args.output} already exists. Use --resume or choose a new --output.")
    build = json.loads((args.bundle / "build.json").read_bytes())
    if sys.platform == "darwin":
        # PyInstaller can rewrite Mach-O library paths and ad-hoc signatures.
        # Identify the workers actually extracted on this Mac in the report.
        build["files_sha256"] = {name: assets.digest(args.bundle / name) for name in build["files_sha256"]}
    catalog = build.pop("cases")
    public = build.pop("public_mirror", "")
    mirror_smoke = bool(args.base_url)
    args.base_url = args.base_url or os.environ.get("STEELIX_BENCH_URL") or public
    backends.package_options(args, build)
    cases = select(catalog, args) if not args.check else []
    previous = json.loads(args.output.read_bytes()) if args.resume and args.output.is_file() else None
    args.reported_passes = set(reuse.reported_passes(previous))
    fixture = next(c for c in catalog if c["study"] == "smoke")
    report["build"] = build
    if args.list_models:
        names = {study: sorted({c["model"] for c in catalog if c["study"] == study})
                 for study in (args.study if args.study and "all" not in args.study else ("smoke", *GROUPS))}
        report.update(status="models", models=names)
        return 0
    if args.list or args.plan:
        report["backends"] = ["auto"] if args.backend == "auto" else runner.routes({}, args)
        report.update(status="catalog" if args.list else "plan", cases=cases,
                      files=sorted(set().union(*(assets.required(c) for c in cases))))
        return 0
    if sys.platform != "darwin":
        for name, expected in build["files_sha256"].items():
            if assets.digest(args.bundle / name) != expected:
                raise ValueError(f"Packaged file changed: {name}")
    args.hardware = report["hardware"]
    print(f"CPU: {args.hardware['cpu']}", file=sys.stderr)
    sides = backends.resolve(args, report)
    report["backends"] = sides
    args.build = build
    if os.name != "nt":
        for name in ("runners", "applications", "cuda"):
            if not (args.bundle / name).is_dir():
                continue
            for path in (args.bundle / name).iterdir():
                if path.is_file() and "." not in path.name:
                    path.chmod(0o755)
    if args.asan and not (args.bundle / "runners/ort-heap.exe").is_file():
        raise ValueError("This build has no heap worker")
    config = {k: getattr(args, k) for k in ("backend", "cpu_isa", "threads", "trials", "runs", "warmup", "d3d12",
                                            "vulkan_only", "timing_only", "skip_app", "allow_software", "expect_gpu")}
    config["asan_sha256"] = args.asan_sha256 = assets.digest(args.asan) if args.asan else None
    if args.no_arguments and not args.base_url and (
            (previous and previous.get("selected") == [fixture]) or
            ((not previous or previous.get("status") == "awaiting_models") and
             any(not (args.cache / sha).is_file()
                                  for case in cases for sha in assets.required(case)))):
        cases = [fixture]
        print("Running the bundled linear model offline. Use --help to choose other models.", file=sys.stderr)
    report.update(settings=config, selected=cases, results=[], total_cases=len(cases), stages_seconds={})
    if (args.no_arguments and previous and previous.get("schema") == SCHEMA
            and previous.get("build") != build and previous.get("hardware") == args.hardware):
        # Keep the original report with its exact build and measurement dates.
        archived = args.output.with_name(f"{args.output.stem}-{reuse.fingerprint(previous)[:16]}.json")
        if not archived.exists():
            write(archived, previous)
        if args.reported_passes and not args.db.execute("SELECT 1 FROM passes LIMIT 1").fetchone():
            raise ValueError("Restore the measurements cache before applying this build. Saved results are intact.")
        previous = None
    if previous is not None:
        for field in ("schema", "build", "hardware", "settings", "selected"):
            if previous.get(field) != report[field]:
                raise ValueError(f"Cannot resume: {field} changed. Use a new --output.")
        for result in previous["results"]:
            if "error" in result:
                continue
            case = result["case"]
            if case not in cases or any(r["case"] == case for r in report["results"]):
                raise ValueError("Invalid benchmark checkpoint")
            if not runner.complete(result, args):
                print(f"Recovering saved passes for: {case['model']} batch {case['batch']}", file=sys.stderr)
                continue
            report["results"].append(result)
    report["resumed_cases"] = len(report["results"])

    if previous and len(cases) == len(report["results"]) and previous.get("status") in ("complete", "differences"):
        report.update(previous, resumed_cases=len(cases))
        print("All requested measurements already exist.", file=sys.stderr)
        return int(report["status"] == "differences")
    remaining = [(i, c) for i, c in enumerate(cases)
                 if not any(r["case"] == c for r in report["results"])]
    files = [c for _, c in remaining if c["study"] != "local" and
             (c["study"] != "smoke" or mirror_smoke)]
    if not args.base_url and files:
        missing = {sha for case in files for sha in assets.required(case) if not (args.cache / sha).is_file()}
        unavailable = missing - assets.graph_sources().keys()
        if unavailable:
            report.update(status="awaiting_models", missing_files=sorted(missing),
                          mirror_required=sorted(unavailable))
            print("These cases need --base-url or cached files. Try --study hub --models yolov11n "
                  "or --models linear offline. Use --skip-app to omit photo checks.", file=sys.stderr)
            return 2
    with tempfile.TemporaryDirectory(prefix="steelix-bench-") as tmp:
        temp = Path(tmp)
        report["scratch_free_bytes"] = shutil.disk_usage(temp).free
        args.shaders = args.cache / "shaders" / reuse.fingerprint(args.hardware)
        args.shaders.mkdir(parents=True, exist_ok=True)
        probe = temp / "probe"
        start = time.monotonic()
        assets.stage(fixture, args.cache, probe, args.bundle / "linear.onnx")
        report["preflight"] = runner.measure(fixture, probe, args, 0, verify_only=True)
        if report["preflight"]["different"]:
            raise ValueError("The offline linear graph failed its output check")
        args.checked = report["preflight"]["adapter"]
        if "steelix-cpu" in sides:
            isa = report["preflight"]["checks"]["steelix-cpu"]["cpu_isa"]
            print(f"Steelix CPU {isa}", file=sys.stderr)
        if args.checked:
            print(f"Verified GPU: {args.checked['name']}", file=sys.stderr)
        report["stages_seconds"]["preflight"] = time.monotonic() - start
        if args.check:
            report["status"] = "checked"
            return 0
        start = time.monotonic()
        report["assets"] = assets.download(files, args.base_url, args.cache) if files else {"downloaded_bytes": 0}
        report["stages_seconds"]["download"] = time.monotonic() - start
        report["status"] = "running"
        report["passes"] = args.reuse
        progress = time.monotonic()
        if str(args.output) != "-":
            write(args.output, report)
        for i, case in remaining:
            print(f"{i+1}/{len(cases)} {case['study']} {case['model']} batch {case['batch']}", file=sys.stderr)
            start = time.monotonic()
            result = {"case": case, "started_utc": utc()}
            try:
                with tempfile.TemporaryDirectory(dir=temp) as td:
                    work = Path(td) / "run"
                    offline = case["study"] == "smoke" and not mirror_smoke
                    if case["study"] == "local":
                        local_models.stage(case, args, work)
                    else:
                        assets.stage(case, args.cache, work, args.bundle / "linear.onnx" if offline else None)
                    result.update(runner.measure(case, work, args, i))
                    if "photo_feed" in case:
                        photos = dict(case, feed=case["photo_feed"])
                        folder = Path(td) / "photos"
                        assets.stage(photos, args.cache, folder)
                        photo = runner.measure(photos, folder, args, i, verify_only=True)
                        result["photo_check"] = photo
                        result["different"] |= photo["different"]
                    if case.get("app"):
                        app = runner.application(case, args.cache, work, args)
                        result["application"] = app
                        result["different"] |= any(x.get("different", False) for x in app.values())
                    failures = [*result["failures"].values(), *result.get("photo_check", {}).get("failures", {}).values()]
                    if failures:
                        result["error"] = " | ".join(failures)
            except Exception as exc:
                result["error"] = str(exc)
                print(f"ERROR {exc}", file=sys.stderr)
            result["duration_seconds"] = time.monotonic() - start
            report["results"].append(result)
            for check in (result, result.get("photo_check", {})):
                for key in ("unsupported", "failures"):
                    for side, message in check.get(key, {}).items():
                        print(f"{side}: {message}", file=sys.stderr)
            if "error" not in result:
                print_result(result)
            done = len(report["results"]) - report["resumed_cases"]
            eta = (time.monotonic() - progress) / done * (len(remaining) - done)
            print(f"{done}/{len(remaining)} attempted this run, about {eta/60:.1f} min left", file=sys.stderr)
            # Raw passes are durable immediately. Limit rewrites of large reports.
            if str(args.output) != "-" and (done == 1 or done % 10 == 0):
                write(args.output, report)
        errors = sum("error" in r for r in report["results"])
        unsupported = sum(bool(r.get("unsupported") or r.get("photo_check", {}).get("unsupported"))
                          for r in report["results"])
        report["unsupported_cases"] = unsupported
        diffs = sum(bool(r.get("different")) for r in report["results"])
        report.update(failed_cases=errors, different_cases=diffs, completed_cases=len(cases)-errors,
                      status="incomplete" if errors or unsupported else "differences" if diffs else "complete")
        return 2 if errors or unsupported else int(bool(diffs))


def main(argv=None):
    args = arguments(argv)
    start = time.monotonic()
    report = dict(schema=SCHEMA, started_utc=utc())
    try:
        if args.list or args.plan:
            status = execute(args, report)
        else:
            with reuse.session(args):
                report["hardware"] = hardware.snapshot()
                status = execute(args, report)
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="error", error=str(exc) or type(exc).__name__)
        print(report["error"], file=sys.stderr)
        status = 2
        if str(args.output) != "-" and args.output.exists():
            # A bad resume or interrupted run must never overwrite a good checkpoint.
            return status
    if args.list_models and status == 0 and str(args.output) == "-":
        for study, names in report["models"].items():
            print(f"{study}: " + " ".join(names))
        return 0
    if args.no_arguments and "finished_utc" in report:
        return status
    report.update(finished_utc=utc(), invocation_seconds=time.monotonic()-start)
    write(args.output, report)
    if str(args.output) != "-":
        print(f"{report['status']}: {args.output}", file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
