"""Paired CPU and Vulkan benchmarking in one executable."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import assets
import hardware
import runner

SCHEMA = "steelix-bench/v1"
GROUPS = ("five", "hub", "ultralytics")
ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2] / "target/portable"))
BUNDLE = ROOT / "payload" if getattr(sys, "frozen", False) else ROOT


def positive(text):
    number = int(text)
    if not 1 <= number <= 1_000_000:
        raise argparse.ArgumentTypeError("expected an integer between 1 and 1000000")
    return number


def arguments(argv):
    p = argparse.ArgumentParser(prog="steelix-bench", description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="offline hardware and paired inference check")
    mode.add_argument("--list", action="store_true", help="print the embedded catalog as JSON")
    mode.add_argument("--plan", action="store_true", help="list selected cases and required SHA-256 files")
    p.add_argument("--study", "--group", nargs="+", choices=(*GROUPS, "all", "smoke"), default=["ultralytics"])
    p.add_argument("--models", nargs="+", help="exact model names within the selected studies")
    p.add_argument("--batches", nargs="+", default=["1"], help="batch sizes, or all supported sizes")
    p.add_argument("--backend", choices=("both", "cpu", "gpu"), default="both",
                   help="each selected backend always measures both runtimes")
    graphics = p.add_mutually_exclusive_group()
    graphics.add_argument("--d3d12", action="store_true", help="add the Windows ORT control for every group")
    graphics.add_argument("--vulkan-only", action="store_true", help="omit the additional five-model D3D12 control")
    p.add_argument("--threads", type=positive, default=8)
    for name in ("trials", "runs", "warmup"):
        p.add_argument("--" + name, type=positive, help="override this study's count")
    p.add_argument("--timing-only", action="store_true", help="keep accuracy, skip memory and allocation passes")
    p.add_argument("--skip-app", action="store_true", help="omit separate Ultralytics application checks")
    p.add_argument("--base-url", default=os.environ.get("STEELIX_BENCH_URL"),
                   help="HTTPS mirror or local directory of files named by SHA-256")
    p.add_argument("--cache", type=Path, default=Path(os.environ.get("LOCALAPPDATA",
                   os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))) / "steelix-bench")
    p.add_argument("--resume", action="store_true", help="reuse completed pairs in a matching output JSON")
    p.add_argument("--output", "-o", type=Path, help="default: steelix-bench.json, or - for stdout")
    p.add_argument("--expect-gpu", help="fail if the measured adapter name lacks this substring")
    p.add_argument("--allow-software", action="store_true", help="allow software Vulkan for CI only")
    p.add_argument("--asan", type=Path, help="locally installed matching MSVC x64 ASan DLL for heap counts")
    args = p.parse_args(argv)
    if args.d3d12 and (os.name != "nt" or args.backend == "cpu"):
        p.error("--d3d12 requires Windows and GPU measurements")
    if args.expect_gpu and args.backend == "cpu":
        p.error("--expect-gpu requires GPU measurements")
    if args.threads > 1024:
        p.error("too many threads")
    if args.output is None:
        args.output = Path("-" if args.list or args.plan else "steelix-bench.json")
    if args.resume and (str(args.output) == "-" or args.list or args.plan or args.check):
        p.error("--resume requires a benchmark output file")
    if args.asan and (os.name != "nt" or not args.asan.is_file()
                      or args.asan.name.lower() != "clang_rt.asan_dynamic-x86_64.dll"):
        p.error("--asan requires a local clang_rt.asan_dynamic-x86_64.dll on Windows")
    args.bundle = BUNDLE
    args.cache = args.cache.resolve()
    return args


def select(catalog, args):
    if args.list:
        return catalog
    groups = set(args.study)
    if "all" in groups:
        groups.update(GROUPS)
    models = set(args.models or ())
    batches = None if args.batches == ["all"] else {positive(b) for b in args.batches}
    rows = [dict(row) for row in catalog if row["study"] in groups and
            (not models or row["model"] in models) and (batches is None or row["batch"] in batches)]
    for requested, field in ((models, "model"), (batches or set(), "batch")):
        if unknown := requested - {row[field] for row in rows}:
            raise ValueError(f"No matching {field}: {sorted(unknown)}")
    if not rows:
        raise ValueError("No matching cases")
    if args.skip_app:
        for case in rows:
            case.pop("app", None)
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


def execute(args, report):
    build = json.loads((args.bundle / "build.json").read_bytes())
    catalog = build.pop("cases")
    cases = select(catalog, args) if not args.check else []
    report["build"] = build
    if args.list or args.plan:
        report.update(status="catalog" if args.list else "plan", cases=cases,
                      files=sorted(set().union(*(assets.required(c) for c in cases))))
        return 0
    args.hardware = report["hardware"]
    if os.name != "nt":
        for name in ("runners", "applications"):
            for path in (args.bundle / name).iterdir():
                if path.is_file() and "." not in path.name:
                    path.chmod(0o755)
    if args.asan and not (args.bundle / "runners/ort-heap.exe").is_file():
        raise ValueError("This build has no heap worker")
    config = {k: getattr(args, k) for k in ("backend", "threads", "trials", "runs", "warmup", "d3d12",
                                            "vulkan_only", "timing_only", "skip_app", "allow_software", "expect_gpu")}
    config["asan_sha256"] = assets.digest(args.asan) if args.asan else None
    report.update(settings=config, selected=cases, results=[], total_cases=len(cases), stages_seconds={})
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_bytes())
        for field in ("schema", "build", "hardware", "settings", "selected"):
            if previous.get(field) != report[field]:
                raise ValueError(f"Cannot resume: {field} changed. Use a new --output.")
        report["results"] = [r for r in previous["results"] if "error" not in r]
    elif str(args.output) != "-" and args.output.exists():
        raise ValueError(f"{args.output} already exists. Use --resume or choose a new --output.")

    with tempfile.TemporaryDirectory(prefix="steelix-bench-") as tmp:
        temp = Path(tmp)
        args.shaders = temp / "shaders"
        args.shaders.mkdir()
        fixture = next(c for c in catalog if c["study"] == "smoke")
        probe = temp / "probe"
        start = time.monotonic()
        assets.stage(fixture, args.cache, probe, args.bundle / "linear.onnx")
        if args.backend != "cpu" and not args.hardware["adapters"]:
            raise RuntimeError("No Vulkan GPU. Check graphics drivers or use --backend cpu.")
        # Validate both GPU APIs before the large downloads if the five-model study needs them.
        original = args.d3d12
        if any("ort-d3d12" in runner.routes(c, args) for c in cases):
            args.d3d12 = True
        report["preflight"] = runner.measure(fixture, probe, args, 0, verify_only=True)
        args.d3d12 = original
        if report["preflight"]["different"]:
            raise ValueError("The offline linear graph failed its output check")
        args.checked = report["preflight"]["adapter"]
        report["stages_seconds"]["preflight"] = time.monotonic() - start
        if args.check:
            report["status"] = "checked"
            return 0
        start = time.monotonic()
        remaining = [(i, c) for i, c in enumerate(cases)
                     if not any(r["case"] == c for r in report["results"])]
        files = [c for _, c in remaining if c["study"] != "smoke" or args.base_url]
        report["assets"] = assets.download(files, args.base_url, args.cache) if files else {"downloaded_bytes": 0}
        report["stages_seconds"]["download"] = time.monotonic() - start
        report["status"] = "running"
        for i, case in remaining:
            print(f"{i+1}/{len(cases)} {case['study']} {case['model']} batch {case['batch']}", file=sys.stderr)
            start = time.monotonic()
            result = {"case": case, "started_utc": utc()}
            try:
                with tempfile.TemporaryDirectory(dir=temp) as td:
                    work = Path(td) / "run"
                    offline = case["study"] == "smoke" and not args.base_url
                    assets.stage(case, args.cache, work, args.bundle / "linear.onnx" if offline else None)
                    result.update(runner.measure(case, work, args, i))
                    if case.get("app"):
                        app = runner.application(case, args.cache, work, args)
                        result["application"] = app
                        result["different"] |= any(x.get("different", False) for x in app.values())
            except Exception as exc:
                result["error"] = str(exc)
                print(f"ERROR {exc}", file=sys.stderr)
            result["duration_seconds"] = time.monotonic() - start
            report["results"].append(result)
            if str(args.output) != "-":
                write(args.output, report)
        errors = sum("error" in r for r in report["results"])
        diffs = sum(bool(r.get("different")) for r in report["results"])
        report.update(failed_cases=errors, different_cases=diffs, completed_cases=len(cases)-errors,
                      status="incomplete" if errors else "differences" if diffs else "complete")
        return 2 if errors else int(bool(diffs))


def main(argv=None):
    args = arguments(argv)
    start = time.monotonic()
    report = dict(schema=SCHEMA, started_utc=utc())
    try:
        if not (args.list or args.plan):
            report["hardware"] = hardware.snapshot()
        status = execute(args, report)
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="error", error=str(exc) or type(exc).__name__)
        print(report["error"], file=sys.stderr)
        status = 2
        if str(args.output) != "-" and args.output.exists():
            # A bad resume or interrupted run must never overwrite a good checkpoint.
            return status
    report.update(finished_utc=utc(), invocation_seconds=time.monotonic()-start)
    write(args.output, report)
    if str(args.output) != "-":
        print(f"{report['status']}: {args.output}", file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
