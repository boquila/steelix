"""Check Steelix CUDA and WGPU on batch-one inputs from the published image study."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__:
    from . import accuracy, records
    from .benchmark import write
    from .prepare import CACHE, FILES, IMAGES, MODELS, REPO, REVISION, digest
else:
    import accuracy
    import records
    from benchmark import write
    from prepare import CACHE, FILES, IMAGES, MODELS, REPO, REVISION, digest

from benchmark_io import read_outputs
from benchmark_performance import BUILD_CACHE, WEBGPU_BUILD_CACHE, build, command, launch
from study import THREADS, hardware_name

ARCHIVE = REPO / "docs/ultralytics.json.gz"
ACCEPTED = {"within tolerance", "reordered detections", "control confirms low scores"}


def published_cases(archive):
    """Reuse only the graph and input identities. Both CPU answers are regenerated."""
    with gzip.open(archive) as file:
        rows = json.load(file)["rows"]
    cases = {}
    for row in rows:
        c = row["case"]
        if (c["backend"], c["mode"], c["batch"]) == ("ort-cpu", "verify", 1):
            if c["model"] in cases or c["images"] != REVISION:
                raise ValueError(f"Unexpected study entry for {c['model']}")
            cases[c["model"]] = {k: c[k] for k in ("model", "batch", "task", "shape", "graph", "input")}
    return cases


def run(case, cache, label, binaries, data):
    folder = cache / "1"
    if (digest(folder / "model.onnx") != case["graph"] or digest(folder / "input.bin") != case["input"]
            or json.loads((folder / "input-shape.json").read_bytes()) != case["shape"]):
        raise ValueError(f"Staged input changed before {label}")
    cpu = label in ("ref", "control")
    info, version = launch(case["model"], binaries["ort" if cpu else label], 1, "cpu" if cpu else label,
                           "timing", 1, save=True, cache=cache, control=label == "control")
    device = info["device"]
    if cpu:
        if device != "CPU" or not version or data.setdefault("ort", version) != version:
            raise ValueError("ONNX Runtime CPU device or build changed")
    else:
        api = (" (Vulkan)", " (Vulkan HAL)") if label == "wgpu" else " (CUDA)"
        gpu = hardware_name(device)
        if not gpu or not device.endswith(api) or data.setdefault("gpu", gpu) != gpu:
            raise ValueError(f"Unexpected {label} device {device}")
    return device, dict(read_outputs(folder))


def graph_source(case, expected, exports):
    """cases.prepare already checked the export stamp against the graph and pinned weights."""
    if case == expected:
        return {"source": "published"}
    name = case["model"]
    if exports is None or name not in IMAGES or case != dict(expected, graph=case["graph"]):
        raise ValueError(f"Graph or input differs from published study for {name}")
    weights = exports / "models" / (name + ".pt")
    if digest(weights) != FILES[weights.name]:
        raise ValueError(f"Unverified weights for {name}")
    return dict(source="new export", weights=FILES[weights.name], published_graph=expected["graph"])


def check(case, expected, cache, binaries, data, *, exports=None):
    name = case["model"]
    checks = {}
    row = dict(case=case, checks=checks, passed=False, **graph_source(case, expected, exports))
    for label in ("ref", "control", "wgpu", "cuda"):
        try:
            device, actual = run(case, cache, label, binaries, data)
            if label == "ref":
                reference = actual
            outputs = accuracy.compare(case["task"], actual, reference)
            records.validate_outputs(outputs, 1, case["task"])
            checks[label] = dict(device=device, outputs=outputs)
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            checks[label] = dict(error=str(error)[-2000:])
            print(name, label, checks[label]["error"], file=sys.stderr)
            if label == "ref":
                return row

    control = checks["control"]
    passed = "outputs" in control and not any(accuracy.decision_changes(o) for o in control["outputs"])
    for label in ("wgpu", "cuda"):
        status = records.quality({("verify", 1): checks[label], ("control", 1): control})
        checks[label]["quality"] = status
        print(name, label, status, flush=True)
        passed &= status in ACCEPTED
    row["passed"] = passed
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=CACHE, help="directory populated by prepare.py")
    runners = parser.add_mutually_exclusive_group()
    runners.add_argument("--build", action="store_true", help="build the release timing runners first")
    runners.add_argument("--bin", type=Path,
                         help="directory with ort-timing, steelix-timing and steelix-cuda-timing")
    parser.add_argument("--allow-new-exports", action="store_true",
                        help="allow a different graph hash for freshly exported pinned weights")
    parser.add_argument("--models", nargs="+", required=True, choices=MODELS, metavar="MODEL")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(part.lower() == "target" for path in (args.assets, args.output) for part in path.resolve().parts):
        parser.error("Keep study inputs and results outside Cargo target directories")
    if __package__:
        from .cases import prepare
    else:
        from cases import prepare

    os.environ["WGPU_BACKEND"] = "vulkan"
    suffix = ".exe" if os.name == "nt" else ""
    if args.build:
        build(WEBGPU_BUILD_CACHE, timing_only=True, cuda=True)
        build(WEBGPU_BUILD_CACHE, timing_only=True)
    if not args.bin:
        args.bin = WEBGPU_BUILD_CACHE / "release"
        if not (args.bin / ("steelix-cuda-timing" + suffix)).is_file():
            args.bin = BUILD_CACHE / "release"
    binaries = {k: args.bin.resolve() / (name + "-timing" + suffix)
                for k, name in (("ort", "ort"), ("wgpu", "steelix"), ("cuda", "steelix-cuda"))}
    if not all(path.is_file() for path in binaries.values()):
        parser.error("Missing release runners. Use --build or supply their directory with --bin.")
    expected = published_cases(ARCHIVE)
    data = dict(checkout_head=command("git", "rev-parse", "HEAD"), expected_images_revision=REVISION,
                allow_new_exports=args.allow_new_exports, threads=THREADS,
                cpu_optimization=dict(ref="enabled", control="disabled"),
                binaries={k: digest(v) for k, v in binaries.items()}, cases=[])
    scratch = REPO / ".steelix-local"
    scratch.mkdir(exist_ok=True)
    for name in args.models:
        case = dict(model=name, batch=1)
        try:
            with TemporaryDirectory(prefix="cuda-check-", dir=scratch) as tmp:
                case = prepare(args.assets, Path(tmp), name, 1)
                row = check(case, expected[name], Path(tmp), binaries, data,
                            exports=args.assets if args.allow_new_exports else None)
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            row = dict(case=case, passed=False, error=str(error)[-2000:])
            print(name, row["error"], file=sys.stderr)
        data["cases"].append(row)
    if data["binaries"] != {k: digest(v) for k, v in binaries.items()} or data["checkout_head"] != command(
            "git", "rev-parse", "HEAD"):
        raise ValueError("Runners or checkout changed during verification")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write(args.output, data)
    return int(any(not row["passed"] for row in data["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
