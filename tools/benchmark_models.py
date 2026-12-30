"""Compare an ONNX directory against a per-sample reference and time inference."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import webgpu_trace
from benchmark_io import checked_outputs, runner_env, save_study, valid_timing
from study import (
    BACKENDS,
    BATCHES,
    BROADCAST_ERROR,
    CACHE,
    DIRECTORY,
    MODELS,
    PHOTO_MODELS,
    PHOTOS,
    PROTOCOL,
    REPEATS,
    RUNTIMES,
    THREADS,
    WEBGPU_BUILD_CACHE,
    digest,
    host_identity,
    ort_build,
    verify_assets,
    vulkan_runners,
)

ROOT = Path(__file__).resolve().parents[1]
BIN = WEBGPU_BUILD_CACHE / "release"
PUBLISHED = ROOT / "docs/hub-results.json"


def runner_paths(runtimes):
    suffix = ".exe" if os.name == "nt" else ""
    return {r: BIN / (r + "-bench" + suffix) for r in runtimes}


def prepare(path, batch, work, photos=None):
    import onnx
    from benchmark_performance import link_or_copy

    # Both processes open the same standalone graph with identical load boundaries.
    graph_file = work / "model.onnx"
    link_or_copy(path, graph_file)
    signature = digest(graph_file)
    spec = (
        MODELS.get(path.stem, {})
        if path.parent.resolve() == DIRECTORY / "models"
        else {}
    )
    if spec and signature != spec["sha256"]:
        raise ValueError(f"{path.name} differs from study.json")
    graph = onnx.load(graph_file, load_external_data=False).graph
    x = graph.input[0]
    dimensions = x.type.tensor_type.shape.dim
    shape = list(spec.get("shape", [d.dim_value or 1 for d in dimensions]))
    native = not dimensions[0].HasField("dim_value")
    if spec and native is not spec["native"]:
        raise ValueError(f"{path.name} batch dimension differs from study.json")
    shape[0] = batch
    return {
        "model": path.stem,
        "input_sha256": write_input(work, shape, photos),
        "sha256": signature,
        "shape": shape,
        "native": native,
        "ops": sorted({n.op_type for n in graph.node}),
    }


def write_input(work, shape, photos=None):
    data = np.random.default_rng(42).random(shape, dtype=np.float32)
    if len(shape) == 2:
        data = data * 2 - 1
    if photos:
        from PIL import Image

        if shape != [4, 3, 640, 640]:
            raise ValueError("Photo check requires four 640px RGB samples")
        data = np.ascontiguousarray(
            np.stack(
                [
                    np.asarray(
                        Image.open(photos / name).convert("RGB").resize((640, 640)),
                        dtype=np.float32,
                    ).transpose(2, 0, 1)
                    / 255
                    for name in PHOTOS
                ]
            )
        )
    data.tofile(work / "input.bin")
    (work / "input-shape.json").write_text(json.dumps(shape))
    return hashlib.sha256(data).hexdigest()


def detection_errors(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("Invalid detection output")
    scores = np.maximum(actual[:, :, 4], expected[:, :, 4])
    # Include rows crossing the threshold in either direction.
    high = scores >= 0.001
    crossed = (actual[:, :, 4] >= 0.001) != (expected[:, :, 4] >= 0.001)
    different = (~np.isclose(actual, expected, rtol=1e-4, atol=1e-4)).any(axis=2)
    return {
        "max_score_error": float(np.abs(actual[:, :, 4] - expected[:, :, 4]).max()),
        "outside_rows": int(different.sum()),
        "highest_affected_score": float(scores[different].max(initial=0)),
        "rows_above_0.001": int(high.sum()),
        "threshold_crossings": int(crossed.sum()),
        "rows_outside_above_0.001": int((different & high).sum()),
    }


def dense_errors(task, actual, expected, outside):
    """Check all aligned anchors before filtering, including changes below FP32 tolerance."""
    # The pinned dense heads have four coordinates, class scores, then
    # either 17 xyz joints, 32 mask coefficients or one rotation angle.
    extras = {"detect": 0, "pose": 51, "segment": 32, "obb": 1}[task]
    end = expected.shape[1] - extras
    if end <= 4 or expected.shape[1] >= expected.shape[2]:
        raise ValueError(f"Unknown dense {task} layout {expected.shape}")
    a, b = actual[:, 4:end], expected[:, 4:end]
    scores, reference = a.max(axis=1), b.max(axis=1)
    high = np.maximum(scores, reference) >= .001
    crossed = (scores >= .001) != (reference >= .001)
    # The detector retains the first winning class in a tie.
    changed = (a.argmax(axis=1) != b.argmax(axis=1)) & high
    different = outside.any(axis=1)
    wrong = (different & high) | changed | crossed
    return {
        "max_score_error": float(np.abs(scores - reference).max()),
        "outside_rows": int(different.sum()),
        "highest_affected_score": float(np.maximum(scores, reference)[different].max(initial=0)),
        "rows_above_0.001": int(high.sum()),
        "threshold_crossings": int(crossed.sum()),
        "changed_decisions": int(changed.sum()),
        "rows_outside_above_0.001": int((different & high).sum()),
        "unmatched_anchors": int(wrong.sum()),
    }


def reference(work, shape, *, control=False, joint=False):
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = THREADS
    ref = ort.InferenceSession(
        str(work / "model.onnx"), opt, providers=["CPUExecutionProvider"]
    )
    x = ref.get_inputs()[0].name
    data = np.fromfile(work / "input.bin", np.float32).reshape(shape)
    feeds = (data,) if joint else tuple(v[None] for v in data)
    samples = [ref.run(None, {x: feed}) for feed in feeds]
    expected = []
    for meta, values in zip(ref.get_outputs(), zip(*samples), strict=True):
        merged = values[0] if joint else np.concatenate(values)
        if not np.isfinite(merged).all():
            raise ValueError(f"non-finite reference output {meta.name}")
        stats = None
        if control and merged.shape[1:] == (300, 6):
            opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            plain = ort.InferenceSession(
                str(work / "model.onnx"), opt, providers=["CPUExecutionProvider"]
            )
            other = np.concatenate(
                [plain.run([meta.name], {x: feed})[0] for feed in feeds]
            )
            stats = {
                "version": ort.__version__,
                "graph_optimizations": "disabled",
                **detection_errors(other, merged),
            }
        expected.append((meta.name, merged, stats))
    return expected


def compare(directory, reference_outputs):
    results = []
    for (name, expected, stats), actual in checked_outputs(directory, reference_outputs):
        dims = list(actual.shape)
        err = np.abs(actual - expected)
        bad = (
            actual != expected
            if expected.dtype.kind in "biu"
            else ~np.isclose(actual, expected, rtol=1e-4, atol=1e-4)
        )
        result = {
            "name": name,
            "shape": dims,
            "max_abs": float(err.max()),
            "outside": int(bad.sum()),
        }
        if dims[1:] == [300, 6]:
            result.update(detection_errors(actual, expected))
            if stats is not None:
                result["ort_cpu_control"] = stats
        results.append(result)
    return results


def failed(row):
    if row.get("error") == webgpu_trace.UNSUPPORTED:
        return row.get("runtime") != "ort" or row.get("backend") != "wgpu" or bool(row.get("trials"))
    return (
        "error" in row
        or not row.get("outputs")
        or any(o["outside"] or o.get("threshold_crossings") for o in row["outputs"])
    )


def reusable(cached, current):
    return all(cached.get(k) == v for k, v in current.items())


def published_control(item, model, batch, photos):
    """Unpack the original ORT case. Published photo checks contain no timings."""
    row = item[f"ort-wgpu-{batch}"]
    result = {k: item[k] for k in ("sha256", "ops", "native", "protocol", "host")}
    result.update(model=model, runtime="ort", backend="wgpu",
                  shape=[batch, *item["shape"][1:]], binary_sha256=item["binaries"]["ort"])
    if photos:
        result.update(item["photo_checks"]["ort"]["wgpu"], warmup=1, runs=1, repeats=1)
        if "error" not in result:
            result["device"] = row["device"]
    else:
        result.update(row, input_sha256=item["input_sha256"][str(batch)], runs=5, repeats=REPEATS)
    if "error" not in result:
        result["ort_build"] = item["ort_build"]
    return result


def restore_control(path, current, published, photos):
    """Protect an existing Vulkan control independently of the Steelix executable."""
    model, batch = current["model"], current["shape"][0]
    try:
        present = path.exists()
        if not published and not present and model in MODELS:
            raise FileNotFoundError(f"Restore {PUBLISHED} before scheduling WebGPU controls for {model}")
        local = json.loads(path.read_bytes()) if present else None
        item = published.get(model)
        if (present and not isinstance(local, dict)) or (model in published and not isinstance(item, dict)):
            raise ValueError("invalid saved record")
        if not any(row and row["host"].get("ort_webgpu") == "Vulkan"
                   for row in (item, local, current)):
            return None
        if item is None and local is None:
            return None
        from study_report import _valid_execution

        saved = published_control(item, model, batch, photos) if item is not None else local
        if local is not None and (local.get("error") != saved.get("error")
                                  or not reusable({"cpu_fallback_allowed": False, **local}, saved)):
            raise ValueError("local and published results conflict")
        if not reusable(saved, current):
            raise ValueError("input, workload, host or ONNX Runtime binary changed")
        if "error" in saved:
            if saved["error"] != webgpu_trace.UNSUPPORTED or saved.get("trials") or saved.get("outputs"):
                raise ValueError("unrecognized failure")
        else:
            trials = saved.get("trials", [])
            adapters = [name for name, _ in saved["host"].get("display_drivers", [])]
            if (not saved.get("device") or (adapters and saved["device"] not in adapters)
                    or not saved["ort_build"].startswith("ORT Build Info: ")
                    or not _valid_execution(saved, "ort", "wgpu", batch, saved["native"])
                    or not saved.get("outputs")
                    or any(o["shape"][0] != batch or not np.isfinite(o["max_abs"]) or o["outside"] < 0
                           for o in saved["outputs"])
                    or (not photos and len(trials) != REPEATS)
                    or not all(valid_timing(t, current["runs"]) for t in trials)):
                raise ValueError("incomplete measurements or output checks")
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{model} batch {batch} cannot reuse ONNX Runtime WebGPU Vulkan: {error}") from error
    if local is None:
        with path.open("x") as output:
            json.dump(saved, output)
    return saved


def resume_control(path, current):
    """Keep accepted trials outside the report until the last trial verifies outputs."""
    from iteration_cache import read

    previous = read(path)
    if previous is None:
        return current
    from study_report import _valid_execution

    trials = previous.get("trials", [])
    if (not reusable(previous, current) or "error" in previous or "outputs" in previous
            or not previous.get("device") or not previous.get("ort_build", "").startswith("ORT Build Info: ")
            or not _valid_execution(previous, "ort", "wgpu", current["shape"][0], current["native"])
            or not 0 < len(trials) < current["repeats"]
            or not all(valid_timing(row, current["runs"]) for row in trials)):
        raise ValueError(f"{path} contains incompatible ONNX Runtime Vulkan trials")
    return previous


def measure(info, exe, work, env, save):
    """Retry only known graph shape errors. Keep the failed joint result."""
    backend = info["backend"]
    runtime = info["runtime"]
    batch = info["shape"][0]
    settings = env.copy()
    if save:
        settings["SAVE_OUTPUTS"] = "1"
        (work / "outputs.json").unlink(missing_ok=True)
    if (
        runtime == "ort"
        and batch > 1
        and (not info["native"] or info.get("native_error"))
    ):
        settings["ORT_SEQUENTIAL"] = "1"

    def launch():
        return subprocess.run(
            [exe, work, backend, str(THREADS), str(info["runs"]), "timing"],
            env=settings,
            check=False,
            capture_output=True,
            timeout=300,
            text=True,
        )

    p = launch()
    if (
        runtime == "ort"
        and batch > 1
        and p.returncode
        and "ORT_SEQUENTIAL" not in settings
        and "broadcast" in p.stderr.lower()
    ):
        # Preserve the shape error, excluding build directories and heap addresses.
        error = BROADCAST_ERROR.search(p.stderr)
        if error:
            info["native_error"] = error.group().removesuffix("\\n")
            settings["ORT_SEQUENTIAL"] = "1"
            p = launch()
    if p.returncode:
        if (runtime == "ort" and backend == "wgpu" and not info.get("trials")
                and webgpu_trace.ORT_CPU_REQUIRED in p.stderr):
            info["error"] = webgpu_trace.UNSUPPORTED
            return
        raise RuntimeError(p.stderr[-450:])
    data = json.loads(p.stdout)
    if not valid_timing(data, info["runs"]):
        raise ValueError("Incomplete trial")
    execution = batch
    if runtime == "steelix":
        match = re.search(r"^execution_batch=(\d+)$", p.stderr, re.MULTILINE)
        if not match or int(match[1]) not in (1, batch):
            raise ValueError("Invalid execution batch")
        execution = int(match[1])
    else:
        version = ort_build(p.stderr)
        if info.setdefault("ort_build", version) != version:
            raise ValueError("ORT build changed between trials")
        if "ORT_SEQUENTIAL" in settings:
            execution = 1
    for key, value in (
        ("device", data["device"]),
        ("execution_batch", execution),
    ):
        if info.setdefault(key, value) != value:
            raise ValueError(f"{key} changed between trials")
    info.setdefault("trials", []).append(
        {k: data[k] for k in ("elapsed_ns", "latency_ns", "load_ns", "load_first_ns")}
    )
    if save:
        # Move the first runner's files aside before the second uses the same
        # graph and inputs. Defer CPU reference inference until both finish.
        outputs = work / runtime
        outputs.mkdir(exist_ok=True)
        metadata = work / "outputs.json"
        for i in range(len(json.loads(metadata.read_bytes()))):
            name = f"out{i}.bin"
            (work / name).replace(outputs / name)
        metadata.replace(outputs / metadata.name)


def run(args, backend, batch, runtimes, photos=None):
    pinned_photos = photos and photos.resolve() == DIRECTORY / "assets"
    if pinned_photos:
        verify_assets(photos, PHOTOS)
    pinned = args.models.resolve() == DIRECTORY / "models" and (not photos or pinned_photos)
    paired = len(runtimes) > 1
    hub_gpu = (pinned and backend == "wgpu" and "ort" in runtimes
               and (paired or bool(getattr(args, "dawn_vulkan", None))))
    directory = CACHE if pinned and (paired or hub_gpu) else DIRECTORY / "custom"
    # Only checkpoints and the shader cache need to survive this run.
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory, prefix="work-") as tmp:
        return _run(args, backend, batch, runtimes, photos, hub_gpu, Path(tmp))


def _run(args, backend, batch, runtimes, photos, hub_gpu, work):
    directory = work.parent
    case_id = f"{backend}-{batch}" + ("-photos" if photos else "")
    bins = runner_paths(runtimes)
    builds = {r: digest(exe) for r, exe in bins.items()}
    host = host_identity(BIN)
    repeats = REPEATS if (len(runtimes) > 1 or hub_gpu) and not photos else 1
    env = runner_env()
    env["BENCH_WARMUP"] = str(1 if photos else args.warmup)
    shader_cache = directory / "shader-cache"
    shader_cache.mkdir(exist_ok=True, parents=True)
    env["__GL_SHADER_DISK_CACHE_PATH"] = str(shader_cache)
    if getattr(args, "dawn_vulkan", None):
        env["ORT_WEBGPU_API"] = "vulkan"
        host["ort_webgpu"] = "Vulkan"
    published = json.loads(PUBLISHED.read_bytes()) if hub_gpu and PUBLISHED.exists() else {}
    failures = []
    matched = set()
    only = args.only
    if photos:
        only = only or sorted(PHOTO_MODELS)
    if not only and args.models.resolve() == DIRECTORY / "models":
        only = list(MODELS)
    for path in sorted(args.models.glob("*.onnx")):
        if only and path.stem not in only:
            continue
        matched.add(path.stem)
        inputs = prepare(path, batch, work, photos)
        dest = {}
        runs = {}
        for rt in runtimes:
            folder = directory / f"{rt}-{case_id}"
            folder.mkdir(exist_ok=True)
            dest[rt] = folder / (path.stem + ".json")
            runs[rt] = dict(
                inputs,
                runtime=rt,
                backend=backend,
                warmup=int(env["BENCH_WARMUP"]),
                runs=1 if photos else args.runs,
                repeats=repeats,
                binary_sha256=builds[rt],
                protocol=PROTOCOL,
                host=host,
            )
        control = restore_control(dest["ort"], runs["ort"], published, photos) if hub_gpu else None
        pending = None
        if control is not None:
            del runs["ort"]
            if not runs:
                print(path.stem, batch, "reusing ONNX Runtime WebGPU (Vulkan) control", flush=True)
        elif hub_gpu:
            checkpoint = dest["ort"].with_suffix(".pending.json.gz")
            if checkpoint.exists() or host.get("ort_webgpu") == "Vulkan":
                from iteration_cache import write

                pending = checkpoint
                runs["ort"] = resume_control(pending, runs["ort"])
        if args.resume and all(dest[rt].exists() for rt in runs):
            cached = {rt: json.loads(dest[rt].read_bytes()) for rt in runs}
            if all(
                reusable(cached[r], runs[r]) and "error" not in cached[r] for r in runs
            ):
                if (control and failed(control)) or any(failed(c) for c in cached.values()):
                    failures.append(path.stem)
                continue
        for i in range(repeats):
            for rt in runs if i % 2 == 0 else reversed(runs):
                case = runs[rt]
                if "error" in case or i < len(case.get("trials", [])):
                    continue
                try:
                    measure(case, bins[rt], work, env, i == repeats - 1)
                except (
                    RuntimeError,
                    ValueError,
                    OSError,
                    subprocess.SubprocessError,
                ) as exc:
                    case["error"] = str(exc)
                if pending and rt == "ort" and "error" not in case and i < repeats - 1:
                    write(pending, case)
        expected = None
        for rt, case in runs.items():
            if "error" not in case:
                try:
                    if expected is None:
                        expected = reference(
                            work,
                            case["shape"],
                            control=bool(photos and backend == "cpu"),
                        )
                    case["outputs"] = compare(work / rt, expected)
                except (RuntimeError, ValueError, OSError) as exc:
                    case["error"] = str(exc)
            if pending and rt == "ort":
                if "error" not in case or case["error"] == webgpu_trace.UNSUPPORTED:
                    save_study(case, dest[rt])
                    pending.unlink(missing_ok=True)
            else:
                dest[rt].write_text(json.dumps(case))
            if "error" in case:
                print(
                    path.stem,
                    backend,
                    batch,
                    rt,
                    "UNAVAILABLE" if case["error"] == webgpu_trace.UNSUPPORTED else "FAILED",
                    case["error"][:150],
                    flush=True,
                )
            else:
                times = [np.median(t["latency_ns"]) / 1e6 for t in case["trials"]]
                print(
                    path.stem,
                    backend,
                    batch,
                    rt,
                    round(np.median(times), 3),
                    sum(o["outside"] for o in case.get("outputs", [])),
                    flush=True,
                )
        del expected
        if (control and failed(control)) or any(failed(case) for case in runs.values()):
            failures.append(path.stem)
    if not matched:
        raise SystemExit(
            f"No ONNX files selected in {args.models}. Prepare the study with python tools/study.py."
        )
    failures.extend(sorted(set(only or []) - matched))
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=(*RUNTIMES, "pair", "study"))
    parser.add_argument("backend", choices=BACKENDS, nargs="?")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--models", type=Path, default=DIRECTORY / "models")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dawn-vulkan", type=Path, help="Windows Vulkan build of webgpu_dawn.dll")
    parser.add_argument(
        "--photos",
        type=Path,
        help="Directory of four RGB test images for detector checks",
    )
    args = parser.parse_args()
    runtimes = RUNTIMES if args.runtime in ("pair", "study") else (args.runtime,)
    if args.dawn_vulkan:
        os.environ["WGPU_BACKEND"] = "vulkan"
        BIN = vulkan_runners(BIN, args.dawn_vulkan, runner_paths(runtimes).values())
    if min(args.runs, args.warmup, args.batch) < 1:
        parser.error("Expected positive runs, warm-up and batch")
    failures = []
    if args.runtime == "study":
        if (
            args.backend
            or args.photos
            or args.models.resolve() != DIRECTORY / "models"
            or args.batch != 1
        ):
            parser.error(
                "study measures both backends and batch sizes on the pinned graphs"
            )
        for b in BATCHES:
            for backend in BACKENDS:
                failures.extend(run(args, backend, b, RUNTIMES))
        if not args.only or PHOTO_MODELS.intersection(args.only):
            args.only = sorted(PHOTO_MODELS.intersection(args.only or PHOTO_MODELS))
            for backend in BACKENDS:
                failures.extend(run(args, backend, 4, RUNTIMES, DIRECTORY / "assets"))
    else:
        if not args.backend:
            parser.error("Select cpu or wgpu")
        failures = run(
            args, args.backend, 4 if args.photos else args.batch, runtimes, args.photos
        )
    if failures:
        raise SystemExit(
            "Failed execution or raw output comparison for "
            + ", ".join(sorted(set(failures)))
        )
