"""Fetch the Boquila catalog, compare raw outputs, and time inference."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "target/hub"
BIN = ROOT / "target/benchmark/release"
URL = "https://boquila.org/hub"


def catalog_urls():
    html = urllib.request.urlopen(URL, timeout=30).read().decode()
    urls = dict.fromkeys(
        re.findall(r'https://huggingface.co/boquila/[^" <>]+?\.bq', html)
    )
    if not urls:
        raise ValueError("No BQ files in Hub catalog")
    return urls


def catalog(directory):
    for url in catalog_urls():
        name = Path(url).name
        path = directory / name
        if not path.exists():
            path = CACHE / name
        if not path.exists():
            temp = path.with_suffix(".download")
            with (
                urllib.request.urlopen(url, timeout=180) as src,
                temp.open("wb") as dst,
            ):
                shutil.copyfileobj(src, dst)
            temp.replace(path)
        yield path


def prepare(path, batch, work, photos=None):
    import onnx

    with path.open("rb") as f:
        if f.read(8) != b"BQMODEL\x01":
            raise ValueError(path.name)
        f.read(int.from_bytes(f.read(4), "little"))
        model = f.read(int.from_bytes(f.read(4), "little"))
    (work / "model.onnx").write_bytes(model)
    digest = hashlib.sha256(model).hexdigest()
    graph = onnx.load_from_string(model).graph
    x = graph.input[0]
    shape = [
        d.dim_value
        or {"height": 512, "width": 512, "time_steps": 469}.get(d.dim_param, 1)
        for d in x.type.tensor_type.shape.dim
    ]
    native = not x.type.tensor_type.shape.dim[0].HasField("dim_value")
    shape[0] = batch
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
                    for name in ("img.jpg", "embed/2.jpg", "embed/3.jpg", "embed/4.jpg")
                ]
            )
        )
    data.tofile(work / "input.bin")
    (work / "input-shape.json").write_text(json.dumps(shape))
    return {
        "model": path.stem,
        "input_sha256": hashlib.sha256(data.tobytes()).hexdigest(),
        "sha256": digest,
        "shape": shape,
        "native": native,
        "ops": sorted({n.op_type for n in graph.node}),
    }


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


def compare(work, shape, *, control=False):
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 8
    ref = ort.InferenceSession(
        str(work / "model.onnx"), opt, providers=["CPUExecutionProvider"]
    )
    x = ref.get_inputs()[0].name
    data = np.fromfile(work / "input.bin", np.float32).reshape(shape)
    samples = [ref.run(None, {x: v[None]}) for v in data]
    outputs = json.loads((work / "outputs.json").read_text())
    results = []
    for i, (meta, values, (name, dims)) in enumerate(
        zip(ref.get_outputs(), zip(*samples), outputs, strict=True)
    ):
        expected = np.concatenate(values)
        if name != meta.name or dims != list(expected.shape):
            raise ValueError(f"{name} {dims} != {meta.name} {expected.shape}")
        actual = np.fromfile(work / f"out{i}.bin", np.float32).reshape(dims)
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(f"non-finite output {name}")
        err = np.abs(actual - expected)
        bad = ~np.isclose(actual, expected, rtol=1e-4, atol=1e-4)
        result = {
            "name": name,
            "shape": dims,
            "max_abs": float(err.max()),
            "outside": int(bad.sum()),
        }
        if dims[1:] == [300, 6]:
            result.update(detection_errors(actual, expected))
            if control:
                opt.graph_optimization_level = (
                    ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                )
                plain = ort.InferenceSession(
                    str(work / "model.onnx"), opt, providers=["CPUExecutionProvider"]
                )
                other = np.concatenate(
                    [plain.run([name], {x: v[None]})[0] for v in data]
                )
                result["ort_cpu_control"] = {
                    "version": ort.__version__,
                    "graph_optimizations": "disabled",
                    **detection_errors(other, expected),
                }
        results.append(result)
    return results


def failed(row):
    return "error" in row or (
        row["runtime"] == "steelix"
        and (not row.get("outputs") or any(o["outside"] for o in row["outputs"]))
    )


def reusable(cached, current):
    return all(cached.get(k) == v for k, v in current.items())


def run(args):
    CACHE.mkdir(exist_ok=True, parents=True)
    work = CACHE / f"{args.runtime}-{args.backend}-{args.batch}"
    if args.photos:
        work = work.with_name(work.name + "-photos")
    work.mkdir(exist_ok=True)
    exe = BIN / (args.runtime + "-bench" + (".exe" if os.name == "nt" else ""))
    binary = hashlib.sha256(exe.read_bytes()).hexdigest()
    env = dict(os.environ, BENCH_WARMUP=str(args.warmup))
    shader_cache = BIN.parent / "shader-cache"
    shader_cache.mkdir(exist_ok=True, parents=True)
    env["__GL_SHADER_DISK_CACHE_PATH"] = str(shader_cache)
    env.pop("ORT_ALLOW_CPU_FALLBACK", None)
    env.pop("SAVE_OUTPUTS", None)
    if args.runtime == "steelix":
        env["SAVE_OUTPUTS"] = "1"
    failures = []
    matched = set()
    for path in catalog(args.models):
        if args.only and path.stem not in args.only:
            continue
        matched.add(path.stem)
        dest = work / (path.stem + ".json")
        env["STEELIX_BQ_MODEL"] = str(path.resolve())
        result = prepare(path, args.batch, work, args.photos)
        result.update(
            runtime=args.runtime,
            backend=args.backend,
            warmup=args.warmup,
            runs=args.runs,
            binary_sha256=binary,
            protocol=3
            if path.stem.startswith("cai_") and args.runtime == "steelix"
            else 2,
        )
        if args.resume and dest.exists():
            cached = json.loads(dest.read_bytes())
            if reusable(cached, result):
                if failed(cached):
                    failures.append(path.stem)
                continue
        if args.runtime == "ort" and args.batch > 1 and not result["native"]:
            print(path.stem, "fixed batch 1", flush=True)
            continue
        try:

            def launch(settings):
                return subprocess.run(
                    [exe, work, args.backend, "8", str(args.runs), "timing"],
                    env=settings,
                    capture_output=True,
                    check=False,
                    timeout=300,
                )

            p = launch(env)
            # Retry a rejected strict WebGPU session with the Hub policy.
            result["cpu_fallback_allowed"] = False
            if (
                (args.runtime, args.backend) == ("ort", "wgpu")
                and p.returncode
                and b"fallback to CPU" in p.stderr
            ):
                p = launch(dict(env, ORT_ALLOW_CPU_FALLBACK="1"))
                result["cpu_fallback_allowed"] = True
            log = p.stderr.decode(errors="replace")
            if p.returncode:
                raise RuntimeError(log[-450:])
            result.update(json.loads(p.stdout))
            if args.runtime == "steelix":
                result["execution_batch"] = int(
                    re.search(r"execution_batch=(\d+)", log)[1]
                )
                result["outputs"] = compare(
                    work,
                    result["shape"],
                    control=bool(args.photos and args.backend == "cpu"),
                )
            print(
                path.stem,
                round(np.median(result["latency_ns"]) / 1e6, 2),
                sum(o["outside"] for o in result.get("outputs", [])),
                flush=True,
            )
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            result["error"] = str(exc)
            print(path.stem, "FAILED", str(exc)[:120], flush=True)
        dest.write_text(json.dumps(result))
        if failed(result):
            failures.append(path.stem)
    failures.extend(sorted(set(args.only or []) - matched))
    if failures:
        raise SystemExit(
            "Failed execution or raw output comparison for " + ", ".join(failures)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=["ort", "steelix"])
    parser.add_argument("backend", choices=["cpu", "wgpu"])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument(
        "--models", type=Path, default=ROOT.parent / "boquilahub/models"
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--photos",
        type=Path,
        help="Four BoquilaHub test images for CAI detector checks",
    )
    args = parser.parse_args()
    if args.photos:
        if args.runtime != "steelix":
            parser.error("--photos compares Steelix to a single-sample ORT reference")
        args.batch = 4
        args.only = ["cai_uk_mammals_yolo10x_v1.0.0", "cai_uk_mammals_yolo26x_v1.0.0"]
    run(args)
