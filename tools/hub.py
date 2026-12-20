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


def catalog(directory):
    html = urllib.request.urlopen(URL, timeout=30).read().decode()
    urls = dict.fromkeys(
        re.findall(r'https://huggingface.co/boquila/[^" <>]+?\.bq', html)
    )
    if not urls:
        raise ValueError("No BQ files in Hub catalog")
    for url in urls:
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


def prepare(path, batch, work):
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
    data.tofile(work / "input.bin")
    (work / "input-shape.json").write_text(json.dumps(shape))
    return {
        "model": path.stem,
        "sha256": digest,
        "shape": shape,
        "native": native,
        "ops": sorted({n.op_type for n in graph.node}),
    }


def compare(work, shape):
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
            result["max_score_error"] = float(err[:, :, 4].max())
        results.append(result)
    return results


def failed(row):
    return "error" in row or (
        row["runtime"] == "steelix"
        and (not row.get("outputs") or any(o["outside"] for o in row["outputs"]))
    )


def run(args):
    CACHE.mkdir(exist_ok=True, parents=True)
    work = CACHE / f"{args.runtime}-{args.backend}-{args.batch}"
    work.mkdir(exist_ok=True)
    exe = BIN / (args.runtime + "-bench" + (".exe" if os.name == "nt" else ""))
    env = dict(os.environ, BENCH_WARMUP=str(args.warmup))
    if args.runtime == "steelix":
        env["SAVE_OUTPUTS"] = "1"
    failures = []
    matched = set()
    for path in catalog(args.models):
        if args.only and path.stem not in args.only:
            continue
        matched.add(path.stem)
        dest = work / (path.stem + ".json")
        if args.resume and dest.exists():
            if failed(json.loads(dest.read_bytes())):
                failures.append(path.stem)
            continue
        env["STEELIX_BQ_MODEL"] = str(path.resolve())
        result = prepare(path, args.batch, work)
        result.update(runtime=args.runtime, backend=args.backend, warmup=args.warmup)
        if args.runtime == "ort" and args.batch > 1 and not result["native"]:
            print(path.stem, "fixed batch 1", flush=True)
            continue
        try:
            p = subprocess.run(
                [exe, work, args.backend, "8", str(args.runs), "timing"],
                env=env,
                capture_output=True,
                check=False,
                timeout=300,
            )
            log = p.stderr.decode(errors="replace")
            if p.returncode:
                raise RuntimeError(log[-450:])
            result.update(json.loads(p.stdout))
            if args.runtime == "steelix":
                result["execution_batch"] = int(
                    re.search(r"execution_batch=(\d+)", log)[1]
                )
                result["outputs"] = compare(work, result["shape"])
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
    run(parser.parse_args())
