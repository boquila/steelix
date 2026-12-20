"""Rebuild the FP32 YOLO11n-seg comparison using separate native executables."""

import argparse
import json
import os
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "target/benchmark"
RAW = CACHE / "measurements.json"
RUNTIMES = ("steelix", "ort")
WARMUP = 10
THREADS = 8
BATCHES = (1, 4)
TRIALS = 3
RUNS = 200
ASSETS = ROOT.parent / "boquilahub/tests/assets"


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def build():
    suffix = ".exe" if os.name == "nt" else ""
    binaries = {}
    for mode in ("allocations", "timing"):
        flags = ["--features", "allocations"] if mode == "allocations" else []
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "--bins",
                "--manifest-path",
                "tools/benchmark/Cargo.toml",
                "--target-dir",
                CACHE,
                *flags,
            ],
            cwd=ROOT,
            check=True,
        )
        for runtime in RUNTIMES:
            exe = CACHE / "release" / (runtime + "-bench" + suffix)
            # Keep both builds next to the provider libraries.
            binaries[runtime, mode] = shutil.copyfile(
                exe, exe.with_name(f"{runtime}-{mode}{suffix}")
            )
            shutil.copymode(exe, binaries[runtime, mode])
    return binaries


def specialize(data, batch):
    """Only for the fixed 640px YOLO11n-seg export. Never rewrite the source."""
    import onnx

    if batch == 1:
        return data
    model = onnx.load_from_string(data)
    graph = model.graph
    for v in [*graph.input, *graph.output, *graph.value_info]:
        t = v.type.tensor_type
        if (
            t.elem_type == onnx.TensorProto.FLOAT
            and t.shape.dim
            and t.shape.dim[0].dim_value == 1
        ):
            t.shape.dim[0].dim_value = batch
    shapes = {n.input[1] for n in graph.node if n.op_type == "Reshape"}
    for tensor in graph.initializer:
        if tensor.name in shapes:
            shape = onnx.numpy_helper.to_array(tensor).copy()
            if shape[0] != 1:
                raise ValueError(f"Unexpected batch in {tensor.name}")
            shape[0] = batch
            tensor.CopyFrom(onnx.numpy_helper.from_array(shape, tensor.name))
            shapes.remove(tensor.name)
    if shapes:
        raise ValueError(f"Expected constant reshape initializers: {shapes}")
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def prepare(assets):
    import numpy as np
    import onnxruntime as rt
    from PIL import Image

    raw = (assets / "yolo11n-seg.bq").read_bytes()
    if not raw.startswith(b"BQMODEL\x01"):
        raise ValueError("Expected BoquilaHub v1 fixture")
    pos = 12 + int.from_bytes(raw[8:12], "little")
    data = raw[pos + 4 : pos + 4 + int.from_bytes(raw[pos : pos + 4], "little")]
    names = ["img.jpg", "embed/2.jpg", "embed/3.jpg", "embed/4.jpg"]
    photos = [
        np.asarray(
            Image.open(assets / name).convert("RGB").resize((640, 640)),
            dtype=np.float32,
        ).transpose(2, 0, 1)
        / 255
        for name in names
    ]
    x = np.ascontiguousarray(np.stack(photos))
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = THREADS
    ref = rt.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
    # Check every batch against independent predictions from the original graph.
    expected = [ref.run(None, {"images": photo[None]}) for photo in x]
    sources = {}
    for batch in BATCHES:
        folder = CACHE / str(batch)
        folder.mkdir(exist_ok=True, parents=True)
        model = specialize(data, batch)
        (folder / "model.onnx").write_bytes(model)
        x[:batch].tofile(folder / "input.bin")
        sources[batch] = {
            "model_sha256": sha256(model).hexdigest(),
            "input_sha256": sha256(x[:batch].tobytes()).hexdigest(),
            "photos": names[:batch],
        }
    return sources, expected, [out.name for out in ref.get_outputs()]


def launch(binary, batch, backend, mode, runs, save=False):
    env = os.environ.copy()
    env.pop("SAVE_OUTPUTS", None)
    if save:
        env["SAVE_OUTPUTS"] = "1"
    result = subprocess.run(
        [binary, CACHE / str(batch), backend, str(THREADS), str(runs), mode],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(f"{result.args}: {result.stderr}")
    info = json.loads(result.stdout)
    if len(info["latency_ns"]) != runs:
        raise ValueError("Incomplete trial")
    return info, result.stderr.strip()


def check(batch, expected, names):
    import numpy as np

    checks = []
    outputs = json.loads((CACHE / str(batch) / "outputs.json").read_bytes())
    if [name for name, _ in outputs] != names:
        raise ValueError(f"Unexpected output order or names: {outputs}")
    for i, parts in enumerate(zip(*expected[:batch])):
        reference = np.concatenate(parts)
        name, shape = outputs[i]
        if shape != list(reference.shape):
            raise ValueError(
                f"Incorrect shape for {name}: {shape}, expected {reference.shape}"
            )
        actual = np.fromfile(CACHE / str(batch) / f"out{i}.bin", dtype="<f4").reshape(
            shape
        )
        errors = np.abs(actual - reference)
        bad = int((~np.isclose(actual, reference, rtol=1e-4, atol=1e-4)).sum())
        checks.append(
            {
                "name": name,
                "shape": shape,
                "max_abs": float(errors.max()),
                "mean_abs": float(errors.mean()),
                "outside_tolerance": bad,
            }
        )
    return checks


def measure(assets):
    import numpy as np
    import onnx
    import onnxruntime as rt
    import PIL

    binaries = build()
    sources, expected, names = prepare(assets)
    cpu = platform.processor()
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    data = {
        "schema": "steelix-inference-comparison-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "revision": command("git", "rev-parse", "HEAD"),
        "host": {
            "platform": platform.platform(),
            "cpu": cpu,
            "rust": command("rustc", "-V"),
        },
        "inputs": sources,
        "reference": rt.__version__,
        "onnx": onnx.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "methodology": {
            "repeats": TRIALS,
            "warmup": WARMUP,
            "runs": RUNS,
            "threads": THREADS,
            "batch_sizes": BATCHES,
            "precision": "FP32",
            "input_px": 640,
            "percentile": "nearest rank within trial, then median across trials",
        },
        "binaries": {
            f"{k}-{m}": sha256(p.read_bytes()).hexdigest()
            for (k, m), p in binaries.items()
        },
        "checks": [],
        "trials": [],
    }
    for batch in BATCHES:
        for backend in ("cpu", "wgpu"):
            for runtime in RUNTIMES:
                info, version = launch(
                    binaries[runtime, "timing"], batch, backend, "timing", 1, True
                )
                if runtime == "ort":
                    data["ort_build"] = version
                if backend == "wgpu":
                    data["host"][runtime + "_gpu"] = info["device"]
                checks = check(batch, expected, names)
                print("Reference", batch, backend, runtime, checks, flush=True)
                data["checks"].append(
                    {
                        "batch": batch,
                        "backend": backend,
                        "runtime": runtime,
                        "outputs": checks,
                    }
                )
                if any(c["outside_tolerance"] for c in checks):
                    raise ValueError("Reference check failed")
    del expected
    for batch in BATCHES:
        for backend in ("cpu", "wgpu"):
            passes = [("timing", RUNS)] * TRIALS + [
                ("memory", 40),
                ("allocations", 100),
            ]
            for trial, (mode, runs) in enumerate(passes):
                order = RUNTIMES if trial % 2 == 0 else reversed(RUNTIMES)
                for runtime in order:
                    build_mode = "allocations" if mode == "allocations" else "timing"
                    record, _ = launch(
                        binaries[runtime, build_mode], batch, backend, mode, runs
                    )
                    if (
                        backend == "wgpu"
                        and record["device"] != data["host"][runtime + "_gpu"]
                    ):
                        raise ValueError("Selected GPU changed during the comparison")
                    record.update(
                        runtime=runtime,
                        backend=backend,
                        batch=batch,
                        mode=mode,
                        trial=trial + 1 if mode == "timing" else 1,
                    )
                    data["trials"].append(record)
                    print(
                        batch,
                        backend,
                        runtime,
                        mode,
                        round(record["elapsed_ns"] / runs / 1e6, 3),
                        flush=True,
                    )
                    RAW.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--render", type=Path, help="regenerate from a saved JSON run")
    args = parser.parse_args()
    result = (
        json.loads(args.render.read_bytes()) if args.render else measure(args.assets)
    )
    from performance_report import publish

    publish(result, ROOT / "docs")
