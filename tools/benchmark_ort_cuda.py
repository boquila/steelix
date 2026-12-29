"""Add ONNX Runtime CUDA throughput to the README without rerunning existing backends."""
import argparse
import ctypes
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import benchmark_performance as suite
import performance_gate as gate
import study
import webgpu_trace

PROVIDER = "CUDAExecutionProvider"
PROFILE = "FP32 (use_tf32=0)"
DEFAULT = suite.CACHE / "with-ort-cuda.json"


def device_zero():
    """Use the same visible ordinal as the runner, without changing CUDA_VISIBLE_DEVICES."""
    lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    device, name = ctypes.c_int(), ctypes.create_string_buffer(256)
    if (lib.cuInit(0) or lib.cuDeviceGet(ctypes.byref(device), 0)
            or lib.cuDeviceGetName(name, len(name), device)):
        raise ValueError("Cannot identify CUDA device 0")
    return name.value.decode()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def identity(binary, base):
    host = study.host_identity(binary.parent)
    libs = host.pop("libraries")
    if any(v != base["host"].get(k) for k, v in host.items()) or device_zero() != base["host"]["ort_gpu"]:
        raise ValueError("Use the original host, driver, GPU and ONNX Runtime CPU reference")
    libraries = {k: v for k, v in libs.items() if "onnxruntime_providers" in k and ("cuda" in k or "shared" in k)}
    if os.name == "nt":
        for name in ("cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll", "cudnn64_9.dll"):
            path = binary.parent / name
            if not path.is_file():
                path = next((Path(p) / name for p in os.get_exec_path() if (Path(p) / name).is_file()), path)
            if not path.is_file():
                raise ValueError(f"Missing CUDA dependency for ONNX Runtime: {name}")
            libraries[name] = study.digest(path)
    return dict(binary_sha256=study.digest(binary), libraries=libraries, device=base["host"]["ort_gpu"],
                precision=PROFILE, revision=suite.command("git", "rev-parse", "HEAD"))


def run_case(model, batch, binary, folder, expected, reference):
    def run(save):
        info, version = suite.launch(model["model"], binary, batch, "cuda", "timing",
                                     1 if save else suite.RUNS, save=save, profile=save, cache=folder)
        if info["device"] != "CUDA device 0":
            raise ValueError("ONNX Runtime did not select the expected CUDA device")
        if record.setdefault("ort_build", version) != version:
            raise ValueError("ONNX Runtime build changed during timing")
        info.update(model=model["model"], batch=batch, runtime="ort", backend="cuda", mode="timing",
                    cpu_fallback_allowed=True)
        return info

    record = model["ort_cuda"]
    name = model["model"]
    names, arrays = zip(*expected, strict=True)
    source = model["inputs"][str(batch)]
    info = run(True)
    opts = suite.check_options(name, batch, folder, source, names)
    outputs = suite.check(batch, {batch: arrays}, names, **opts)
    check = dict(model=name, batch=batch, runtime="ort", backend="cuda", device=info["device"],
                 cpu_fallback_allowed=True, source_sha256=digest(source),
                 reference_sha256=study.digest(reference), outputs=outputs)
    webgpu_trace.consume(info["profile"], check, (name, batch), gpu=PROVIDER)
    print(name, batch, check["provider_nodes"], "outside tolerance",
          [o["outside_tolerance"] for o in outputs], flush=True)
    if not gate.valid_outputs(name, batch, outputs):
        raise ValueError(f"Output check failed for {name} batch {batch}: {outputs}")
    record["checks"].append(check)
    for trial in range(1, suite.TRIALS + 1):
        row = dict(run(False), trial=trial)
        record["trials"].append(row)
        print(name, batch, trial, f"{batch * suite.RUNS * 1e9 / row['elapsed_ns']:.2f} inputs/s", flush=True)


def measure(base, binary, output):
    import quick
    import performance_report as report

    report.collect(base, pinned=True)
    build = identity(binary, base["models"][0])
    output.parent.mkdir(exist_ok=True, parents=True)
    root = quick.CACHE / "suite"
    root.mkdir(exist_ok=True, parents=True)
    if output.exists():
        saved = json.loads(output.read_bytes())
        if without_cuda(saved) != without_cuda(base):
            raise ValueError("Different source study in the saved comparison")
        base = saved
    for model in base["models"]:
        name = model["model"]
        gate.validate_protocol(model)
        record = model.setdefault("ort_cuda", dict(**build, created_utc=datetime.now(UTC).isoformat(),
                                                  checks=[], trials=[]))
        if any(record.get(k) != v for k, v in build.items() if k != "revision"):
            raise ValueError("ONNX Runtime CUDA build differs from the saved measurements")
        done = {c["batch"] for c in record["checks"]}
        batches = [b for b in suite.BATCHES if b not in done]
        if not batches:
            continue
        with TemporaryDirectory(prefix="ort-cuda-", dir=root) as tmp:
            folder = Path(tmp)
            inputs, answers = quick.prepare("suite", name, batches, folder, None)
            for batch in batches:
                if inputs[batch] != model["inputs"][str(batch)]:
                    raise ValueError(f"Graph or input changed for {name} batch {batch}")
                run_case(model, batch, binary, folder, answers[batch],
                         root / str(batch) / f"{name}.ort-cpu.npz")
                partial = output.with_suffix(".tmp")
                partial.write_text(json.dumps(base, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
                partial.replace(output)
    if identity(binary, base["models"][0]) != build:
        raise ValueError("Host or binary changed during measurement")
    print(output)


def without_cuda(data):
    return dict(data, models=[{k: v for k, v in m.items() if k != "ort_cuda"} for m in data["models"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=study.ROOT / "docs/performance-comparison.json")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--runner", type=Path, default=suite.BUILD_CACHE / "release" /
                        ("ort-cuda-timing.exe" if os.name == "nt" else "ort-cuda-timing"))
    args = parser.parse_args()
    if args.base.resolve() == args.output.resolve():
        parser.error("Choose a separate output file to preserve the original study")
    measure(json.loads(args.base.read_bytes()), args.runner.resolve(strict=True), args.output)


if __name__ == "__main__":
    main()
