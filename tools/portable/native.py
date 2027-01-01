"""Stage the pinned native components for the single-file distribution."""

import argparse
from importlib.metadata import distribution
import os
from pathlib import Path
import shutil
import subprocess
import sys

TOOLS = Path(__file__).resolve().parents[1]
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
OUT = ROOT / ".steelix-local/portable"
WORK = ROOT / ".steelix-local/portable-work"
SUFFIX = ".exe" if os.name == "nt" else ""


def workers(dest, provider):
    """Keep the two incompatible ORT packages in separate Cargo and runtime directories."""
    import heap_counts

    cache = ROOT / "target" / f"portable-{provider}"
    runtimes = ["ort"] if provider == "cuda" else ["ort", "steelix"]
    features = ["ort-" + provider]
    if "steelix" in runtimes and sys.platform != "darwin":
        features.append("cuda")
    env = dict(os.environ, ORT_CUDA_VERSION="13")
    modes = ["allocations", "timing"]
    if dll := heap_counts.runtime():
        env["STEELIX_ASAN_LIB"] = str(heap_counts.library_dir(dll))
        modes.insert(0, "heap")
    for mode in modes:
        flags = features if mode == "timing" else [*features, mode]
        subprocess.run(["cargo", "build", "--release", "--locked", "--no-default-features",
                        "--manifest-path", TOOLS / "benchmark/Cargo.toml", "--target-dir", cache,
                        "--features", ",".join(flags),
                        *(arg for name in runtimes for arg in ("--bin", name + "-bench"))],
                       cwd=ROOT, env=env, check=True)
        for name in runtimes:
            shutil.copy2(cache / "release" / (name + "-bench" + SUFFIX), dest / f"{name}-{mode}{SUFFIX}")
    return cache / "release"


def runners(dest):
    for path in workers(dest, "webgpu").iterdir():
        if path.name.endswith((".dll", ".dylib")) or ".so" in path.name:
            shutil.copy2(path, dest / path.name)
    if sys.platform == "darwin":
        if not (dest / "libwebgpu_dawn.dylib").is_file():
            raise RuntimeError("Missing Dawn Metal library")
        subprocess.run(["otool", "-L", dest / "ort-timing"], check=True)
    elif os.name == "posix":
        subprocess.run(["ldd", dest / "ort-timing"], check=True)


def stage_library(path, dest):
    # cuDNN and cuBLAS together exceed 1 GB. Share read-only wheel files
    # with the packaging venv and replace links, never their contents.
    target = dest / path.name
    target.unlink(missing_ok=True)
    try:
        target.hardlink_to(path)
    except OSError:
        shutil.copy2(path, target)


def nvidia(dest):
    # ORT's CUDA EP loads cuDNN engines on demand. Keep all sublibraries and
    # their notices together, without copying headers, samples or Python.
    packages = ["nvidia-cuda-nvrtc", "nvidia-curand", "nvidia-cufft", "nvidia-nvjitlink"]
    local = os.environ.get("STEELIX_BENCH_CUDA_LIBS")
    if local and os.name == "nt":
        if Path(local).resolve() == dest.resolve():
            raise ValueError("CUDA source and staging directories must be distinct")
        for pattern in ("cudart64_13.dll", "cublas*64_13.dll", "cudnn*64_9.dll"):
            for path in Path(local).glob(pattern):
                (dest / path.name).unlink(missing_ok=True)
                shutil.copy2(path, dest)
    else:
        packages.extend(["nvidia-cuda-runtime", "nvidia-cublas", "nvidia-cudnn-cu13"])
    for package in packages:
        dist = distribution(package)
        for entry in dist.files:
            if entry.name.endswith(".dll") or ".so." in entry.name:
                stage_library(dist.locate_file(entry), dest)
            elif entry.name.upper().startswith(("LICENSE", "NOTICE", "NVIDIA_SLA")):
                shutil.copy2(dist.locate_file(entry), dest / f"{package}-{entry.name}")


def check_cuda(dest):
    if os.name == "nt":
        required = ("onnxruntime_providers_shared.dll", "onnxruntime_providers_cuda.dll", "DirectML.dll",
                    "curand64_10.dll", "cufft64_12.dll", "nvJitLink_130_0.dll",
                    "cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll",
                    "cudnn64_9.dll", "cudnn_ops64_9.dll", "cudnn_engines_precompiled64_9.dll",
                    "cudnn_graph64_9.dll", "cudnn_cnn64_9.dll", "cudnn_heuristic64_9.dll",
                    "nvrtc64*.dll", "nvrtc-builtins64*.dll")
    else:
        required = ("libonnxruntime_providers_shared.so", "libonnxruntime_providers_cuda.so",
                    "libcurand.so.10",
                    "libcublas.so.13", "libcublasLt.so.13", "libcudart.so.13", "libcufft.so.12",
                    "libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_engines_precompiled.so.9",
                    "libcudnn_graph.so.9", "libcudnn_cnn.so.9", "libcudnn_heuristic.so.9",
                    "libnvrtc.so.13", "libnvrtc-builtins.so.*", "libnvJitLink.so.13")
    for name in required:
        if not any(path.is_file() for path in dest.glob(name)):
            raise RuntimeError(f"Missing CUDA dependency {name}")


def cuda(dest):
    release = workers(dest, "cuda")
    for provider in ("shared", "cuda"):
        lib = f"onnxruntime_providers_{provider}"
        shutil.copy2(release / (lib + ".dll" if os.name == "nt" else "lib" + lib + ".so"), dest)
    if os.name == "nt":
        shutil.copy2(release / "DirectML.dll", dest)
    nvidia(dest)
    check_cuda(dest)
    if os.name == "nt":
        # Verify the actual provider imports, independent of the build machine's PATH.
        import pefile
        imports = ["IMAGE_DIRECTORY_ENTRY_IMPORT", "IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"]
        with pefile.PE(str(dest / "onnxruntime_providers_cuda.dll"), fast_load=True) as provider:
            provider.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY[i] for i in imports])
            for group in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
                for entry in getattr(provider, group, ()):
                    dll = entry.dll.decode("ascii").lower()
                    if dll.startswith(("cu", "nvrtc", "nvjit", "onnxruntime_providers")):
                        print("ONNX Runtime CUDA imports", dll)
                        if not (dest / dll).is_file():
                            raise RuntimeError(f"Unresolved ONNX Runtime CUDA dependency {dll}")
    if sys.platform == "linux":
        linked = subprocess.check_output(["ldd", dest / "libonnxruntime_providers_cuda.so"],
                                         env=dict(os.environ, LD_LIBRARY_PATH=str(dest)), text=True)
        print(linked)
        if any("not found" in line and "libcuda.so.1" not in line for line in linked.splitlines()):
            raise RuntimeError("Unresolved ONNX Runtime CUDA dependencies")


def applications(dest):
    sys.path.insert(0, str(TOOLS / "ultralytics"))
    import verify_app

    work = WORK / "app"
    work.mkdir(parents=True, exist_ok=True)
    verify_app.build(work)
    for name in ("stock", "adapter"):
        shutil.copy2(work / "build-cpu/release" / (name + SUFFIX), dest)
    for lib in (work / "build-cpu/release").iterdir():
        if lib.name.endswith((".dll", ".dylib")) or ".so" in lib.name:
            shutil.copy2(lib, dest / lib.name)
    for name in ("bus", "zidane", "boats"):
        shutil.copy2(work / "stock/assets" / (name + ".jpg"), dest)


def dawn(dest):
    work = WORK / "dawn"
    subprocess.run([sys.executable, TOOLS / "ultralytics/dawn.py", "--dir", work], check=True)
    shutil.copy2(work / "build/webgpu_dawn.dll", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parts = {f.__name__: f for f in (runners, cuda, applications, dawn)}
    parser.add_argument("part", choices=parts)
    part = parser.parse_args().part
    folder = OUT / part
    folder.mkdir(parents=True, exist_ok=True)
    parts[part](folder)
    for file in sorted(folder.iterdir()):
        print(file.name, file.stat().st_size)
