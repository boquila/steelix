"""Build the Vulkan variant of ONNX Runtime 1.31's Dawn library on Windows.

Run in an x64 MSVC developer shell with Ninja, CMake, Git and Jinja2.
Builds into an isolated directory and leaves the packaged library intact.
"""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess as sp
import sys

REVISION = "402979ac1bef89dcd55add41eaa7277c407599eb"
DAWN = "v20260916.214021"  # cmake/deps.txt in this ONNX Runtime build
SHA = "507949fd45d7ca0cfc672617fd1e06ee02ce23c4f32856b342c48133e71d682e"
OPTIONS = """
CMAKE_BUILD_TYPE=Release DAWN_BUILD_MONOLITHIC_LIBRARY=SHARED BUILD_SHARED_LIBS=OFF
DAWN_FORCE_SYSTEM_COMPONENT_LOAD=ON DAWN_ENABLE_VULKAN=ON TINT_BUILD_SPV_WRITER=ON
DAWN_ENABLE_D3D11=OFF DAWN_ENABLE_D3D12=OFF DAWN_ENABLE_NULL=OFF DAWN_ENABLE_INSTALL=ON
DAWN_BUILD_TESTS=OFF DAWN_BUILD_SAMPLES=OFF DAWN_BUILD_BENCHMARKS=OFF DAWN_ENABLE_RTTI=ON
DAWN_ENABLE_DESKTOP_GL=OFF DAWN_ENABLE_OPENGLES=OFF DAWN_SUPPORTS_GLFW_FOR_WINDOWING=OFF
DAWN_USE_GLFW=OFF DAWN_USE_WINDOWS_UI=OFF DAWN_USE_X11=OFF DAWN_USE_WAYLAND=OFF
DAWN_BUILD_NODE_BINDINGS=OFF DAWN_USE_BUILT_DXC=OFF DAWN_SUPPORTS_CXX_MODULES=OFF
DAWN_ENABLE_SPIRV_VALIDATION=OFF DAWN_BUILD_PROTOBUF=OFF DAWN_FETCH_DEPENDENCIES=OFF
DAWN_JINJA2_DIR= DAWN_MARKUPSAFE_DIR= ABSL_PROPAGATE_CXX_STD=ON
TINT_BUILD_GLSL_WRITER=OFF TINT_BUILD_GLSL_VALIDATOR=OFF TINT_BUILD_HLSL_WRITER=OFF
TINT_BUILD_TESTS=OFF TINT_BUILD_CMD_TOOLS=OFF TINT_BUILD_IR_BINARY=OFF
TINT_BUILD_SPV_READER=OFF TINT_BUILD_WGSL_WRITER=ON
"""


def run(*command):
    sp.run(command, check=True)


def fetch(path, url):
    run("curl.exe", "--retry", "3", "-fsSL", url, "-o", path)


def sources(root):
    src = root / "source"
    archive = root / "dawn.zip"
    fetch(archive, f"https://codeload.github.com/google/dawn/zip/refs/tags/{DAWN}")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected Dawn archive")
    src.mkdir()
    run("tar.exe", "-xf", archive, "--strip-components=1", "-C", src)
    run("git", "-C", src, "init", "-q")
    # Other ORT patches target the DirectX and Emscripten builds.
    path = root / "dawn_binskim.patch"
    try:
        fetch(path, f"https://raw.githubusercontent.com/microsoft/onnxruntime/{REVISION}/cmake/patches/dawn/{path.name}")
    except sp.CalledProcessError:
        run("curl.exe", "--retry", "3", "-fsSL", "-H", "Accept: application/vnd.github.raw+json",
            f"https://api.github.com/repos/microsoft/onnxruntime/contents/cmake/patches/dawn/{path.name}?ref={REVISION}",
            "-o", path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != "e9904ba1dfcfc090774a4d266cdb11d2c2f8f9cb436e900faa39a0b5cdf239a2":
        raise ValueError("Unexpected Dawn patch")
    run("git", "-C", src, "apply", "--ignore-space-change", path)
    deps = (src / "DEPS").read_text(encoding="utf-8")
    for lib in ("abseil-cpp", "spirv-headers", "spirv-tools", "vulkan-headers", "vulkan-utility-libraries"):
        out = src / "third_party" / lib
        archive = root / f"{lib}.tgz"
        if lib == "abseil-cpp":
            rev = re.search(r"abseil-cpp@([0-9a-f]{40})", deps)[1]
            fetch(archive, f"https://chromium.googlesource.com/chromium/src/third_party/abseil-cpp/+archive/{rev}.tar.gz")
            strip = []
        else:
            out /= "src"
            name, rev = re.search(rf"github.com/(KhronosGroup/{lib})@([0-9a-f]{{40}})", deps, re.I).groups()
            fetch(archive, f"https://codeload.github.com/{name}/tar.gz/{rev}")
            strip = ["--strip-components=1"]
        out.mkdir(exist_ok=True, parents=True)
        run("tar.exe", "-xf", archive, *strip, "-C", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(".steelix-local/data/ultralytics/dawn"))
    args = parser.parse_args()
    root = args.dir.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if not (root / "ready").exists():
        sources(root)
        (root / "ready").touch()
    build = root / "build"
    run("cmake", "-S", root / "source", "-B", build, "-G", "Ninja",
        f"-DPython3_EXECUTABLE={sys.executable}", *("-D" + s for s in OPTIONS.split()))
    run("cmake", "--build", build, "--parallel", "5", "--target", "webgpu_dawn")
    print(build / "webgpu_dawn.dll")
