"""Package and test a native CLI or C SDK outside the build tree."""

from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib


WINDOWS = sys.platform == "win32"
MACOS = sys.platform == "darwin"
CLI = "steelix.exe" if WINDOWS else "steelix"


def stage_sdk(build, stage):
    for directory in ("include", "lib", "examples"):
        (stage / directory).mkdir()
    shutil.copy2("capi/include/steelix.h", stage / "include")
    shutil.copy2("docs/c-api.md", stage / "README.md")
    shutil.copy2("capi/examples/infer.c", stage / "examples")
    shutil.copy2("tests/fixtures/linear.onnx", stage / "examples")
    if WINDOWS:
        (stage / "bin").mkdir()
        shutil.copy2(build / "steelix_c.dll", stage / "bin")
        shutil.copy2(build / "steelix_c.dll.lib", stage / "lib/steelix_c.lib")
    else:
        library = "libsteelix_c.dylib" if MACOS else "libsteelix_c.so"
        shutil.copy2(build / library, stage / "lib")


def check_sdk(root, version):
    compiler = "clang" if WINDOWS else "cc"
    command = [compiler, "-std=c11", "-Wall", "-Wextra", "-Werror", "-Iinclude", "examples/infer.c"]
    if WINDOWS:
        # Keep the executable beside the DLL, as it would be in a native app.
        exe = root / "bin/infer.exe"
        command += ["lib/steelix_c.lib"]
    else:
        exe = root / "infer"
        if MACOS:
            names = subprocess.check_output(["otool", "-D", root / "lib/libsteelix_c.dylib"], text=True)
            if "@rpath/libsteelix_c.dylib" not in names.split():
                raise SystemExit("Packaged macOS library needs a relocatable install name")
        origin = "@loader_path" if MACOS else "$ORIGIN"
        command += ["-Llib", "-lsteelix_c", f"-Wl,-rpath,{origin}/lib"]
    subprocess.run([*command, "-o", exe], cwd=root, check=True)
    # Run from outside the SDK so finding the library cannot depend on the working directory.
    model = root / "examples/linear.onnx"
    if WINDOWS:
        model = model.rename(model.with_name("模型 test.onnx"))
    output = subprocess.check_output([exe, model], cwd=root.parent, text=True)
    if output.splitlines() != [f"Steelix {version}", "y [-9, -11, -13]"]:
        raise SystemExit(f"Unexpected SDK example output: {output}")


def check_cli(root, version):
    def run(*args):
        return subprocess.check_output([root / CLI, *args], cwd=root, encoding="utf-8")

    if run("--version").strip() != f"steelix {version}":
        raise SystemExit("Packaged CLI version differs from Cargo.toml")
    model = Path("tests/fixtures/identity.onnx").resolve()
    if (
        "Identity" not in run("summary", model)
        or json.loads(run("summary", model, "--json", "--full"))["nodes"][0]["op_type"] != "Identity"
        or "Loaded on CPU" not in run("check", model)
        or run("weights", model) != "0\n"
        or run("weights", model.with_name("linear.onnx")) != "9\n"
        or "digraph steelix" not in run("plot", model)
    ):
        raise SystemExit("Packaged CLI failed its model checks")


def package(kind, target, platform):
    with Path("Cargo.toml").open("rb") as manifest:
        version = tomllib.load(manifest)["workspace"]["package"]["version"]
    tag = os.environ.get("RELEASE_TAG")
    if tag and tag.removeprefix("v") != version:
        raise SystemExit(f"Release tag {tag} must match Cargo.toml version {version}")

    build = Path("target") / target / "release"
    prefix, check = {"cli": ("steelix", check_cli), "sdk": ("steelix-c", check_sdk)}[kind]
    with TemporaryDirectory() as temp:
        stage = Path(temp) / "package"
        stage.mkdir()
        shutil.copy2("LICENSE", stage)
        if kind == "sdk":
            stage_sdk(build, stage)
        else:
            shutil.copy2(build / CLI, stage)
        name = f"target/dist/{prefix}-{platform}"
        archive = Path(shutil.make_archive(name, "zip" if WINDOWS else "gztar", stage))

        extracted = Path(temp) / "extracted"
        shutil.unpack_archive(archive, extracted)
        if (extracted / "LICENSE").read_bytes() != Path("LICENSE").read_bytes():
            raise SystemExit("Packaged license differs from LICENSE")
        check(extracted, version)

    with archive.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    archive.with_name(archive.name + ".sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="ascii", newline="\n"
    )


if __name__ == "__main__":
    package(*sys.argv[1:])
