"""Package a native Steelix CLI build and verify it outside the build tree."""

from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib


def package(target, platform):
    version = tomllib.loads(Path("Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    tag = os.environ.get("RELEASE_TAG")
    if tag and tag.removeprefix("v") != version:
        raise SystemExit(f"Release tag {tag} must match Cargo.toml version {version}")

    name = "steelix.exe" if os.name == "nt" else "steelix"
    archive_format = "zip" if os.name == "nt" else "gztar"
    with TemporaryDirectory() as temp:
        stage = Path(temp) / "package"
        stage.mkdir()
        shutil.copy2(Path("target") / target / "release" / name, stage)
        shutil.copy2("LICENSE", stage)
        archive = Path(shutil.make_archive(f"target/dist/steelix-{platform}", archive_format, stage))

        extracted = Path(temp) / "extracted"
        shutil.unpack_archive(archive, extracted)
        if (extracted / "LICENSE").read_bytes() != Path("LICENSE").read_bytes():
            raise SystemExit("Packaged license differs from LICENSE")

        def run(*args):
            return subprocess.check_output([extracted / name, *args], cwd=extracted, encoding="utf-8")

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

    with archive.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    archive.with_name(archive.name + ".sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="ascii", newline="\n"
    )


if __name__ == "__main__":
    package(*sys.argv[1:])
