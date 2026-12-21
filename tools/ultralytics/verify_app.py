"""Compare predictions from the unmodified Ultralytics app and the optional Steelix adapter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
from tempfile import TemporaryDirectory

from compare import LIMITS, compare
from prepare import BATCHES, CACHE, FILES, HERE, IMAGES, REPO, REVISION, digest, sources, text_digest

BACKENDS = ("cpu", "steelix-cpu", "steelix-wgpu")


def identity(root):
    suffix = ".exe" if os.name == "nt" else ""
    files = [REPO / "Cargo.toml", *sorted((REPO / "src").rglob("*.rs"))]
    sources = hashlib.sha256()
    for path in files:
        sources.update(path.relative_to(REPO).as_posix().encode())
        sources.update(bytes.fromhex(text_digest(path)))
    return dict(revision=REVISION, patch=text_digest(HERE / "steelix.patch"),
                runtime=sources.hexdigest(), verifier=text_digest(HERE / "verify.rs"),
                manifest=text_digest(HERE / "Cargo.toml.in"),
                **{k: digest(root / "build-cpu/release" / (k + suffix)) for k in ("stock", "adapter")})


def build(root):
    stock = sources(root)
    adapter = root / "adapter"
    if not adapter.exists():
        sp.run(["git", "-C", stock, "worktree", "add", "--detach", adapter, REVISION], check=True)
    git = ["git", "-C", adapter]
    if sp.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError(f"Unexpected revision in {adapter}")
    patch = (HERE / "steelix.patch").read_text(encoding="utf-8").replace(
        'path = "../../.."', "path = " + json.dumps(os.path.relpath(REPO, adapter).replace("\\", "/"))
    ).encode()
    apply = [*git, "apply", "--unidiff-zero"]
    if sp.run([*apply, "--check", "--reverse"], input=patch, capture_output=True).returncode:
        sp.run([*git, "diff", "--quiet", "HEAD"], check=True)
        sp.run(apply, input=patch, check=True)
    # The relative dependency path changes the Git blob ID on each machine.
    def changes(data):
        return [s for s in data.splitlines() if not s.startswith(b"index ")]

    actual = sp.check_output([*git, "diff", "--no-color", "--no-ext-diff", "-U0", "HEAD"])
    if changes(patch) != changes(actual):
        raise ValueError(f"{adapter} differs from the checked-in adapter patch")
    for app in (stock, adapter):
        package = root / ("check-" + app.name)
        package.mkdir(exist_ok=True)
        spec = (HERE / "Cargo.toml.in").read_text().replace("@APP@", app.name)
        spec = spec.replace("@TOOLS@", os.path.relpath(HERE.parent, package).replace("\\", "/"))
        spec = spec.replace("@ADAPTER@", ', features = ["steelix"]' if app == adapter else "")
        cargo = package / "Cargo.toml"
        cargo.write_text(spec, encoding="utf-8")
        if not (package / "Cargo.lock").exists():
            shutil.copyfile(stock / "Cargo.lock", package / "Cargo.lock")
        target = root / "build-cpu"
        sp.run(["cargo", "build", "--release", "--manifest-path", cargo, "--target-dir", target], check=True)
        out = target / "release"
        suffix = ".exe" if os.name == "nt" else ""
        shutil.copy2(out / f"ultra-study{suffix}", out / (app.name + suffix))
    (root / "build-cpu/identity.json").write_text(json.dumps(identity(root)))


def check(root, name, batch, mode):
    graph = root / "models" / f"{name}.onnx"
    if graph.name in FILES:
        expected = FILES[graph.name]
    else:
        graph = root / "fixed/1" / graph.name
        expected = json.loads(graph.with_suffix(".json").read_bytes())["sha256"]
    if digest(graph) != expected:
        raise ValueError(f"Unverified graph {graph}")
    files = ("boats", "zidane", "bus") if name.endswith("-obb") else ("bus", "zidane", "boats")
    paths = [root / "stock/assets" / f"{files[i % len(files)]}.jpg" for i in range(batch)]
    result = dict(model=name, batch=batch, graph=expected, padding=mode, images=[p.name for p in paths])
    with TemporaryDirectory(dir=root) as tmp:
        for side in BACKENDS:
            binary = "stock" if side == "cpu" else "adapter"
            exe = root / "build-cpu/release" / (binary + (".exe" if os.name == "nt" else ""))
            dest = Path(tmp) / side
            output = sp.check_output([exe, graph, side, dest, mode, *paths], text=True, timeout=600)
            info = json.loads(output.splitlines()[-1])
            if info["batch"] != batch or (side == "steelix-wgpu" and "Vulkan" not in info["provider"]):
                raise ValueError(f"Unexpected image API result {info}")
            if side != "cpu":
                info["errors"] = compare(Path(tmp) / "cpu", dest)
                for k, v in info["errors"].items():
                    if k in LIMITS and v > LIMITS[k]:
                        raise ValueError(f"{side} {k} = {v} exceeds {LIMITS[k]}")
            result[side] = info
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=CACHE)
    parser.add_argument("--models", nargs="+", choices=IMAGES, default=IMAGES)
    parser.add_argument("--batches", nargs="+", type=int, choices=BATCHES, default=BATCHES)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--rect", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.dir.resolve()
    if args.build:
        build(root)
    os.environ.update(RAYON_NUM_THREADS="8", WGPU_BACKEND="vulkan")
    mode = "rect" if args.rect else "fixed"
    stamp = root / "build-cpu/identity.json"
    if not stamp.is_file() or (proof := json.loads(stamp.read_bytes())) != identity(root):
        parser.error("Build both applications from the current sources with --build")
    if not args.build:
        sources(root)
    failures = 0
    with (args.output or root / f"app-{mode}.jsonl").open("w") as out:
        for name in args.models:
            for b in args.batches:
                try:
                    row = check(root, name, b, mode)
                    row["build"] = proof
                    print(name, b, "ok", flush=True)
                except (ValueError, OSError, sp.SubprocessError) as exc:
                    row = dict(model=name, batch=b, error=str(exc))
                    print(name, b, "ERROR", exc, flush=True)
                    failures += 1
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
