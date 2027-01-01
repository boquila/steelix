"""Time one Steelix change and check the outputs against ONNX Runtime CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from zipfile import BadZipFile

import numpy as np

import benchmark_models as hub
import benchmark_performance as suite
from benchmark_io import read_outputs
from performance_gate import valid_outputs, validate_inputs
import other
import point_clouds
import study

# The installed Ultralytics package and this project's study share a name.
sys.path.insert(0, str(study.ROOT))
from tools.ultralytics import accuracy, prepare as catalog

BUILD_CACHE = study.ROOT / "target/quick"
CACHE = study.DATA / "quick"
RUNS = 10
SOURCES = {
    "suite": (suite.MODELS, suite.BATCHES),
    "hub": (study.MANIFEST["models"], study.BATCHES),
    "ultralytics": (catalog.MODELS, catalog.BATCHES),
    "other": (other.MODELS, suite.BATCHES),
}


def select_model(parser, name, batches, source=None, assets=None):
    """Resolve shared model names and validate every requested batch before building."""
    batches = tuple(batches)
    profile = name in study.PROFILE_MODELS and source in (None, "hub")
    if assets is not None and not profile:
        if source and source != "ultralytics":
            parser.error("--dir requires Ultralytics or a Hub model with a prepared sample")
        source = "ultralytics"
    if batches != (1,) and (profile or name in other.MODELS and other.batches(name) == (1,)):
        parser.error(f"{name} processes one sample per call. Use batch 1.")
    matches = [s for s, (models, sizes) in SOURCES.items() if name in models and set(batches) <= set(sizes)]
    if not batches or not matches or (source is not None and source not in matches):
        parser.error(f"unknown model or unsupported batch for the selected study: {name} {batches}")
    # Earlier exports already verified by cases.prepare can be used in place.
    if assets is None and (source or matches[0]) == "ultralytics":
        legacy = study.DATA.parent / "ultra"
        if not (catalog.CACHE / "fixed").is_dir() and (legacy / "fixed").is_dir():
            assets = legacy
    assets = assets or (study.DIRECTORY / "models" if profile else catalog.CACHE)
    return source or matches[0], Path(assets).resolve()


def select_models(parser, names, batches, source=None, assets=None, *, include_all=False):
    """Keep named requests strict and sweep only supported batches with --all."""
    batches = tuple(dict.fromkeys(batches))
    selected = {}
    if not include_all:
        if not names:
            parser.error("Choose one or more models or use --all")
        for name in dict.fromkeys(names):
            origin, path = select_model(parser, name, batches, source, assets)
            selected[origin, name] = path, batches
        return selected

    if names:
        parser.error("Omit model names when using --all")
    if assets is not None and source != "ultralytics":
        parser.error("--all with --dir requires --study ultralytics")
    for origin, (models, sizes) in SOURCES.items():
        if source is not None and origin != source:
            continue
        for name in models:
            allowed = sizes
            if origin == "hub" and name in study.PROFILE_MODELS:
                allowed = (1,)
            elif origin == "other":
                allowed = other.batches(name)
            valid = tuple(b for b in batches if b in allowed)
            if valid:
                _, path = select_model(parser, name, valid, origin, assets)
                selected[origin, name] = path, valid
    if not selected:
        parser.error("No models support the requested batches in the selected study")
    return selected


def reference_dir(source, name):
    """Keep CPU answers in the same location when staging a temporary graph."""
    return CACHE / source if source in ("suite", "ultralytics") else CACHE / source / name


def build(*, cuda=False):
    # Keep incremental code generation and its executables out of release results.
    subprocess.run(
        [
            "cargo", "build", "--release", "--locked", "--no-default-features",
            *(["--features", "cuda"] if cuda else []),
            "--bin", "steelix-bench",
            "--manifest-path", "tools/benchmark/Cargo.toml", "--target-dir", BUILD_CACHE,
        ],
        cwd=study.ROOT,
        env=dict(os.environ, CARGO_INCREMENTAL="1"),
        check=True,
    )
    return BUILD_CACHE / "release" / ("steelix-bench.exe" if os.name == "nt" else "steelix-bench")


def cached_references(cache, name, cases, run):
    """Reuse CPU answers per input. Run only the missing batches together."""
    import onnxruntime as ort

    build = [study.THREADS, ort.__version__, ort.get_build_info()]
    answers, missing = {}, {}
    for batch, case in cases.items():
        key = json.dumps([case, *build], sort_keys=True)
        path = cache / str(batch) / f"{name}.ort-cpu.npz"
        try:
            with np.load(path, allow_pickle=False) as data:
                if data["key"].item() == key:
                    names = data["names"].tolist()
                    answers[batch] = [(n, data[f"arr_{i}"]) for i, n in enumerate(names)]
                    print(f"Reusing ONNX Runtime CPU outputs · batch {batch}", flush=True)
                    continue
        except (BadZipFile, EOFError, KeyError, OSError, ValueError):
            pass  # Recompute missing or incomplete local caches.
        missing[batch] = path, key

    if missing:
        if run is None:
            raise ValueError(f"Missing or incompatible saved CPU reference for {name}")
        fresh = run(tuple(missing))
        for batch, (path, key) in missing.items():
            answers[batch] = list(fresh[batch])
            names, arrays = zip(*answers[batch], strict=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npz")
            try:
                np.savez(tmp, *arrays, key=key, names=names)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    return answers


def stage_hub(name, batches, cache):
    # The full study also parses the graph and lists its operators.
    spec = study.MODELS[name]
    graph = study.DIRECTORY / "models" / f"{name}.onnx"
    if study.digest(graph) != spec["sha256"]:
        raise ValueError(f"{name}.onnx differs from study.json")
    cases = {}
    for batch in batches:
        folder = cache / str(batch)
        folder.mkdir(exist_ok=True, parents=True)
        suite.link_or_copy(graph, folder / "model.onnx")
        shape = [batch, *spec["shape"][1:]]
        cases[batch] = dict(model=name, sha256=spec["sha256"], shape=shape,
                            input_sha256=hub.write_input(folder, shape))
    return cases


def prepare(source, name, batches, cache, assets, *, references=None, paths=None):
    if references is None:
        references = cache.parent if source == "suite" else cache
    cases, reference = stage(source, name, batches, cache, assets, paths=paths)
    return cases, cached_references(references, name, cases, reference)


def stage(source, name, batches, cache, assets, *, paths=None):
    """Stage verified inputs. Defer CPU inference until a reference is requested."""
    if source == "other":
        return other.prepare(name, batches, cache)
    if source == "suite":
        paths = paths or argparse.Namespace(
            assets=suite.ASSETS, models=study.DIRECTORY / "models",
            yolo=study.SUITE / "yolo26n-seg.onnx", text=study.GEMMA_DIR,
        )
        cases, reference = suite.stage(name, paths, batches=batches, cache=cache, link=True)
        validate_inputs(name, {str(b): cases[b] for b in batches}, batches=batches)

        def run(missing):
            expected, names = reference(missing)
            return {b: zip(names, expected[b], strict=True) for b in missing}

        # Keep the existing CPU answers separate from the per-model linked graphs.
        return cases, run

    joint = source == "ultralytics" or name in study.PROFILE_MODELS
    if source == "ultralytics":
        from tools.ultralytics.cases import prepare as images

        cases = {b: images(assets, cache, name, b) for b in batches}
    elif name in study.PROFILE_MODELS:
        cases = {1: point_clouds.prepare(assets, name, cache / "1")}
    else:
        cases = stage_hub(name, batches, cache)

    def run(missing):
        return {b: [(k, v) for k, v, _ in hub.reference(cache / str(b), cases[b]["shape"], joint=joint)]
                for b in missing}

    return cases, run


def check(source, name, batch, cache, case, expected):
    folder = cache / str(batch)
    if source in ("suite", "other"):
        names, arrays = zip(*expected, strict=True)
        options = suite.check_options(name, batch, cache, case, names)
        rows = suite.check(batch, {batch: arrays}, list(names), **options)
        if source == "other":
            return not other.differs(rows), rows
        return valid_outputs(name, batch, rows), rows
    if source == "ultralytics":
        rows = accuracy.compare(case["task"], dict(read_outputs(folder)), dict(expected))
        return not any(r["outside"] or accuracy.decision_changes(r) for r in rows), rows
    if name in study.PROFILE_MODELS:
        rows = point_clouds.compare(folder, dict(expected))
        return not any(r["outside_tolerance"] or r.get("changed_labels") for r in rows), rows
    rows = hub.compare(folder, [(k, v, None) for k, v in expected])
    return not hub.failed({"outputs": rows}), rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--batch", type=int, nargs=1, dest="batches", choices=study.BATCHES)
    sizes.add_argument("--batches", type=int, nargs="+", choices=study.BATCHES)
    parser.add_argument("--backend", choices=(*study.BACKENDS, "cuda"), help="defaults to CPU and WGPU")
    parser.add_argument("--study", choices=SOURCES, help="default: first matching study")
    parser.add_argument("--dir", type=Path, help="Ultralytics assets or Hub ONNX files and samples")
    args = parser.parse_args(argv)
    name, batches = args.model, tuple(dict.fromkeys(args.batches or [1]))
    source, assets = select_model(parser, name, batches, args.study, args.dir)
    # Older tools staged writable copies directly under the study directory.
    # Isolate links from those writes, even when switching branches.
    cache = CACHE / source if source == "ultralytics" else CACHE / source / name
    label = "hub · seeded random inputs" if source == "hub" and name not in study.PROFILE_MODELS else source
    print(f"Quick check · {label} · {name} · {RUNS} calls per batch size · incremental build", flush=True)
    # Keep ONNX Runtime on the main thread while Cargo builds.
    with ThreadPoolExecutor(max_workers=1) as pool:
        compiled = pool.submit(build, cuda=True) if args.backend == "cuda" else pool.submit(build)
        cases, answers = prepare(source, name, batches, cache, assets)
        binary = compiled.result()
    failed = False
    for batch in batches:
        for backend in [args.backend] if args.backend else study.BACKENDS:
            info, _ = suite.launch(
                name, binary, batch, backend, "timing", RUNS, save=True,
                cache=cache, require_joint=source not in ("hub", "other"),
            )
            ok, rows = check(source, name, batch, cache, cases[batch], answers[batch])
            label = backend.upper()
            if backend != "cpu":
                label += " " + info["device"].removesuffix(" (CUDA)")
            if info.get("execution_batch", batch) != batch:
                label += f" (execution batch {info['execution_batch']})"
            rate = batch * RUNS * 1e9 / info["elapsed_ns"]
            ms = statistics.median(info["latency_ns"]) / 1e6
            print(f"{label} · batch {batch} · {rate:.1f} inputs/s · {ms:.2f} ms/batch median · "
                  f"{info['load_ns']/1e6:.2f} ms load · {'outputs passed' if ok else 'outputs differ'}")
            if not ok:
                failed = True
                print(rows)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
