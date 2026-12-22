"""Time one Steelix change and check the outputs against ONNX Runtime CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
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
from performance_gate import valid_outputs, validate_inputs
import study

# The installed Ultralytics package and this project's study share a name.
sys.path.insert(0, str(study.ROOT))
from tools.ultralytics import accuracy, prepare as catalog

CACHE = study.ROOT / "target/quick"
RUNS = 10


def build():
    # Keep incremental code generation and its executables out of release results.
    subprocess.run(
        [
            "cargo", "build", "--release", "--locked", "--no-default-features",
            "--bin", "steelix-bench",
            "--manifest-path", "tools/benchmark/Cargo.toml", "--target-dir", CACHE,
        ],
        cwd=study.ROOT,
        env=dict(os.environ, CARGO_INCREMENTAL="1"),
        check=True,
    )
    return CACHE / "release" / ("steelix-bench.exe" if os.name == "nt" else "steelix-bench")


def cached_reference(path, case, run):
    """Cache CPU answers only. Always run Steelix on the freshly prepared input."""
    import onnxruntime as ort

    # The study provides graph, input and any external weight digests.
    key = json.dumps([case, study.THREADS, ort.__version__, ort.get_build_info()], sort_keys=True)
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                if data["key"].item() == key:
                    rows = [(name, data[f"arr_{i}"]) for i, name in enumerate(data["names"].tolist())]
                    print("Reusing ONNX Runtime CPU outputs", flush=True)
                    return rows
        except (BadZipFile, EOFError, KeyError, OSError, ValueError):
            pass  # Recompute incomplete local caches.
    rows = list(run())
    names, arrays = zip(*rows, strict=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, *arrays, key=key, names=names)
    tmp.replace(path)
    return rows


def stage_hub(name, batch, folder):
    # The pinned shape is enough for the quick check. The full study also
    # parses the graph to verify its batch dimension and list its operators.
    spec = study.MODELS[name]
    graph = folder / "model.onnx"
    suite.link_or_copy(study.DIRECTORY / "models" / f"{name}.onnx", graph)
    if study.digest(graph) != spec["sha256"]:
        raise ValueError(f"{name}.onnx differs from study.json")
    shape = [batch, *spec["shape"][1:]]
    return dict(model=name, sha256=spec["sha256"], shape=shape, input_sha256=hub.write_input(folder, shape))


def prepare(source, name, batch, cache, assets):
    """Reuse the full study's graph, inputs and output checks for just one batch."""
    folder = cache / str(batch)
    folder.mkdir(exist_ok=True, parents=True)
    saved = folder / f"{name}.ort-cpu.npz"
    if source == "suite":
        paths = argparse.Namespace(
            assets=suite.ASSETS, models=study.DIRECTORY / "models",
            yolo=study.SUITE / "yolo26n-seg.onnx", text=study.GEMMA_DIR,
        )
        inputs, reference = suite.stage(name, paths, batches=(batch,), cache=cache)
        validate_inputs(name, {str(batch): inputs[batch]}, batches=(batch,))

        def run():
            expected, names = reference()
            return zip(names, expected[batch], strict=True)

        names, arrays = zip(*cached_reference(saved, inputs[batch], run), strict=True)

        def verify():
            rows = suite.check(batch, {batch: arrays}, list(names), cache=cache,
                               classification=name == study.SPECIESNET)
            return valid_outputs(name, batch, rows), rows

        return verify

    joint = source == "ultralytics"
    if joint:
        from tools.ultralytics.cases import prepare as images

        case = images(assets, cache, name, batch)
    else:
        case = stage_hub(name, batch, folder)

    def run():
        return [(k, v) for k, v, _ in hub.reference(folder, case["shape"], joint=joint)]

    expected = cached_reference(saved, case, run)

    def verify():
        if joint:
            rows = accuracy.compare(case["task"], accuracy.outputs(folder), dict(expected))
            return not any(r["outside"] or accuracy.decision_changes(r) for r in rows), rows
        rows = hub.compare(folder, [(k, v, None) for k, v in expected])
        return not hub.failed({"outputs": rows}), rows

    return verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--batch", type=int, default=1, choices=study.BATCHES)
    parser.add_argument("--backend", choices=study.BACKENDS, help="default: both")
    sources = {
        "suite": (suite.MODELS, suite.BATCHES),
        "hub": (study.MODELS, study.BATCHES),
        "ultralytics": (catalog.MODELS, catalog.BATCHES),
    }
    parser.add_argument("--study", choices=sources, help="default: first matching study")
    parser.add_argument("--dir", type=Path, help="select Ultralytics and use this asset directory")
    args = parser.parse_args(argv)
    if args.dir is not None:
        if args.study and args.study != "ultralytics":
            parser.error("--dir is only for the Ultralytics study")
        args.study = "ultralytics"
    name, batch = args.model, args.batch
    matches = [s for s, (models, batches) in sources.items() if name in models and batch in batches]
    if not matches or (args.study and args.study not in matches):
        parser.error(f"unknown model or unsupported batch for the selected study: {name} batch {batch}")
    source = args.study or matches[0]
    # Avoid writing through graph links, including with older tools that
    # staged writable Hub copies directly under the study directory.
    cache = CACHE / source / name if source == "hub" else CACHE / source
    print(f"Quick check · {source} · {name} · batch {batch} · {RUNS} calls · incremental build", flush=True)
    # Overlap Cargo and native library loading with input preparation.
    # Join both workers before timing even when using a cached CPU answer.
    with ThreadPoolExecutor(max_workers=2) as pool:
        compiled = pool.submit(build)
        provider = pool.submit(import_module, "onnxruntime")
        verify = prepare(source, name, batch, cache, (args.dir or catalog.CACHE).resolve())
        provider.result()
        binary = compiled.result()
    failed = False
    for backend in [args.backend] if args.backend else study.BACKENDS:
        info, _ = suite.launch(
            name, binary, batch, backend, "timing", RUNS, save=True,
            cache=cache, require_joint=source != "hub",
        )
        ok, rows = verify()
        label = "CPU" if backend == "cpu" else f"WGPU {info['device']}"
        if info.get("execution_batch", batch) != batch:
            label += f" (execution batch {info['execution_batch']})"
        rate = batch * RUNS * 1e9 / info["elapsed_ns"]
        ms = statistics.median(info["latency_ns"]) / 1e6
        print(f"{label} · {rate:.1f} inputs/s · {ms:.2f} ms/batch median · "
              f"{info['load_ns']/1e6:.2f} ms load · {'outputs passed' if ok else 'outputs differ'}")
        if not ok:
            failed = True
            print(rows)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
