"""Time one Steelix change and check the outputs against ONNX Runtime CPU."""
import argparse
import os
from pathlib import Path
import statistics
import subprocess
import sys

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
            "cargo", "build", "--release", "--locked", "--bin", "steelix-bench",
            "--manifest-path", "tools/benchmark/Cargo.toml", "--target-dir", CACHE,
        ],
        cwd=study.ROOT,
        env=dict(os.environ, CARGO_INCREMENTAL="1", ORT_SKIP_DOWNLOAD="1"),
        check=True,
    )
    return CACHE / "release" / ("steelix-bench.exe" if os.name == "nt" else "steelix-bench")


def prepare(source, name, batch, cache, assets):
    """Reuse the full study's graph, inputs and output checks for just one batch."""
    folder = cache / str(batch)
    folder.mkdir(exist_ok=True, parents=True)
    if source == "suite":
        paths = argparse.Namespace(
            assets=suite.ASSETS, models=study.DIRECTORY / "models",
            yolo=study.SUITE / "yolo26n-seg.onnx", text=study.GEMMA_DIR,
        )
        inputs, expected, names = suite.prepare(name, paths, batches=(batch,), cache=cache)
        validate_inputs(name, {str(batch): inputs[batch]}, batches=(batch,))

        def verify():
            rows = suite.check(batch, expected, names, cache=cache, classification=name == study.SPECIESNET)
            return valid_outputs(name, batch, rows), rows

    elif source == "ultralytics":
        from tools.ultralytics.cases import prepare as images

        case = images(assets, cache, name, batch)
        ref = {k: v for k, v, _ in hub.reference(folder, case["shape"], joint=True)}

        def verify():
            rows = accuracy.compare(case["task"], accuracy.outputs(folder), ref)
            return not any(r["outside"] or accuracy.decision_changes(r) for r in rows), rows

    else:
        case = hub.prepare(study.DIRECTORY / "models" / f"{name}.onnx", batch, folder)
        expected = hub.reference(folder, case["shape"])

        def verify():
            rows = hub.compare(folder, expected)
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
    parser.add_argument("--dir", type=Path, default=catalog.CACHE, help="Ultralytics assets")
    args = parser.parse_args(argv)
    name, batch = args.model, args.batch
    matches = [s for s, (models, batches) in sources.items() if name in models and batch in batches]
    if not matches or (args.study and args.study not in matches):
        parser.error(f"unknown model or unsupported batch for the selected study: {name} batch {batch}")
    source = args.study or matches[0]
    # Keep the catalog's hard-linked graphs separate from writable copies.
    cache = CACHE / source
    print(f"Quick check · {source} · {name} · batch {batch} · {RUNS} calls · incremental build", flush=True)
    binary = build()
    verify = prepare(source, name, batch, cache, args.dir.resolve())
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
