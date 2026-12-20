"""Numerical and timing comparison. Run from the repository root."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--backend", choices=["cpu", "wgpu", "both"], default="both")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--dir", type=Path, default=Path("target/compare"))
    args = parser.parse_args()
    if args.runs < 1 or args.threads < 1:
        parser.error("runs and threads must be positive")
    args.dir.mkdir(exist_ok=True, parents=True)
    data = args.model.read_bytes()
    if data.startswith(b"BQMODEL\x01"):
        pos = 12 + int.from_bytes(data[8:12], "little")
        length = int.from_bytes(data[pos : pos + 4], "little")
        data = data[pos + 4 : pos + 4 + length]
    (args.dir / "model.onnx").write_bytes(data)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    ref = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
    (x,) = ref.get_inputs()
    if args.image:
        from PIL import Image

        im = Image.open(args.image).convert("RGB").resize(x.shape[2:][::-1])
        values = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    else:
        values = np.random.default_rng(42).random(x.shape, dtype=np.float32)
    values = np.ascontiguousarray(values)
    values.tofile(args.dir / "input.bin")
    feed = {x.name: values}
    times = []
    for _ in range(5 + args.runs):
        t = time.perf_counter()
        expected = ref.run(None, feed)
        times.append((time.perf_counter() - t) * 1000)
    print(
        f"ORT {ort.__version__} CPU ({args.threads} threads) median {np.median(times[5:]):.3f} ms",
        flush=True,
    )
    metadata = [[o.name, list(y.shape)] for o, y in zip(ref.get_outputs(), expected)]
    del ref
    binary = Path(
        "target/release/examples/bench" + (".exe" if sys.platform == "win32" else "")
    )
    failed = False
    for backend in ["cpu", "wgpu"] if args.backend == "both" else [args.backend]:
        subprocess.run(
            [binary, args.dir, backend, str(args.threads), str(args.runs)], check=True
        )
        outputs = json.loads((args.dir / "outputs.json").read_text())
        if outputs != metadata:
            raise ValueError(f"{backend} returned {outputs}, expected {metadata}")
        for i, y in enumerate(expected):
            actual = np.fromfile(args.dir / f"out{i}.bin", dtype="<f4").reshape(y.shape)
            err = np.abs(actual - y)
            bad = ~np.isclose(actual, y, atol=1e-4, rtol=1e-4)
            print(
                f"  output {i} max abs {err.max():.7g}, mean {err.mean():.7g}, outside tolerance {bad.sum()}/{y.size}",
                flush=True,
            )
            failed |= bad.any()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
