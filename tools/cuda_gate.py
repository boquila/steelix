"""Audit Steelix CUDA against each backend in the CUDA report."""

import json
from collections import Counter
from pathlib import Path

import cuda_report
import performance_gate as gate


def gain(first, current):
    """Keep the denominator on the same backend for both batch sizes."""
    base = first.get(cuda_report.RATE)
    rate = current.get(cuda_report.RATE)
    return rate / base if base and rate else None


def findings(keys, rows):
    # The report orders CUDA, WGPU, CPU, then the ONNX Runtime GPU paths.
    # The gate's "ort" slot also holds Steelix WGPU and CPU comparisons.
    first = {}
    for model, batch, cases in rows:
        if batch == 1:
            first[model] = cases
        for i in range(1, len(keys)):
            device = "CPU" if i == 2 else "GPU"
            name = f"{model} {keys[0][0]} vs {keys[i][0]}"
            pair = {"steelix": cases[0], "ort": cases[i]}
            for case, metric, status in gate.exceptions(f"{name} batch {batch}", device, pair):
                yield case, metric, "loss" if status == "ort" else status
            if keys[i][0] == cuda_report.ORT_CUDA and not cases[i]["outputs_valid"]:
                yield f"{name} batch {batch}", "ONNX Runtime CUDA output check", "raw differences"
            if batch != 1:
                left = gain(first[model][0], cases[0])
                right = gain(first[model][i], cases[i])
                status = gate.outcome(left, right, higher=True)
                if status != "steelix":
                    yield (f"{name} batch 1 to {batch}", "throughput gain",
                           "loss" if status == "ort" else status)


def audit(suite):
    if not suite.get("models") or any("cuda" not in m for m in suite["models"]):
        raise ValueError("Missing CUDA comparisons. Run the five-model study with --cuda.")
    gate.validate_series(suite, final=True)
    # Use the same verified checks, trial medians and metric units as the plots.
    yield from findings(*cuda_report.collect(suite, include_ort_cuda=True))


def main():
    path = Path(__file__).resolve().parents[1] / "docs" / "performance-comparison.json"
    try:
        rows = list(audit(json.loads(path.read_bytes())))
    except ValueError as error:
        raise SystemExit(str(error)) from error
    failures = Counter()
    for case, metric, status in rows:
        print(case, metric, status, sep="\t")
        if status != "both zero":
            failures[status] += 1
    if failures:
        raise SystemExit(f"CUDA comparison has exceptions. {dict(failures)}")


if __name__ == "__main__":
    main()
