"""Audit optimized ONNX Runtime nodes outside all measured passes."""
import json
from collections import Counter
from pathlib import Path

UNSUPPORTED = "GPU-only unsupported"
ORT_CPU_REQUIRED = "fallback to CPU EP has been explicitly disabled"


def missing(row):
    """Keep measured WebGPU sessions in end-to-end runtime comparisons."""
    return "error" in row or row.get("device", "").endswith(" + CPU")


def unavailable(row, check=None):
    """Keep archived mixed-device runs out of GPU comparisons."""
    counts = row.get("provider_nodes", (check or {}).get("provider_nodes", {}))
    gpu = counts.get("WebGpuExecutionProvider")
    return (
        missing(row)
        or (bool(row.get("cpu_fallback_allowed")) and (type(gpu) is not int or gpu < 1))
        or bool(row.get("cpu_ops"))
        or "CPUExecutionProvider" in counts
    )


def consume(path, row, case, *, gpu="WebGpuExecutionProvider"):
    """Keep the original device fields when validating the trace."""
    trace = Path(path)
    row.update(summarize(json.loads(trace.read_bytes()), gpu=gpu))
    validate(row, case, gpu=gpu)
    trace.unlink()


def summarize(events, *, gpu="WebGpuExecutionProvider"):
    nodes = {}
    for e in events:
        if e.get("cat") != "Node" or not e["name"].endswith("_kernel_time"):
            continue
        args = e["args"]
        provider, op = args.get("provider"), args.get("op_name")
        if not provider or not op:
            raise ValueError("Missing operator or execution provider")
        nodes[provider, args.get("node_index"), e["name"]] = op
    compute, transfers, cpu = Counter(), Counter(), Counter()
    for (provider, _, _), op in nodes.items():
        if op.startswith("Memcpy"):
            transfers[provider] += 1
        else:
            compute[provider] += 1
            if provider == "CPUExecutionProvider":
                cpu[op] += 1
    if not compute[gpu]:
        name = "WebGPU" if gpu == "WebGpuExecutionProvider" else "CUDA"
        raise ValueError(f"Trace has no {name} computation")
    return dict(provider_nodes=dict(compute), transfer_nodes=dict(transfers), cpu_ops=dict(cpu))


def validate(row, case, *, gpu="WebGpuExecutionProvider"):
    """Check compute placement separately from data transfers."""
    counts = row.get("provider_nodes", {})
    cpu = row.get("cpu_ops", {})
    if (gpu not in counts
            or counts.keys() - {"CPUExecutionProvider", gpu}
            or any(type(v) is not int or v < 1 for v in (*counts.values(), *cpu.values()))
            or counts.get("CPUExecutionProvider", 0) != sum(cpu.values())
            or (cpu and row.get("cpu_fallback_allowed") is not True)
            or missing(row)):
        name = "WebGPU" if gpu == "WebGpuExecutionProvider" else "CUDA"
        raise ValueError(f"Invalid {name} compute trace for {case}")
