"""Audit optimized ONNX Runtime nodes outside all measured passes."""
from collections import Counter


def summarize(events):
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
    if not compute["WebGpuExecutionProvider"]:
        raise ValueError("Trace has no WebGPU computation")
    return dict(provider_nodes=dict(compute), transfer_nodes=dict(transfers), cpu_ops=dict(cpu))


def validate(row, case):
    """Check compute placement separately from data transfers."""
    counts = row.get("provider_nodes", {})
    cpu = row.get("cpu_ops", {})
    if (counts.keys() - {"CPUExecutionProvider", "WebGpuExecutionProvider"}
            or any(type(v) is not int or v < 1 for v in [*counts.values(), *cpu.values()])
            or "WebGpuExecutionProvider" not in counts
            or counts.get("CPUExecutionProvider", 0) != sum(cpu.values())
            or (cpu and not row["cpu_fallback_allowed"])):
        raise ValueError(f"Invalid WebGPU compute trace for {case}")
