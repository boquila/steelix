"""Audit one complete set of Ultralytics measurements before plotting anything."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

if __package__:
    from .accuracy import decision_changes
    from .compare import LIMITS
    from .prepare import BATCHES, FILES, IMAGES, MODELS, REVISION
else:
    from accuracy import decision_changes
    from compare import LIMITS
    from prepare import BATCHES, FILES, IMAGES, MODELS, REVISION

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import heap_counts
from performance_report import percentile, trial_row
from study import THREADS

SIDES = ("ort-cpu", "steelix-cpu", "ort-vulkan", "steelix-vulkan")
# Number of processes, calls per process and warm-up calls. The timer never
# runs in the processes used for profiling or counting allocations.
PASSES = {
    "verify": (1, 1, 1),
    "timing": (5, 20, 3),
    "memory": (1, 10, 3),
    "allocations": (1, 10, 3),
    "heap": (1, 10, 3),
}


def collect(root, app=None):
    records, controls = [], []
    for path in sorted(root.glob("*/*/*.json")):
        if path.relative_to(root).parts[0] == "work":
            continue
        row = json.loads(path.read_bytes())
        c = row["case"]
        control = "optimization" in c
        filename = "control.json" if control else f"{c['backend']}-{c['mode']}-{c['trial']}.json"
        if path != root / c["model"] / str(c["batch"]) / filename or "error" in row:
            raise ValueError(f"Unexpected or failed measurement {path}")
        (controls if control else records).append(row)
    return dict(host=json.loads((root / "host.json").read_bytes()), rows=records, controls=controls,
                app=[json.loads(line) for line in app.read_text().splitlines()] if app else [])


def sha(s):
    if not isinstance(s, str) or not re.fullmatch("[a-f0-9]{64}", s):
        raise ValueError(f"Invalid digest {s}")
    return s


def validate_outputs(outputs, b):
    if not outputs or len({o["name"] for o in outputs}) != len(outputs):
        raise ValueError("Missing or repeated outputs")
    for o in outputs:
        shape = o["shape"]
        if (not o["name"] or not shape or shape[0] != b or min(shape) <= 0
                or not math.isfinite(o["max_abs"]) or o["max_abs"] < 0
                or not 0 <= o["outside"] <= math.prod(shape)):
            raise ValueError(f"Invalid output {o['name']}")
    return [(o["name"], o["shape"]) for o in outputs]


def validate_app(rows, names=IMAGES):
    missing = {(name, b) for name in names for b in BATCHES}
    graphs = {}
    identity = rows[0]["build"] if rows else {}
    if identity:
        sha(identity["patch"])
    for row in rows:
        name, b = key = row["model"], row["batch"]
        if key not in missing or "error" in row or row.get("padding") != "fixed":
            raise ValueError(f"Unexpected or failed image API check {key}")
        missing.remove(key)
        expected = FILES.get(name + ".onnx", graphs.setdefault(name, sha(row["graph"])))
        order = ["boats", "zidane", "bus"] if name.endswith("-obb") else ["bus", "zidane", "boats"]
        if (row["build"] != identity or identity["revision"] != REVISION
                or sha(identity["stock"]) == sha(identity["adapter"])
                or expected != row["graph"] or row["cpu"]["provider"] != "CPUExecutionProvider"
                or row["images"] != [order[i % 3] + ".jpg" for i in range(b)]
                or row["cpu"]["batch"] != b):
            raise ValueError(f"Image API source changed for {key}")
        for side in ("steelix-cpu", "steelix-wgpu"):
            x = row[side]
            if (x["batch"] != b or x["shape"] != row["cpu"]["shape"] or not x["provider"].startswith("Steelix ")
                    or (side == "steelix-wgpu") != ("Vulkan" in x["provider"])
                    or not x["errors"] or any(
                        not math.isfinite(v) or not 0 <= v <= LIMITS.get(k, -1)
                        for k, v in x["errors"].items() if k != "depth_abs")):
                raise ValueError(f"Invalid {side} app prediction for {key}")
    if missing:
        raise ValueError(f"Missing image API checks {sorted(missing)}")


def audit(data, names=MODELS, batches=BATCHES, passes=PASSES):
    """Match both binaries, graph, inputs, host and provider across every pass."""
    host = data["host"]
    identities = {}

    def same(scope, value):
        if identities.setdefault(scope, value) != value:
            raise ValueError(f"Measurements disagree on {scope}")

    if (host["wgpu_backend"] != "vulkan" or host["threads"] != THREADS
            or not host["cpu"] or sha(host["vulkan"]) == host["libraries"]["webgpu_dawn.dll"]):
        raise ValueError("Expected distinct stock and Vulkan builds")
    hashes = {hashlib.sha256((json.dumps(host) + end).encode()).hexdigest() for end in ("\n", "\r\n")}
    pending = {(n, b, side, p, i+1) for n in names for b in batches for side in SIDES
               for p, (count, _, _) in passes.items() for i in range(count)}
    cases = defaultdict(dict)
    controls = set()
    for entry in data["rows"]:
        c, r = entry["case"], entry["result"]
        n, b, side, p, i = key = (c["model"], c["batch"], c["backend"], c["mode"], c["trial"])
        if key not in pending:
            raise ValueError(f"Unexpected or repeated trial {key}")
        pending.remove(key)
        rt, device = side.split("-")
        _, runs, warmup = passes[p]
        if (c["host"] not in hashes or c["images"] != REVISION or c["threads"] != THREADS
                or c["shape"][:2] != [b, 3] or len(c["shape"]) != 4 or min(c["shape"]) < 1
                or c["runs"] != runs or c["warmup"] != warmup or r["execution_batch"] != b
                or r["cpu_fallback_allowed"] != (side == "ort-vulkan")):
            raise ValueError(f"Invalid benchmark setup {key}")
        same("host", c["host"])
        same(("graph", n, b), (sha(c["graph"]), sha(c["input"]), c["shape"], c["task"]))
        if n not in IMAGES and FILES[n + ".onnx"] != c["graph"]:
            raise ValueError(f"Unverified helper model {n}")
        variant = p if p in ("allocations", "heap") else "timing"
        same((rt, variant), sha(c["binary"]))
        if rt == "ort":
            same("ORT", r["ort_build"])
            if not r["ort_build"]:
                raise ValueError("Missing ONNX Runtime build")
        adapter = r["device"]
        if side == "steelix-vulkan":
            if not adapter.endswith((" (Vulkan)", " (Vulkan HAL)")):
                raise ValueError(f"Unknown WGPU backend {adapter}")
            adapter = adapter.rsplit(" (", 1)[0]
        if not adapter or (device == "cpu") != (adapter == "CPU"):
            raise ValueError(f"Unexpected device {adapter}")
        same(device, adapter)
        if p == "verify":
            same(("ort", "timing"), sha(c["reference"]))
            same(("outputs", n, b), validate_outputs(r["outputs"], b))
            if side == "ort-vulkan":
                counts = r["provider_nodes"]
                if (counts.get("WebGpuExecutionProvider", 0) <= 0
                        or counts.get("CPUExecutionProvider", 0) != sum(r["cpu_ops"].values())):
                    raise ValueError(f"Missing compute trace {key}")
            if any(o["outside"] or decision_changes(o) for o in r["outputs"]):
                if side == "ort-cpu":
                    raise ValueError("Reference did not match itself")
                controls.add((n, b))
        elif len(r["latency_ns"]) != runs:
            raise ValueError(f"Wrong sample count for {key}")
        if p == "heap":
            a = r["allocation_counters"]["heap"]
            same("asan", sha(c["asan"]))
            same("asan", a["runtime_sha256"])
            heap_counts.counts(a, runs)
        if p == "memory":
            m = r["memory"]
            if not m or not m.get("peak_rss_bytes") or (device == "vulkan" and (
                    not m.get("peak_dedicated_vram_bytes") or not m.get("gpu_samples"))):
                raise ValueError(f"Missing RAM or VRAM for {key}")
        cases[n, b, side][p, i] = r
    if pending:
        raise ValueError(f"{len(pending)} missing measurements, including {min(pending)}")
    variants = {"timing", "allocations", "heap"} & set(passes)
    if len({identities[rt, t] for rt in ("ort", "steelix") for t in variants}) != len(variants)*2:
        raise ValueError("Instrumentation builds overlap")
    for entry in data["controls"]:
        c, r = entry["case"], entry["result"]
        n, b = key = c["model"], c["batch"]
        if key not in controls or c["optimization"] != "disabled" or c["threads"] != THREADS:
            raise ValueError(f"Unexpected control for {key}")
        controls.remove(key)
        same("host", c["host"])
        same(("graph", n, b), (c["graph"], c["input"], c["shape"], c["task"]))
        same(("ort", "timing"), c["binary"])
        same("ORT", r["ort_build"])
        same(("outputs", n, b), validate_outputs(r["outputs"], b))
        for side in SIDES:
            cases[n, b, side]["control", 1] = r
    if controls:
        raise ValueError(f"Missing optimizer controls for {sorted(controls)}")
    return cases


def measurements(key, rows, passes=PASSES):
    """Pool tail samples, retaining the median trial for rate and typical latency."""
    name, batch, side = key
    rt, dev = side.split("-")

    def convert(mode, i=1):
        return trial_row(dict(rows[mode, i], model=name, batch=batch, trial=i, mode=mode,
                              runtime=rt, backend="cpu" if dev == "cpu" else "wgpu"))

    indices = range(1, passes["timing"][0]+1)
    times = [convert("timing", i) for i in indices]
    samples = [v for i in indices for v in rows["timing", i]["latency_ns"]]
    rates = [t["samples_per_second"] for t in times]
    summary = {k: median(t[k] for t in times) for k in (
        "load_ms", "load_first_ms", "mean_ms", "median_ms", "samples_per_second"
    )}
    summary.update(range=[min(rates), max(rates)], backend=times[0]["backend"])
    if set(passes) == {"timing"}:
        return summary
    memory = convert("memory")
    alloc = {k: v for k, v in convert("allocations").items() if k.endswith("_per_call")}
    heap = rows["heap", 1]["allocation_counters"]["heap"]
    alloc.update(heap_counts.counts(heap, passes["heap"][1]))
    vram = memory["peak_dedicated_vram_bytes"]
    return dict(**summary, p95_ms=percentile(samples, 95)/1e6, p99_ms=percentile(samples, 99)/1e6,
                ram=memory["peak_rss_bytes"]/2**20, vram=vram/2**20 if vram else None, alloc=alloc)
