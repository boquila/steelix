"""Audit one complete set of Ultralytics measurements before plotting anything."""

from collections import defaultdict
from datetime import datetime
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
    from .prepare import BATCHES, FILES, HERE, IMAGES, MODELS, REVISION, text_digest
else:
    from accuracy import decision_changes
    from compare import LIMITS
    from prepare import BATCHES, FILES, HERE, IMAGES, MODELS, REVISION, text_digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import heap_counts
import webgpu_trace
from benchmark_io import valid_timing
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
    "cold-load": (3, 1, 1),
    "cold-memory": (1, 10, 3),
}
COLD = {"cold-load": "timing", "cold-memory": "memory"}
COLD_FIELDS = ("cold_load_ms", "cold_first_ms", "cold_ram_mib", "cold_vram_mib")


def unsupported(row):
    c = row["case"]
    return (c["backend"] == "ort-vulkan" and c["mode"] == "verify"
            and row.get("error") == webgpu_trace.UNSUPPORTED and "result" not in row)


def collect(root, app=None):
    records, controls = [], []
    for path in sorted(root.glob("*/*/*.json")):
        if path.relative_to(root).parts[0] == "work":
            continue
        row = json.loads(path.read_bytes())
        c = row["case"]
        control = "optimization" in c
        filename = "control.json" if control else f"{c['backend']}-{c['mode']}-{c['trial']}.json"
        if path != root / c["model"] / str(c["batch"]) / filename or ("error" in row and not unsupported(row)):
            raise ValueError(f"Unexpected or failed measurement {path}")
        (controls if control else records).append(row)
    proof = root / "steelix-build.json"
    return dict(host=json.loads((root / "host.json").read_bytes()), rows=records, controls=controls,
                build=json.loads(proof.read_bytes()) if proof.is_file() else None,
                app=[json.loads(line) for line in app.read_text().splitlines()] if app else [])


def validate_run(case, result):
    """Apply the same per-process checks when saving, resuming and publishing."""
    mode, side = case["mode"], case["backend"]
    label = f"{case['model']} batch {case['batch']} {side} {mode}"
    if not isinstance(result, dict) or result.get("execution_batch") != case["batch"]:
        raise ValueError(f"Expected one call for the full batch in {label}")
    if mode == "verify":
        return
    samples = result.get("latency_ns")
    if not isinstance(samples, list) or len(samples) != case["runs"]:
        raise ValueError(f"Wrong sample count for {label}")
    if not valid_timing(result):
        raise ValueError(f"Inconsistent timing for {label}")
    if mode in COLD:
        if type(result.get("shader_cache_bytes")) is not int or result["shader_cache_bytes"] <= 0:
            raise ValueError(f"No driver writes to the fresh shader cache for {label}")
        if mode == "cold-load" and result.get("memory"):
            raise ValueError(f"Invalid first-use trial for {label}")
    if mode in ("memory", "cold-memory"):
        memory = result.get("memory") or {}
        required = ["peak_rss_bytes"]
        if not side.endswith("-cpu"):
            required.extend(("peak_dedicated_vram_bytes", "gpu_samples"))
        if not isinstance(memory, dict) or any(type(memory.get(k)) is not int or memory[k] <= 0 for k in required):
            raise ValueError(f"Missing RAM or VRAM for {label}")


def reusable(plan):
    """Keep live runners in the planned order. Recorded Vulkan controls are separate."""
    saved = {}
    previous = None
    for run, (key, _, path) in plan.items():
        if not path.is_file():
            return {}
        try:
            row = json.loads(path.read_bytes())
            if row["case"] != key or "error" in row:
                return {}
            validate_run(key, row["result"])
            stamp = datetime.fromisoformat(row["utc"])
        except (KeyError, TypeError, ValueError):
            return {}
        if stamp.tzinfo is None or (previous is not None and stamp <= previous):
            return {}
        saved[run] = row["result"]
        previous = stamp
    return saved


def sha(s):
    if not isinstance(s, str) or not re.fullmatch("[a-f0-9]{64}", s):
        raise ValueError(f"Invalid digest {s}")
    return s


def validate_outputs(outputs, b, task):
    required = {
        "reid": {"min_cosine"}, "semantic": {"changed_decisions"},
        "recognition": {"changed_decisions", "changed_steps"},
        "orientation": {"changed_decisions"}, "classify": {"changed_decisions"},
    }
    if not outputs or len({o["name"] for o in outputs}) != len(outputs):
        raise ValueError("Missing or repeated outputs")
    for o in outputs:
        shape = o["shape"]
        fields = required.get(task, set())
        if task in ("detect", "segment", "pose", "obb") and len(shape) == 3:
            fields = {"max_score_error", "outside_rows", "highest_affected_score", "rows_above_0.001",
                      "threshold_crossings", "rows_outside_above_0.001"}
            if shape[1] == 300:
                fields.update(("missing_above_0_001", "extra_above_0_001"))
            else:
                fields.update(("unmatched_anchors", "changed_decisions"))
        if not fields <= o.keys() or not all(math.isfinite(o[k]) and
                (-1 <= o[k] <= 1 if k == "min_cosine" else 0 <= o[k] <= math.prod(shape)) for k in fields):
            raise ValueError(f"Incomplete {task} quality check")
        if (not o["name"] or not shape or shape[0] != b or min(shape) <= 0
                or not math.isfinite(o["max_abs"]) or o["max_abs"] < 0
                or not 0 <= o["outside"] <= math.prod(shape)):
            raise ValueError(f"Invalid output {o['name']}")
    return [(o["name"], o["shape"]) for o in outputs]


def validate_app(rows, specs, device, names=IMAGES):
    fields = {
        "detect": {"box_px", "score"}, "pose": {"box_px", "score", "keypoint_px", "visibility"},
        "obb": {"angle_rad", "box_px", "score"}, "segment": {"box_px", "score", "mask_error"},
        "depth": {"depth_abs", "depth_error"}, "semantic": {"changed_labels"}, "classify": {"probability"},
    }
    missing = {(name, b) for name in names for b in BATCHES}
    identity = rows[0]["build"] if rows else {}
    if identity:
        sha(identity["runtime"])
        for key, file in (("patch", "steelix.patch"), ("verifier", "verify.rs"), ("manifest", "Cargo.toml.in")):
            if identity[key] != text_digest(HERE / file):
                raise ValueError(f"Image API source changed for {file}")
    for row in rows:
        name, b = key = row["model"], row["batch"]
        if key not in missing or "error" in row or row.get("padding") != "fixed":
            raise ValueError(f"Unexpected or failed image API check {key}")
        missing.remove(key)
        spec = specs[name]
        expected = FILES.get(name + ".onnx", spec["graph"])
        order = ["boats", "zidane", "bus"] if name.endswith("-obb") else ["bus", "zidane", "boats"]
        if (row["build"] != identity or identity["revision"] != REVISION
                or sha(identity["stock"]) == sha(identity["adapter"])
                or expected != row["graph"] or row["cpu"]["provider"] != "CPUExecutionProvider"
                or row["images"] != [order[i % 3] + ".jpg" for i in range(b)]
                or row["cpu"]["batch"] != b or row["cpu"]["shape"] != spec["shape"][2:]):
            raise ValueError(f"Image API source changed for {key}")
        for side in ("steelix-cpu", "steelix-wgpu"):
            x = row[side]
            adapter = "CPU" if side == "steelix-cpu" else device
            if (x["batch"] != b or x["shape"] != row["cpu"]["shape"]
                    or x["provider"] != f"Steelix {adapter} (batch {b})"
                    or x["errors"].keys() != fields[spec["task"]]
                    or any(not math.isfinite(v) or not 0 <= v <= LIMITS.get(k, math.inf)
                           for k, v in x["errors"].items())):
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
               for p, (count, _, _) in passes.items() if p not in COLD or side.endswith("-vulkan")
               for i in range(count)}
    cases = defaultdict(dict)
    controls = set()
    timing = defaultdict(list)
    for entry in data["rows"]:
        c, r = entry["case"], entry.get("result", {})
        n, b, side, p, i = key = (c["model"], c["batch"], c["backend"], c["mode"], c["trial"])
        if key not in pending:
            raise ValueError(f"Unexpected or repeated trial {key}")
        pending.remove(key)
        rt, device = side.split("-")
        recorded = entry.get("recorded_control", False)
        if type(recorded) is not bool or recorded and side != "ort-vulkan":
            raise ValueError(f"Unexpected recorded control for {key}")
        same(("recording", n, b, side, p), recorded)
        _, runs, warmup = passes[p]
        fallback = r.get("cpu_fallback_allowed", False)
        if (c["host"] not in hashes or c["images"] != REVISION or c["threads"] != THREADS
                or c["shape"][:2] != [b, 3] or len(c["shape"]) != 4 or min(c["shape"]) < 1
                or c["runs"] != runs or c["warmup"] != warmup
                or type(fallback) is not bool or (fallback and side != "ort-vulkan")):
            raise ValueError(f"Invalid benchmark setup {key}")
        same(("WebGPU policy", n, b, side), fallback)
        same("host", c["host"])
        same(("graph", n, b), (sha(c["graph"]), sha(c["input"]), c["shape"], c["task"]))
        same(("model", n), (c["task"], c["shape"][1:]))
        # Vision graphs are static per batch. Only the helper exports are dynamic.
        same(("owner", c["graph"]), (n, b if n in IMAGES else None))
        if n not in IMAGES and FILES[n + ".onnx"] != c["graph"]:
            raise ValueError(f"Unverified helper model {n}")
        variant = p if p in ("allocations", "heap") else "timing"
        same((rt, variant), sha(c["binary"]))
        if unsupported(entry):
            same(("ort", "timing"), sha(c["reference"]))
            if cases[n, b, side]:
                raise ValueError(f"Unexpected trials for {key}")
            pending = {t for t in pending if t[:3] != key[:3]}
            cases[n, b, side][p, i] = {"error": entry["error"]}
            continue
        validate_run(c, r)
        if rt == "ort":
            same("ORT", r["ort_build"])
            if not r["ort_build"]:
                raise ValueError("Missing ONNX Runtime build")
        adapter = r["device"]
        if side == "steelix-vulkan":
            if not adapter.endswith((" (Vulkan)", " (Vulkan HAL)")):
                raise ValueError(f"Unknown WGPU backend {adapter}")
            same("Steelix execution path", adapter)
            adapter = adapter.rsplit(" (", 1)[0]
        if not adapter or (device == "cpu") != (adapter == "CPU"):
            raise ValueError(f"Unexpected device {adapter}")
        same(device, adapter)
        if p == "verify":
            same(("ort", "timing"), sha(c["reference"]))
            same(("outputs", n, b), validate_outputs(r["outputs"], b, c["task"]))
            if side == "ort-vulkan":
                webgpu_trace.validate(r, key)
            if any(o["outside"] or decision_changes(o) for o in r["outputs"]):
                if side == "ort-cpu":
                    raise ValueError("Reference did not match itself")
                controls.add((n, b))
        if p in ("timing", "cold-load"):
            # Only runners measured together can alternate in timestamp order.
            timing[n, b, p, recorded].append((datetime.fromisoformat(entry["utc"]), i, side))
        if p == "heap":
            a = r["allocation_counters"]["heap"]
            same("asan", sha(c["asan"]))
            same("asan", a["runtime_sha256"])
            heap_counts.counts(a, runs)
        cases[n, b, side][p, i] = r
    if pending:
        raise ValueError(f"{len(pending)} missing measurements, including {min(pending)}")
    for key, events in timing.items():
        events.sort()
        first = [side for _, i, side in events if i == 1]
        expected = [(i, s) for i in range(1, passes[key[2]][0]+1)
                    for s in (first if i % 2 else first[::-1])]
        if (len({t for t, _, _ in events}) != len(events)
                or [(i, s) for _, i, s in events] != expected):
            raise ValueError(f"Timing trials did not alternate for {key}")
    variants = {"timing", "allocations", "heap"} & set(passes)
    if len({identities[rt, t] for rt in ("ort", "steelix") for t in variants}) != len(variants)*2:
        raise ValueError("Instrumentation builds overlap")
    if data.get("app"):
        build = data.get("build")
        if build and build.get("revision") is not None and not re.fullmatch("[a-f0-9]{40}", build["revision"]):
            raise ValueError("Invalid Steelix revision")
        if not build or sha(build["runtime"]) != data["app"][0]["build"]["runtime"]:
            raise ValueError("Image API and benchmark need the same Steelix sources. Rebuild both with --build.")
        for mode in variants:
            if build["binaries"].get(mode) != identities["steelix", mode]:
                raise ValueError(f"Different Steelix {mode} build in the timed study")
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
        same(("outputs", n, b), validate_outputs(r["outputs"], b, c["task"]))
        for side in SIDES:
            cases[n, b, side]["control", 1] = r
    if controls:
        raise ValueError(f"Missing optimizer controls for {sorted(controls)}")
    return cases


def quality(group):
    """Report order-sensitive differences even if thresholded predictions agree.

    Never convert a clean independent control into evidence of unstable scores.
    """
    if webgpu_trace.missing(group["verify", 1]):
        return "missing"
    outputs = group["verify", 1]["outputs"]
    if any(decision_changes(o) for o in outputs):
        return "decision change"
    outside = [o for o in outputs if o["outside"]]
    if not outside:
        return "within tolerance"
    control = {o["name"]: o for o in group.get(("control", 1), {}).get("outputs", [])}

    def unstable(o):
        return ("max_score_error" in o and o["max_score_error"] <= 1e-4 and not decision_changes(o)
                and not o["threshold_crossings"] and o["outside_rows"] > 0 and not o["rows_outside_above_0.001"])

    if all("missing_above_0_001" in o and o["outside_rows"] == o["rows_outside_above_0.001"]
           and o["outside_rows"] > 0 and not o["threshold_crossings"] for o in outside):
        # The one-to-one matcher compared all fields in these rows. Raw
        # output order still differs and remains visible in the archive.
        return "reordered detections"
    if all(unstable(o) and unstable(control.get(o["name"], {})) for o in outside):
        return "control confirms low scores"
    return "raw difference"


def measurements(key, rows, passes=PASSES):
    """Pool tail samples, retaining the median trial for rate and typical latency."""
    name, batch, side = key
    rt, dev = side.split("-")
    if side == "ort-vulkan" and any(map(webgpu_trace.missing, rows.values())):
        return dict(backend="WebGPU", alloc={}, status="missing")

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
    if dev == "vulkan" and "cold-load" in passes:
        fresh = [rows["cold-load", i+1] for i in range(passes["cold-load"][0])]
        mem = rows["cold-memory", 1]["memory"]
        summary.update(cold_load_ms=median(r["load_ns"] for r in fresh)/1e6,
                       cold_first_ms=median(r["load_first_ns"] for r in fresh)/1e6,
                       cold_ram_mib=mem["peak_rss_bytes"]/2**20,
                       cold_vram_mib=mem["peak_dedicated_vram_bytes"]/2**20)
    memory = convert("memory")
    alloc = {k: v for k, v in convert("allocations").items() if k.endswith("_per_call")}
    heap = rows["heap", 1]["allocation_counters"]["heap"]
    alloc.update(heap_counts.counts(heap, passes["heap"][1]))
    vram = memory["peak_dedicated_vram_bytes"]
    return dict(**summary, p95_ms=percentile(samples, 95)/1e6, p99_ms=percentile(samples, 99)/1e6,
                ram=memory["peak_rss_bytes"]/2**20, vram=vram/2**20 if vram else None, alloc=alloc)
