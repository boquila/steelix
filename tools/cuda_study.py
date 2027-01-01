"""Compare saved Steelix CUDA and ONNX Runtime CUDA measurements without inference."""
import argparse
from base64 import b64encode
from collections import Counter
import gzip
from html import escape
import json
from pathlib import Path

import benchmark_ort_cuda as cuda
import benchmark_performance as suite
from benchmark_io import save_bytes, save_csv, save_study
import iteration_cache as cache
import iteration_cases as cases
import iteration_cuda
import performance_gate as gate
import performance_report as report
import study
from tools.ultralytics.accuracy import decision_changes

NOTES = [
    "Paired measurements use separate runs on the same host, graphs and inputs.",
    "Each timing metric is the median of trial values. First result includes loading. Time is ms per batch.",
    "Loading starts after reading the prepared input. It includes runtime and session setup. Process startup is excluded.",
    "Nearest-rank p95 and p99 both equal the slowest call with 5 or 10 calls per trial.",
    "Throughput is inputs/s. Scaling divides by each runtime's own batch 1 rate. Higher is better for both.",
    "Lower is better for latency, peak RAM and sampled VRAM in MiB, and requests per warm call.",
    "RAM is the process peak working set. VRAM samples sum process-local video memory across adapters roughly every 5 ms.",
    "Activity counts cover accepted trials only. Repeated zero utilization readings can coexist with CPU and board power samples.",
    "Per-call counters divide each pass total by its own run count. Counts can vary between calls.",
    "Rust requests count allocations plus resizes. For ONNX Runtime they cover only the Rust benchmark wrapper.",
    "Rust bytes count new allocations and growth on resize. ASan records bytes requested. The counters overlap.",
    "One warm call processes the entire requested batch, even when execution is sequential.",
    "Each runtime uses its recorded ONNX Runtime CPU reference. DIFF includes changed decisions.",
    "Outcomes name the favorable runtime, tie or missing. Numerical comparisons include DIFF cases.",
    "Scaling uses each runtime's batch 1 rate. Compare output checks at both sizes.",
    "Some batch sizes need separate ONNX exports. Both runtimes use the same file at each size.",
    "Differences subtract ONNX Runtime CUDA from Steelix CUDA in the original metric units.",
    "Partial timing sets have no rate or latency. Missing readings stay empty. Batch 1 has no scaling outcome.",
]


def decision_check(outputs):
    """Keep scalar errors separate from the recorded decision and detection rules."""
    counts = []
    for o in outputs:
        if {"changed_decisions", "missing_above_0_001", "unmatched_anchors"} & o.keys():
            counts.append(decision_changes(o))
        elif "changed_labels" in o:
            counts.append(o["changed_labels"])
        elif "threshold_crossings" in o:
            counts.append(o["threshold_crossings"])
    return "changed" if any(counts) else "matched" if counts else "not checked"


def reduce_case(src, case, data, steelix):
    if data is None:
        return dict(status="missing", alloc={})
    provenance = data.get("timing_origin", data)
    row = dict(revision=provenance["revision"], created_utc=provenance["created_utc"],
               binary_sha256=data["config"]["binary"] if steelix else data["binary_sha256"], alloc={})
    if steelix and "precision" in data:
        row["precision"] = data["precision"]
    if "unsupported" in data:
        return dict(row, status="unsupported", error=data["unsupported"])
    if steelix and "reused_timing_trials" in data:
        row.update(reused_timing_trials=data["reused_timing_trials"],
                   collector_revision=data["revision"], collector_created_utc=data["created_utc"])
    if not steelix:
        iteration_cuda.check_origin(data)
    if steelix and "allocations" in data:
        builds = data["binaries"]
        row["allocation_binary_sha256"] = builds["steelix-allocations"]
        if "heap" in data["allocations"]["counters"]:
            heap = data.get("heap_origin", data)
            row.update(heap_binary_sha256=builds["steelix-heap"], asan_runtime_sha256=builds["msvc-asan"],
                       heap_revision=heap["revision"], heap_created_utc=heap["created_utc"])
    for mode in ("memory", "allocations"):
        if "revision" in data.get(mode, {}):
            row.update({mode + "_" + k: data[mode][k] for k in ("revision", "created_utc")})
    trials, check = data["trials"], data["check"]
    name = data["config"]["model"] if steelix else check["model"]
    batch = data["config"]["batch"] if steelix else check["batch"]
    maximum, outside = iteration_cuda.accuracy(src, name, batch, check, case["inputs"])
    during = [t["activity"]["attempts"][-1]["during"] for t in trials if t["activity"]["attempts"]]
    row.update(status="timed" if len(trials) == case["repeats"] else "partial",
               accepted_trials=len(trials), execution_batch=data["execution_batch"] if steelix else check["execution_batch"],
               accuracy="PASS" if check["outputs_valid"] else "DIFF", outputs=check["outputs"],
               decision_check=decision_check(check["outputs"]),
               max_abs=maximum, outside_tolerance=outside,
               activity=sorted({t["activity"]["status"] for t in trials}),
               cpu_sampled_trials=sum(bool(t.get("cpu_pct")) for t in during),
               power_sampled_trials=sum(bool(t.get("gpu_power_pct")) for t in during),
               gpu_nonzero_trials=sum((t.get("gpu_pct") or {}).get("max", 0) > 0 for t in during),
               retries=sum(max(0, len(t["activity"]["attempts"]) - 1) for t in trials))
    if not steelix:
        row.update(cpu_nodes=check["provider_nodes"].get("CPUExecutionProvider", 0),
                   cuda_nodes=check["provider_nodes"][cuda.PROVIDER],
                   transfers=sum(check["transfer_nodes"].values()) if "transfer_nodes" in check else None)
    memory = data.get("memory", {})
    if memory:
        cuda.validate_memory(src, memory, case["warmup"])
        row.update(memory_runs=memory["runs"], gpu_samples=memory["counters"]["gpu_samples"])
    alloc = {}
    if a := data.get("allocations"):
        counts, runs = a["counters"], a["runs"]
        if runs != cuda.ALLOCATION_RUNS[src] or a["warmup"] != case["warmup"]:
            raise ValueError("Different allocation protocol")
        cache.validate_counters(dict(memory=None, allocation_counters=counts))
        row["allocation_runs"] = runs
        if not steelix:
            totals = cuda.allocation_summary(src, a, case["warmup"], data["binary_sha256"])
            row.update({k: v for k, v in totals.items() if k.endswith("_sha256")})
            row.update({k[4:] + "_per_call": v / runs for k, v in totals.items() if k.startswith("ort_")})
        alloc = {f"rust_{k}_per_call": counts[k] / runs
                 for k in ("allocations", "reallocations", "deallocations", "bytes_allocated")}
        alloc["rust_requests_per_call"] = (counts["allocations"] + counts["reallocations"]) / runs
        if heap := counts.get("heap"):
            if steelix and heap["runtime_sha256"] != data["binaries"]["msvc-asan"]:
                raise ValueError("Unexpected heap collector")
            alloc.update(suite.heap_counts.counts(heap, runs))
    timed = [report.trial_row(t) for t in trials] if row["status"] == "timed" else []
    row.update(report.metrics(timed, memory.get("counters", {}), alloc))
    return row


def full_gpu_batch(row, batch):
    """Matched timed runs without sequential groups or profiled ORT CPU compute."""
    ort = row.get("ort", {})
    return (ort.get("cpu_nodes") == 0 and (ort.get("cuda_nodes") or 0) > 0
            and all(row[k]["status"] == "timed" and row[k].get("execution_batch") == batch for k in SIDES))


def compare(rows):
    for (src, name, batch), row in rows.items():
        left, right = row["steelix"], row["ort"]
        row["full_gpu_batch"] = full_gpu_batch(row, batch)
        outcomes = gate.metric_scores("GPU", row)
        for field in ("max_abs", "outside_tolerance"):
            outcomes[field] = gate.outcome(left.get(field), right.get(field))
        field = "rust_requests_per_call"
        outcomes[field] = gate.outcome(left["alloc"].get(field), right["alloc"].get(field))
        if batch != 1:
            first = rows.get((src, name, 1), {})
            row["batch1_graph_sha256"] = first.get("graph_sha256")
            row["batch1_full_gpu_batch"] = full_gpu_batch(first, 1)
            for runtime in ("steelix", "ort"):
                base = first.get(runtime, {})
                current = row[runtime]
                if (base.get("samples_per_second") and current.get("samples_per_second")
                        and base["binary_sha256"] == current["binary_sha256"]):
                    current.update(batch1_rate=base["samples_per_second"], batch1_accuracy=base["accuracy"],
                                   batch1_decision_check=base.get("decision_check"),
                                   scaling=current["samples_per_second"] / base["samples_per_second"])
            outcomes["scaling"] = gate.outcome(left.get("scaling"), right.get("scaling"), higher=True)
        row["outcomes"] = outcomes
        x, y = (dict(r, **r["alloc"]) for r in (left, right))
        row["steelix_minus_ort"] = {k: x[k] - y[k] for k, outcome in outcomes.items() if outcome != "missing"}


def collect(*, folder=None):
    """Use exactly one set of verified graphs, inputs and controls for both runtimes."""
    anchor = suite.read_study(cache.PUBLISHED)["models"][0]
    catalog = cases.catalog(iteration_cuda.SOURCES)
    selected = {}
    for src, name, batch in sorted(catalog):
        selected.setdefault((src, name), (None, []))[1].append(batch)
    pairs, builds = iteration_cuda.resolve(selected, anchor, folder=folder)
    rows = {}
    for key, (control, data) in pairs.items():
        src, name, batch = key
        case = catalog[key]
        inputs = case["inputs"]
        rows[key] = dict(study=src, model=name, batch=batch, warmup=case["warmup"], runs=case["runs"],
                         repeats=case["repeats"], graph_sha256=inputs.get("graph") or inputs.get("sha256") or inputs["model_sha256"],
                         input_sha256=inputs.get("input") or inputs["input_sha256"],
                         ort_cpu_reference_npz_sha256=control["check"]["reference_sha256"] if control else None,
                         ort_key=control["key"] if control else None, steelix=reduce_case(src, case, data, True),
                         ort=reduce_case(src, case, control, False))
        row = rows[key]
        row["suite"] = (data or {}).get("suite", src)
        if data:
            row["steelix"]["cpu_reference"] = data.get("cpu_reference", anchor["host"]["reference"])
            if "cpu_comparison" in data:
                audit = data["cpu_comparison"]
                row["cpu_reference_values_changed"] = audit["changed_values"]
                row["cpu_reference_values_outside_tolerance"] = audit["outside"]
                row["cpu_reference_max_abs"] = audit["max_abs"]
                row["steelix"]["cpu_outputs_sha256"] = audit["native_fp32_sha256"]
                row["ort"]["cpu_outputs_sha256"] = audit["original_fp32_sha256"]
            if data.get("cpu_control"):
                check = data["cpu_control"]
                row["unoptimized_cpu_different"] = check["different"]
                row["steelix"]["unoptimized_cpu_outputs"] = check["outputs"]
        if "task" in inputs:
            rows[key]["task"] = inputs["task"]
        if control:
            rows[key]["ort"]["cpu_reference"] = anchor["host"]["reference"]
            rows[key]["ort"]["precision"] = anchor["ort_cuda"]["precision"]
    compare(rows)
    return dict(notes=NOTES, ort_identity=cases._identity(anchor), steelix_binaries=builds or {},
                cases=list(rows.values()))


def flat(row):
    groups = ("steelix", "ort", "outcomes", "steelix_minus_ort")
    result = {k: v for k, v in row.items() if k not in groups}
    for prefix in groups:
        for field, value in row[prefix].items():
            if field == "alloc":
                result.update({prefix + "_" + k: v for k, v in value.items()})
            else:
                field = {"ram": "peak_ram_mib", "vram": "sampled_peak_vram_mib"}.get(field, field)
                result[prefix + "_" + field] = json.dumps(value, separators=(",", ":")) if isinstance(value, list) else value
    return result


RATE = "samples_per_second"
SIDES = ("steelix", "ort")


def qualified(row, key=RATE):
    return row["outcomes"][key] != "missing" and all(
        row[k]["status"] == "timed" and row[k]["accuracy"] == "PASS"
        and (key != "scaling" or row[k]["batch1_accuracy"] == "PASS") for k in SIDES
    )


def coverage_summary(cases):
    """Keep the wider timing comparison visible alongside the checked results."""
    timed = [r for r in cases if r["outcomes"][RATE] != "missing"]
    passed = [r for r in timed if qualified(r)]
    wins = Counter(r["outcomes"][RATE] for r in passed)
    raw = Counter(r["outcomes"][RATE] for r in timed)
    if not timed:
        lead = "No case has complete timings for both runtimes."
    elif not passed:
        lead = "No timed case passed both output checks."
    elif wins["tie"] == len(passed):
        lead = ("The only case where both outputs passed was a tie." if len(passed) == 1
                else f"All {len(passed)} cases where both outputs passed were ties.")
    elif wins["steelix"] == wins["ort"]:
        lead = f"Both outputs passed in {len(passed)} cases. Each runtime led in {wins['steelix']} and {wins['tie']} tied."
    else:
        leader = "Steelix" if wins["steelix"] > wins["ort"] else "ONNX Runtime"
        count = "the only case" if len(passed) == 1 else f"{max(wins[k] for k in SIDES)} of {len(passed)} cases"
        lead = f"{leader} was faster in {count} where both outputs passed."
    if timed:
        speed = f"All timed cases ({len(timed)}) · Steelix led {raw['steelix']} · ORT led {raw['ort']} · {raw['tie']} tied"
        diffs = Counter(tuple(r[s]["accuracy"] == "DIFF" for s in SIDES) for r in timed)
        checks = (f"Timed cases with an output difference ({len(timed) - len(passed)}) · Steelix only {diffs[True, False]} · "
                  f"ORT only {diffs[False, True]} · Both {diffs[True, True]}")
    else:
        counts = [Counter(r[k].get("accuracy") for r in cases) for k in SIDES]
        left, right = (sum(r[k]["status"] == "timed" for r in cases) for k in SIDES)
        speed = f"Complete timings · Steelix {left} · ORT {right}"
        checks = "Output checks · " + " · ".join(
            f"{name} {n['PASS']} passed, {n['DIFF']} DIFF" for name, n in zip(("Steelix", "ORT"), counts))
    # Give each case one coverage label, even when both sides are incomplete.
    gaps = Counter(next(k for k in ("unsupported", "partial", "missing") if any(r[s]["status"] == k for s in SIDES))
                   for r in cases if r["outcomes"][RATE] == "missing")
    coverage = (f"Pairs ({len(cases)}) · {len(timed)} timed · {gaps['unsupported']} unsupported · "
                f"{gaps['partial']} partial · {gaps['missing']} missing")
    ranges = [(r["steelix"]["range"], r["ort"]["range"]) for r in passed
              if all(r[s].get("range") for s in SIDES)]
    timing = "Median inputs/s, separate runs."
    if ranges:
        overlap = sum(a[0] <= b[1] and b[0] <= a[1] for a, b in ranges)
        timing += f" Overlapping trial ranges where both passed · {overlap} of {len(ranges)} recorded pairs"
    return timed, passed, (lead, speed, checks, coverage, timing)


INK, MUTED = "#172633", "#435568"
# Match the Steelix CUDA and ONNX Runtime CUDA colors in the README.
COLUMNS = (
    ("steelix", "Steelix", "#B85400", 638),
    ("ort", "ORT", "#A72D69", 718),
    ("tie", "Tied", "#63788B", 786),
    ("missing", "Missing", "#CCD6DF", 866),
)
RUST, HEAP = "rust_requests_per_call", "asan_requests_per_call"


def context_notes(rows):
    """Keep operator placement, output checks and system load separate."""
    for key, name in zip(SIDES, ("Steelix", "ORT")):
        counts = Counter(r[key]["decision_check"] for r in rows
                         if r[key].get("accuracy") == "DIFF" and "decision_check" in r[key])
        if counts:
            yield (f"Decision or detector checks in {name} DIFF cases · {counts['changed']} changed · "
                   f"{counts['matched']} matched · {counts['not checked']} not checked.")
    profiles = [r["ort"] for r in rows if r["ort"].get("cpu_nodes") is not None]
    if profiles:
        cpu = sum(x["cpu_nodes"] > 0 for x in profiles)
        diffs = [x for x in profiles if x.get("accuracy") == "DIFF"]
        line = f"Cases with ORT CPU compute · {cpu} of {len(profiles)}."
        if diffs:
            gpu = sum(x["cpu_nodes"] == 0 for x in diffs)
            line += f" Of {len(diffs)} ORT cases marked DIFF, {gpu} showed no CPU compute."
        yield line
    small = [sum(r[k].get("execution_batch", r["batch"]) < r["batch"] for r in rows) for k in SIDES]
    if any(small):
        yield (f"Cases run in smaller groups · Steelix {small[0]} · ORT {small[1]}. "
               "Rates and times include the full requested batch.")
    unchecked = sum(any("unmonitored" in r[k].get("activity", ()) for k in SIDES) for r in rows)
    if unchecked:
        line = f"Other GPU activity could not be ruled out in {unchecked} cases."
        timed = [r[k] for r in rows for k in SIDES if r[k].get("accepted_trials")]
        if timed and all(t.get("cpu_sampled_trials") == t.get("power_sampled_trials") == t["accepted_trials"] for t in timed):
            line += " CPU load and GPU power were sampled in every accepted trial."
        yield line


def overview(report):
    """Count cases on one common scale. Never score a missing value as a tie."""
    cases = report["cases"]
    timed, passed, intro = coverage_summary(cases)
    larger = [r for r in cases if r["batch"] > 1]
    zeros = [sum(r["outcomes"].get(key) == "tie" and r["steelix"]["alloc"][key] == 0 for r in cases)
             for key in (RUST, HEAP)]
    n = len(cases)
    gpu = report["ort_identity"]["host"]["ort_gpu"]
    title = "Steelix CUDA vs ONNX Runtime (ORT) CUDA"
    out = [f'<title>{escape(title)}</title>',
           f'<desc>{escape(" ".join(intro))}</desc>']

    def label(x, y, value, size=16, color=INK, bold=False, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>')

    def rect(x, y, width, height, color):
        out.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" fill="{color}"/>')

    label(22, 34, title, 25, bold=True)
    label(898, 33, gpu, 17, MUTED, True, "end")
    label(22, 67, intro[0], 21, bold=True)
    label(22, 93, intro[1], 18, bold=True)
    label(22, 118, intro[2], 16, MUTED)
    label(22, 141, intro[3], 16, MUTED)
    label(22, 164, intro[4], 16, MUTED)
    rect(0, 181, 920, 35, "#F1F5F8")
    label(22, 204, "Better result", bold=True)
    label(258, 204, f"Number of cases (0–{n})", bold=True)
    for key, name, color, x in COLUMNS:
        rect(x - 35 if key in ("ort", "tie") else x - 43, 194, 10, 10, color)
        label(x + 4, 204, name, 16, INK, True, "middle")

    y = 238

    def row(title, key, selection=cases, group=False, detail=False):
        nonlocal y
        if group:
            rect(22, y - 15, 876, 1, "#D7E0E7")
            y += 9
        counts = Counter(r["outcomes"].get(key, "missing") for r in selection)
        label(40 if detail else 22, y, title, 16, MUTED if detail else INK, key == RATE and not detail)
        start = 258
        for outcome, _, color, x in COLUMNS:
            count = counts[outcome]
            width = count * 328 / n
            if count:
                rect(start, y - 13, width, 15, color)
                start += width
            label(x + 4, y, count, 17, color if outcome in ("steelix", "ort") else INK, True, "middle")
        y += 28

    row("Inputs/s ↑ · both passed", RATE, passed)
    row("Inputs/s ↑ · all cases", RATE)
    for suite, name in (("ultralytics", "Ultralytics"), ("hub", "BoquilaHub"),
                        ("other", "Other models"), ("clouds", "Point clouds")):
        subset = [r for r in cases if r.get("suite", r.get("study")) == suite]
        if subset:
            row(f"{name} ({len(subset)})", RATE, subset, detail=True)
    row("Load time (ms) ↓", "load_ms", group=True)
    row("First result (ms) ↓", "load_first_ms")
    row("Warm median (ms) ↓", "median_ms")
    row("Warm p95 (ms) ↓", "p95_ms")
    row("Warm p99 (ms) ↓", "p99_ms")
    row("Peak RAM (MiB) ↓", "ram", group=True)
    row("Sampled peak VRAM (MiB) ↓", "vram")
    row("Rust requests per call ↓", RUST, group=True)
    row("ASan heap requests/call ↓", HEAP)
    if larger:
        row("Batch gain ↑ · both passed", "scaling", [r for r in larger if qualified(r, "scaling")], group=True)
        row(f"Batch gain ↑ · all ({len(larger)})", "scaling", larger)
    notes = [
        "Each case covers one study, model and batch size. ORT used CUDA defaults, which allow lower-precision TF32 math.",
        "↑ Higher is better. ↓ Lower is better. First results include loading. Missing includes unsupported cases.",
        "Both passed means each runtime met its own ORT CPU checks. The separate five-model README study is excluded.",
        "Rust requests include allocations and resizes. For ORT they cover only the Rust benchmark wrapper.",
        f"Warm counts overlap. Zero request ties · Rust {zeros[0]} · Windows AddressSanitizer (ASan) heap {zeros[1]}",
    ]
    different_refs = sum(r["steelix"]["cpu_reference"] != r["ort"]["cpu_reference"] for r in cases
                         if all(r[side].get("cpu_reference") for side in SIDES))
    if different_refs:
        message = f"Different ORT CPU versions · {different_refs} pairs"
        if all("cpu_reference_values_changed" in r for r in cases):
            changed = sum(r["cpu_reference_values_changed"] > 0 for r in cases)
            outside = sum(r["cpu_reference_values_outside_tolerance"] > 0 for r in cases)
            message += f" · CPU answers differed in {changed} · Outside tolerance in {outside}"
        notes.append(message)
    if passed and all("full_gpu_batch" in r for r in passed):
        count = sum(r["full_gpu_batch"] for r in passed)
        notes.append(f"Of {len(passed)} pairs passing both checks, {count} used full batches with no ORT CPU compute.")
    if larger:
        notes.append("Batch gain divides each larger batch’s rate by its own batch 1 rate. Both sizes must pass for the checked row.")
        changed = sum(1 for r in larger if r.get("batch1_graph_sha256") and r["batch1_graph_sha256"] != r["graph_sha256"])
        if changed:
            notes.append(f"{changed} of {len(larger)} larger batches use a different ONNX file from batch 1. Both runtimes use the same file at each size.")
    pools = [r["ort"]["cuda_backing_allocations_per_call"] for r in cases
             if r["ort"].get("cuda_requests_per_call") and "cuda_backing_allocations_per_call" in r["ort"]]
    if pools:
        notes.append(f"ORT CUDA pool after warm-up · Cases with requests {len(pools)} · Of those, {pools.count(0)} needed no new backing allocations.")
    notes.extend(context_notes(cases))
    rect(0, y - 9, 920, 21 * len(notes) + 22, "#F1F5F8")
    for line in notes:
        label(22, y + 14, line, 15, MUTED)
        y += 21
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="920" height="{y+13}" viewBox="0 0 920 {y+13}" '
            'font-family="Segoe UI, Arial, sans-serif" role="img">\n'
            f'<rect width="920" height="{y+13}" fill="#FFFFFF"/>\n' + "\n".join(out) + "\n</svg>\n")


def interactive(report):
    """Embed the checked results in a single offline file."""
    raw = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    payload = b64encode(gzip.compress(raw, compresslevel=5, mtime=0)).decode()
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    _, _, (lead, speed, checks, coverage, timing) = coverage_summary(report["cases"])
    return (template.replace("@LEAD@", escape(lead)).replace("@SPEED@", escape(speed))
            .replace("@CHECKS@", escape(checks)).replace("@COVERAGE@", escape(coverage))
            .replace("@TIMING@", escape(timing))
            .replace("@CONTEXT@", escape(" ".join(context_notes(report["cases"]))))
            .replace("@DATA@", payload))


CHART = study.ROOT / "docs/assets/cuda-study.svg"
TASKS = {
    "detect": "Object detection", "obb": "Rotated boxes", "classify": "Classification",
    "depth": "Depth", "orientation": "Text orientation", "pose": "Pose",
    "recognition": "Text recognition", "reid": "Re-identification",
    "segment": "Instance masks", "semantic": "Semantic masks",
}


def timings(title, rows):
    """Keep both absolute values visible, even when rates vary by orders of magnitude."""
    metrics = [(RATE, "Inputs/s ↑"), ("load_ms", "Load ↓"), ("load_first_ms", "First ↓"),
               ("median_ms", "Warm ↓"), ("p95_ms", "p95 ↓"), ("p99_ms", "p99 ↓")]
    height = 133 + 54 * len(rows)
    colors = {key: color for key, _, color, _ in COLUMNS}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="{height}" viewBox="0 0 1360 {height}" '
           f'font-family="Segoe UI, Arial, sans-serif" font-size="16" fill="{INK}" role="img">',
           f'<title>{escape(title)} · Steelix CUDA vs ONNX Runtime CUDA</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="16" y="31" font-size="24" font-weight="700">{escape(title)}</text>',
           f'<text x="870" y="30" fill="{colors["steelix"]}" font-weight="700">Steelix CUDA</text>',
           f'<text x="1045" y="30" fill="{colors["ort"]}" font-weight="700">ONNX Runtime CUDA (ORT)</text>',
           '<text x="16" y="58">↑ Higher is better. ↓ Lower is better. Times in ms per batch. First includes loading. '
           'Warm is the median after warm-up. Bars share a scale within each pair.</text>',
           '<text x="16" y="81">DIFF marks a difference from that run’s CPU reference. '
           '* ORT ran operations on CPU. Group is the number of inputs processed together.</text>',
           '<rect y="94" width="1360" height="32" fill="#E9EFF4"/>',
           '<g font-weight="600"><text x="16" y="116">Model</text><text x="280" y="116">Batch</text>'
           '<text x="347" y="116">Group</text><text x="429" y="116">Check</text>']
    for j, (_, label) in enumerate(metrics):
        out.append(f'<text x="{510 + 142*j}" y="116">{label}</text>')
    out.append("</g>")
    for i, row in enumerate(rows):
        out.append(f'<g transform="translate(0 {127 + 54*i})">')
        if i % 2:
            out.append('<rect width="1360" height="54" fill="#F2F6F9"/>')
        model = escape(row["model"])
        out.append(f'<text x="16" y="33" font-size="15">{model}</text>'
                   f'<text x="302" y="33" text-anchor="middle">{row["batch"]}</text>')
        for side, y in zip(SIDES, (21, 44)):
            r = row[side]
            star = "*" if r.get("cpu_nodes") else ""
            out.append(f'<g fill="{colors[side]}"><text x="365" y="{y}">{r["execution_batch"]}{star}</text>'
                       f'<text x="429" y="{y}" font-weight="600">{r["accuracy"]}</text>')
            for j, (key, _) in enumerate(metrics):
                value = r[key]
                width = 60 * value / max(row[s][key] for s in SIDES)
                x = 510 + 142*j
                out.append(f'<rect x="{x}" y="{y-11}" width="{width:.3f}" height="10"/>'
                           f'<text x="{x+130}" y="{y}" text-anchor="end">{value:.5g}</text>')
            out.append("</g>")
        out.append("</g>")
    return "\n".join(out) + "\n</svg>\n"


def sheets(rows):
    """One chart per study, splitting the large catalogs by batch or task."""
    groups = {}
    for r in rows:
        suite = r["suite"]
        if suite == "ultralytics":
            key = "ultralytics-" + r["task"], "Ultralytics · " + TASKS[r["task"]]
        elif suite == "hub":
            key = f'hub-{r["batch"]}', f'BoquilaHub · Batch {r["batch"]}'
        else:
            key = suite, {"other": "Other models", "clouds": "Point clouds"}[suite]
        groups.setdefault(key, []).append(r)
    for (slug, title), cases in groups.items():
        yield slug, timings(title, cases)
    slower = [r for r in rows if r["outcomes"][RATE] == "ort"]
    if slower:
        yield "exceptions", timings("Where ONNX Runtime CUDA processed more inputs per second", slower)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, default=CHART,
                        help="Output SVG, HTML, JSON or CSV. JSON and CSV also support .gz.")
    output.add_argument("--publish", action="store_true", help="Redraw the overview, timing charts, HTML and CSV.")
    args = parser.parse_args(argv)
    path = args.out.resolve()
    if "target" in (part.casefold() for part in path.parts):
        parser.error("Store reports outside Cargo target directories")
    sources = (iteration_cuda.ARCHIVE, cases.ARCHIVE, cache.PUBLISHED, cases.quick.hub.PUBLISHED,
               cases.point_cloud_report.DATA, study.ROOT / "docs/ultralytics.json.gz",
               study.ROOT / "docs/other.json.gz", study.ROOT / "tools/study.json",
               Path(__file__).with_suffix(".html"))
    if any(path == p.resolve() for p in sources):
        parser.error("Choose a report filename separate from the source files")
    result = collect()
    if path == CHART.resolve() and any(
        row[side]["status"] in ("missing", "partial") for row in result["cases"] for side in SIDES
    ):
        parser.error("The published study is incomplete. Use --out to preview a partial report.")
    if args.publish:
        for slug, chart in sheets(result["cases"]):
            save_bytes(CHART.parent / "cuda-study" / (slug + ".svg"), chart.encode())
        save_bytes(CHART.parents[1] / "cuda-study.html", interactive(result).encode())
        save_csv(CHART.parents[1] / "cuda-study.csv.gz", [flat(row) for row in result["cases"]])
    if path.name.endswith((".csv", ".csv.gz")):
        save_csv(path, [flat(row) for row in result["cases"]])
    elif path.name.endswith((".json", ".json.gz")):
        save_study(result, path)
    elif path.suffix in (".html", ".svg"):
        draw = interactive if path.suffix == ".html" else overview
        save_bytes(path, draw(result).encode())
    else:
        parser.error("Choose .svg, .html, .csv or .json. CSV and JSON also support .gz.")
    print(f"{len(result['cases'])} cases in {path}")


if __name__ == "__main__":
    main()
