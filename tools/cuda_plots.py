"""Read the recorded CUDA runs once, match their inputs and supply the existing plots."""
import csv
from functools import cache
import gzip
from hashlib import sha256
import io
import json
from math import ceil
from pathlib import Path
from statistics import median

import cuda_sources
from cuda_sources import published
import heap_counts

DOCS = Path(__file__).resolve().parents[1] / "docs"
SIDES = {"cuda": "Steelix CUDA", "ort_cuda": "ONNX Runtime CUDA"}


def _archive(name):
    data = json.loads(gzip.decompress((DOCS / f"{name}.json.gz").read_bytes()))
    if name != "cuda-five":
        digest = data.pop("checksum")
        raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"{name} checksum mismatch")
        data["checksum"] = digest
    return data


def _timing(trials, batch, runs, pooled):
    if not trials or any(len(t["latency_ns"]) != runs or t.get("batch", batch) != batch for t in trials):
        raise ValueError("Incomplete CUDA timing")
    samples = [t["latency_ns"] for t in trials]
    rates = [batch * runs * 1e9 / t["elapsed_ns"] for t in trials]
    tails = [sum(samples, [])] if pooled else samples

    def percentile(p):
        return median(sorted(s)[ceil(p * len(s)) - 1] for s in tails) / 1e6

    return dict(samples_per_second=median(rates), range=[min(rates), max(rates)],
                mean_ms=median(sum(s) / runs for s in samples) / 1e6,
                median_ms=median(map(median, samples)) / 1e6,
                p95_ms=percentile(.95), p99_ms=percentile(.99),
                load_ms=median(t["load_ns"] for t in trials) / 1e6,
                load_first_ms=median(t["load_first_ns"] for t in trials) / 1e6)


def _resources(memory, counters, heap, runs, asan):
    if not asan or heap["runtime_sha256"] != asan:
        raise ValueError("Mismatched Windows heap collector")
    alloc = heap_counts.counts(heap, runs)
    for name in ("allocations", "reallocations", "deallocations", "bytes_allocated"):
        alloc[f"rust_{name}_per_call"] = counters[name] / runs
    alloc["rust_requests_per_call"] = (counters["allocations"] + counters["reallocations"]) / runs
    for pool, after in (counters.get("native_after") or {}).items():
        before = counters["native_before"][pool]
        names = ("NumAllocs", "NumArenaExtensions", "NumArenaShrinkages", "NumReserves")
        delta = {n: (int(after[n]) - int(before[n])) / runs for n in names}
        delta["backing_allocations"] = sum(delta[n] for n in names[1:])
        alloc.update({f"ort_{pool}_{n}_per_call": v for n, v in delta.items()})
    return dict(ram=memory["peak_rss_bytes"] / 2**20, vram=memory["peak_dedicated_vram_bytes"] / 2**20,
                alloc=alloc, allocation_runs=runs)


def _row(key, trials, settings, spec, check, source, host, resources, reference, valid):
    suite, _, batch = key
    expected = settings.get("trials", settings.get("repeats"))
    if expected != len(trials) or settings.get("threads", host["threads"]) != host["threads"]:
        raise ValueError(f"Inconsistent CUDA settings for {key}")
    outputs = check["outputs"]
    error = max(o["max_abs"] for o in outputs)
    changes = [o[n] for o in outputs for n in ("changed_labels", "changed_decisions") if n in o]
    outside = lambda o: o.get("outside", o.get("outside_tolerance", 0))
    return dict(
        backend="CUDA", status="timed", trials=len(trials), runs=settings["runs"], warmup=settings["warmup"],
        graph_sha256=spec.get("graph") or spec.get("model_sha256") or spec["sha256"],
        input_sha256=spec.get("feed") or spec.get("input") or spec["input_sha256"],
        host=host, cpu_reference=reference, cpu_reference_values_outside_tolerance=0,
        cpu_nodes=check.get("provider_nodes", {}).get("CPUExecutionProvider", 0),
        execution_batch=check.get("execution_batch", batch), outputs_valid=valid, outputs=outputs,
        unoptimized_cpu_outputs=[], outside=sum(map(outside, outputs)), max_abs=error, max_error=error,
        max_mean=max((o["mean_abs"] for o in outputs if "mean_abs" in o), default=None),
        changed=sum(changes) if changes else None,
        **{field: sum(o.get(field, 0) for o in outputs) for field in
           ("unmatched_anchors", "missing_above_0_001", "extra_above_0_001", "threshold_crossings")
           if any(field in o for o in outputs)},
        tree_ids=next((outside(o) for o in outputs if o["name"] == "tree_id"), None),
        **{n: source[n] for n in ("created_utc", "revision", "binary_sha256")},
        **_timing(trials, batch, settings["runs"], suite == "ultralytics"), **resources)


def _five():
    from performance_gate import valid_outputs
    for model in _archive("cuda-five")["models"]:
        for size, spec in model["inputs"].items():
            batch = int(size)
            key = "five", model["model"], batch
            pair = {}
            for side in SIDES:
                run = model[side]
                records = [t for t in run["trials"] if t["batch"] == batch]
                check, = [c for c in run["checks"] if c["batch"] == batch]
                trials = [t for t in records if t["mode"] == "timing"]
                resources = dict(ram=None, vram=None, alloc={})
                source = run
                if side == "cuda":
                    builds = run["binaries"]
                    source = dict(run, binary_sha256=builds["steelix-timing"])
                    memory, = [t for t in records if t["mode"] == "memory"]
                    sample, = [t for t in records if t["mode"] == "allocations"]
                    counters = sample["allocation_counters"]
                    resources = _resources(memory["memory"], counters, counters["heap"], len(sample["latency_ns"]),
                                           builds["msvc-asan"])
                    resources["memory_runs"] = len(memory["latency_ns"])
                valid = check.get("outputs_valid", valid_outputs(key[1], batch, check["outputs"]))
                pair[side] = _row(key, trials, model["methodology"], spec, check, source, model["host"],
                                  resources, model["reference"], valid)
            yield key, pair


@cache
def registry():
    native, ort = _archive("steelix-cuda"), _archive("ort-cuda")
    if native["schema"] != "steelix-bench/v4" or len(native["results"]) != 520:
        raise ValueError("Expected the complete native CUDA study")
    if native["publication"]["control_checksum"] != ort["checksum"]:
        raise ValueError("Wrong ONNX Runtime CUDA archive")
    host, machine = ort["host"], native["hardware"]
    drivers = [[d["DriverDesc"], d["DriverVersion"]] for d in machine["display_drivers"]]
    if (machine["cpu"] != host["cpu"] or machine["cuda"]["name"] != host["ort_gpu"]
            or drivers != host["display_drivers"] or machine["kernel"] not in host["platform"]):
        raise ValueError("CUDA runs use different machines or drivers")
    controls = {(c["study"], c["check"]["model"], c["check"]["batch"]): c for c in ort["cases"]}
    if len(controls) != len(ort["cases"]):
        raise ValueError("Duplicate ONNX Runtime CUDA measurement")
    cases = dict(_five())
    for result in native["results"]:
        spec, settings = result["case"], result["settings"]
        suite, name, batch = key = spec["study"], spec["model"], spec["batch"]
        control = controls.pop(("hub" if suite == "clouds" else suite, name, batch))
        check, sample = control["check"], control["allocations"]
        counters = sample["counters"]
        asan = sample["asan_runtime_sha256"]
        resources = _resources(control["memory"]["counters"], counters, counters["heap"], sample["runs"], asan)
        resources["memory_runs"] = control["memory"]["runs"]
        baseline = _row(key, control["trials"], control["methodology"], control["inputs"], check,
                        control, host, resources, host["reference"], check["outputs_valid"])
        checks = result["checks"]
        check, cpu = checks["steelix-cuda"], checks["ort-cpu"]
        m = result["measurements"]["steelix-cuda"]
        for mode, field in (("memory", "memory_runs"), ("allocations", "allocation_runs")):
            calls = len(m[mode].get("latency_ns", [])) or settings.get(field)
            if calls != control[mode]["runs"]:
                raise ValueError(f"Different {mode} pass lengths for {key}")
        resources = _resources(m["memory"]["memory"], m["allocations"]["allocation_counters"],
                               m["heap"]["allocation_counters"]["heap"], sample["runs"], asan)
        resources["memory_runs"] = control["memory"]["runs"]
        version = cpu.get("version") or cpu["ort_build"].split("rel-")[1].split(",")[0]
        steelix = _row(key, m["timing"], settings, spec, check, m["timing"][0]["source"], host,
                       resources, version, check.get("outputs_valid", not result["different"]))
        baseline["cpu_reference_values_outside_tolerance"] = result["cpu_comparison"]["outside"]
        steelix.update(unoptimized_cpu_outputs=checks.get("ort-cpu-unoptimized", {}).get("outputs", []),
                       cpu_reference_values_outside_tolerance=result["cpu_comparison"]["outside"],
                       memory_revision=m["memory"]["source"]["revision"],
                       memory_created_utc=m["memory"]["source"]["created_utc"])
        cases[key] = {"cuda": steelix, "ort_cuda": baseline}
    if controls:
        raise ValueError("Unmatched ONNX Runtime CUDA records")
    cuda_sources.validate(DOCS, cases)
    return cases


def get(suite, name, batch):
    return registry().get((suite, name, batch), {})


def augment(results, suite):
    """Add GPU measurements to a copy. Preserve the baseline inputs for the existing gate."""
    if not published(results, suite):
        return results
    rows = registry()
    return [(data, [(device, b, {**pair, **rows[suite, data["model"], b]} if device == "GPU" else pair)
                    for device, b, pair in groups]) for data, groups in results]


def csv_bytes():
    rows = []
    for (suite, model, batch), pair in sorted(registry().items()):
        for side, row in pair.items():
            flat = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
            rows.append(dict(study=suite, model=model, batch=batch, runtime=SIDES[side], **flat, **row["alloc"]))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()
