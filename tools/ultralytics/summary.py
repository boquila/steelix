"""Convert audited paired measurements into the common Steelix plotting format."""

from collections import Counter, defaultdict
from io import StringIO
from statistics import fmean, geometric_mean

if __package__:
    from .records import BATCHES, COLD_FIELDS, MODELS, PASSES, decision_changes, measurements, quality
else:
    from records import BATCHES, COLD_FIELDS, MODELS, PASSES, decision_changes, measurements, quality

import batch_scaling
import cuda_plots
from benchmark_io import write_csv
from webgpu_trace import UNSUPPORTED
from performance_gate import matrix, outcome
from performance_report import backend_name
from study import MODELS as HUB
from study_report import adapter_id, latency, published_hub, validate_coverage


def group_names(info):
    """Use short titles in the plots. Preserve exact file names in the CSV."""
    name, task = info["model"], info["task"]
    if task == "orientation":
        return "PP-LCNet x0.25", "Text orientation"
    if task == "recognition":
        if name.startswith("PP-OCRv6"):
            return "PP-OCRv6", "Medium recognizer"
        return name.partition("_")[0] + "_PP-OCRv5", "Mobile recognizer"
    kinds = {"detect": "Detection", "pose": "Pose", "segment": "Instance masks",
             "classify": "Classification", "depth": "Depth", "semantic": "Semantic masks",
             "obb": "Text detection" if name.endswith("-text") else "Rotated boxes",
             "reid": "Re-identification"}
    title = name.replace("yolo", "YOLO").replace("rtdetr-", "RT-DETR ")
    return (title.upper() if name.startswith("rtdetr-") else title), kinds[task]


def groups(data, cases, passes=PASSES):
    info = {(e["case"]["model"], e["case"]["batch"]): e["case"] for e in data["rows"]}
    controls = defaultdict(set)
    for row in data["rows"]:
        if row.get("recorded_control") and row["case"]["mode"] == "timing":
            controls[row["case"]["model"]].add(row["utc"][:10])
    first = cases[MODELS[0], 1, "steelix-vulkan"]["timing", 1]
    host = dict(data["host"], steelix_gpu=first["device"], ort_webgpu="Vulkan")
    labels, results = {}, []
    for name in MODELS:
        labels[name] = group_names(info[name, 1])
        values = []
        for backend, dev in (("CPU", "cpu"), ("GPU", "vulkan")):
            for b in BATCHES:
                pair = {}
                for rt in ("steelix", "ort"):
                    key = (name, b, f"{rt}-{dev}")
                    pair[rt] = measurements(key, cases[key], passes)
                values.append((backend, b, pair))
        results.append((dict(model=name, task=info[name, 1]["task"], size=info[name, 1]["shape"][2:],
                             inputs={b: (info[name, b]["graph"], info[name, b]["input"]) for b in BATCHES},
                             host=host, traced="verify" in passes,
                             control_dates=sorted(controls[name]),
                             revision=(data.get("build") or {}).get("revision"),
                             hub_snapshot=data.get("hub_snapshot")), values))
    return labels, results


TASKS = {
    "detect": "Detection", "segment": "Instance masks", "pose": "Pose",
    "classify": "Classification", "obb": "Rotated boxes & text", "semantic": "Semantic masks",
    "depth": "Depth", "reid": "Re-identification", "recognition": "Read text",
    "orientation": "Text orientation",
}


def tasks(results):
    """Keep family members in order from nano to extra large."""
    def order(item):
        name = item[0]["model"]
        base, _, suffix = name.partition("-")
        if not base.startswith("yolo"):
            return name, "", 0
        return base[:-1], suffix, "nsmlx".index(base[-1])

    groups = defaultdict(list)
    for result in sorted(results, key=order):
        groups[result[0]["task"]].append(result)
    return {k: groups[k] for k in TASKS if k in groups}


def overview(parts):
    """Equal weight per model. The ratio of geometric means equals the mean speedup in log space."""
    labels, results = {}, []
    for task, group in parts.items():
        labels[task] = (TASKS[task], f"{len(group)} models" if len(group) > 1 else "1 model")
        values = []
        for batch in zip(*(g for _, g in group), strict=True):
            device, b, first = batch[0]
            if any((d, n) != (device, b) or p.keys() != first.keys() for d, n, p in batch):
                raise ValueError(f"Unpaired measurements in {task}")
            pair = {}
            for rt in first:
                rows = [p[rt] for _, _, p in batch]
                if any(r.get("status") == "missing" for r in rows):
                    pair[rt] = dict(backend=rows[0]["backend"], alloc={}, status="missing")
                    continue
                fields = [k for k in rows[0] if k.endswith("_ms") or k == "samples_per_second"]
                pair[rt] = {k: geometric_mean(r[k] for r in rows) for k in fields}
                pair[rt]["backend"] = rows[0]["backend"]
                if all(r.get("outputs_valid") is not None for r in rows):
                    pair[rt]["outputs_valid"] = all(r["outputs_valid"] for r in rows)
                if all(r.get("cpu_nodes") is not None for r in rows):
                    pair[rt]["cpu_nodes"] = sum(r["cpu_nodes"] for r in rows)
                if "alloc" in rows[0]:
                    pair[rt]["alloc"] = {k: fmean(r["alloc"][k] for r in rows)
                                         for k in set.intersection(*(set(r["alloc"]) for r in rows))}
                    pair[rt]["ram"] = fmean(r["ram"] for r in rows)
                    if device == "GPU":
                        for field in ("vram", "cold_ram_mib", "cold_vram_mib"):
                            if field in rows[0]:
                                pair[rt][field] = fmean(r[field] for r in rows)
            values.append((device, b, pair))
        results.append((dict(model=task, host=group[0][0]["host"], traced=group[0][0].get("traced")), values))
    return labels, results


def csv_rows(results, cases):
    """Pair every summary with its raw quality and resource checks."""
    leads = defaultdict(lambda: defaultdict(list))
    for model, device, b, field, winner in scores(results):
        leads[model, device, b][winner].append(field)
    for info, entries in results:
        name = info["model"]
        first = {d: pair for d, b, pair in entries if b == 1}
        for backend, b, runtimes in entries:
            outcome = leads[name, backend, b]
            dev = "cpu" if backend == "CPU" else "vulkan"
            for rt, r in runtimes.items():
                if r.get("status") == "missing":
                    continue
                group = cases[name, b, f"{rt}-{dev}"]
                v = group["verify", 1]
                stats = v["outputs"]
                refs = group.get(("control", 1), {}).get("outputs", [])
                providers = v.get("provider_nodes", {})
                base = first[backend][rt].get("samples_per_second")
                yield {
                    "model": name, "task": info["task"], "batch": b,
                    "height": info["size"][0], "width": info["size"][1],
                    "runtime": rt, "backend": r["backend"], "api": dev, "accuracy": quality(group),
                    "inputs_per_second": r["samples_per_second"],
                    "rate_vs_batch_1": r["samples_per_second"] / base if base else None,
                    "throughput_leader": next(k for k, v in outcome.items() if "samples_per_second" in v),
                    **{label: " ".join(outcome[key]) for label, key in (
                        ("ort_leads", "ort"), ("nonzero_ties", "tie"), ("zero_ties", "zero tie"),
                        ("missing_metrics", "missing"))},
                    "lowest_rate": min(r["range"]), "highest_rate": max(r["range"]),
                    **{k: val for k, val in r.items() if k.endswith("_ms")},
                    "cold_ram_mib": r.get("cold_ram_mib"), "cold_vram_mib": r.get("cold_vram_mib"),
                    "peak_ram_mib": r["ram"], "peak_vram_mib": r["vram"], **r["alloc"],
                    "values_outside": sum(o["outside"] for o in stats),
                    "max_abs": max(o["max_abs"] for o in stats),
                    "changed_decisions": sum(o.get("changed_decisions", 0) for o in stats),
                    "threshold_crossings": sum(o.get("threshold_crossings", 0) for o in stats),
                    "max_score_error": max((o["max_score_error"] for o in stats if "max_score_error" in o), default=None),
                    "ordered_misses_above_0.001": sum(o.get("rows_outside_above_0.001", 0) for o in stats),
                    "min_cosine": min((o["min_cosine"] for o in stats if "min_cosine" in o), default=None),
                    "unmatched_detections": sum(
                        decision_changes(o) for o in stats if "max_score_error" in o),
                    "control_outside": sum(o["outside"] for o in refs) if refs else None,
                    "webgpu_nodes": providers.get("WebGpuExecutionProvider"),
                    "cpu_nodes_in_webgpu": providers.get("CPUExecutionProvider", 0) if providers else None,
                }


def csv_text(records):
    out = StringIO()
    write_csv(out, list(records))
    return out.getvalue()


def score_counts(results):
    counts = {device: defaultdict(Counter) for device in ("CPU", "GPU")}
    # Apply the same gate to each matched pair. Empty shader caches only exist for Vulkan.
    paired = []
    for info, entries in results:
        groups = []
        for device, batch, pair in entries:
            groups.append((device, batch, {"steelix": pair["steelix"], "ort": pair["ort"]}))
            if "cuda" in pair or "ort_cuda" in pair:
                groups.append(("CUDA", batch, {"steelix": pair["cuda"], "ort": pair["ort_cuda"]}))
                counts.setdefault("CUDA", defaultdict(Counter))
        paired.append((info, groups))
    for _, device, _, metric, winner in scores(paired):
        counts[device][metric][winner] += 1
    return counts


def scores(results):
    """Keep absolute speed, relative batch scaling and zero ties separate."""
    pairs = {(d["model"], device, b): pair for d, group in results for device, b, pair in group}
    for model, device, b, fields in matrix(results):
        pair = pairs[model, device, b]
        for key in COLD_FIELDS:
            if key in pair["steelix"] or key in pair["ort"]:
                fields[key] = outcome(pair["steelix"].get(key), pair["ort"].get(key))
        for k, winner in fields.items():
            a = pair["steelix"]
            value = a["alloc"].get(k, a.get(k))
            yield model, device, b, k, "zero tie" if winner == "tie" and value == 0 else winner
        if b != 1:
            base = pairs[model, device, 1]
            ratios = [
                pair[r]["samples_per_second"]/base[r]["samples_per_second"]
                if "samples_per_second" in pair[r] and "samples_per_second" in base[r] else None
                for r in ("steelix", "ort")
            ]
            yield model, device, b, "batch_scaling", outcome(*ratios, higher=True)


def split_hub(hub):
    """Refuse to silently drop an error or give a serial run a joint label."""
    split = {"joint": [], "serial": []}
    for model, record in hub.items():
        native = True
        for rt in ("ort", "steelix"):
            for device in ("cpu", "wgpu"):
                for b in BATCHES:
                    key = f"{rt}-{device}-{b}"
                    row = record.get(key, {})
                    if rt == "ort" and device == "wgpu" and row.get("error") == UNSUPPORTED:
                        continue
                    if "error" in row or not row.get("trials"):
                        raise ValueError(f"Missing paired BoquilaHub measurements for {model} {key}")
                    if row["execution_batch"] != b:
                        if rt != "ort":
                            raise ValueError(f"Unexpected serial Steelix measurement for {model} {key}")
                        native = False
        split["joint" if native else "serial"].append(record)
    return split


def published_studies(results, hub):
    return published_hub(hub) and cuda_plots.published(results, "ultralytics")


def cuda_study_groups(results, hub, split):
    """Keep each bar on the same models, even when a runtime splits a request."""
    if not published_studies(results, hub):
        return {}
    groups = {"ultra": [info["model"] for info, _ in results], "joint": [], "serial": []}
    for name, row in hub.items():
        serial = any(cuda_plots.get("hub", name, b)["ort_cuda"]["execution_batch"] != b for b in BATCHES)
        key = "serial" if serial else "joint"
        if row not in split[key]:
            raise ValueError(f"Different ONNX Runtime batching on CUDA for {name}")
        groups[key].append(name)
    return groups


def cross_study(results, archive, hub, *, paired_snapshot=None):
    """Show the effect of serial fallback instead of conflating it with joint batches."""
    validate_coverage(hub, [f"{name}.onnx" for name in HUB])
    split = split_hub(hub)
    first = next(iter(hub.values()))
    host = dict(archive["host"])
    host["ort_webgpu"] = "Vulkan"
    host["libraries"] = {"webgpu_dawn.dll": host.pop("vulkan")}
    if host != first["host"]:
        raise ValueError("Host or Dawn build changed between studies")
    # The Hub study can combine Vulkan HAL replay and portable WGPU.
    gpu = adapter_id("steelix", results[0][0]["host"]["steelix_gpu"])
    if gpu != adapter_id("steelix", first["steelix-wgpu-1"]["device"]):
        raise ValueError("Steelix adapter changed between studies")
    # An archived comparison keeps both halves of each original pair.
    # Require the published Hub and README runs to establish its provenance.
    saved = archive.get("hub_snapshot")
    if saved is not None and (saved != paired_snapshot or not results[0][0].get("revision")):
        raise ValueError("Unverified BoquilaHub snapshot or missing Ultralytics revision")
    for e in archive["rows"]:
        if "error" in e:
            continue
        c, r = e["case"], e["result"]
        rt, device = c["backend"].split("-")
        if (saved is None and c["mode"] == "timing" and c["binary"] != first["binaries"][rt]
                or rt == "ort" and r["ort_build"] != first["ort_build"]
                or device == "vulkan" and rt == "ort" and r["device"] != gpu.removesuffix(" (Vulkan)")):
            raise ValueError("Adapter or binary changed between studies")

    series = {"ultra": results, **split}
    cuda_groups = cuda_study_groups(results, hub, split)
    labels = {
        "ultra": ("Ultralytics", f"{len(results)} · joint batches"),
        "joint": ("BoquilaHub", f"{len(split['joint'])} · joint batches"),
        "serial": ("BoquilaHub", f"{len(split['serial'])} · ORT serial"),
    }
    if saved and not cuda_groups:
        for key, (title, _) in labels.items():
            revision = results[0][0]["revision"] if key == "ultra" else saved["revision"]
            kind = "ORT serial" if key == "serial" else "joint"
            labels[key] = (title, f"{len(series[key])} {kind} · {revision[:7]}")
    output = []
    for key, items in series.items():
        if not items:
            del labels[key]
            continue
        values = []
        for device, backend in (("CPU", "cpu"), ("GPU", "wgpu")):
            for b in BATCHES:
                pair = {}
                for rt in ("steelix", "ort"):
                    provider = backend_name(rt, backend, gpu)
                    if key == "ultra":
                        group = [p[rt] for _, e in items for d, n, p in e if d == device and n == b]
                        rates = [x.get("samples_per_second") for x in group]
                        times = [x.get("median_ms") for x in group]
                    else:
                        group = [one[f"{rt}-{backend}-{b}"] for one in items]
                        rates = [batch_scaling.rate(x, b) for x in group]
                        times = [latency(x) for x in group] if all(rates) else []
                    if all(rates):
                        pair[rt] = dict(backend=provider, samples_per_second=geometric_mean(rates),
                                        median_ms=geometric_mean(times))
                    else:
                        pair[rt] = dict(backend=provider, alloc={}, status="missing")
                if device == "GPU" and cuda_groups:
                    suite = "ultralytics" if key == "ultra" else "hub"
                    rows = [cuda_plots.get(suite, name, b) for name in cuda_groups[key]]
                    for side in ("cuda", "ort_cuda"):
                        pair[side] = dict(
                            backend="CUDA",
                            samples_per_second=geometric_mean(row[side]["samples_per_second"] for row in rows),
                            median_ms=geometric_mean(row[side]["median_ms"] for row in rows),
                            outputs_valid=all(row[side]["outputs_valid"] for row in rows),
                            cpu_nodes=sum(row[side]["cpu_nodes"] for row in rows),
                        )
                values.append((device, b, pair))
        output.append((dict(model=key, host=results[0][0]["host"]), values))
    return labels, output
