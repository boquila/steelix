"""Audit, summarize and plot the full matched Vulkan and CPU catalog."""

import argparse
import gzip
import json
from pathlib import Path

if __package__:
    from . import figures, records, summary
    from .prepare import CACHE, IMAGES, REPO, REVISION
else:
    import figures
    import records
    import summary
    from prepare import CACHE, IMAGES, REPO, REVISION

from study_report import output_status, paired_snapshot

DOCS = REPO / "docs"
DATA = DOCS / "ultralytics.json.gz"


def study(archive, hub):
    cases = records.audit(archive)
    labels, results = summary.groups(archive, cases)
    specs = {e["case"]["model"]: e["case"] for e in archive["rows"] if e["case"]["batch"] == 1}
    records.validate_app(archive["app"], specs, results[0][0]["host"]["steelix_gpu"])
    paired = paired_snapshot(hub, DOCS) if "hub_snapshot" in archive else None
    comparison = summary.cross_study(results, archive, hub, paired_snapshot=paired)
    return results, labels, comparison, cases


def hub_failures(hub):
    for name, row in hub.items():
        for rt, title in (("steelix", "Steelix"), ("ort", "ONNX Runtime")):
            if output_status(name, row, rt) == "failed":
                yield f"{name} ({title})"


def exceptions(results, cases, hub):
    for check in hub_failures(hub):
        yield f"BoquilaHub · {check} · failed output check"
    for model, device, b, field, winner in summary.scores(results):
        if winner not in ("steelix", "zero tie"):
            label = "CPU" if device == "CPU" else "WGPU vs WebGPU (Vulkan)"
            yield f"{model} · {label} · batch {b} · {field} · {winner}"
    for (model, b, backend), group in sorted(cases.items()):
        status = records.quality(group)
        if status not in ("within tolerance", "control confirms low scores"):
            yield f"{model} · {backend} · batch {b} · {status}"


def plot(name, label):
    path = f"assets/ultralytics-{name}.png"
    return f"[![{label}]({path})]({path})"


def document(results, cases, hub):
    failures = list(hub_failures(hub))
    revision = results[0][0].get("revision")
    steelix = (f"Steelix [`{revision[:7]}`](https://github.com/boquila/steelix/commit/{revision})"
               if revision else "Steelix (source hash in the archive)")
    provenance = f"Both studies used {steelix} on the same PC with identical executables and Vulkan library."
    if snapshot := results[0][0].get("hub_snapshot"):
        rev = snapshot["revision"]
        provenance = (f"Ultralytics · {steelix} · [BoquilaHub batch sweep](hub.md#batching) · "
                      f"[Steelix `{rev[:7]}`](https://github.com/boquila/steelix/commit/{rev}). "
                      "Same PC, ONNX Runtime and Vulkan library.")
    version = next(iter(hub.values()))["ort_build"].partition("git-branch=")[2].partition(",")[0]
    dates = sorted({date for model, _ in results for date in model.get("control_dates", [])})
    timing = "Five alternating trials in fresh processes."
    if dates:
        provenance += f" ONNX Runtime WebGPU controls recorded separately on {', '.join(dates)} retain their original timings."
        timing = "Five trials in fresh processes. Runners measured together alternated order."
    warning = ("**Failed BoquilaHub output checks** · " + ", ".join(failures) +
               ". These timings remain in the plot.\n\n") if failures else ""
    totals = summary.score_counts(results)

    def measured(metric):
        counts = totals["CPU"][metric] + totals["GPU"][metric]
        counts.pop("missing", None)
        return counts

    rates = measured("samples_per_second")
    headline = f"Steelix led {rates['steelix']}/{rates.total()} CPU and Vulkan throughput comparisons."
    startup = "Steelix compiles GPU programs while loading. This can increase load time and peak RAM."
    if set(measured("cold_load_ms")) == {"ort"} and set(measured("cold_first_ms")) == {"steelix"}:
        startup = "Steelix loaded slower and returned the first prediction sooner."
        ram = measured("cold_ram_mib")
        if ram["ort"] > ram.total() / 2:
            startup += " Peak RAM was usually higher."
    checks = {records.quality(g) for g in cases.values()}
    missing = totals["GPU"]["samples_per_second"]["missing"]
    gaps = f" {missing} GPU-only comparisons unavailable." if missing else ""
    if any(group["verify", 1].get("cpu_ops") for group in cases.values()):
        gaps += " WebGPU ran some operations on CPU."
    if "decision change" in checks:
        quality = "Some [predictions differed](#output-checks)."
    elif checks - {"within tolerance", "control confirms low scores", "missing"}:
        quality = "Some [raw outputs differ](#output-checks)."
    else:
        quality = "The [output checks](#output-checks) passed."
    n_app = len(IMAGES) * len(records.BATCHES) * 2
    tasks = "\n".join(f"| {name} | [Rate](assets/ultralytics-{key}.png) | "
                      f"[Latency](assets/ultralytics-{key}-tails.png) |"
                      for key, name in summary.TASKS.items())
    host = results[0][0]["host"]
    return f"""# Ultralytics · Switching ONNX runtimes

**{headline}** {quality}

Steelix WGPU vs ONNX Runtime WebGPU on Vulkan.{gaps}

[Empty shader cache](#all-metrics) · {startup}

[All {len(results)} models](assets/ultralytics-all.svg?raw=1) · [By task](#find-a-model) · [CSV](ultralytics.csv) · [Raw trials](ultralytics.json.gz) · [Reproduce](../tools/ultralytics/README.md)

{plot("overview", "Inputs per second, warm latency and gain by batch")}

## Startup and slower calls

**First** includes loading. **Warm** is the median after warm-up.

{plot("load", "Load, first and warm times in milliseconds")}

**p95** and **p99** are calls 95 and 99 of 100, fastest first.

{plot("latency", "Mean, median, p95 and p99 milliseconds per batch")}

## All metrics

**Shared** can reuse GPU programs from validation. **Empty** starts with a fresh NVIDIA shader cache.

{plot("metrics", "Wins, ties and missing results by metric")}

## Two case studies

{warning}{plot("studies", "Throughput by batch strategy")}

{provenance} Gains compare runtimes within each study.

**Joint** runs one batch per call. **ORT serial** runs one input per call in some ONNX Runtime tests.

## Find a model

| Task | Inputs/s | ms/batch |
| --- | --- | --- |
{tasks}

## Batching and memory

Scaling compares each runtime with its own batch 1.

{plot("batching", "Throughput gains at batches 4 and 8")}

{plot("memory", "Peak RAM and sampled VRAM in MiB")}

{plot("allocations", "Rust and Windows heap requests and bytes per call")}

Rust and AddressSanitizer counts overlap. The CSV separates ONNX Runtime pool activity.

## Output checks

{plot("accuracy", "Raw outputs vs ONNX Runtime CPU")}

The [adapter](../tools/ultralytics/steelix.patch) passed all {n_app} [prediction checks](../tools/ultralytics/compare.py) against the [original app](https://github.com/ultralytics/inference/tree/{REVISION}) on identical photos across {len(IMAGES)} models. These checks are untimed.

<details>
<summary>Raw differences</summary>

| Label | Meaning |
| --- | --- |
| Within tolerance | Decisions match. Absolute and relative tolerances are 0.0001. |
| Low scores | Detections scoring ≥0.001 match. Disabling CPU optimizations also changed lower scores. |
| Reordered | Same detections, different order. |
| Raw difference | Values outside tolerance, possibly reordered. |
| Prediction Δ | Changed decision, even one pixel, or mismatched detection field at ≥0.001. |

</details>

<details>
<summary>Method</summary>

- Windows · {host["cpu"]} · {host["steelix_gpu"]} · 8 CPU threads · ONNX Runtime `{version}`
- Identical FP32 graphs and inputs. Timing includes transfers to host memory. Loading, preprocessing, drawing and profiling excluded.
- {timing} Ultralytics uses 3 warm-ups and 20 [photo batches](../tools/ultralytics/cases.py). The BoquilaHub sweep uses 2 warm-ups and 5 [seeded batches](../tools/benchmark_models.py), with separate detector photos.
- Median across trials except pooled p95 and p99. Task means are geometric for rates and times, arithmetic for memory and allocations. Averages require complete groups.
- [Shared first](../tools/ultralytics/README.md#reproduce-both-studies). Empty uses three launches for median startup and a fourth for memory. Windows may cache model files throughout.
- Separate 10-call memory, Rust and heap passes. Peak RAM includes startup. DXGI samples process VRAM every ~5 ms and at exit. Brief peaks can be missed.
- Count outcomes on one runtime’s CSV rows.

</details>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="directory with the complete benchmark sweep")
    parser.add_argument("--app", type=Path, default=CACHE / "app-fixed.jsonl")
    parser.add_argument("--hub-snapshot", action="store_true",
                        help="keep the published Hub and five-model run together at their measured revision")
    parser.add_argument("--gate", action="store_true", help="report all exceptions without rendering")
    args = parser.parse_args()
    data = (records.collect(args.collect, args.app) if args.collect
            else json.loads(gzip.decompress(DATA.read_bytes())))
    hub = json.loads((DOCS / "hub-results.json").read_bytes())
    if args.hub_snapshot:
        if not args.collect:
            parser.error("--hub-snapshot requires --collect")
        data["hub_snapshot"] = paired_snapshot(hub, DOCS)
        if not data["hub_snapshot"]:
            parser.error("Hub and README measurements must share one verified build")
    results, labels, comparison, cases = study(data, hub)
    if args.gate:
        failures = list(exceptions(results, cases, hub))
        for failure in failures:
            print(failure)
        print(f"{len(failures)} exceptions")
        return int(bool(failures))
    figures.render(results, labels, comparison, cases, DOCS / "assets")
    csv = summary.csv_text(summary.csv_rows(results, cases))
    (DOCS / "ultralytics.csv").write_text(csv, encoding="utf-8", newline="\n")
    (DOCS / "ultralytics.md").write_text(document(results, cases, hub), encoding="utf-8", newline="\n")
    if args.collect:
        source = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        DATA.write_bytes(gzip.compress(source, mtime=0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
