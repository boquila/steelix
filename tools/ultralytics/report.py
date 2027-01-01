"""Report Ultralytics CPU, Vulkan and separately measured CUDA results."""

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

import cuda_plots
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


def cuda_text(results):
    if not cuda_plots.published(results, "ultralytics"):
        return "", "", ""
    pairs = [(info["model"], b, pair["cuda"], pair["ort_cuda"])
             for info, _ in results for b in records.BATCHES
             if (pair := cuda_plots.get("ultralytics", info["model"], b))]
    if not pairs:
        return "", "", ""
    wins = sum(s["samples_per_second"] > o["samples_per_second"] for _, _, s, o in pairs)
    passed = sum(s["outputs_valid"] and o["outputs_valid"] for _, _, s, o in pairs)
    mixed = sum(bool(o["cpu_nodes"]) for _, _, _, o in pairs)
    split = sum(s["execution_batch"] != b or o["execution_batch"] != b for _, b, s, o in pairs)
    exceptions = [(name, b, s, o) for name, b, s, o in pairs
                  if o["samples_per_second"] > s["samples_per_second"]]
    intro = (f"**Steelix CUDA processed more inputs per second in {wins}/{len(pairs)} cases. "
             f"Only {passed} passed both [output checks](#output-checks).** "
             "Each case pairs one model and batch size. The plots include flagged timings from separate CUDA runs.\n\n")
    if exceptions:
        names = ", ".join(f"`{name}` batch {b}" for name, b, _, _ in exceptions)
        intro += f"ONNX Runtime CUDA was faster on {names}. "
        if len(exceptions) == 1:
            _, _, s, o = exceptions[0]
            if s.get("range") and o.get("range") and max(s["range"]) >= min(o["range"]):
                intro += "The trial ranges overlapped. "
            if not s["outputs_valid"] and not o["outputs_valid"]:
                intro += "Both runtimes flagged that case. "
    intro += f"ONNX Runtime CUDA used CPU operations in {mixed} cases."
    if split:
        intro += f" At least one runtime split the batch in {split} cases."
    else:
        intro += " Both CUDA paths processed each batch in one call."
    steelix_diff = sum(not s["outputs_valid"] for _, _, s, _ in pairs)
    ort_diff = sum(not o["outputs_valid"] for _, _, _, o in pairs)
    checks = (f"**CUDA output flags** · Steelix CUDA flagged {steelix_diff} cases and ONNX Runtime CUDA flagged "
              f"{ort_diff}. A flag (DIFF) means a value exceeded tolerance or a checked decision changed. "
              "Steelix used ONNX Runtime CPU 1.31.0 for reference answers. ONNX Runtime CUDA used the archived "
              "1.27.0 CPU answers. The references themselves differed beyond tolerance for RT-DETR-X at batches 4 and 8.\n\n")
    sources = ("**Separate CUDA runs** · [ONNX Runtime CUDA](ort-cuda.json.gz) 1.31.0 ran on 30 December 2026 "
               "with defaults that allow lower-precision TF32 arithmetic. [Steelix CUDA](steelix-cuda.json.gz) "
               "ran on 1 January 2027 using the standalone benchmark’s CUDA feature build "
               "[`ee897c7`](https://github.com/boquila/steelix/commit/ee897c788b2cfdf5288893dfaeffb8667cc93d6d). "
               "Both used the same model files, inputs, RTX 5080 and driver 610.88.\n\n")
    return intro + "\n\n", checks, sources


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
    cuda_intro, cuda_checks, cuda_sources = cuda_text(results)
    study_note = "The batch comparison groups models by how ONNX Runtime processed each batch on CPU and Vulkan."
    if summary.published_studies(results, hub):
        study_note = ("The same models form each group on CPU, Vulkan and CUDA. In the **ORT serial** group, "
                      "ONNX Runtime processed one input at a time. Steelix CUDA split some larger batches into "
                      "groups of two or four. All timings cover the full request.")
        provenance = "CPU and Vulkan revisions · " + provenance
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

{cuda_intro}**{headline}** {quality}

Steelix WGPU vs ONNX Runtime WebGPU on Vulkan.{gaps}

[Vulkan with an empty shader cache](#all-metrics) · {startup}

[All {len(results)} models](assets/ultralytics-all.svg?raw=1) · [By task](#find-a-model) · [CUDA CSV](cuda-measurements.csv.gz) · [CPU and Vulkan CSV](ultralytics.csv) · [CPU and Vulkan trials](ultralytics.json.gz) · [Redraw](../tools/ultralytics/README.md#redraw-without-inference)

{plot("overview", "Inputs per second, warm latency and gain by batch")}

## Startup and slower calls

**First** includes loading. **Warm** is the median after warm-up.

{plot("load", "Load, first and warm times in milliseconds")}

**p95** and **p99** are calls 95 and 99 of 100, fastest first. All backends pool the 20 timed calls from each of five trials.

{plot("latency", "Mean, median, p95 and p99 milliseconds per batch")}

## All metrics

On Vulkan, **Shared** can reuse GPU programs from validation. **Empty** starts with a fresh NVIDIA shader cache. CUDA had no empty-cache trials.

{plot("metrics", "Wins, ties and missing results by metric")}

## Two case studies

{study_note}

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

Rust and Windows AddressSanitizer heap counts overlap. Drivers may bypass the heap counter. For ONNX Runtime, Rust counts cover only the benchmark wrapper. The CSV files list ONNX Runtime memory pool activity separately.

## Output checks

{plot("accuracy", "Raw outputs vs ONNX Runtime CPU")}

{cuda_checks}**Application checks** · Steelix CPU and Steelix WGPU (Vulkan) passed all {n_app} untimed [prediction checks](../tools/ultralytics/compare.py). The [adapter](../tools/ultralytics/steelix.patch) and the [original app](https://github.com/ultralytics/inference/tree/{REVISION}) used the same photos across {len(IMAGES)} models.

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

{cuda_sources}- CPU and Vulkan runs · Windows · {host["cpu"]} · {host["steelix_gpu"]} · 8 CPU threads · ONNX Runtime `{version}`
- Identical FP32 graphs and inputs. Timing includes transfers to host memory. Loading, preprocessing, drawing and profiling excluded.
- CPU and Vulkan · {timing} Each CUDA runtime also used five fresh processes. Each Ultralytics trial uses 3 warm-ups and 20 [photo batches](../tools/ultralytics/cases.py). The BoquilaHub sweep uses 2 warm-ups and 5 [seeded batches](../tools/benchmark_models.py), with separate detector photos.
- Median across trials except pooled p95 and p99. Task means are geometric for rates and times, arithmetic for memory and allocations. Averages require complete groups.
- Vulkan ran Shared first. Empty used three launches for median startup and a fourth for memory. Windows may cache model files throughout.
- Separate 10-call memory, Rust and heap passes. Peak RAM includes startup. DXGI samples process VRAM every ~5 ms and at exit. Brief peaks can be missed.
- Count CPU and Vulkan outcomes on one runtime’s CSV rows. Filter the CUDA CSV to the Ultralytics study for this report.

Redraw the saved plots with `python tools/plot_bench.py`. For new measurements, use [steelix-bench](../tools/ultralytics/README.md#reproduce-both-studies) with `--study ultralytics`.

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
