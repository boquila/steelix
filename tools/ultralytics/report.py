"""Audit, summarize and plot the full matched Vulkan and CPU catalog."""

import argparse
from collections import Counter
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
    provenance = "Both studies use the same hardware, executables and Vulkan library."
    if snapshot := results[0][0].get("hub_snapshot"):
        rev = snapshot["revision"]
        provenance = (f"Ultralytics used {steelix}. BoquilaHub used "
                      f"[Steelix `{rev[:7]}`](https://github.com/boquila/steelix/commit/{rev}). "
                      "Both runs used the same PC, ONNX Runtime release and Vulkan library.")
    version = next(iter(hub.values()))["ort_build"].partition("git-branch=")[2].partition(",")[0]
    warning = ("**Failed BoquilaHub output checks** · " + ", ".join(failures) +
               ". These timings remain in the plot.\n\n") if failures else ""
    scores = list(summary.scores(results))

    def leaders(metric):
        return Counter(winner for *_, key, winner in scores if key == metric)

    rates = leaders("samples_per_second")
    total = rates.total()
    wins = rates["steelix"]
    headline = ("Steelix led median throughput on CPU and Vulkan for every model and batch size." if wins == total
                else f"Steelix led median throughput in {wins} of {total} CPU and Vulkan comparisons.")
    startup = "Steelix compiles GPU programs while loading. This can increase load time and peak RAM."
    if set(leaders("cold_load_ms")) == {"ort"} and set(leaders("cold_first_ms")) == {"steelix"}:
        startup = "Steelix took longer to load and delivered the first prediction sooner for every model and batch."
        ram = leaders("cold_ram_mib")
        if ram["ort"] > ram.total() / 2:
            startup += " Peak RAM was usually higher in Steelix."
    checks = {records.quality(g) for g in cases.values()}
    cpu_ops = any(g["verify", 1].get("cpu_ops") for g in cases.values())
    fallback = " Some WebGPU operations ran on CPU." if cpu_ops else ""
    if "decision change" in checks:
        quality = "Timings include cases with [prediction differences](#output-checks)."
    elif checks - {"within tolerance", "control confirms low scores"}:
        quality = "Some [raw outputs differ](#output-checks)."
    else:
        quality = "The [output checks](#output-checks) passed."
    n_app = len(IMAGES) * len(records.BATCHES) * 2
    tasks = "\n".join(f"| {name} | [Throughput](assets/ultralytics-{key}.png) | "
                      f"[Median, p95 and p99](assets/ultralytics-{key}-tails.png) |"
                      for key, name in summary.TASKS.items())
    return f"""# Ultralytics · Switching ONNX runtimes

**{headline}** {quality}

Steelix WGPU and ONNX Runtime WebGPU both use Vulkan here.{fallback} The [five-model comparison](performance-comparison.md) also tests Direct3D 12.

**[Empty Vulkan shader cache](#all-metrics)** · {startup}

[**All {len(results)} models in one scrollable plot**](assets/ultralytics-all.svg?raw=1) · Search with Ctrl+F · Batches 1, 4 and 8 · 100 timed calls per setting

{plot("overview", "Inputs per second, warm latency and gain at batches 1, 4 and 8")}

Each Ultralytics batch takes one call, whether it contains 1, 4 or 8 inputs. Compare bars within the same group and backend. Each model gets equal weight.

[Find a model](#find-a-model) · [All metrics](#all-metrics) · [Exact values and exceptions](ultralytics.csv) · [Raw trials and output checks](ultralytics.json.gz) · [Reproduce](../tools/ultralytics/README.md)

## All metrics

**Shared** lets the driver reuse GPU programs cached during validation. **Empty** measures first use in a separate sweep with a new NVIDIA shader cache for each launch. Both use fresh processes.

{plot("metrics", "Steelix and ONNX Runtime wins, ties and missing results per metric")}

[**Scaling**](#batching-and-memory) compares each runtime with its own batch 1. A runtime can scale better and still process fewer inputs per second.

## Two case studies

{warning}{plot("studies", "Ultralytics and BoquilaHub throughput by batch strategy")}

{provenance} Each gain compares the two runtimes within one study.

Ultralytics uses [preprocessed photos and crops](../tools/ultralytics/cases.py). BoquilaHub uses [random inputs from a fixed seed](../tools/benchmark_models.py) for timing and photos for separate detector checks.

| Group | Larger batches |
| --- | --- |
| Ultralytics | One call on both runtimes |
| [BoquilaHub](hub.md) · joint | Both runtimes process the full batch together |
| BoquilaHub · ORT serial | ONNX Runtime processes inputs one at a time for at least one setting |

Each trial times 20 batches after 3 warm-ups for Ultralytics and 5 batches after 2 warm-ups for BoquilaHub. With serial execution, a batch of 8 takes 8 calls.

## Startup and slower calls

**First result** includes loading and one inference. **Warm** is the median after warm-up. Bars show the geometric mean across models in each task.

{plot("load", "Model load, first result and warm result in milliseconds with shared and empty shader caches")}

Sort 100 calls per model from fastest to slowest. **p95** is call 95 and **p99** is the second slowest. Each bar shows the geometric mean across models in one task.

{plot("latency", "Mean, median, p95 and p99 latency per batch")}

## Find a model

| Task | Inputs per second | Milliseconds per batch |
| --- | --- | --- |
{tasks}

## Batching and memory

{plot("batching", "Throughput at batches 4 and 8 relative to batch 1")}

{plot("memory", "Peak RAM and highest sampled VRAM in MiB with shared and empty shader caches")}

{plot("allocations", "Rust and Windows heap requests and bytes per call")}

The Rust allocator and AddressSanitizer (ASan) can count the same request. The [CSV](ultralytics.csv) lists these and ONNX Runtime’s memory pool separately.

## Output checks

{plot("accuracy", "Raw output checks against ONNX Runtime CPU")}

**Image API** · All {n_app} decoded checks across {len(IMAGES)} models met the [application tolerances](../tools/ultralytics/compare.py). The [adapter](../tools/ultralytics/steelix.patch) and [original application](https://github.com/ultralytics/inference/tree/{REVISION}) used the same photos. This check is separate from runtime timing.

<details>
<summary>How to read the differences</summary>

| Check | Meaning |
| --- | --- |
| Within tolerance | All outputs agree within absolute and relative tolerances of 0.0001. Task decisions match. |
| Low scores | Detections scoring at least 0.001 match. Small differences below the cutoff also occurred in the CPU control with optimizations disabled. |
| Reordered | The same detections appeared in a different order. The raw comparison still records a mismatch. |
| Raw difference | Values exceeded tolerance, including mixed reordering and score differences. |
| Prediction Δ | A decision changed, or a detection at or above 0.001 had a field outside tolerance after matching. Even a single changed pixel counts. |

The [CSV](ultralytics.csv) includes score cutoffs, changed decisions, similarity of tracking features and WebGPU node counts. The [archive](ultralytics.json.gz) keeps per-output checks, controls and image API errors.

</details>

<details>
<summary>Hardware, inputs and timing</summary>

- {steelix} · ONNX Runtime `{version}`
- Windows · {results[0][0]["host"]["cpu"]} · {results[0][0]["host"]["steelix_gpu"]}. Both CPU runners use eight threads.
- The same standalone FP32 graph and input bytes go to both runtimes. The [catalog](../tools/ultralytics/README.md) includes every ONNX download in the pinned app and both RT-DETR exports. Image models use fixed batches. Tracking and text helpers use their released dynamic graphs.
- A separate trace identifies operations that ONNX Runtime WebGPU assigned to the CPU with the [Vulkan build](../tools/ultralytics/README.md#match-the-graphics-api).
- The main timing test alternates runtime order across five trials. Each fresh process warms up three times before twenty timed calls. Throughput divides timed inputs by elapsed time. We take the median of five trials for throughput, load, first result, mean and median latency. Tail percentiles pool all 100 calls. Task plots use geometric means for rates and times and arithmetic means for memory and allocations.
- Timing includes transfers and ends with outputs available on the host. Loading, image preparation, drawing and profiling are separate. Separate ten-call passes measure memory, Rust allocations and the Windows heap. Memory includes startup.
- The [published procedure](../tools/ultralytics/README.md#reproduce-both-studies) measures **Shared** first. For **Empty**, each launch must write to a fresh NVIDIA shader cache. Startup uses the median of three launches. A fourth measures memory through startup, three warm-ups and ten calls. Windows may reuse model files in both tests.
- RAM uses the Windows peak working set. DXGI sums process-local video memory across adapters roughly every 5 ms and once at the end. Short VRAM spikes may go unobserved.
- Each runtime comparison appears on both rows of the CSV. Filter to one runtime to count outcomes.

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
