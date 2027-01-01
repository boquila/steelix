"""Report Ultralytics CPU, Vulkan and separately measured CUDA results."""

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
    pairs = [(info["model"], b, pair["cuda"], pair["ort_cuda"])
             for info, groups in results for _, b, pair in groups if "cuda" in pair]
    if not pairs:
        return "", "", "", ""
    passed = sum(s["outputs_valid"] and o["outputs_valid"] for _, _, s, o in pairs)
    caution = f" Only **{passed} of {len(pairs)}** CUDA cases passed both [output checks](#output-checks)."
    exceptions = [(name, b, s, o) for name, b, s, o in pairs
                  if o["samples_per_second"] > s["samples_per_second"]]
    if exceptions:
        names = ", ".join(f"`{name}` batch {b}" for name, b, _, _ in exceptions)
        caution += f"\n\nONNX Runtime CUDA was faster on {names}."
        if len(exceptions) == 1:
            _, _, s, o = exceptions[0]
            if max(s["range"]) >= min(o["range"]) and max(o["range"]) >= min(s["range"]):
                caution += " Trial ranges overlapped."
            if not s["outputs_valid"] and not o["outputs_valid"]:
                caution += " Both outputs were flagged."

    mixed = sum(bool(o["cpu_nodes"]) for _, _, _, o in pairs)
    setup = f" ONNX Runtime CUDA used CPU operations in {mixed} cases."
    if all(s["execution_batch"] == o["execution_batch"] == b for _, b, s, o in pairs):
        setup += " Both CUDA runtimes ran whole batches."
    steelix_diff = sum(not s["outputs_valid"] for _, _, s, _ in pairs)
    ort_diff = sum(not o["outputs_valid"] for _, _, _, o in pairs)
    checks = (f"Steelix CUDA flagged {steelix_diff} cases against ONNX Runtime CPU 1.31.0. "
              f"ONNX Runtime CUDA flagged {ort_diff} against archived CPU 1.27.0 answers. "
              "The CPU references differed beyond tolerance for RT-DETR-X at batches 4 and 8.\n\n")
    sources = ("- [CUDA CSV](cuda-measurements.csv.gz) · Filter to `ultralytics`. "
               "[ONNX Runtime CUDA](ort-cuda.json.gz) ran on 30 December 2026 with defaults allowing lower-precision TF32. "
               "[Steelix CUDA](steelix-cuda.json.gz) ran separately on 1 January 2027 with "
               "[build `ee897c7`](https://github.com/boquila/steelix/commit/ee897c788b2cfdf5288893dfaeffb8667cc93d6d).\n")
    return caution, setup, checks, sources


def document(results, cases, hub):
    model = results[0][0]
    host = model["host"]
    version = next(iter(hub.values()))["ort_build"].partition("git-branch=")[2].partition(",")[0].removeprefix("rel-")
    results = cuda_plots.augment(results, "ultralytics")
    totals = summary.score_counts(results)
    rates = sum((counts["samples_per_second"] for counts in totals.values()), start=Counter())
    missing = rates.pop("missing", 0)
    gaps = f" {missing} comparisons were unavailable." if missing else ""
    caution, setup, checks, sources = cuda_text(results)
    platforms = "CPU, Vulkan and CUDA" if sources else "CPU and Vulkan"
    webgpu = sum(bool(group["verify", 1].get("cpu_ops")) for (_, _, side), group in cases.items()
                 if side == "ort-vulkan")
    if any(records.quality(g) == "decision change" for g in cases.values()):
        caution = " Some predictions changed." + caution

    gpu = totals["GPU"]
    startup = ""
    if set(gpu["cold_load_ms"]) == {"ort"} and set(gpu["cold_first_ms"]) == {"steelix"}:
        startup = " With an empty cache, Steelix WGPU loaded more slowly but returned its first prediction sooner."
        if gpu["cold_ram_mib"]["ort"] > gpu["cold_ram_mib"].total() / 2:
            startup += " It usually used more RAM."

    def build(revision):
        return f"[Steelix `{revision[:7]}`](https://github.com/boquila/steelix/commit/{revision})"

    provenance = build(model["revision"]) if model.get("revision") else "Steelix build in the archive"
    dates = sorted({date for info, _ in results for date in info.get("control_dates", [])})
    if dates:
        provenance += f" with separate WebGPU controls from {', '.join(dates)}"
    comparison = ""
    if snapshot := model.get("hub_snapshot"):
        comparison = f" The BoquilaHub CPU and Vulkan tests used {build(snapshot['revision'])}."
    if summary.published_studies(results, hub):
        comparison += " Steelix CUDA split some BoquilaHub batches into groups of two or four."
    if failures := list(hub_failures(hub)):
        comparison += " **Failed BoquilaHub checks** · " + ", ".join(failures) + "."

    n_app = len(IMAGES) * len(records.BATCHES) * 2
    tasks = "\n".join(f"| {name} | [Rate](assets/ultralytics-{key}.png) | "
                      f"[Latency](assets/ultralytics-{key}-tails.png) |"
                      for key, name in summary.TASKS.items())
    adapter = host["steelix_gpu"].partition(" (")[0]
    return f"""# Ultralytics · Switching ONNX runtimes

**Steelix processed more inputs per second than ONNX Runtime in {rates['steelix']} of {rates.total()} comparisons** across {platforms}.{gaps}{caution}

[All {len(results)} models](assets/ultralytics-all.svg?raw=1) · [By task](#find-a-model) · [All metrics](#all-metrics) · [Raw data](#raw-data)

{plot("overview", "Inputs per second, warm latency and gain by batch")}

## Test setup

Both runtimes used the same 32-bit ONNX files and photos. Each case tests one model at batch 1, 4 or 8.

Windows · {host['cpu']} · 8 CPU threads · {adapter} · driver 610.88 · ONNX Runtime {version}.

On Vulkan, Steelix used WGPU and ONNX Runtime used WebGPU. WebGPU used CPU operations in {webgpu} cases.{setup} Plots include flagged timings.

## Output checks

{checks}Flags mark a value outside tolerance or a changed prediction, even one pixel. **Low scores** means all detections scoring ≥0.001 matched and a CPU control confirmed variation below that threshold.

{plot("accuracy", "Outputs compared with ONNX Runtime CPU")}

Steelix CPU and WGPU passed all {n_app} [application checks](../tools/ultralytics/compare.py) against [Ultralytics](https://github.com/ultralytics/inference/tree/{REVISION}) on {len(IMAGES)} models. These checks excluded CUDA.

## Startup and slower calls

**First** includes loading. **Warm** is the median after warm-up. Only Vulkan tested reusable (**Shared**) and fresh (**Empty**) shader caches.{startup}

{plot("load", "Load, first and warm times in milliseconds")}

**p95** and **p99** are calls 95 and 99 of 100 pooled across five trials, fastest first.

{plot("latency", "Mean, median, p95 and p99 milliseconds per batch")}

## All metrics

{plot("metrics", "Wins, ties and missing results by metric")}

[Batching gains](assets/ultralytics-batching.png) compare each runtime with its own batch 1. [Peak RAM](assets/ultralytics-memory.png) includes startup. Sampling GPU memory every 5 ms can miss brief peaks.

[Rust and Windows heap counts](assets/ultralytics-allocations.png) overlap. For ONNX Runtime, Rust counts only the benchmark wrapper. The Windows counter can miss driver allocations.

[Compare with BoquilaHub](assets/ultralytics-studies.png) · **Joint** means one call per batch. **ORT serial** means ONNX Runtime processed one input at a time. Timings cover the whole request.{comparison}

## Find a model

| Task | Inputs/s | ms/batch |
| --- | --- | --- |
{tasks}

## Raw data

- [CPU and Vulkan CSV](ultralytics.csv) · [Trials](ultralytics.json.gz) · {provenance}.
{sources}
<details>
<summary>Timing and averages</summary>

Each trial used a fresh process, three warm-ups and 20 timed calls. Paired trials alternated order. Throughput includes output transfers and excludes loading and photo preparation. Memory, Rust and Windows AddressSanitizer heap counts used separate ten-call passes.

Timings use trial medians except for pooled p95 and p99. Task averages use geometric means for speed and time, arithmetic means for memory and allocations.

</details>

Redraw from saved measurements with `uv run tools/plot_bench.py`.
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
