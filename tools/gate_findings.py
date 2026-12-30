"""Export the unchanged gate results, grouped by source, status and metric set."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import sys

import performance_gate as gate
import performance_report as report
import point_cloud_report as profiles
import study_report
from study import ROOT

DOCS = ROOT / "docs"


def run(name, failure):
    p = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", f"tools/{name}.py"], cwd=ROOT,
        capture_output=True, encoding="utf-8", check=False,
    )
    if p.returncode and not (p.returncode == 1 and p.stderr.startswith(failure)):
        raise SystemExit(p.stderr or f"{name} exited with {p.returncode}")
    rows = [tuple(line.split("\t")) for line in p.stdout.splitlines()]
    if p.stderr:
        print(p.stderr.rstrip(), file=sys.stderr)
    return p.returncode, rows


def totals(rows):
    return dict(sorted(Counter(status for _, _, status in rows).items()))


def pack(source, rows, models=(), revision=None, *, include_cuda=False):
    metrics = defaultdict(list)
    for case, metric, status in rows:
        metrics[status, case].append(metric)
    groups = defaultdict(list)
    for (status, case), names in metrics.items():
        groups[status, tuple(sorted(names))].append(case)
    # Both WebGPU paths share the same control. Only the CUDA gate includes the timing supplement.
    compared = ("steelix", "ort", "cuda") if include_cuda else ("steelix", "ort")
    revisions = {report.provenance(m, key)["revision"] for m in models for key in compared}
    if include_cuda:
        revisions.update(m["ort_cuda"]["revision"] for m in models if "ort_cuda" in m)
    item = {
        "source": source,
        "revisions": sorted(revisions) or ([revision] if revision else []),
        "counts": totals(rows),
        "findings": [
            {"status": status, "metrics": names, "cases": sorted(cases)}
            for (status, names), cases in sorted(groups.items())
        ],
    }
    errors = [
        {"model": m["model"], **{k: c[k] for k in (
            "runtime", "backend", "webgpu_api", "batch", "error"
        ) if k in c}}
        for m in models for series in (m, m.get("windows_webgpu", {}))
        for c in series.get("checks", []) if "error" in c
    ]
    if errors:
        item["unavailable_routes"] = errors
    print(source, item["counts"], file=sys.stderr)
    return item


def bundle(result, sources):
    code, rows = result
    restored = Counter(
        (case, metric, f["status"])
        for study in sources for f in study["findings"]
        for case in f["cases"] for metric in f["metrics"]
    )
    if restored != Counter(rows):
        raise ValueError("The export does not reproduce the original gate findings")
    return {"exit_code": code, "counts": totals(rows), "studies": sources}


def export(suite, performance, cuda):
    docs = "performance-comparison.json"
    hub = json.loads((DOCS / "hub-results.json").read_bytes())
    snapshot = study_report.paired_snapshot(hub, DOCS) or {}
    models = suite["models"]
    results = [(m, report.summarize(m, [report.trial_row(t) for t in m["trials"]]))
               for m in models]
    primary = list(gate.comparison_findings(results, report.MODELS))
    primary.extend((m["model"], "output check", "missing or failed")
                   for m in models if not gate.valid_checks(m))
    other_file = DOCS / "other.json.gz"
    if other_file.exists():
        other = json.loads(gzip.decompress(other_file.read_bytes()))
        other_rows = list(gate.audit_other(other))
    else:
        other, other_rows = {}, [("Other", "paired measurements", "missing")]
    if profiles.DATA.is_file():
        clouds = json.loads(profiles.DATA.read_bytes())
        cloud_rows = list(profiles.audit(profiles.collect(clouds)[0]))
    else:
        clouds, cloud_rows = {}, [("BoquilaHub", "paired measurements", "missing")]
    # The CLI combines hub comparisons with the five-model study. Remove
    # exact multisets to preserve repeated findings and every nonmetric check.
    hub_rows = list((Counter(performance[1]) - Counter(primary + other_rows + cloud_rows)).elements())
    return {
        "format": "Each finding applies to every combination of its cases and metrics. Counts include each combination once. Unavailable routes give context and do not add findings.",
        "statuses": {
            "ort": "loss to ONNX Runtime",
            "loss": "Steelix CUDA loss to named backend",
            "both zero": "zero allocation tie",
            "tie": "other tie",
            "missing": "no comparable measurement available",
            "raw differences": "output exceeded the reference limits",
            "low scores only": "only low-scoring detections differed",
            "decision changes": "selected labels or tokens differed",
        },
        "performance_gate": bundle(performance, [
            pack(docs, primary, models),
            pack("hub-results.json", hub_rows, revision=snapshot.get("revision")),
            pack(profiles.DATA.name, cloud_rows, clouds.get("models", [])),
            pack(other_file.name, other_rows, other.get("models", [])),
        ]),
        "cuda_gate": bundle(cuda, [pack(docs, cuda[1], models, include_cuda=True)]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Omit to verify and count without writing")
    args = parser.parse_args()
    performance = run("performance_gate", "Merge blocked. ")
    cuda = run("cuda_gate", "CUDA comparison has exceptions. ")
    result = export(json.loads((DOCS / "performance-comparison.json").read_bytes()), performance, cuda)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8", newline="\n")
    return performance[0] or cuda[0]


if __name__ == "__main__":
    raise SystemExit(main())
