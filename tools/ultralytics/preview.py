"""Reproduce the full catalog pilot. The longer study also requires counters and output checks."""

import argparse
import gzip
import json
from pathlib import Path

from records import audit, collect
from figures import catalog
from summary import TASKS, groups, overview, tasks
from latency_plot import paired

DOCS = Path(__file__).resolve().parents[2] / "docs"
DATA = DOCS / "ultralytics-preview.json.gz"
PILOT = {"timing": (1, 5, 2)}


def chart(data):
    labels, results = groups(data, audit(data, passes=PILOT), PILOT)
    parts = tasks(results)
    names, rows = overview(parts)
    assets = DOCS / "assets"
    catalog(results, labels, assets, "Ultralytics preview")
    paired(rows, names, assets / "ultralytics-overview.png", throughput=True,
           study="Ultralytics preview", aggregate=True)
    for task, values in parts.items():
        paired(values, labels, assets / f"ultralytics-{task}.png", throughput=True, study=TASKS[task])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    folder = parser.parse_args().collect
    data = collect(folder) if folder else json.loads(gzip.decompress(DATA.read_bytes()))
    chart(data)
    if folder:
        DATA.write_bytes(gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
