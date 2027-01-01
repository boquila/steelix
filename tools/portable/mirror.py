"""Assemble a local mirror from the original study caches. Never upload anything."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

from assets import digest, required
from catalog import ROOT, SMOKE_INPUT, catalog, fixture

sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))


def install(source, sha, dest):
    if not source.is_file() or digest(source) != sha:
        raise ValueError(f"{source} does not match {sha}")
    # Separate copies protect the source cache if the mirror is later edited.
    with tempfile.NamedTemporaryFile(dir=dest, delete=False) as out:
        path = Path(out.name)
        try:
            with source.open("rb") as f:
                shutil.copyfileobj(f, out)
            out.close()
            path.replace(dest / sha)
        finally:
            out.close()
            path.unlink(missing_ok=True)


def populate(cases, dest, study, suite, ultra):
    dest.mkdir(exist_ok=True, parents=True)
    needed = set().union(*(required(c) for c in cases))
    for sha in sorted(needed):
        if (dest / sha).is_file() and digest(dest / sha) == sha:
            needed.remove(sha)

    def put(src, sha):
        if sha in needed:
            install(src, sha, dest)
            needed.remove(sha)

    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        for case in cases:
            if not (required(case) & needed):
                continue
            name, batch = case["model"], case["batch"]
            print(case["study"], name, batch, flush=True)
            folder = cache / str(batch)
            if case["study"] == "smoke":
                put(ROOT / "tests/fixtures/linear.onnx", case["graph"])
                feed = cache / "smoke.bin"
                feed.write_bytes(SMOKE_INPUT)
                put(feed, case["feed"])
            elif case["study"] == "hub":
                put(study / "models" / (name + ".onnx"), case["graph"])
                if "photo_feed" in case:
                    from benchmark_models import write_input
                    folder.mkdir(exist_ok=True)
                    write_input(folder, case["shape"], study / "assets")
                    put(folder / "input.bin", case["photo_feed"])
            elif case["study"] == "clouds":
                from point_clouds import prepare
                prepare(study / "models", name, folder)
                put(folder / "model.onnx", case["graph"])
                put(folder / "input.bin", case["feed"])
            elif case["study"] == "other":
                from other import prepare
                prepare(name, [batch], cache)
                put(folder / "model.onnx", case["graph"])
                # other.prepare hashes the exact JSON metadata followed by
                # each named tensor in graph order, including empty inputs.
                feed = folder / "named.bin"
                with feed.open("wb") as stream:
                    stream.write((folder / "inputs.json").read_bytes())
                    for i in range(len(case["feeds"])):
                        with (folder / f"in{i}.bin").open("rb") as source:
                            shutil.copyfileobj(source, stream)
                put(feed, case["feed"])
            elif case["study"] == "ultralytics":
                from tools.ultralytics.cases import prepare
                prepare(ultra, cache, name, batch)
                put(folder / "model.onnx", case["graph"])
                put(folder / "input.bin", case["feed"])
                if "app" in case:
                    graph = ultra / "models" / (name + ".onnx")
                    if not graph.is_file() or digest(graph) != case["app"]:
                        graph = ultra / "fixed/1" / graph.name
                    put(graph, case["app"])
            elif case["study"] == "five":
                from benchmark_performance import stage
                opts = argparse.Namespace(models=study / "models", assets=study / "assets",
                                          text=suite / "embeddinggemma-300m", yolo=suite / "yolo26n-seg.onnx")
                stage(name, opts, batches=[batch], cache=cache, link=True)
                put(folder / "model.onnx", case["graph"])
                feed = folder / "input.bin"
                if "external" in case:
                    put(folder / "model.onnx_data", case["external"])
                    feed.write_bytes((folder / "input-ids.bin").read_bytes() +
                                     (folder / "attention-mask.bin").read_bytes())
                put(feed, case["feed"])
    if needed:
        raise ValueError(f"Missing files: {sorted(needed)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--plan", type=Path, help="restrict to the cases in a steelix-bench --plan JSON")
    for group in ("study", "suite", "ultralytics"):
        p.add_argument("--" + group, type=Path, default=ROOT / ".steelix-local/data" / group)
    args = p.parse_args()
    rows = catalog()
    if args.plan:
        rows.append(fixture())
        selected = json.loads(args.plan.read_bytes())["cases"]
        for c in selected:
            if c not in rows and c not in [{k: v for k, v in row.items() if k not in ("app", "photo_feed")} for row in rows]:
                p.error("Plan does not match the catalog in this checkout")
        rows = selected
    populate(rows, args.destination, args.study, args.suite, args.ultralytics)
