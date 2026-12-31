"""Generate the portable catalog from the repository's recorded graph and feed hashes."""
import gzip
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
# Placeholder until the verified model mirror is available. The build can
# supply STEELIX_BENCH_PUBLIC_URL instead. Leave this empty for offline use.
PUBLIC_MIRROR = ""
SMOKE_INPUT = bytes.fromhex("0000803f00000040")


def catalog():
    docs = ROOT / "docs"
    cases = []
    for model in json.loads((docs / "performance-comparison.json").read_bytes())["models"]:
        for batch, spec in model["inputs"].items():
            entry = dict(study="five", model=model["model"], batch=int(batch), shape=spec["shape"],
                         graph=spec["model_sha256"], feed=spec["input_sha256"])
            if "external_sha256" in spec:
                entry["external"] = spec["external_sha256"]
            cases.append(entry)
    manifest = json.loads((ROOT / "tools/study.json").read_bytes())
    for name, result in json.loads((docs / "hub-results.json").read_bytes()).items():
        spec = manifest["models"][name]
        if spec["sha256"] != result["sha256"]:
            raise ValueError(f"{name} changed")
        for batch, feed in result["input_sha256"].items():
            cases.append(dict(study="hub", model=name, batch=int(batch), graph=spec["sha256"],
                              shape=[int(batch), *spec["shape"][1:]], native=spec["native"], feed=feed))
            if batch == "4" and "photo_checks" in result:
                cases[-1]["photo_feed"] = result["photo_checks"]["steelix"]["cpu"]["input_sha256"]
    for model in json.loads((docs / "hub-profiles.json").read_bytes())["models"]:
        name = model["model"]
        spec = manifest["models"][name]
        sample = manifest["samples"][spec["sample"]]
        source = model["inputs"]["1"]
        if (source["model_sha256"] != spec["sha256"] or source["shape"] != sample["shape"]
                or source["input_sha256"] != sample["input_sha256"]):
            raise ValueError(f"{name} point cloud or graph changed")
        cases.append(dict(study="clouds", model=name, batch=1, graph=spec["sha256"],
                          shape=sample["shape"], feed=sample["input_sha256"]))
    with gzip.open(docs / "other.json.gz") as stream:
        for model in json.load(stream)["models"]:
            name = model["model"]
            spec = manifest["other"]["models"][name]
            for batch, source in model["inputs"].items():
                if source["model_sha256"] != spec["sha256"]:
                    raise ValueError(f"{name} graph changed")
                cases.append(dict(study="other", model=name, batch=int(batch), graph=spec["sha256"],
                                  native=not spec.get("fixed"), feeds=source["feeds"], feed=source["input_sha256"]))
    with gzip.open(docs / "ultralytics.json.gz") as stream:
        study = json.load(stream)
    app = {(x["model"], x["batch"]): x["graph"] for x in study["app"]}
    entries = {}
    for trial in study["rows"]:
        row = trial["case"]
        key = row["model"], row["batch"]
        entry = dict(study="ultralytics", model=key[0], batch=key[1], task=row["task"],
                     graph=row["graph"], feed=row["input"], shape=row["shape"])
        if key in app:
            entry["app"] = app[key]
        if entries.setdefault(key, entry) != entry:
            raise ValueError(f"Conflicting graph or input for {key}")
    cases.extend(entries.values())
    keys = {(c["study"], c["model"], c["batch"]) for c in cases}
    if len(keys) != len(cases) or len(keys) != 535:
        raise ValueError("Incomplete or duplicate benchmark catalog")
    for case in cases:
        for key in ("graph", "feed", "app", "external", "photo_feed"):
            if key in case and not re.fullmatch("[0-9a-f]{64}", case[key]):
                raise ValueError(f"Invalid {key} digest for {case['model']}")
    return cases


def fixture():
    # A real Gemm graph with known answers, also used before any network access.
    data = (ROOT / "tests/fixtures/linear.onnx").read_bytes()
    return dict(study="smoke", model="linear", batch=1, shape=[1, 2],
                graph=hashlib.sha256(data).hexdigest(),
                feed=hashlib.sha256(SMOKE_INPUT).hexdigest())


if __name__ == "__main__":
    print(json.dumps([fixture(), *catalog()], indent=2))
