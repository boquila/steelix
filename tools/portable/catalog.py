"""Generate the portable catalog from the repository's recorded graph and feed hashes."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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
    if len(cases) != 489:
        raise ValueError("Incomplete benchmark catalog")
    return cases


def fixture():
    # A real Gemm graph with known answers, also used before any network access.
    data = (ROOT / "tests/fixtures/linear.onnx").read_bytes()
    return dict(study="smoke", model="linear", batch=1, shape=[1, 2],
                graph=hashlib.sha256(data).hexdigest(),
                feed=hashlib.sha256(bytes.fromhex("0000803f00000040")).hexdigest())


if __name__ == "__main__":
    print(json.dumps([fixture(), *catalog()], indent=2))
