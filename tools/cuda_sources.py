"""Verify that each CUDA bar uses the model, inputs and timing protocol in its plot."""
from collections import defaultdict
from functools import cache
import gzip
import json
from pathlib import Path


def _read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        return json.load(stream)


def _gpu(name):
    return name.removesuffix(" (Vulkan HAL)").removesuffix(" (Vulkan)")


@cache
def _snapshot(suite):
    """Rebuild the unmodified plot rows once from the published CPU and Vulkan records."""
    docs = Path(__file__).resolve().parents[1] / "docs"
    if suite == "ultralytics":
        try:
            from tools.ultralytics import records, summary
        except ModuleNotFoundError:  # Running tools/ultralytics/report.py directly.
            import records
            import summary
        data = _read(docs / "ultralytics.json.gz")
        _, rows = summary.groups(data, records.audit(data))
    elif suite == "clouds":
        import point_cloud_report
        rows, _ = point_cloud_report.collect(_read(docs / "hub-profiles.json"))
    elif suite in ("five", "other"):
        import performance_report
        data = _read(docs / ("other.json.gz" if suite == "other" else "performance-comparison.json"))
        _, rows = performance_report.collect(data, other=suite == "other", pinned=True)
    else:
        return {}
    return {model["model"]: (model, groups) for model, groups in rows}


def published(results, suite):
    """Accept subsets only when both the source metadata and plotted values match."""
    if not results:
        return False
    saved = _snapshot(suite)
    for model, groups in results:
        original, rows = saved.get(model["model"], (None, ()))
        if model != original or not groups or any(group not in rows for group in groups):
            return False
    return True


def validate(docs: Path, cases):
    pending = set(cases)
    if len(pending) != 535:
        raise ValueError(f"Expected 535 CUDA cases, found {len(pending)}")

    def check(key, graph, feed, host, devices, runs, warmup, trials):
        if key not in pending or set(cases[key]) != {"cuda", "ort_cuda"}:
            raise ValueError(f"Missing or duplicate CUDA pair for {key}")
        pending.remove(key)
        expected = graph, feed, runs, warmup, trials
        # Hub, point clouds and Ultralytics omit ort_gpu in the host metadata.
        # Use the measured device names. Never derive a driver from a GPU name.
        devices.update(host[k] for k in ("ort_gpu", "steelix_gpu") if k in host)
        for backend, row in cases[key].items():
            observed = tuple(row[k] for k in ("graph_sha256", "input_sha256", "runs", "warmup", "trials"))
            if observed != expected:
                raise ValueError(f"{backend} graph, input or timing settings differ for {key}")
            hardware = row["host"]
            fields = ("cpu", "platform", "threads", "display_drivers")
            same_host = host.get("display_drivers") and all(hardware.get(k) == host[k] for k in fields)
            if not same_host or {_gpu(name) for name in devices} != {hardware["ort_gpu"]}:
                raise ValueError(f"{backend} host, GPU or driver differs for {key}")

    for suite, filename in (("five", "performance-comparison.json"), ("other", "other.json.gz"),
                            ("clouds", "hub-profiles.json")):
        for model in _read(docs / filename)["models"]:
            host, method = model["host"], model["methodology"]
            if method["threads"] != host["threads"]:
                raise ValueError(f"Inconsistent thread count for {model['model']}")
            for batch, spec in model["inputs"].items():
                key = suite, model["model"], int(batch)
                timing = [t for t in model["trials"] if t["batch"] == int(batch) and t["mode"] == "timing"]
                devices = {t["device"] for t in timing if t["backend"] == "wgpu"}
                if not devices or any(len(t["latency_ns"]) != method["runs"] for t in timing):
                    raise ValueError(f"Missing GPU timings or inconsistent sample counts for {key}")
                # model_sha256 hashes the ONNX file. graph_sha256 can refer to its graph alone.
                check(key, spec["model_sha256"], spec["input_sha256"], host, devices,
                      method["runs"], method["warmup"], method["repeats"])

    for model, result in _read(docs / "hub-results.json").items():
        for batch, feed in result["input_sha256"].items():
            workers = [result[f"{runtime}-{backend}-{batch}"] for runtime in ("ort", "steelix")
                       for backend in ("cpu", "wgpu")]
            # Hub records individual trial samples instead of a methodology block.
            settings = {(len(t["latency_ns"]), w["warmup"], len(w["trials"]))
                        for w in workers for t in w["trials"]}
            if len(settings) != 1 or any(not w["trials"] for w in workers):
                raise ValueError(f"Inconsistent Hub timing settings for {model}, batch {batch}")
            devices = {w["device"] for w in workers if w["device"] != "CPU"}
            check(("hub", model, int(batch)), result["sha256"], feed, result["host"], devices, *settings.pop())

    study = _read(docs / "ultralytics.json.gz")
    groups = defaultdict(list)
    for row in study["rows"]:
        spec = row["case"]
        groups["ultralytics", spec["model"], spec["batch"]].append(row)
    for key, rows in groups.items():
        first = rows[0]["case"]
        timing = defaultdict(list)
        devices, settings = set(), set()
        for row in rows:
            spec, result = row["case"], row["result"]
            if (spec["graph"] != first["graph"] or spec["input"] != first["input"]
                    or spec["threads"] != study["host"]["threads"]):
                raise ValueError(f"Inconsistent Ultralytics graph, inputs or threads for {key}")
            if spec["mode"] == "timing":
                settings.add((spec["runs"], spec["warmup"]))
                timing[spec["backend"]].append(spec["trial"])
                if spec["runs"] != len(result["latency_ns"]):
                    raise ValueError(f"Wrong timing sample count for {key}")
                if spec["backend"].endswith("-vulkan"):
                    devices.add(result["device"])
        count = len(timing["steelix-vulkan"])
        indices = list(range(1, count + 1))
        if not count or len(settings) != 1 or any(sorted(ids) != indices for ids in timing.values()):
            raise ValueError(f"Inconsistent Ultralytics timing settings for {key}")
        check(key, first["graph"], first["input"], study["host"], devices, *settings.pop(), count)
    if pending:
        raise ValueError(f"CUDA cases without matching plot inputs: {sorted(pending)}")
