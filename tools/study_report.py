"""Publish the BoquilaHub study from paired measurements or saved JSON."""

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

import batch_scaling
import point_cloud_report as profiles
import webgpu_trace
from latency_plot import bar_keys
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from performance_report import backend_name
from benchmark_io import valid_timing
from study import (
    BACKENDS,
    BATCHES,
    BROADCAST_ERROR,
    CACHE,
    MANIFEST,
    MODELS,
    PHOTO_MODELS,
    PHOTOS,
    PROTOCOL,
    REPEATS,
    RUNTIMES,
    THREADS,
    hardware_name,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DATA = DOCS / "hub-results.json"


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _valid_execution(row, runtime, backend, batch, native):
    execution = row.get("execution_batch")
    fallback = row.get("cpu_fallback_allowed", False)
    if (
        type(execution) is not int
        or execution not in (1, batch)
        or type(fallback) is not bool
        or (fallback and (runtime, backend) != ("ort", "wgpu"))
    ):
        return False
    if runtime != "ort" or batch == 1:
        return "native_error" not in row
    if not native:
        return execution == 1 and "native_error" not in row
    if execution == batch:
        return "native_error" not in row
    # Only the benchmark's documented broadcast failure triggers a serial retry.
    reason = row.get("native_error")
    return isinstance(reason, str) and BROADCAST_ERROR.fullmatch(reason) is not None


def _matching_photo(item, runtime, backend):
    photo = item.get("photo_checks", {}).get(runtime, {}).get(backend, {})
    run = item.get(f"{runtime}-{backend}-{len(PHOTOS)}", {})
    if "error" in photo:
        return ((runtime, backend) == ("ort", "wgpu")
                and photo["error"] == run.get("error") == webgpu_trace.UNSUPPORTED)
    digest = photo.get("input_sha256")
    return (
        _sha256(digest)
        and digest not in item.get("input_sha256", {}).values()
        and _valid_execution(photo, runtime, backend, len(PHOTOS), item["native"])
        and photo["execution_batch"] == run.get("execution_batch")
        and webgpu_trace.unavailable(photo) == webgpu_trace.unavailable(run)
    )


def validate_coverage(records, urls):
    expected = {Path(u).stem for u in urls}
    if set(records) != expected or not expected:
        raise ValueError(
            f"Study coverage mismatch: missing {expected - set(records)}, extra {set(records) - expected}"
        )

    first = next(iter(records.values()))
    binaries = first.get("binaries")
    if (
        not isinstance(binaries, dict)
        or set(binaries) != set(RUNTIMES)
        or not all(_sha256(value) for value in binaries.values())
    ):
        raise ValueError("Missing or invalid benchmark executables")
    host = first["host"]
    if (
        host["threads"] != THREADS
        or not host["reference"]
        or not host["cpu"]
        or not first["ort_build"]
    ):
        raise ValueError("Missing benchmark host or runtime details")
    devices = {}
    for name in expected:
        item = records[name]
        if item.get("binaries") != binaries:
            raise ValueError(f"Different benchmark executables for {name}")
        if name in MODELS and (
            item.get("sha256") != MODELS[name]["sha256"]
            or item.get("shape") != MODELS[name]["shape"]
            or item.get("native") is not MODELS[name]["native"]
        ):
            raise ValueError(f"{name} differs from study.json")
        if (
            item.get("protocol") != PROTOCOL
            or item.get("host") != host
            or item.get("ort_build") != first["ort_build"]
        ):
            raise ValueError(
                "Study measurements use different hosts, builds or protocols"
            )
        hashes = item.get("input_sha256", {})
        if (
            not isinstance(hashes, dict)
            or set(hashes) != {str(b) for b in BATCHES}
            or not all(_sha256(digest) for digest in hashes.values())
            or len(set(hashes.values())) != len(BATCHES)
        ):
            raise ValueError(f"Missing or invalid input hashes for {name}")
        if name in PHOTO_MODELS:
            checks = item.get("photo_checks", {})
            digests = set()
            for rt in RUNTIMES:
                for dev in BACKENDS:
                    if not _matching_photo(item, rt, dev):
                        raise ValueError(
                            f"Photo inputs differ or execution changed for {name} {rt} {dev}"
                        )
                    if "error" not in checks[rt][dev]:
                        digests.add(checks[rt][dev]["input_sha256"])
            if len(digests) != 1:
                raise ValueError(f"Photo inputs differ for {name}")
        for batch in BATCHES:
            for backend in BACKENDS:
                for runtime in RUNTIMES:
                    label = f"{runtime}-{backend}-{batch}"
                    row = item.get(label)
                    if not row:
                        raise ValueError(f"Missing {name} {label}")
                    if "error" in row:
                        if runtime == "steelix":
                            raise ValueError(f"{name} failed on {backend}")
                        continue
                    device = row["device"]
                    if backend == "wgpu":
                        device = adapter_id(runtime, device)
                    if (
                        not device
                        or devices.setdefault((runtime, backend), device) != device
                    ):
                        raise ValueError(f"Device changed for {name} {label}")
                    trials = row["trials"]
                    if (
                        row.get("warmup") != 2
                        or len(trials) != REPEATS
                        or not _valid_execution(
                            row, runtime, backend, batch, item["native"]
                        )
                        or not all(valid_timing(t, runs=5) for t in trials)
                    ):
                        raise ValueError(
                            f"Incomplete or inconsistent trials for {name} {label}"
                        )

    adapter = devices.get(("steelix", "wgpu"), "")
    baseline = devices.get(("ort", "wgpu"))
    if baseline and adapter != baseline and hardware_name(adapter) != baseline:
        raise ValueError("Steelix and ONNX Runtime used different adapters")


def collect():
    records = {}
    binaries = {}
    for batch in BATCHES:
        for backend in BACKENDS:
            for runtime in RUNTIMES:
                label = f"{runtime}-{backend}-{batch}"
                for path in sorted((CACHE / label).glob("*.json")):
                    if path.stem in ("outputs", "input-shape"):
                        continue
                    data = json.loads(path.read_bytes())
                    name = data["model"]
                    if (
                        data.get("protocol") != PROTOCOL
                        or data["sha256"] != MODELS[name]["sha256"]
                    ):
                        raise ValueError(
                            f"{name} requires a new standalone ONNX measurement"
                        )
                    if (
                        data["runtime"] != runtime
                        or data["backend"] != backend
                        or data["warmup"] != 2
                        or data["runs"] != 5
                        or data.get("repeats") != REPEATS
                    ):
                        raise ValueError(f"{name} must use the standard study workload")
                    if "error" not in data and not data.get("outputs"):
                        raise ValueError(
                            f"{name} has no reference comparison on {backend}"
                        )
                    item = records.setdefault(
                        name,
                        {
                            k: data[k]
                            for k in (
                                "sha256",
                                "shape",
                                "ops",
                                "native",
                                "host",
                                "protocol",
                            )
                        },
                    )
                    if not (
                        data["sha256"] == item["sha256"]
                        and data["host"] == item["host"]
                        and data["native"] is item["native"]
                        and path.stem == name
                        and data["shape"] == [batch, *item["shape"][1:]]
                    ):
                        raise ValueError(
                            f"{name} has inconsistent model versions or input shapes"
                        )
                    if (
                        runtime == "ort"
                        and "error" not in data
                        and item.setdefault("ort_build", data["ort_build"])
                        != data["ort_build"]
                    ):
                        raise ValueError(f"ONNX Runtime build changed on {name}")
                    binary = data["binary_sha256"]
                    if binaries.setdefault(runtime, binary) != binary:
                        raise ValueError(f"{runtime} executable changed between trials")
                    item.setdefault("binaries", {})[runtime] = binary
                    hashes = item.setdefault("input_sha256", {})
                    if (
                        hashes.setdefault(str(batch), data["input_sha256"])
                        != data["input_sha256"]
                    ):
                        raise ValueError(f"{name} has inconsistent inputs")
                    item[label] = {
                        k: data[k]
                        for k in (
                            "device",
                            "cpu_fallback_allowed",
                            "warmup",
                            "trials",
                            "execution_batch",
                            "native_error",
                            "outputs",
                        )
                        if k in data
                    }
                    if "error" in data:
                        if runtime == "steelix":
                            raise ValueError(f"{name} failed on {backend}")
                        item[label]["error"] = data["error"]
    for model in sorted(PHOTO_MODELS):
        item = records[model]
        photos = item["photo_checks"] = {}
        for runtime in RUNTIMES:
            photos[runtime] = {}
            for backend in BACKENDS:
                path = CACHE / f"{runtime}-{backend}-4-photos" / f"{model}.json"
                photo = json.loads(path.read_bytes())
                if (
                    photo.get("protocol") != PROTOCOL
                    or photo["sha256"] != item["sha256"]
                    or photo.get("native") is not item["native"]
                    or photo["host"] != item["host"]
                    or photo.get("device") != item[f"{runtime}-{backend}-4"].get("device")
                    or photo["model"] != model
                    or photo["shape"] != [4, *item["shape"][1:]]
                    or photo["backend"] != backend
                    or photo["runtime"] != runtime
                    or photo["binary_sha256"] != binaries[runtime]
                    or runtime == "ort" and "error" not in photo
                    and photo.get("ort_build") != item["ort_build"]
                ):
                    raise ValueError(
                        f"Inconsistent photo check for {model} {runtime} {backend}"
                    )
                photos[runtime][backend] = {
                    k: photo[k]
                    for k in (
                        "input_sha256",
                        "error",
                        "outputs",
                        "execution_batch",
                        "cpu_fallback_allowed",
                        "native_error",
                    )
                    if k in photo
                }
    validate_coverage(records, [f"{name}.onnx" for name in MODELS])
    return records


def profile_rows(results, records):
    """Use only the matched CPU and Vulkan trials in the common latency chart."""
    first = next(iter(records.values()))
    adapter = hardware_name(first["steelix-wgpu-1"]["device"])
    rows = {}
    for model, groups in results:
        name, host = model["model"], model["host"]
        if name in records or name in rows:
            raise ValueError(f"Duplicate study model {name}")
        if (
            any(host.get(k) != v for k, v in first["host"].items())
            or model["ort_build"] != first["ort_build"]
            or host.get("ort_gpu", adapter) != adapter
            or "steelix_gpu" in host and hardware_name(host["steelix_gpu"].removesuffix(" + CPU")) != adapter
        ):
            raise ValueError(f"Different benchmark host or ONNX Runtime for {name}")
        pairs = {device: pair for device, _, pair in groups}
        row = rows[name] = {"host": host, "profile": True}
        for check in model["checks"]:
            rt, dev = check["runtime"], check["backend"]
            trials = sorted(
                (
                    t for t in model["trials"]
                    if t["mode"] == "timing" and (t["runtime"], t["backend"]) == (rt, dev)
                ),
                key=lambda t: t["trial"],
            )
            metrics = pairs["CPU" if dev == "cpu" else "GPU"][rt]
            run = row[f"{rt}-{dev}-1"] = dict(
                check, trials=trials, repeats=model["methodology"]["repeats"], status=metrics["status"]
            )
            if "samples_per_second" not in metrics:
                run["error"] = "missing timing"
    return rows


def latency(row):
    if not row or webgpu_trace.missing(row):
        return None
    return statistics.median(trial_times(row)) / 1e6


def trial_times(row):
    return [statistics.median(t["latency_ns"]) for t in row["trials"]]


def clear_lead(a, b):
    """Report a practical margin only when every matched trial agrees."""
    if not a or not b or webgpu_trace.missing(a) or webgpu_trace.missing(b):
        return False
    x, y = trial_times(a), trial_times(b)
    return (
        len(x) == len(y) == a.get("repeats", REPEATS) == b.get("repeats", REPEATS)
        and 11 * statistics.median(x) <= 10 * statistics.median(y)
        and all(left < right for left, right in zip(x, y, strict=True))
    )


def matches(item, runtime="steelix", *, backends=BACKENDS):
    if item.get("profile"):
        return all(item[f"{runtime}-{dev}-1"]["status"] == "matched" for dev in backends)
    signature = None
    for backend in backends:
        for b in BATCHES:
            run = item.get(f"{runtime}-{backend}-{b}", {})
            outputs = run.get("outputs")
            if (
                "error" in run
                or not outputs
                or any(
                    o.get("outside") != 0
                    or o.get("threshold_crossings", 0) != 0
                    or not o.get("name")
                    or o.get("shape", [])[:1] != [b]
                    for o in outputs
                )
            ):
                return False
            current = [(o["name"], o["shape"][1:]) for o in outputs]
            if signature is not None and current != signature:
                return False
            signature = current
    return True


def low_score_only(name, item, runtime="steelix", *, backends=BACKENDS):
    """Require independent photo and graph-optimization checks for flagged detectors."""
    if name not in PHOTO_MODELS:
        return False

    def close(stats, photos):
        return (
            0 <= stats.get("max_score_error", 1) <= 1e-4
            and 0 <= stats.get("highest_affected_score", 1) < 0.001
            and stats.get("rows_outside_above_0.001") == 0
            and stats.get("threshold_crossings") == 0
            and stats.get("rows_above_0.001", -1) >= int(photos)
        )

    hashes = set()
    for device in backends:
        if not _matching_photo(item, runtime, device):
            return False
        photo = item["photo_checks"][runtime][device]
        if "error" in photo:
            return False
        hashes.add(photo["input_sha256"])
        # A synthetic four-sample run and the four-photo control are distinct.
        cases = [(b, item.get(f"{runtime}-{device}-{b}", {}), False) for b in BATCHES]
        cases.append((len(PHOTOS), photo, True))
        for b, run, is_photo in cases:
            outputs = run.get("outputs", [])
            if "error" in run or len(outputs) != 1:
                return False
            out = outputs[0]
            if (
                out.get("name") != "output0"
                or out.get("shape") != [b, 300, 6]
                or not close(out, is_photo)
                or out.get("outside", -1) < 0
                or not (
                    0
                    <= out.get("outside_rows", -1)
                    <= out["outside"]
                    <= 6 * out["outside_rows"]
                )
            ):
                return False
            if is_photo and device == "cpu":
                control = out.get("ort_cpu_control", {})
                if (
                    control.get("graph_optimizations") != "disabled"
                    or control.get("version") != item["host"]["reference"]
                    or control.get("outside_rows", 0) <= 0
                    or not close(control, True)
                ):
                    return False
    return len(hashes) == 1


def tested(row, runtime):
    batches = (1,) if row.get("profile") else BATCHES
    return tuple(
        dev for dev in BACKENDS
        if all(not webgpu_trace.missing(row.get(f"{runtime}-{dev}-{b}", {})) for b in batches)
    )


def output_status(name, row, runtime="steelix"):
    devices = tested(row, runtime)
    if not devices:
        return "missing"
    if name in PHOTO_MODELS:
        if not low_score_only(name, row, runtime, backends=devices):
            return "failed"
        photos = row["photo_checks"][runtime]
        if not matches(row, runtime, backends=devices) or any(
            photos[d]["outputs"][0]["outside"] for d in devices
        ):
            return "low scores only"
    return "matched" if matches(row, runtime, backends=devices) else "failed"


def win_count(records, backend, batch):
    wins = compared = 0
    for name, row in records.items():
        a, b = (row.get(f"{rt}-{backend}-{batch}") for rt in RUNTIMES)
        if latency(a) is None or latency(b) is None:
            continue
        compared += 1
        if clear_lead(a, b) and output_status(name, row) != "failed" and (
            low_score_only(name, row, "ort", backends=tested(row, "ort"))
            if name in PHOTO_MODELS
            else matches(row, "ort", backends=(backend,))
        ):
            wins += 1
    return wins, compared


def adapter_id(runtime, device):
    # Vulkan HAL replay and portable WGPU can share a physical Vulkan adapter.
    if runtime == "steelix" and device.endswith(" (Vulkan HAL)"):
        return device.removesuffix(" (Vulkan HAL)") + " (Vulkan)"
    return device


def wgpu_api(row, batch):
    device = row[f"steelix-wgpu-{batch}"].get("device")
    return backend_name("steelix", "wgpu", device.removesuffix(" + CPU")) if device else None


def hub_api(records, batches=BATCHES):
    paths = {wgpu_api(row, b) for row in records.values() for b in batches} - {None}
    if paths == {"WGPU (Vulkan HAL)", "WGPU (Vulkan)"}:
        return "WGPU (Vulkan)"
    (api,) = paths
    return api


def model_label(name):
    return MODELS.get(name, {}).get("label", name)


def chart(records, batch, path):
    api = hub_api(records, (batch,))
    mixed = any(wgpu_api(row, batch) not in (api, None) for row in records.values())
    (graphics,) = {r.get("host", {}).get("ort_webgpu") for r in records.values()}
    ink = "#182734"
    muted = "#506478"
    fig, ax = plt.subplots(figsize=(13, 2.1 + 0.53 * len(records)), dpi=140)
    ax.set_xlim(0, 100)
    ax.set_ylim(len(records) + 0.9, -4.5)
    ax.axis("off")

    def label(x, y, t, size=9, color=ink, weight="normal", align="center"):
        ax.text(
            x, y, t, fontsize=size, ha=align, va="center", color=color, weight=weight
        )

    label(
        0,
        -3.95,
        f"ONNX case study   ·   Batch {batch}   ·   Milliseconds per batch   ↓",
        17,
        weight="bold",
        align="left",
    )
    label(0, -2.9, "Shorter is faster", 10, muted, weight="bold", align="left")
    label(0, -2.3, "Each pair has its own scale", 9, muted, align="left")
    label(0, -1.0, "Model", 10, weight="bold", align="left")
    if batch > 1:
        joint = sum(
            all(
                row[f"steelix-{dev}-{batch}"]["execution_batch"] == batch
                for dev in BACKENDS
            )
            for row in records.values()
        )
        label(
            0,
            -1.72,
            f"Steelix joint batches   ·   {joint}/{len(records)}",
            9,
            weight="bold",
            align="left",
        )
    baseline = f"WebGPU ({graphics})" if graphics else "WebGPU"
    keys = bar_keys(api, baseline, windows=False)
    panels = (("cpu", 27, keys["CPU"]), ("wgpu", 63, keys["GPU"]))
    missing = portable = False
    for backend, x, entries in panels:
        for y, (name, color) in zip((-2.9, -2.3), entries.values(), strict=True):
            ax.add_patch(Rectangle((x, y - 0.19), 1.8, 0.38, color=color, lw=0))
            label(x + 2.4, y, name, 9.5, align="left")
        wins, compared = win_count(records, backend, batch)
        missing |= compared != len(records)
        label(x, -1.0, f"Clear leads {wins}/{compared}", 10, weight="bold", align="left")
        label(x + 32, -1.0, "Speedup", 8.5, muted, weight="bold")
    for i, (name, record) in enumerate(
        sorted(records.items(), key=lambda x: x[0].lower())
    ):
        y = i + 0.2
        if i % 2 == 0:
            ax.add_patch(Rectangle((0, y - 0.48), 100, 0.96, color="#f1f5f8", lw=0))
        title = model_label(name)
        if not matches(record, backends=tested(record, "steelix")):
            title += " *"
        if not matches(record, "ort", backends=tested(record, "ort")):
            title += " °"
        label(0.4, y, title, 9, align="left")
        for backend, x, entries in panels:
            s, o = (
                latency(record.get(f"{runtime}-{backend}-{batch}"))
                for runtime in RUNTIMES
            )
            for runtime, value, dy in zip(RUNTIMES, (s, o), (-0.19, 0.19), strict=True):
                color = entries[runtime][1]
                key = f"{runtime}-{backend}-{batch}"
                suffix = ""
                if (
                    mixed
                    and value is not None
                    and runtime == "steelix"
                    and backend == "wgpu"
                    and wgpu_api(record, batch) == api
                ):
                    portable = True
                    suffix += " §"
                if record[key].get("execution_batch", batch) != batch:
                    suffix += " †"
                if value is None:
                    label(x, y + dy, "—", 8, muted, align="left")
                    continue
                width = 19 * value / max(s or value, o or value)
                ax.add_patch(Rectangle((x, y + dy - 0.14), width, 0.28, fc=color, lw=0))
                label(
                    x + width + 0.6, y + dy, f"{value:,.2f}{suffix}", 8.3, align="left"
                )
            factor = "—" if s is None or o is None else f"{o / s:.2f}×"
            if (
                s and o
                and s < o
                and not clear_lead(
                    record[f"steelix-{backend}-{batch}"],
                    record[f"ort-{backend}-{batch}"],
                )
            ):
                factor += " ~"
            label(x + 32, y, factor, weight="bold")
    caption = "Raw mismatch   * Steelix   ° ORT.    ~ Small or variable lead."
    if missing:
        caption += "    — No measurement."
    if portable:
        caption += "    § Vulkan without command replay."
    if any(row[f"ort-wgpu-{batch}"].get("cpu_fallback_allowed") for row in records.values()):
        caption += "    WebGPU may use CPU operations."
    if batch > 1:
        caption += f"    † {batch} calls using one loaded session."
    label(0, len(records) + 0.45, caption, 8.5, muted, align="left")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def paired_snapshot(records, directory):
    """Identify the pinned trials or match both executables to the current suite."""
    if not records:
        return None
    first = next(iter(records.values()))
    binaries = first["binaries"]
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    pin = MANIFEST["batch_snapshot"]
    if digest == pin["hub_sha256"]:
        return dict(pin, binaries=binaries)
    file = directory / "performance-comparison.json"
    if not file.is_file():
        return None
    models = json.loads(file.read_bytes())["models"]
    if [m["model"] for m in models] != list(MANIFEST["suite"]):
        return None
    revision = models[0].get("revision")
    if not revision or not re.fullmatch(r"[a-f0-9]{40}", revision):
        return None
    if any(row["binaries"] != binaries for row in records.values()):
        return None
    for model in models:
        if (model.get("revision") != revision or model["ort_build"] != first["ort_build"]
                or any(model["host"].get(k) != v for k, v in first["host"].items())
                or any(model["binaries"][rt + "-timing"] != binaries[rt] for rt in RUNTIMES)):
            return None
    return dict(revision=revision, binaries=binaries, hub_sha256=digest)


def render(records, directory, profiles_file=None):
    raw = json.loads((profiles_file or profiles.DATA).read_bytes())
    results, rows = profiles.collect(raw)
    singles = records | profile_rows(results, records)
    profile_details = profiles.render(results, rows, directory)
    batches = {b: singles if b == 1 else records for b in BATCHES}
    assets = directory / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for batch, rows in batches.items():
        chart(rows, batch, assets / f"hub-batch-{batch}.png")
    batch_scaling.hub_chart(
        records,
        BATCHES[1:],
        hub_api({k: r for k, r in records.items() if r["native"]}),
        assets / "hub-batching.png",
        label=model_label,
    )
    first = next(iter(records.values()))
    host = first["host"]
    vulkan = host.get("ort_webgpu") == "Vulkan"
    version = first["ort_build"].split("git-branch=")[-1].split(",")[0]
    adapter = hardware_name(first["steelix-wgpu-1"]["device"])
    graphics = "Vulkan" if vulkan else "GPU"
    wins = compared = 0
    gaps = ""
    for device, label in (("cpu", "CPU"), ("wgpu", graphics)):
        missing = 0
        for batch, rows in batches.items():
            won, measured = win_count(rows, device, batch)
            wins += won
            compared += measured
            missing += len(rows) - measured
        if missing:
            gaps += f" {missing} {label} pairs unavailable."
    total = len(MANIFEST["models"])
    different = [name for name, row in records.items() if not matches(row)]

    def titles(names):
        return ", ".join(map(model_label, names))

    photo_failures = sorted(
        n
        for n in PHOTO_MODELS.intersection(records)
        if any(output_status(n, records[n], rt) == "failed" for rt in RUNTIMES)
    )
    ort_different = sorted(
        n for n, r in records.items() if not matches(r, "ort", backends=tested(r, "ort"))
    )
    caveats = []
    if different and set(ort_different) == set(different):
        caveats.append(f"Both runtimes exceeded tolerance on {titles(different)}.")
    else:
        if different:
            caveats.append(f"Steelix differed on {titles(different)}.")
        if ort_different:
            caveats.append(f"ONNX Runtime differed on {titles(ort_different)}.")
    if photo_failures:
        caveats.append(f"Failed detector checks on {titles(photo_failures)}.")
    elif set(different) == PHOTO_MODELS:
        caveats.append(
            "All measured paths matched detections scoring ≥0.001 on four photos. "
            "ONNX Runtime CPU optimizations also shifted lower scores."
        )
    rejected = sorted(
        {
            n
            for n, item in records.items()
            for device in BACKENDS
            for batch in BATCHES[1:]
            if item.get(f"ort-{device}-{batch}", {}).get("native_error")
            and not webgpu_trace.missing(item[f"ort-{device}-{batch}"])
        }
    )
    joint = all(
        r[f"steelix-{dev}-{b}"]["execution_batch"] == b
        for r in records.values()
        for dev in BACKENDS
        for b in BATCHES[1:]
    )
    batching = "Steelix ran whole batches." if joint else "† marks one call per input."
    fixed = sum(not r["native"] for r in records.values())
    if fixed:
        batching += f" ONNX Runtime ran {fixed} fixed-size exports sequentially."
    if rejected:
        batching += f" It retried {titles(rejected)} sequentially after a batch error."
    details = "\n\n".join(
        f"""<details>
<summary>Batch {b}</summary>

![Time and speedup at batch {b}](assets/hub-batch-{b}.png)

</details>"""
        for b in BATCHES[1:]
    )
    gains = [
        pair
        for b in BATCHES[1:]
        for case in batch_scaling.hub_scaling(records, b)
        for pair in (case.cpu, case.wgpu)
        if None not in pair
    ]
    if gains:
        leads = sum(a > b for a, b in gains)
        batching += f" Steelix gained more from batching in {leads}/{len(gains)} comparisons."
    snapshot = paired_snapshot(records, directory)
    source = ""
    if snapshot:
        rev = snapshot["revision"]
        source = f" · [Steelix `{rev[:7]}`](https://github.com/boquila/steelix/commit/{rev})"
    exceptions = "\n".join(filter(None, [" ".join(caveats), profiles.notes(results)]))
    summary = f"""# BoquilaHub · {total} ONNX models

**Steelix won {wins}/{compared} median latency comparisons** on CPU and {graphics} (Steelix WGPU vs ONNX Runtime WebGPU).{gaps} Timings include any CPU operations used by WebGPU. Wins require ≥1.10× speedup, a lead every trial and passing output checks.

{exceptions}

![Time and speedup per input](assets/hub-batch-1.png)

{profile_details}

## Batching

{batching} Gains compare each runtime’s throughput with batch 1. One scan counts as one input.

![Throughput gains on variable batches](assets/hub-batching.png)

{details}

<details>
<summary>Method and reproduction</summary>

| Setting | Value |
| --- | --- |
| Hardware | {host["cpu"]} · {host["threads"]} inference threads · {adapter} · {host["platform"]} |
| [Batch timings](hub-results.json) | ONNX Runtime {version}{source} · {REPEATS} trials × 5 calls after 2 warm-ups. Preloaded inputs to readable outputs. |
| Speedup | ONNX Runtime ÷ Steelix time, median of trial medians |
| Checks | Steelix on both backends, ONNX Runtime on the tested backend. Exact names, shapes, integers and masks. Float tolerance `0.0001 × (1 + abs(reference))`. |
| Reference | ONNX Runtime CPU per input (Python {host["reference"]} for batches). The species sample also appeared in training. |
| — | No measurement. |

[Inputs](../tools/study.json) · [Reproduce](../tools/ultralytics/README.md#boquilahub) · Redraw with `python tools/study_report.py --render`.

</details>
"""
    (directory / "hub.md").write_text(summary, encoding="utf-8")
    if profiles_file:
        (directory / profiles.DATA.name).write_text(
            json.dumps(raw, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--profiles", type=Path, help="Publish a complete measurement file")
    args = parser.parse_args()
    if args.render:
        records = json.loads(DATA.read_bytes())
        validate_coverage(records, [f"{name}.onnx" for name in MODELS])
    else:
        records = collect()
        DATA.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    render(records, DOCS, args.profiles)
