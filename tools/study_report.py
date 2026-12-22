"""Publish measured ONNX coverage and latency. Rendering needs only the JSON file."""

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

import batch_scaling
from latency_plot import bar_keys
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from performance_report import backend_name, cpu_setup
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
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DATA = DOCS / "hub-results.json"


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _valid_execution(row, runtime, backend, batch, native):
    execution = row.get("execution_batch")
    fallback = row.get("cpu_fallback_allowed")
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
    digest = photo.get("input_sha256")
    return (
        _sha256(digest)
        and digest not in item.get("input_sha256", {}).values()
        and _valid_execution(photo, runtime, backend, len(PHOTOS), item["native"])
        and photo["execution_batch"] == run.get("execution_batch")
        and photo["cpu_fallback_allowed"] is run.get("cpu_fallback_allowed")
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
                        or any(
                            len(t["latency_ns"]) != 5
                            or any(
                                type(v) is not int or v <= 0 for v in t["latency_ns"]
                            )
                            or type(t["elapsed_ns"]) is not int
                            or t["elapsed_ns"] < sum(t["latency_ns"])
                            or not 0 < t["load_ns"] <= t["load_first_ns"]
                            for t in trials
                        )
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
                        item[label]["error"] = (
                            "CPU fallback required"
                            if "fallback to CPU" in data["error"]
                            else "runtime error"
                        )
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
                    or photo["device"] != item[f"{runtime}-{backend}-1"]["device"]
                    or photo["model"] != model
                    or photo["shape"] != [4, *item["shape"][1:]]
                    or photo["backend"] != backend
                    or photo["runtime"] != runtime
                    or photo["binary_sha256"] != binaries[runtime]
                    or runtime == "ort"
                    and photo.get("ort_build") != item["ort_build"]
                    or "error" in photo
                ):
                    raise ValueError(
                        f"Inconsistent photo check for {model} {runtime} {backend}"
                    )
                photos[runtime][backend] = {
                    k: photo[k]
                    for k in (
                        "input_sha256",
                        "outputs",
                        "execution_batch",
                        "cpu_fallback_allowed",
                        "native_error",
                    )
                    if k != "native_error" or k in photo
                }
    validate_coverage(records, [f"{name}.onnx" for name in MODELS])
    return records


def latency(row):
    if not row or "error" in row:
        return None
    return statistics.median(trial_times(row)) / 1e6


def trial_times(row):
    return [statistics.median(t["latency_ns"]) for t in row["trials"]]


def clear_lead(a, b):
    """Report a practical margin only when every matched trial agrees."""
    if not a or not b or "error" in a or "error" in b:
        return False
    x, y = trial_times(a), trial_times(b)
    return (
        len(x) == len(y) == REPEATS
        and 11 * statistics.median(x) <= 10 * statistics.median(y)
        and all(left < right for left, right in zip(x, y, strict=True))
    )


def matches(item, runtime="steelix", *, backends=BACKENDS):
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


def low_score_only(name, item, runtime="steelix"):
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
    for device in BACKENDS:
        if not _matching_photo(item, runtime, device):
            return False
        photo = item["photo_checks"][runtime][device]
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


def output_status(name, row, runtime="steelix"):
    if name in PHOTO_MODELS:
        if not low_score_only(name, row, runtime):
            return "failed"
        photos = row["photo_checks"][runtime]
        if not matches(row, runtime) or any(
            photos[d]["outputs"][0]["outside"] for d in BACKENDS
        ):
            return "low scores only"
    return "matched" if matches(row, runtime) else "failed"


def win_count(records, backend, batch):
    wins = compared = 0
    for name, row in records.items():
        a, b = (row.get(f"{rt}-{backend}-{batch}") for rt in RUNTIMES)
        if latency(a) is None or latency(b) is None:
            continue
        compared += 1
        if clear_lead(a, b) and all(
            output_status(name, row, rt) != "failed" for rt in RUNTIMES
        ):
            wins += 1
    return wins, compared


def hardware_name(device):
    # Only the final parenthesis is the API. Adapter names may include parentheses.
    name, sep, api = device.rpartition(" (")
    return name if sep and api.endswith(")") else device


def adapter_id(runtime, device):
    # Vulkan HAL replay and portable WGPU can share a physical Vulkan adapter.
    if runtime == "steelix" and device.endswith(" (Vulkan HAL)"):
        return device.removesuffix(" (Vulkan HAL)") + " (Vulkan)"
    return device


def wgpu_api(row, batch):
    return backend_name("steelix", "wgpu", row[f"steelix-wgpu-{batch}"]["device"])


def hub_api(records, batches=BATCHES):
    paths = {wgpu_api(row, b) for row in records.values() for b in batches}
    if paths == {"WGPU (Vulkan HAL)", "WGPU (Vulkan)"}:
        return "WGPU (Vulkan)"
    (api,) = paths
    return api


def model_label(name):
    return MODELS.get(name, {}).get("label", name)


def chart(records, batch, path):
    api = hub_api(records, (batch,))
    mixed = any(wgpu_api(row, batch) != api for row in records.values())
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
    missing = False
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
        if not matches(record):
            title += " *"
        if not matches(record, "ort"):
            title += " °"
        label(0.4, y, title, 9, align="left")
        for backend, x, entries in panels:
            s, o = (
                latency(record.get(f"{runtime}-{backend}-{batch}"))
                for runtime in RUNTIMES
            )
            hybrid = record.get(f"ort-{backend}-{batch}", {}).get(
                "cpu_fallback_allowed", False
            )
            for runtime, value, dy in zip(RUNTIMES, (s, o), (-0.19, 0.19), strict=True):
                color = entries[runtime][1]
                key = f"{runtime}-{backend}-{batch}"
                suffix = " ‡" if runtime == "ort" and hybrid else ""
                if (
                    mixed
                    and runtime == "steelix"
                    and backend == "wgpu"
                    and wgpu_api(record, batch) == api
                ):
                    suffix += " §"
                if record[key].get("execution_batch", batch) != batch:
                    suffix += " †"
                if o is None:
                    label(
                        x,
                        y + dy,
                        "—" if value is None else f"{value:,.2f} ms{suffix}",
                        8,
                        muted,
                        align="left",
                    )
                    continue
                width = 19 * value / max(s, o)
                ax.add_patch(Rectangle((x, y + dy - 0.14), width, 0.28, fc=color, lw=0))
                label(
                    x + width + 0.6, y + dy, f"{value:,.2f}{suffix}", 8.3, align="left"
                )
            factor = "—" if o is None else f"{o / s:.2f}×"
            if (
                o
                and s < o
                and not clear_lead(
                    record[f"steelix-{backend}-{batch}"],
                    record[f"ort-{backend}-{batch}"],
                )
            ):
                factor += " ~"
            label(x + 32, y, factor, weight="bold")
    caption = "Raw mismatch   * Steelix   ° ORT.    ‡ CPU fallback allowed.    ~ Small or variable lead."
    if missing:
        caption += "    — Unavailable."
    if mixed:
        caption += "    § Portable Vulkan, others use Vulkan HAL."
    if batch > 1:
        caption += f"    † {batch} calls using one loaded session."
    label(0, len(records) + 0.45, caption, 8.5, muted, align="left")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def paired_snapshot(records, directory):
    """Credit a Hub revision only if every timing executable matches the README run."""
    file = directory / "performance-comparison.json"
    if not file.is_file() or not records:
        return None
    models = json.loads(file.read_bytes())["models"]
    if [m["model"] for m in models] != list(MANIFEST["suite"]):
        return None
    first = next(iter(records.values()))
    revision = models[0].get("revision")
    binaries = first["binaries"]
    if not revision or not re.fullmatch(r"[a-f0-9]{40}", revision):
        return None
    if any(row["binaries"] != binaries for row in records.values()):
        return None
    for model in models:
        if (model.get("revision") != revision or model["ort_build"] != first["ort_build"]
                or any(model["host"].get(k) != v for k, v in first["host"].items())
                or any(model["binaries"][rt + "-timing"] != binaries[rt] for rt in RUNTIMES)):
            return None
    # Pin the actual trials too. A new run can use the same executables.
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return dict(revision=revision, binaries=binaries, hub_sha256=hashlib.sha256(encoded).hexdigest())


def render(records, directory):
    assets = directory / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for batch in BATCHES:
        chart(records, batch, assets / f"hub-batch-{batch}.png")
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
    api = hub_api(records)
    mixed = any(wgpu_api(row, b) != api for row in records.values() for b in BATCHES)
    paths = (
        " § marks portable WGPU (Vulkan). Other Steelix WGPU runs used Vulkan HAL replay."
        if mixed
        else ""
    )
    wins = sum(
        win_count(records, device, batch)[0] for device in BACKENDS for batch in BATCHES
    )
    scheduled = len(records) * len(BACKENDS) * len(BATCHES)
    passed = sum(matches(row) for row in records.values())
    total = len(records)
    different = [name for name, row in records.items() if not matches(row)]

    def titles(names):
        return ", ".join(map(model_label, names))

    photo_failures = sorted(
        n
        for n in PHOTO_MODELS.intersection(records)
        if any(not low_score_only(n, records[n], rt) for rt in RUNTIMES)
    )
    ort_different = sorted(n for n, r in records.items() if not matches(r, "ort"))
    caveat = ""
    if different:
        caveat = f"**Steelix raw outputs outside tolerance** · {titles(different)}."
    if ort_different:
        if set(ort_different) == set(different) and not photo_failures:
            if all(
                n in PHOTO_MODELS
                and matches(records[n], "ort", backends=("cpu",))
                and not matches(records[n], "ort", backends=("wgpu",))
                and records[n]["photo_checks"]["ort"]["cpu"]["outputs"][0]["outside"] == 0
                and all(records[n][f"ort-wgpu-{b}"].get("cpu_fallback_allowed") for b in BATCHES)
                for n in ort_different
            ):
                provider = "WebGPU/Vulkan" if vulkan else "WebGPU"
                caveat += (
                    " ONNX Runtime CPU matched the reference."
                    f" ONNX Runtime {provider} also exceeded tolerance with CPU fallback allowed."
                )
            else:
                caveat += " ONNX Runtime also differed on those models."
        else:
            caveat += (
                f" **ORT raw mismatch or missing outputs** · {titles(ort_different)}."
            )
    if photo_failures:
        caveat += f" **Photo or low-score checks failed** · {titles(photo_failures)}."
    elif set(different) == PHOTO_MODELS:
        caveat += " Only boxes below 0.001 differed on these detectors. Both runtimes on both backends matched all detections scoring at least 0.001 on four photos. Changing ONNX Runtime CPU graph optimizations also moved low-scoring boxes."
    rejected = sorted(
        {
            n
            for n, item in records.items()
            for device in BACKENDS
            for batch in BATCHES[1:]
            if item.get(f"ort-{device}-{batch}", {}).get("native_error")
        }
    )
    joint = all(
        r[f"steelix-{dev}-{b}"]["execution_batch"] == b
        for r in records.values()
        for dev in BACKENDS
        for b in BATCHES[1:]
    )
    batching = (
        "Steelix processed all larger batches jointly."
        if joint
        else "† marks one call per sample."
    )
    fixed = sum(not r["native"] for r in records.values())
    if fixed:
        batching += (
            f" ONNX Runtime used one call per sample for {fixed} fixed-size exports."
        )
    if rejected:
        batching += f" It also retried {titles(rejected)} one sample at a time after a batch error."
    details = "\n\n".join(
        f"""<details>
<summary>Batch {b} · Time and speedup for all {total} models</summary>

![Median latency and speedup per batch of {b} inputs](assets/hub-batch-{b}.png)

</details>"""
        for b in BATCHES[1:]
    )
    gains = [
        pair
        for b in BATCHES[1:]
        for case in batch_scaling.hub_scaling(records, b)
        for pair in (case.cpu, case.wgpu)
    ]
    scaling = ""
    if gains:
        leads = sum(a > b for a, b in gains if a is not None and b is not None)
        scaling = f"Steelix gained more from batching in {leads}/{len(gains)} comparisons on variable-batch models. "
    dawn = " --dawn-vulkan target/ultralytics/dawn/build/webgpu_dawn.dll" if vulkan else ""
    snapshot = paired_snapshot(records, directory)
    source = ""
    if snapshot:
        rev = snapshot["revision"]
        source = f"[Steelix `{rev[:7]}`](https://github.com/boquila/steelix/commit/{rev}) · "
    summary = f"""# Case study · Switching ONNX runtimes

**Steelix won {wins}/{scheduled} median latency comparisons.** A win requires at least 1.10× ONNX Runtime’s median speed, a lead in all five trials and passing output checks.

All {total} models ran on Steelix CPU and {api} at batches 1, 2, 4 and 8. {passed}/{total} matched every raw value within tolerance.

{caveat}

**[Batching](#batching)** · {scaling}{batching}

{source}[Model source](https://boquila.org/hub) · [Study inputs](../tools/study.json) · [Raw timings and errors](hub-results.json) · [Detailed benchmarks](performance-comparison.md) · [Ultralytics](ultralytics.md)

![Median latency and speedup for one sample on Steelix and ONNX Runtime](assets/hub-batch-1.png)

## Batching

Gains compare each runtime with its own single-input speed. † marks one call per sample. ‡ means ONNX Runtime allowed CPU fallback with WebGPU at either batch size.

![Throughput gain at batches 2, 4 and 8 on models with a variable batch size](assets/hub-batching.png)

{details}

<details>
<summary>How to read the results</summary>

| Measure | Method |
| --- | --- |
| Throughput gain | Inputs per second at batch 2, 4 or 8 divided by the same runtime’s rate at batch 1. Rates use the median across trials. Only variable-batch exports appear. |
| Speedup | ONNX Runtime (ORT) median time divided by Steelix median time. Above 1× favors Steelix. |
| Timing | Five pairs of fresh processes, alternating runtime order. Each uses two warm-ups and five timed batches. Bars show the median of trial medians. Comparisons use unrounded times. |
| Clear leads | Both runtimes must pass output checks, allowing verified low-score changes. A ~ marks a smaller or inconsistent lead. |
| Hardware | {host["cpu"]} · {host["threads"]} CPU inference threads · {host["platform"]} · {adapter} |
| CPU setup | {cpu_setup(host)} |
| Devices | Steelix {api} and ORT {version} WebGPU ({"Vulkan" if vulkan else "graphics API unreported"}) with CPU fallback disabled first. ‡ marks a retry with CPU fallback allowed. A dash means no comparable timing.{paths} |
| Inputs | Both runtimes used the same ONNX graph and seeded random FP32 inputs. HerdNet uses 512 × 512 pixels. AudioBirds uses 469 time steps. |
| Reference | Each sample separately in Python ONNX Runtime {host["reference"]} CPU. Check names, shapes and every float against `0.0001 + 0.0001 × abs(reference)`. Integer labels and boolean masks must match exactly. |
| Batches | The joint count requires Steelix to process the whole batch together on both backends. Fixed batch-1 exports use one ORT call per sample. If a dynamic batch hits a known shape error, the JSON retains it under `native_error` and reports separate calls. |
| Scope | Preloaded input through host-readable outputs. Excludes model load and preprocessing. When ORT runs one sample at a time, it releases each result before the next call. We assemble those results for validation outside the timer. |

</details>

## Reproduce

Install the [benchmark dependencies](performance-comparison.md#reproduce). Stage the [pinned graphs](../tools/study.json) once. The sweep tests both backends at all four batch sizes, then checks the two detectors on four photos.

```sh
python tools/study.py
cargo build --release --locked --bins --manifest-path tools/benchmark/Cargo.toml --target-dir target/benchmark
{"python tools/ultralytics/dawn.py" + chr(10) if vulkan else ""}python tools/benchmark_models.py study{dawn}
```

| Task | Command or option |
| --- | --- |
| Compare your own graphs | `python tools/benchmark_models.py pair cpu --models DIRECTORY --batch 1` |
| One model | Add `--only dinov3-vits16` |
| Detector photos | Included in the study. Add `--photos DIRECTORY` to `pair cpu` or `pair wgpu` to check your own photos. |
| Publish | `python tools/study_report.py` |
| Redraw saved results | `python tools/study_report.py --render` |

Execution failures and raw mismatches return a nonzero exit code after the sweep.
"""
    (directory / "hub.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.render:
        records = json.loads(DATA.read_bytes())
        validate_coverage(records, [f"{name}.onnx" for name in MODELS])
    else:
        records = collect()
        DATA.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    render(records, DOCS)
