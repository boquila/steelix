"""Audit every benchmark case. Report losses, ties, missing measurements and verified exceptions."""

import json
from collections import Counter
from math import isfinite
from pathlib import Path

import batch_scaling
import latency_plot
import webgpu_trace

METRICS = {
    "samples_per_second": "Rate ↑",
    "load_ms": "Load ↓",
    "load_first_ms": "First ↓",
    "mean_ms": "Mean ↓",
    "median_ms": "Median ↓",
    "p95_ms": "p95 ↓",
    "p99_ms": "p99 ↓",
    "ram": "RAM ↓",
    "vram": "VRAM ↓",
    "asan_requests_per_call": "Requests ↓",
    "asan_frees_per_call": "Frees ↓",
    "asan_requested_bytes_per_call": "Bytes ↓",
    "rust_allocations_per_call": "Allocs ↓",
    "rust_reallocations_per_call": "Resize ↓",
    "rust_deallocations_per_call": "Frees ↓",
    "rust_bytes_allocated_per_call": "Bytes ↓",
}


def validate_inputs(model, inputs, *, batches=(1, 4, 8)):
    """Verify the exact graph and feed represented by each suite batch."""
    import re

    from study import GEMMA, GEMMA_FILES, MANIFEST, MODELS, PHOTOS
    from text_inputs import PASSAGES, TEXT_HASHES

    if not isinstance(inputs, dict) or set(inputs) != {str(b) for b in batches}:
        raise ValueError(f"{model} has missing or extra benchmark inputs")
    spec = MANIFEST["suite"][model]
    photos = [*PHOTOS, *(f"{name} (horizontal flip)" for name in PHOTOS)]
    methods = {}
    for key, source in inputs.items():
        if not isinstance(source, dict):
            raise ValueError(f"Missing {model} batch {key} input details")
        batch = int(key)
        methods[key] = "file_sha256"
        if model == GEMMA:
            required = {
                "model_sha256": GEMMA_FILES["model.onnx"]["sha256"],
                "external_sha256": GEMMA_FILES["model.onnx_data"]["sha256"],
                "tokenizer_sha256": GEMMA_FILES["tokenizer.json"]["sha256"],
                "samples": list(PASSAGES)[:batch],
                "tokens_per_passage": [63, 43, 77, 42, 62, 44, 90, 37][:batch],
                "input_sha256": TEXT_HASHES[batch],
                "shape": [batch, 128],
                "inputs": ["input_ids", "attention_mask"],
                "dtype": "int64",
            }
            if any(source.get(k) != v for k, v in required.items()):
                raise ValueError("Text benchmark differs from study.json")
            continue
        pinned = MODELS.get(model, spec)
        if (
            source.get("shape") != [batch, *pinned["shape"][1:]]
            or source.get("samples") != spec.get("samples", photos)[:batch]
            or source.get("input_sha256") != spec["input_sha256"][key]
            or source.get("dtype", "float32") != "float32"
        ):
            raise ValueError(f"{model} batch {batch} feed differs from study.json")
        digest = source.get("model_sha256")
        if model == "yolo26n-seg":
            # A fresh export can change ModelProto metadata. Existing records
            # without a GraphProto digest must match the complete file exactly.
            signature = {
                "graph_sha256": spec["graph_sha256"][key],
                "ir_version": spec["ir_version"],
                "opsets": spec["opsets"],
            }
            changed = digest != spec["model_sha256"][key]
            if changed:
                methods[key] = "graph_sha256_ir_opsets"
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("Benchmark graph differs from study.json")
            if (changed or signature.keys() & source.keys()) and any(
                source.get(k) != v for k, v in signature.items()
            ):
                raise ValueError("Benchmark graph differs from study.json")
        elif digest != pinned["sha256"]:
            raise ValueError("Benchmark graph differs from study.json")
    return methods


def validate_build(data, first):
    """Keep each paired comparison on one build, host and physical adapter."""
    import re
    from study import hardware_name
    from study_report import adapter_id

    def host(row):
        h = row["host"]
        return dict(h, steelix_gpu=adapter_id("steelix", h["steelix_gpu"]))

    if (not re.fullmatch("[a-f0-9]{40}", data["revision"])
            or any(data[k] != first[k] for k in ("revision", "ort_build", "reference", "numpy", "onnx", "pillow"))
            or data["host"]["reference"] != data["reference"] or host(data) != host(first)):
        raise ValueError("Host or runtime changed during comparison")
    if hardware_name(data["host"]["steelix_gpu"]) != data["host"]["ort_gpu"]:
        raise ValueError("Different GPU adapters")
    builds = data["binaries"]
    if (builds != first["binaries"] or any(
        not re.fullmatch("[a-f0-9]{64}", builds.get(f"{runtime}-{mode}", ""))
        for runtime in ("steelix", "ort") for mode in ("timing", "allocations")
    )):
        raise ValueError("Mixed or missing benchmark executables")


def validate_protocol(data, *, batches=(1, 4, 8), precision="FP32"):
    """Only the official comparison needs these settings. Rendering stays portable."""
    settings = data.get("methodology", {})
    if list(settings.get("batch_sizes", [])) != list(batches):
        raise ValueError("Missing benchmark batch")
    if (
        settings
        != {
            "batch_sizes": list(batches),
            "repeats": 3,
            "runs": 100,
            "warmup": 10,
            "threads": 8,
            "precision": precision,
            "percentile": "nearest rank within trial, then median across trials",
        }
        or data["host"].get("threads") != 8
    ):
        raise ValueError("Changed benchmark methodology")
    # Archived checks and repeats must describe the same provider.
    for series in (data, data.get("windows_webgpu", {})):
        policies = {}
        for row in series.get("trials", []) + series.get("checks", []):
            route = row["runtime"], row["backend"], row["batch"]
            flag = row.get("cpu_fallback_allowed", False)
            if (type(flag) is not bool or flag and route[:2] != ("ort", "wgpu")
                    or policies.setdefault(route, flag) != flag):
                raise ValueError("Changed benchmark provider policy")


def validate_series(suite, *, final=False):
    models = suite["models"]
    windows = models[0].get("windows_webgpu", {}).get("libraries")
    if final and models[0]["host"]["platform"].startswith("Windows") and not windows:
        raise ValueError("Final Windows comparison requires --dawn-vulkan and --windows-control")
    if suite.get("schema") == "steelix-inference-comparison-v3" and not windows:
        raise ValueError("Missing Windows WebGPU results")
    if any(m.get("windows_webgpu", {}).get("libraries") != windows for m in models):
        raise ValueError("Mixed Windows WebGPU libraries")


def validate_webgpu(data):
    """The extra Windows series must be a complete second ONNX Runtime path."""
    win = data["windows_webgpu"]
    dll = "webgpu_dawn.dll"
    vk = data["host"]["libraries"].get(dll, "")
    stock = win["libraries"].get(dll, "")
    if (win["api"] != "D3D12" or data["host"].get("ort_webgpu") != "Vulkan"
            or vk == stock or any(len(h) != 64 or set(h) - set("0123456789abcdef") for h in (stock, vk))):
        raise ValueError("Missing or identical WebGPU libraries")

    def gpu(row):
        return row["runtime"] == "ort" and row["backend"] == "wgpu"

    if not all(gpu(t) for t in win["trials"] + win["checks"]):
        raise ValueError("Packaged WebGPU series contains another backend")
    for record, api in [(data, "vulkan"), (win, "d3d12")]:
        trials = [r for r in record["trials"] if gpu(r)]
        counts = Counter(t["batch"] for t in trials)
        if counts.keys() - {1, 4, 8} or any(t.get("webgpu_api") != api for t in trials):
            raise ValueError(f"Incomplete or mixed WebGPU trials for {api}")
        for row in record["checks"]:
            if gpu(row):
                if row.get("webgpu_api") != api:
                    raise ValueError(f"Mislabeled WebGPU check for {api}")
                if counts[row["batch"]] != (0 if "error" in row else 5):
                    raise ValueError(f"Incomplete or mixed WebGPU trials for {api}")
                if "error" not in row:
                    webgpu_trace.validate(row, (data["model"], row["batch"], api))


def valid_outputs(model, batch, outputs):
    """Keep elementwise checks on every task output. Also check each text vector."""
    from study import GEMMA, SPECIESNET

    if not outputs:
        return False
    signatures = [(o["name"], o["shape"]) for o in outputs]
    expected = {
        "yolo26n-seg": [
            ("output0", [batch, 116, 8400]),
            ("output1", [batch, 32, 160, 160]),
        ],
        SPECIESNET: [("Identity:0", [batch, 2498])],
        "dinov3-vits16": [("image_embeds", [batch, 384])],
        "perch-v2": [
            ("embedding", [batch, 1536]),
            ("spatial_embedding", [batch, 16, 4, 1536]),
            ("spectrogram", [batch, 500, 128]),
            ("label", [batch, 14795]),
        ],
        GEMMA: [
            ("last_hidden_state", [batch, 128, 768]),
            ("sentence_embedding", [batch, 768]),
        ],
    }
    if signatures != expected.get(model):
        return False
    if model == SPECIESNET and outputs[0].get("changed_labels") != 0:
        return False
    if model == "yolo26n-seg":
        # Older archives recorded pointwise differences only. When decision
        # counts are present, every class and threshold check must pass too.
        boxes = outputs[0]
        fields = ("threshold_crossings", "changed_decisions", "rows_outside_above_0.001", "unmatched_anchors")
        has_decisions = "max_score_error" in boxes or any(k in boxes for k in fields)
        if has_decisions and any(boxes.get(k) != 0 for k in fields):
            return False
    if model != GEMMA:
        return all(o["outside_tolerance"] == 0 for o in outputs)
    for o, count in zip(outputs, (128 * batch, batch), strict=True):
        if not (
            o.get("vectors") == count
            and o.get("outside_vector_tolerance") == 0
            and 0 <= o.get("max_vector_error_fraction", float("inf")) <= 1
            and 0 <= o.get("max_vector_rms_error", float("inf")) < float("inf")
            and 0.9999999 <= o.get("min_cosine", -1) <= 1
        ):
            return False
    return outputs[1]["outside_tolerance"] == 0


def valid_checks(data, *, batches=(1, 4, 8), validate=valid_outputs):
    """Require one checked result for every batch, backend and runtime."""
    def checked(c):
        if "error" in c:
            return (c["error"] == webgpu_trace.UNSUPPORTED
                    and (c["backend"], c["runtime"]) == ("wgpu", "ort"))
        return validate(data["model"], c["batch"], c.get("outputs"))

    expected = {
        (batch, device, rt)
        for batch in batches
        for device in ("cpu", "wgpu")
        for rt in ("ort", "steelix")
    }
    checks = data.get("checks", [])
    if "windows_webgpu" in data:
        stock = data["windows_webgpu"]["checks"]
        if (len(stock) != len(batches) or {c["batch"] for c in stock} != set(batches)
                or not all(map(checked, stock))):
            return False
    return len(checks) == len(expected) and expected == {
        (c["batch"], c["backend"], c["runtime"])
        for c in checks
        if checked(c)
    }


def outcome(a, b, higher=False):
    if a is None or b is None or not isfinite(a) or not isfinite(b):
        return "missing"
    if a == b:
        return "tie"
    return "steelix" if (a > b if higher else a < b) else "ort"


def sequential_label(steelix, ort):
    if not (steelix or ort):
        return ""
    who = "both" if steelix and ort else "Steelix" if steelix else "ORT"
    return f" ({who} sequential)"


def comparisons(groups):
    """Count CPU once and evaluate each WebGPU implementation separately."""
    for device, batch, pair in groups:
        yield device, batch, {"steelix": pair["steelix"], "ort": pair["ort"]}
        if "windows" in pair:
            yield "D3D12", batch, {"steelix": pair["steelix"], "ort": pair["windows"]}


def metric_scores(device, pair):
    scores = {}
    for key in METRICS:
        if key == "vram" and device == "CPU":
            continue
        left, right = (
            row["alloc"] if key.startswith(("rust_", "asan_")) else row
            for row in (pair["steelix"], pair["ort"])
        )
        scores[key] = outcome(left.get(key), right.get(key), key == "samples_per_second")
    return scores


def exceptions(case, device, pair):
    for key, status in metric_scores(device, pair).items():
        if status != "steelix":
            zero = status == "tie" and pair["steelix"]["alloc"].get(key) == 0
            yield case, key, "both zero" if zero else status


def matrix(results):
    for data, groups in results:
        for device, batch, pair in comparisons(groups):
            yield data["model"], device, batch, metric_scores(device, pair)


def batch_gains(results, models):
    return {
        (case.model, device, batch): outcome(*pair, higher=True)
        for batch in (4, 8)
        for case in batch_scaling.suite_scaling(results, models, batch)
        for device, pair in case.comparisons()
    }


def _cuda_rows(results):
    """Keep the separate CUDA runs out of the CPU and WebGPU regression gate."""
    for model, groups in results:
        gpu = {batch: pair for device, batch, pair in groups if device == "GPU"}
        for batch, pair in gpu.items():
            if not ("cuda" in pair or "ort_cuda" in pair):
                continue
            left, right = (pair.get(k, {"alloc": {}}) for k in ("cuda", "ort_cuda"))
            scores = metric_scores("GPU", {"steelix": left, "ort": right})
            if batch != 1:
                gains = {g.key: g.ratio for g in batch_scaling.cuda_gains(gpu.get(1, {}), pair, batch)}
                scores["batch_gain"] = outcome(gains.get("cuda"), gains.get("ort_cuda"), higher=True)
            checks = tuple(side.get("outputs_valid") for side in (left, right))
            yield model["model"], checks, batch, scores


def chart(results, models, path):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    rows = list(matrix(results))
    cuda = list(_cuda_rows(results))
    gains = batch_gains(results, models)
    columns = list(METRICS.items())
    columns.insert(1, ("batch_gain", "Scaling ↑"))
    api, baseline = latency_plot.gpu_backends(results)
    header = -len(cuda) - 5 if cuda else 0
    fig, ax = plt.subplots(figsize=(18, 2.35 + 0.38 * (len(rows) - header)))
    left = -6
    ax.set_xlim(left - 0.1, len(columns))
    ax.set_ylim(len(rows) + 0.95, header - 4)
    ax.axis("off")

    def label(x, y, t, left=False, size=9, bold=False):
        ax.text(
            x,
            y,
            t,
            ha="left" if left else "center",
            va="center",
            color="#172633",
            fontsize=size,
            weight="bold" if bold else "normal",
        )

    windows = latency_plot.has_windows(results)
    label(left, header - 3.5, "Which runtime leads?", True, 16, True)
    if cuda:
        label(left, -3.5, "CPU and graphics APIs", True, 13, True)
    if windows:
        label(0, -3.5, "Steelix WGPU/Vulkan vs ONNX Runtime WebGPU on the listed graphics API", True, 11, True)
    label(
        left,
        header - 2.55,
        "S = Steelix    ·    O = ONNX Runtime    ·    = tie    ·    ? missing    ·    ↑ higher wins    ·    ↓ lower wins    ·    Scaling = throughput relative to each runtime’s own batch 1",
        True,
        10,
    )
    colors = {
        "steelix": ("#bcf4d0", "S"),
        "ort": ("#ded9fa", "O"),
        "tie": ("#eceff2", "="),
        "missing": ("#ffdea2", "?"),
    }

    def grid(section, start, *, checks=False):
        label(11.5, start - 1.68, "ASan heap", size=9, bold=True)
        label(15, start - 1.68, "Rust only", size=9, bold=True)
        ax.vlines((10, 13), start, start + len(section), color="white", linewidth=3)
        for j, (_, title) in enumerate(columns):
            label(j + 0.5, start - 0.75, title.replace(" ", "\n"), size=8.5, bold=True)
        for i, (name, device, batch, scores) in enumerate(section):
            y = start + i + 0.5
            if i == 0 or name != section[i - 1][0]:
                label(left, y, models[name][0], True, 10, True)
            if checks:
                for x, valid in zip((-2.25, -1.45), device, strict=True):
                    label(x, y, {True: "Pass", False: "Diff", None: "?"}[valid], bold=valid is False)
            else:
                graphics = "Vulkan" if windows else "WGPU*"
                label(-2.05, y, graphics if device == "GPU" else device, True)
                if batch != 1:
                    scores["batch_gain"] = gains[models[name][0], device, batch]
            label(-0.72, y, f"B{batch}")
            for j, (key, _) in enumerate(columns):
                if key not in scores:
                    continue
                color, symbol = colors[scores[key]]
                ax.add_patch(Rectangle((j + 0.025, y - 0.46), 0.95, 0.92, facecolor=color, edgecolor="none"))
                label(j + 0.5, y, symbol, bold=True)

    if cuda:
        label(0, header - 3.5, "Steelix CUDA vs ONNX Runtime CUDA", True, 12, True)
        counts = Counter(scores["samples_per_second"] for _, _, _, scores in cuda)
        label(6.25, header - 3.5, "Rate wins", True, 10, True)
        for x, status, key, title in ((7.7, "steelix", "cuda", "Steelix"), (12, "ort", "ort_cuda", "ONNX Runtime")):
            width = 2 * counts[status] / len(cuda)
            ax.add_patch(Rectangle((x, header - 3.82), 2, 0.64, facecolor="#eceff2"))
            ax.add_patch(Rectangle((x, header - 3.82), width, 0.64, facecolor=latency_plot.COLORS[key]))
            label(x + 2.15, header - 3.5, f"{title} {counts[status]}/{len(cuda)}", True, 10, True)
        label(left, header - 1.68, "Output checks", True, 10, True)
        for x, side in ((-2.25, "S"), (-1.45, "O")):
            label(x, header - 0.75, side, bold=True)
        label(-0.72, header - 0.75, "Batch", bold=True)
        label(left, header - 0.75, "Model", True, bold=True)
        label(0, header - 1.68, "Diff = failed the output check against ONNX Runtime CPU. All timings count.", True, 9)
        grid(cuda, header, checks=True)
        controls = [p["ort_cuda"] for _, groups in results for d, _, p in groups if d == "GPU" and "ort_cuda" in p]
        if controls and all(r.get("ram") is None and r.get("vram") is None and not r.get("alloc") for r in controls):
            label(left, -4.4, "ONNX Runtime CUDA did not record RAM, VRAM or allocation counts for this study.",
                  True, 10, True)
    grid(rows, 0)
    label(
        left,
        len(rows) + 0.55,
        ("B = batch size   ·   D3D12 = Direct3D 12 (Windows package)   ·   CPU has no VRAM measurement"
         if windows else
         f"B = batch size   ·   * Steelix {api} vs ONNX Runtime {baseline}   ·   CPU has no VRAM measurement"),
        True,
        10,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def comparison_findings(results, models, hub=None):
    from study_report import BATCHES, hub_api

    for model, groups in results:
        for device, batch, pair in comparisons(groups):
            api = "D3D12" if device == "D3D12" else model["host"].get("ort_webgpu")
            backend = pair["ort"]["backend"]
            if device != "CPU" and api:
                backend = backend.replace("WebGPU", f"WebGPU/{api}")
            case = f"{model['model']} {pair['steelix']['backend']} vs {backend} batch {batch}"
            yield from exceptions(case, device, pair)
    suite_api = next(
        pair["steelix"]["backend"]
        for device, _, pair in results[0][1]
        if device == "GPU"
    )
    for cases, batch, api in [
        (batch_scaling.suite_scaling(results, models, 4), 4, suite_api),
        (batch_scaling.suite_scaling(results, models, 8), 8, suite_api),
        *((batch_scaling.hub_scaling(hub, b), b, None) for b in BATCHES[1:] if hub),
    ]:
        for case in cases:
            current_api = api or hub_api({case.model: hub[case.model]}, (1, batch))
            for kind, rates in case.comparisons():
                device = "cpu" if kind == "CPU" else "wgpu"
                host = (results[0][0] if api else hub[case.model])["host"]
                graphics = "D3D12" if kind == "D3D12" else host.get("ort_webgpu")
                gpu = f"{current_api} vs WebGPU" + (f"/{graphics}" if graphics else "")
                provider = "CPU" if device == "cpu" else gpu
                status = outcome(*rates, higher=True)
                if status != "steelix":
                    calls = sequential_label(
                        device in case.sequential, device in case.baseline_sequential
                    )
                    yield (
                        f"{case.model} {provider} batch 1 to {batch}{calls}",
                        "throughput gain",
                        status,
                    )


def audit_other(data):
    from performance_report import collect

    models, results = collect(data, other=True, pinned=True)
    for model, _ in results:
        for record in (model, model.get("windows_webgpu", {})):
            for check in record.get("checks", []):
                outputs = check.get("outputs", [])
                count = sum(o["outside_tolerance"] for o in outputs)
                labels = sum(o.get("changed_labels", 0) for o in outputs)
                api = check.get("webgpu_api", check["backend"])
                case = f"{model['model']} {check['runtime']} {api} batch {check['batch']}"
                if count:
                    yield case, f"{count} values outside tolerance", "raw differences"
                if labels:
                    yield case, f"{labels} changed labels or tokens", "decision changes"
    yield from comparison_findings(results, models)


def audit(suite, hub, urls):
    from performance_report import MODELS, summarize, trial_row
    from study import MANIFEST, ROOT
    from study_report import (
        BACKENDS,
        BATCHES,
        clear_lead,
        adapter_id,
        wgpu_api,
        latency,
        output_status,
        paired_snapshot,
        validate_coverage,
    )

    if [m["model"] for m in suite["models"]] != list(MODELS) or not hub:
        raise ValueError("Incomplete comparison")
    validate_coverage(hub, urls)
    first = next(iter(hub.values()))
    current = suite["models"][0]
    pin = MANIFEST["batch_snapshot"]
    archived = (current["revision"] != pin["revision"]
                and paired_snapshot(hub, ROOT / "docs") == dict(pin, binaries=first["binaries"]))
    for model in suite["models"]:
        validate_build(model, current)
        host = model["host"]
        if not archived and (
            any(host.get(k) != v for k, v in first["host"].items())
            or model["ort_build"] != first["ort_build"]
        ):
            raise ValueError("Host or runtime changed between comparisons")
        for rt in ("ort", "steelix"):
            if archived or rt + "_gpu" not in host:
                continue
            if any(
                adapter_id(rt, row[f"{rt}-wgpu-{b}"].get("device", host[rt + "_gpu"]))
                != adapter_id(rt, host[rt + "_gpu"])
                for row in hub.values()
                for b in BATCHES
            ):
                raise ValueError("Adapter changed between comparisons")
        validate_protocol(model)
        methods = validate_inputs(model["model"], model.get("inputs"))
        legacy = dict.fromkeys(methods, "file_sha256")
        if model.get("graph_validation", legacy) != methods:
            raise ValueError("Missing or incorrect graph validation method")
    validate_series(suite)
    builds = current["binaries"]
    expected_binaries = {r: builds[r + "-timing"] for r in ("steelix", "ort")}
    if not archived and first["binaries"] != expected_binaries:
        yield "Study", "benchmark executables", "different build"
    results = []
    for data in suite["models"]:
        results.append((data, summarize(data, [trial_row(t) for t in data["trials"]])))
        if not valid_checks(data):
            yield data["model"], "output check", "missing or failed"
    yield from comparison_findings(results, MODELS, hub)
    for name, row in hub.items():
        for runtime, label in (("steelix", "Study"), ("ort", "ORT")):
            check = output_status(name, row, runtime)
            if check != "matched":
                yield name, f"{label} output check", check
        for batch in BATCHES:
            for device in BACKENDS:
                key = f"{device}-{batch}"
                candidate, baseline = row[f"steelix-{key}"], row[f"ort-{key}"]
                provider = (
                    "CPU"
                    if device == "cpu"
                    else f"{wgpu_api(row, batch)} vs WebGPU"
                )
                case = f"{name} {provider} batch {batch}"
                if batch > 1:
                    case += sequential_label(
                        candidate.get("execution_batch") == 1,
                        baseline.get("execution_batch") == 1,
                    )
                status = outcome(latency(candidate), latency(baseline))
                if status == "steelix" and not clear_lead(candidate, baseline):
                    status = "small or inconsistent lead"
                if status != "steelix":
                    yield case, "Study latency", status
                rate = outcome(
                    batch_scaling.rate(candidate, batch),
                    batch_scaling.rate(baseline, batch),
                    higher=True,
                )
                if rate != "steelix":
                    yield case, "Study throughput", rate


if __name__ == "__main__":
    import point_cloud_report
    from study import MODELS

    docs = Path(__file__).resolve().parents[1] / "docs"
    suite = json.loads((docs / "performance-comparison.json").read_bytes())
    validate_series(suite, final=True)
    findings = list(
        audit(
            suite,
            json.loads((docs / "hub-results.json").read_bytes()),
            [f"{name}.onnx" for name in MODELS],
        )
    )
    if point_cloud_report.DATA.is_file():
        clouds, _ = point_cloud_report.collect(json.loads(point_cloud_report.DATA.read_bytes()))
        findings.extend(point_cloud_report.audit(clouds))
    else:
        findings.append(("BoquilaHub", "paired measurements", "missing"))
    import gzip

    extra = docs / "other.json.gz"
    if extra.exists():
        findings.extend(audit_other(json.loads(gzip.decompress(extra.read_bytes()))))
    else:
        findings.append(("Other", "paired measurements", "missing"))
    failures = []
    for case, key, status in findings:
        print(case, key, status, sep="\t")
        if status not in {"both zero", "low scores only"}:
            failures.append((case, key, status))
    if failures:
        raise SystemExit(
            f"Merge blocked. {dict(Counter(reason for _, _, reason in failures))}"
        )
