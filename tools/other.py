"""Prepare ordinary named ONNX tensors for the Other models study."""
import json
import subprocess
from hashlib import sha256
from math import prod

import numpy as np

import study
from text_inputs import PASSAGES

ROOT = study.DATA / "other"
MODELS = study.MANIFEST["other"]["models"]
TYPES = {"<f4": "f32", "<i4": "i32", "<i8": "i64", "|b1": "bool"}


def batches(name):
    # The speech synthesizer returns a different duration for each phrase.
    return (1,) if name == "kokoro" else (1, 4, 8)


def asset(name):
    if name in study.MANIFEST["assets"]:
        dest = study.DIRECTORY / "assets" / name
        spec = study.MANIFEST["assets"][name]
    else:
        dest = ROOT / "assets" / name
        spec = study.MANIFEST["other"]["assets"][name]
    study.stage(spec, dest)
    return dest


def graph(name):
    path = ROOT / "models" / (name + ".onnx")
    study.stage(MODELS[name], path)
    return path


def cpu(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = study.THREADS
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def speech():
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", asset("jfk.flac"), "-ac", "1",
        "-ar", "16000", "-f", "s16le", "-",
    ])
    return np.frombuffer(raw, "<i2").astype("<f4") / 32768


def features(batch):
    audio = speech()
    window = np.hanning(401)[:-1].astype("<f4")
    with np.load(asset("mel_filters.npz")) as data:
        filters = data["mel_80"]
    rows = []
    for i in range(batch):
        x = np.pad(audio[8000 * i:], (0, 480000 - len(audio) + 8000 * i))
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 200, "reflect"), 400)
        power = np.abs(np.fft.rfft(frames[:-1:160] * window)) ** 2
        log = np.log10(np.maximum(filters @ power.T, 1e-10))
        rows.append((np.maximum(log, log.max() - 8) + 4) / 4)
    return np.asarray(rows, dtype="<f4")


def tokens(name, batch):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(asset(name + ".json")))
    tokenizer.enable_padding(length=32)
    tokenizer.enable_truncation(max_length=32)
    text = list(PASSAGES.values())[:batch]
    rows = [tokenizer.encode(t.partition(".")[0] + "." if name == "minilm" else t) for t in text]
    return {key: np.asarray([getattr(x, attr) for x in rows], dtype="<i8")
            for key, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                              ("token_type_ids", "type_ids"))}


def decoder(name, batch):
    # Populate every cache from real prompt tokens using the original graph.
    session = cpu(graph(name))
    speech_model = name == "whisper-decoder"
    if speech_model:
        state, = cpu(graph("whisper-encoder")).run(None, {"input_features": features(batch)})
        feeds = {"input_ids": np.tile(np.array([[50257, 50362]], "<i8"), (batch, 1)),
                 "encoder_hidden_states": state, "use_cache_branch": np.array([False])}
    else:
        ids = tokens(name, batch)["input_ids"][:, :16].copy()
        feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids),
                 "position_ids": np.tile(np.arange(16, dtype="<i8"), (batch, 1))}
    for port in session.get_inputs():
        if port.name.startswith("past_key_values."):
            feeds[port.name] = np.empty((batch, port.shape[1], 0, port.shape[3]), "<f4")
    logits, *state = session.run(None, feeds)
    for port, values in zip(session.get_outputs()[1:], state, strict=True):
        feeds[port.name.replace("present.", "past_key_values.")] = values
    feeds["input_ids"] = logits[:, -1].argmax(-1, keepdims=True).astype("<i8")
    if speech_model:
        feeds["use_cache_branch"][0] = True
    else:
        feeds["attention_mask"] = np.ones((batch, 17), "<i8")
        feeds["position_ids"] = np.full((batch, 1), 16, "<i8")
    return {x.name: feeds[x.name] for x in session.get_inputs()}


def inputs(name, batch):
    if name in ("minilm", "minilm-int8"):
        return tokens("minilm", batch)
    if name in ("whisper-decoder", "smollm2"):
        return decoder(name, batch)
    if name == "whisper-encoder":
        return {"input_features": features(batch)}
    if name == "silero-vad":
        audio = speech()
        return dict(input=np.stack([audio[i:i + 576] for i in range(16000, 16000 + batch * 8000, 8000)]),
                    state=np.zeros((2, batch, 128), "<f4"), sr=np.array(16000, "<i8"))
    if name == "magika":
        samples = []
        for source in [*study.MANIFEST["assets"], "minilm.json"][:batch]:
            raw = asset(source).read_bytes()
            samples.append(np.frombuffer(raw[:1024] + raw[-1024:], "u1"))
        return {"bytes": np.asarray(samples, dtype="<i4")}
    if name == "kokoro":
        vocab = json.loads(asset("kokoro.json").read_bytes())["model"]["vocab"]
        ids = [vocab[c] for c in MODELS[name]["phonemes"]]
        voice = np.fromfile(asset("af_heart.bin"), "<f4").reshape(-1, 256)
        return dict(input_ids=np.array([[0, *ids, 0]], "<i8"),
                    style=voice[[len(ids)]], speed=np.ones(1, "<f4"))
    from PIL import Image

    segment = name == "u2netp"
    size = 320 if segment else 128
    photos = []
    for source in study.PHOTOS[:batch]:
        with Image.open(asset(source)) as img:
            x = np.asarray(img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), "<f4") / 255
        if segment:
            x = (x / x.max() - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        photos.append(x.transpose(2, 0, 1))
    if batch > len(photos):
        photos.extend(x[:, :, ::-1] for x in photos.copy())
    return {"input.1" if segment else "input": np.asarray(photos, dtype="<f4")}


def prepare(name, batches, cache):
    from benchmark_performance import link_or_copy

    model = graph(name)
    cases, values = {}, {}
    for batch in batches:
        folder = cache / str(batch)
        folder.mkdir(exist_ok=True, parents=True)
        link_or_copy(model, folder / "model.onnx")
        feeds = inputs(name, batch)
        entries = [[key, TYPES[x.dtype.str], list(x.shape)] for key, x in feeds.items()]
        meta = json.dumps(entries).encode()
        digest = sha256(meta)
        (folder / "inputs.json").write_bytes(meta)
        for i, x in enumerate(feeds.values()):
            raw = x.tobytes()
            (folder / f"in{i}.bin").write_bytes(raw)
            digest.update(raw)
        cases[batch] = dict(model_sha256=MODELS[name]["sha256"], input_sha256=digest.hexdigest(),
                            feeds=entries)
        values[batch] = feeds

    def reference(missing):
        session = cpu(model)
        names = [x.name for x in session.get_outputs()]
        result = {}
        for batch in missing:
            feeds = values[batch]
            if MODELS[name].get("fixed") and batch > 1:
                parts = (session.run(None, {k: v[i:i + 1] for k, v in feeds.items()}) for i in range(batch))
                arrays = [np.concatenate(p) for p in zip(*parts, strict=True)]
            else:
                arrays = session.run(None, feeds)
            result[batch] = list(zip(names, arrays, strict=True))
        return result

    return cases, reference


def pooling_mask(source, folder):
    for i, (name, _, shape) in enumerate(source["feeds"]):
        if name == "attention_mask":
            return np.fromfile(folder / f"in{i}.bin", "<i8").reshape(shape)


def differs(outputs):
    return any(o["outside_tolerance"] or o.get("changed_labels") for o in outputs)


def signature(inputs, outputs):
    """Pin feed bytes and every output name and shape, including empty caches."""
    cases = [[batch, source["input_sha256"], source["feeds"], outputs[int(batch)]]
             for batch, source in sorted(inputs.items())]
    return sha256(json.dumps(cases, separators=(",", ":")).encode()).hexdigest()


def verify_signature(name, inputs, outputs):
    if signature(inputs, outputs) != MODELS[name]["case_sha256"]:
        raise ValueError(f"{name} feeds or output signatures changed")


def valid_metrics(model, batch, output):
    def count(key, maximum):
        return type(output.get(key)) is int and 0 <= output[key] <= maximum

    def similarity(key):
        value = output.get(key)
        return type(value) is float and -1 <= value <= 1

    return (0 <= output["mean_abs"] <= output["max_abs"] < float("inf")
            and count("outside_tolerance", prod(output["shape"]))
            and (not (output["name"] in ("target_label", "logits")
                      or model == "silero-vad" and output["name"] == "output") or count("changed_labels", batch))
            and (model not in ("minilm", "minilm-int8") or similarity("min_pooled_cosine"))
            and (model != "kokoro" or similarity("correlation")))


def validate(data, first, *, pinned=False):
    import performance_gate as gate

    name = data["model"]
    sizes = batches(name)
    gate.validate_protocol(data, batches=sizes, precision="as exported")
    gate.validate_build(data, first)
    inputs = data["inputs"]
    if (set(inputs) != set(map(str, sizes))
            or data["graph_validation"] != dict.fromkeys(inputs, "file_sha256")
            or any(source["model_sha256"] != MODELS[name]["sha256"] for source in inputs.values())):
        raise ValueError(f"{name} input or model changed")
    expected = {}

    def checked(_, batch, outputs):
        if not outputs:
            return False
        actual = [(o["name"], o["shape"]) for o in outputs]
        return actual == expected.setdefault(batch, actual) and all(valid_metrics(name, batch, o) for o in outputs)

    if not gate.valid_checks(data, batches=sizes, validate=checked):
        raise ValueError(f"{name} has inconsistent outputs")
    if pinned:
        verify_signature(name, inputs, expected)
    needed = set()
    fixed = MODELS[name].get("fixed")
    for series in (data, data.get("windows_webgpu", {})):
        executed = {}
        for row in series.get("checks", []) + series.get("trials", []):
            if "error" in row:
                continue
            batch, rt = row["batch"], row["runtime"]
            size = row.get("execution_batch")
            if (type(size) is not int or size < 1 or batch % size
                    or not fixed and size != batch or fixed and rt == "ort" and size != 1
                    or executed.setdefault((batch, rt, row["backend"]), size) != size):
                raise ValueError(f"{name} execution batch changed")
            if rt == "ort" and row["backend"] == "wgpu" and "outputs" in row:
                if row.get("cpu_fallback_allowed") is not True:
                    raise ValueError(f"{name} expected WebGPU defaults")
                gate.webgpu_trace.validate(row, (name, batch))
            if differs(row.get("outputs", [])):
                needed.add(str(batch))
    control = data.get("ort_cpu_no_opt", {})
    if control.keys() != needed or not all(checked(name, int(b), out) for b, out in control.items()):
        raise ValueError(f"{name} missing or invalid optimizer control")


def _case_labels(cases):
    grouped = {}
    for model, batch in cases:
        grouped.setdefault(model, []).append(batch)
    return ", ".join(f"{MODELS[model]['label']} ({'batch' if len(sizes) == 1 else 'batches'} "
                     f"{', '.join(map(str, sizes))})" for model, sizes in grouped.items())


def _summary(results):
    """Use the faster WebGPU median for both its speed and its output check."""
    import latency_plot

    scores = {}
    cuda = {}
    faster = []
    for data, groups in results:
        checks = {(c["backend"], c["batch"], "windows" if c.get("webgpu_api") == "d3d12" else c["runtime"]): c
                  for run in (data, data.get("windows_webgpu", {})) for c in run.get("checks", [])}
        for device, batch, pair in groups:
            key = data["model"], batch
            backend = "cpu" if device == "CPU" else "wgpu"
            for side, candidates in (("steelix", ("ort", "windows")), ("cuda", ("ort_cuda",))):
                available = [k for k in candidates if "samples_per_second" in pair.get(k, {})]
                if not available or "samples_per_second" not in pair.get(side, {}):
                    continue
                other = max(available, key=lambda k: pair[k]["samples_per_second"])
                if side == "cuda":
                    cuda[key] = pair
                    passed = pair[side]["outputs_valid"] and pair[other]["outputs_valid"]
                    if pair[other]["samples_per_second"] > pair["steelix"]["samples_per_second"]:
                        faster.append(key)
                else:
                    passed = all(not differs(checks[backend, batch, k]["outputs"]) for k in (side, other))
                won = pair[side]["samples_per_second"] > pair[other]["samples_per_second"]
                scores.setdefault("cuda" if side == "cuda" else backend, []).append((won, passed))

    api, baseline = latency_plot.gpu_backends(results)
    if latency_plot.has_windows(results):
        baseline = "Faster WebGPU path (Vulkan or Direct3D 12)"
    labels = {"cpu": ("CPU", "CPU"), "wgpu": (api.replace(" HAL", ""), baseline), "cuda": ("CUDA", "CUDA")}
    rows = []
    for backend, comparisons in scores.items():
        left, right = labels[backend]
        passed = sum(ok for _, ok in comparisons)
        rows.append(f"| {left} | {right} | {'█' * passed} {passed}/{len(comparisons)} |")
    wins = [won for comparisons in scores.values() for won, _ in comparisons]
    lead = f"**Steelix processed more inputs per second in {sum(wins)}/{len(wins)} comparisons.**"
    if faster:
        lead += f" ONNX Runtime CUDA was faster than Steelix WGPU (Vulkan) on {_case_labels(faster)}."
    return lead, "\n".join(rows), cuda


def _cuda_notes(cases):
    if not cases:
        return "", "", ""
    mixed = sum(bool(pair["ort_cuda"]["cpu_nodes"]) for pair in cases.values())
    placement = f" ONNX Runtime CUDA used CPU operations in {mixed}/{len(cases)} cases."
    shifted = _case_labels(k for k, pair in cases.items() if pair["cuda"]["cpu_reference_values_outside_tolerance"])
    ref, = {pair["cuda"]["cpu_reference"] for pair in cases.values()}
    audit = f" Steelix CUDA used ONNX Runtime CPU {ref} as its reference."
    if shifted:
        audit += f" The reference versions differed beyond tolerance on {shifted}."

    def origin(side):
        runs = sorted({(p[side]["created_utc"][:10], p[side]["revision"]) for p in cases.values()})
        return ", ".join(f"{date} [{rev[:8]}](https://github.com/boquila/steelix/commit/{rev})"
                         for date, rev in runs)

    links = (f"- [Steelix CUDA](steelix-cuda.json.gz) · {origin('cuda')} · steelix-bench\n"
             f"- [ONNX Runtime CUDA](ort-cuda.json.gz) · {origin('ort_cuda')} · defaults allow lower-precision TF32\n"
             "- [CUDA CSV](cuda-measurements.csv.gz)\n")
    return placement, audit, links


def _decisions(results, cuda):
    """Keep changes to a final decision distinct from differences in raw output values."""
    import cuda_plots
    import latency_plot

    labels = latency_plot.bar_keys(*latency_plot.gpu_backends(results), latency_plot.has_windows(results))
    changed = {}
    for data, _ in results:
        counts = {}
        name = data["model"]
        for series in (data, data.get("windows_webgpu", {})):
            for c in series.get("checks", []):
                rt = "windows" if c.get("webgpu_api") == "d3d12" else c["runtime"]
                label = labels["CPU" if c["backend"] == "cpu" else "GPU"][rt][0]
                for o in c.get("outputs", []):
                    if "changed_labels" in o:
                        counts.setdefault(label, []).append((o["changed_labels"], c["batch"]))
        for batch in data["methodology"]["batch_sizes"]:
            for side, label in cuda_plots.SIDES.items():
                row = cuda.get((name, batch), {}).get(side, {})
                if row.get("changed") is not None:
                    counts.setdefault(label, []).append((row["changed"], batch))
        for label, checks in counts.items():
            misses, total = map(sum, zip(*checks))
            if misses:
                changed.setdefault((name, misses, total), []).append(label)
    return " ".join(f"{' and '.join(paths)} changed {misses} of {total} {MODELS[name]['label']} decisions"
                    f"{' each' if len(paths) > 1 else ''}."
                    for (name, misses, total), paths in changed.items())


def document(results, models):
    import cuda_plots
    from performance_report import control_note

    first = results[0][0]
    host, method = first["host"], first["methodology"]
    lead, rows, cuda = _summary(cuda_plots.augment(results, "other"))
    placement, audit, links = _cuda_notes(cuda)
    sources = control_note([data for data, _ in results], models)
    dates = sorted({data["created_utc"][:10] for data, _ in results})
    revision = first["revision"]
    version = first["ort_build"].split("git-branch=")[-1].split(",")[0].removeprefix("rel-")
    return f"""# Other ONNX models

{lead}

Both runtimes used the same model file, inputs and batch size. Timings include cases with [output differences](#accuracy). [Setup and raw data](#measurements)

| Steelix | ONNX Runtime | Both passed output checks ↑ |
| --- | --- | --- |
{rows}

{host["cpu"]} · {method["threads"]} threads · {host["ort_gpu"]} · ONNX Runtime {version}. WebGPU timings include CPU operations.{placement}

![Inputs per second](assets/other-overview.png)

![Load time, first result including load and warm median](assets/other-load-times.png)

![Median, p95 and p99 time per batch](assets/other-latency.png)

## Batching and memory

At batch 8, Steelix WGPU (Vulkan){" and CUDA" if cuda else ""} processed U²-Netp images in pairs and Real-ESRGAN images in groups of four. Steelix CPU and ONNX Runtime processed them individually.

![Throughput gains from batch 1 to batches 4 and 8](assets/other-batching.png)

![Peak RAM and sampled video memory](assets/other-memory.png)

## Accuracy

{_decisions(results, cuda)}

The reference was ONNX Runtime CPU {first["reference"]}.{audit} The error limit was `0.0001 × (1 + abs(reference))`.

![Output differences](assets/other-accuracy.png)

![Wins, losses, ties and missing data](assets/other-by-metric.png)

<details>
<summary>Allocation counts</summary>

The counters overlap. Rust counts only the wrapper for ONNX Runtime.

![Windows heap](assets/other-heap.png)

![Rust allocations](assets/other-allocations.png)

![ONNX Runtime CPU pool](assets/other-arena.png)

</details>

## Measurements

The [models and inputs](../tools/study.json) ran on the same machine and driver. Each of {method["repeats"]} trials used {method["warmup"]} warm-ups and {method["runs"]} timed calls. Kokoro generated one phrase. Decoders generated one token from cache.

{sources}- [CPU, WGPU and WebGPU](other.json.gz) · [CSV](other.csv) · {", ".join(dates)} · [{revision[:8]}](https://github.com/boquila/steelix/commit/{revision})
{links}
Redraw the plots with `uv run tools/plot_bench.py`.
"""
