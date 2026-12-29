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
        entries = [(key, TYPES[x.dtype.str], list(x.shape)) for key, x in feeds.items()]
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


def document(results, models):
    import latency_plot
    from performance_report import control_note, throughput_summary

    first = results[0][0]
    sources = control_note([data for data, _ in results], models)
    host = first["host"]
    api, baseline = latency_plot.gpu_backends(results)
    windows = latency_plot.has_windows(results)
    graphics = baseline + (" and WebGPU (D3D12)" if windows else "")
    checks = [(data["model"], check) for data, _ in results
              for group in (data, data.get("windows_webgpu", {}))
              for check in group.get("checks", [])]
    keys = latency_plot.bar_keys(api, baseline, windows)

    def provider(c):
        runtime = "windows" if c.get("webgpu_api") == "d3d12" else c["runtime"]
        return keys["CPU" if c["backend"] == "cpu" else "GPU"][runtime][0]

    def lowest(field):
        value, name, label, batch = min((o[field], MODELS[n]["label"], provider(c), c["batch"])
                                        for n, c in checks for o in c.get("outputs", []) if field in o)
        return f"{value:.8g} ({name}, {label}, batch {batch})"

    tiles = ", ".join(f"{c['execution_batch']} for {MODELS[n]['label']}" for n, c in checks
                      if MODELS[n].get("fixed") and c["runtime"] == "steelix"
                      and c["backend"] == "wgpu" and c["batch"] == 8)

    def labels(names):
        return ", ".join(MODELS[n]["label"] for n in dict.fromkeys(names))

    decisions = {}
    for n, c in checks:
        for o in c.get("outputs", []):
            if "changed_labels" in o:
                counts = decisions.setdefault((n, provider(c)), [0, 0])
                counts[0] += o["changed_labels"]
                counts[1] += c["batch"]
    changed = {}
    for (n, backend), (misses, total) in decisions.items():
        if misses:
            changed.setdefault((n, misses, total), []).append(backend)
    summary = " ".join(f"{misses}/{total} {MODELS[n]['label']} decisions differed on {' and '.join(names)}."
                       for (n, misses, total), names in changed.items())
    summary = summary + " All other decisions matched." if changed else "All decisions matched."
    placement = ("ONNX Runtime WebGPU ran some operations on CPU by default. "
                 if any(c.get("cpu_ops") for _, c in checks) else "")

    def errors(rt):
        return labels(n for n, c in checks if c["runtime"] == rt
                      and any(o["outside_tolerance"] for o in c.get("outputs", []))) or "None"

    controls = {d["model"]: d["ort_cpu_no_opt"] for d, _ in results if "ort_cpu_no_opt" in d}
    control = ""
    if controls:
        names = labels(n for n, runs in controls.items() if any(map(differs, runs.values())))
        control = " With graph optimizations off, ONNX Runtime CPU " + (
            f"differed on {names}." if names else "matched all retested batches.")
    version = first["ort_build"].split("git-branch=")[-1].split(",")[0].removeprefix("rel-")
    return f"""# Other ONNX models

{throughput_summary(results, models)}

{summary}

| Compared with ONNX Runtime {first["reference"]} CPU | [Outside tolerance](#accuracy) on at least one backend |
| --- | --- |
| Steelix CPU, {api} | {errors("steelix")} |
| ONNX Runtime {version} CPU, {graphics} | {errors("ort")} |

{host["cpu"]} ({first["methodology"]["threads"]} threads each) · {host["ort_gpu"]}. Steelix looked up MiniLM INT8 tokens on CPU before upload. {placement}Kokoro generated one phrase. Each decoder generated one token from cache.

{sources}![Inputs per second](assets/other-overview.png)

![Load, first and warm calls](assets/other-load-times.png)

![Warm median and slower calls](assets/other-latency.png)

## Memory and batching

At batch 8, Steelix WGPU grouped images ({tiles}). Steelix CPU and ONNX Runtime processed one image at a time.

![Peak RAM and VRAM](assets/other-memory.png)

![Batch throughput gains](assets/other-batching.png)

## Accuracy

Allowed error · `0.0001 × (1 + abs(reference))`, including caches. Decisions · file type, speech (≥0.5), next token.{control}

Lowest similarity (−1 to 1) · sentence cosine {lowest("min_pooled_cosine")} · audio correlation {lowest("correlation")}.

![Output differences](assets/other-accuracy.png)

## All metrics

![Wins, losses, ties and missing data](assets/other-by-metric.png)

<details>
<summary>Allocations</summary>

Counters overlap. For ONNX Runtime, Rust counts only the wrapper.

![Windows heap](assets/other-heap.png)

![Rust allocations](assets/other-allocations.png)

![ONNX Runtime CPU pool](assets/other-arena.png)

</details>

[Reproduce](../tools/ultralytics/README.md#match-the-graphics-api) · [Verified models and inputs](../tools/study.json) · [Trials](other.csv) · [Raw data](other.json.gz) · [{"Benchmark" if sources else "Steelix"} {first["revision"][:8]}](https://github.com/boquila/steelix/commit/{first["revision"]})
"""
