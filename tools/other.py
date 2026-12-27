"""Prepare ordinary named ONNX tensors for the Other models study."""
import json
import subprocess
from hashlib import sha256

import numpy as np

import study
from text_inputs import PASSAGES

ROOT = study.ROOT / "target/other"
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

def signature(inputs, outputs):
    """Pin feed bytes and every output name and shape, including empty caches."""
    cases = [[batch, source["input_sha256"], source["feeds"], outputs[int(batch)]]
             for batch, source in sorted(inputs.items())]
    return sha256(json.dumps(cases, separators=(",", ":")).encode()).hexdigest()


def validate(data, first, *, pinned=False):
    import performance_gate as gate

    name = data["model"]
    sizes = batches(name)
    gate.validate_protocol(data, batches=sizes, precision="as exported")
    if any(data[key] != first[key] for key in ("binaries", "revision", "ort_build", "reference")):
        raise ValueError("Mixed comparison builds")
    for key in ("cpu", "ort_gpu", "ort_webgpu", "libraries", "platform"):
        if data["host"].get(key) != first["host"].get(key):
            raise ValueError("Machine or provider changed")
    if data["host"]["steelix_gpu"].rsplit(" (", 1)[0] != data["host"]["ort_gpu"]:
        raise ValueError("Different GPU adapters")
    inputs = data["inputs"]
    if (set(inputs) != set(map(str, sizes))
            or any(source["model_sha256"] != MODELS[name]["sha256"] for source in inputs.values())):
        raise ValueError(f"{name} input or model changed")
    expected = {}

    def checked(_, batch, outputs):
        if not outputs:
            return False
        actual = [(o["name"], o["shape"]) for o in outputs]
        return actual == expected.setdefault(batch, actual) and all(
            0 <= o["mean_abs"] <= o["max_abs"] < float("inf") and o["outside_tolerance"] >= 0
            for o in outputs
        )

    if not gate.valid_checks(data, batches=sizes, validate=checked):
        raise ValueError(f"{name} has inconsistent outputs")
    if pinned and signature(inputs, expected) != MODELS[name]["case_sha256"]:
        raise ValueError(f"{name} feeds or output signatures changed")


def document(results):
    import latency_plot

    first = results[0][0]
    host = first["host"]
    api, baseline = latency_plot.gpu_backends(results)
    windows = latency_plot.has_windows(results)
    graphics = f"Steelix {api} vs ONNX Runtime {baseline}"
    if windows:
        graphics += " and WebGPU (D3D12)"
    checks = [(data["model"], check) for data, _ in results
              for group in (data, data.get("windows_webgpu", {}))
              for check in group.get("checks", [])]
    differences = {name for name, check in checks if any(
        o["outside_tolerance"] for o in check.get("outputs", []))}
    names = ", ".join(MODELS[n]["label"] for n in MODELS if n in differences)
    errors = f"Raw differences on {names}." if names else "All checked values matched."
    return f"""# Other ONNX models

**{len(results)} models on CPU and GPU.** {errors} [Check the outputs](#accuracy).

![Inputs per second](assets/other-overview.png)

![Load, first and warm calls](assets/other-load-times.png)

![Warm median and slower calls](assets/other-latency.png)

## Memory and batching

![Peak RAM and VRAM](assets/other-memory.png)

![Batch throughput gains](assets/other-batching.png)

U²-Netp and Real-ESRGAN accept one image. ONNX Runtime processes those images in sequence. Kokoro returns one variable-length phrase per call.

## Accuracy

Every output, including cached states, is checked against ONNX Runtime CPU with the same inputs. Tolerance is `0.0001 × (1 + abs(reference))`.

![Output differences](assets/other-accuracy.png)

## All metrics

![Wins, losses, ties and missing data](assets/other-by-metric.png)

<details>
<summary>Allocations</summary>

These counters overlap. Rust covers only the wrapper for ONNX Runtime.

![Windows heap](assets/other-heap.png)

![Rust allocations](assets/other-allocations.png)

![ONNX Runtime CPU pool](assets/other-arena.png)

</details>

## Reproduce

{host["cpu"]} · {host["ort_gpu"]} · {graphics}. Both runtimes opened the same verified file. [Benchmark commands](../tools/ultralytics/README.md#match-the-graphics-api) take `--study other`.

[Models and inputs](../tools/study.json) · [Trials](other.csv) · [Raw data](other.json.gz) · [Steelix {first["revision"][:8]}](https://github.com/boquila/steelix/commit/{first["revision"]})
"""
