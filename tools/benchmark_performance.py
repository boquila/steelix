"""Compare ONNX runtimes using separate native executables and identical inputs."""

import argparse
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import benchmark_load
import heap_counts
import other
import webgpu_trace
from benchmark_io import checked_outputs, runner_env, valid_timing
from study import (
    DATA,
    DIRECTORY,
    GEMMA,
    GEMMA_DIR,
    GEMMA_FILES,
    MANIFEST,
    PHOTOS,
    ROOT,
    SPECIESNET,
    SUITE,
    THREADS,
    WEBGPU_BUILD_CACHE,
    digest as file_digest,
    hardware_name,
    host_identity,
    ort_build,
    verify_assets,
    verify_gemma,
    vulkan_runners,
)
from study import MODELS as PINNED_MODELS

BUILD_CACHE = ROOT / "target/benchmark"
CACHE = DATA / "benchmark"
RAW = CACHE / "measurements.json"
RUNTIMES = ("steelix", "ort")
WARMUP = 10
BATCHES = (1, 4, 8)
TRIALS = 3
RUNS = 100
MODELS = tuple(MANIFEST["suite"])
ASSETS = DIRECTORY / "assets"


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def build(cache=None, *, timing_only=False, cuda=False, steelix_only=False):
    suffix = ".exe" if os.name == "nt" else ""
    steelix_only = steelix_only or cuda
    cache = cache or (BUILD_CACHE if steelix_only else WEBGPU_BUILD_CACHE)
    if not steelix_only and cache.resolve() == BUILD_CACHE.resolve():
        raise ValueError(f"Use {WEBGPU_BUILD_CACHE} for WebGPU to preserve the CUDA runner")
    binaries = {}
    # Leave the uninstrumented executables in place for the larger study.
    modes = ["timing"]
    if not timing_only:
        modes.insert(0, "allocations")
        if dll := heap_counts.runtime():
            modes.insert(0, "heap")
            binaries["msvc", "asan"] = dll
        else:
            print("MSVC AddressSanitizer unavailable. Windows heap counts will be missing.")
    for mode in modes:
        flags = [] if mode == "timing" else ["--features", mode]
        if cuda:
            flags.extend(["--features", "cuda"])
        env = os.environ.copy()
        if mode == "heap":
            env["STEELIX_ASAN_LIB"] = str(heap_counts.library_dir(dll))
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                *(["--no-default-features", "--bin", "steelix-bench"] if steelix_only else ["--bins"]),
                "--manifest-path",
                "tools/benchmark/Cargo.toml",
                "--target-dir",
                cache,
                *flags,
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        for runtime in ("steelix",) if steelix_only else RUNTIMES:
            exe = cache / "release" / (runtime + "-bench" + suffix)
            # Keep both builds next to the provider libraries.
            prefix = "steelix-cuda" if cuda else runtime
            binaries[runtime, mode] = shutil.copyfile(exe, exe.with_name(f"{prefix}-{mode}{suffix}"))
            shutil.copymode(exe, binaries[runtime, mode])
    return binaries


def specialize(data, batch):
    """Only for the fixed 640px YOLO26n-seg export. Never rewrite the source."""
    import onnx

    if batch == 1:
        return data
    model = onnx.load_from_string(data)
    graph = model.graph
    for v in [*graph.input, *graph.output, *graph.value_info]:
        t = v.type.tensor_type
        if (
            t.elem_type == onnx.TensorProto.FLOAT
            and t.shape.dim
            and t.shape.dim[0].dim_value == 1
        ):
            t.shape.dim[0].dim_value = batch
    shapes = {n.input[1] for n in graph.node if n.op_type == "Reshape"}
    shapes.update(
        n.input[3]
        for n in graph.node
        if n.op_type == "Resize" and len(n.input) > 3 and n.input[3]
    )
    for tensor in graph.initializer:
        if tensor.name in shapes:
            shape = onnx.numpy_helper.to_array(tensor).copy()
            if shape[0] != 1:
                raise ValueError(f"Unexpected batch in {tensor.name}")
            shape[0] = batch
            tensor.CopyFrom(onnx.numpy_helper.from_array(shape, tensor.name))
            shapes.remove(tensor.name)
    if shapes:
        raise ValueError(f"Expected constant shape initializers: {shapes}")
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def samples(model, assets, limit=max(BATCHES)):
    import numpy as np
    from PIL import Image

    if model == "perch-v2":
        clips = []
        sources = []
        clips_per_source = {"bird.mp3": 3, "audio.mp3": 4, "combined.mp3": 1}
        for name, count in clips_per_source.items():
            if len(clips) >= limit:
                break
            verify_assets(assets, (name,))
            count = min(count, limit - len(clips))
            pcm = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    assets / name,
                    "-ac",
                    "1",
                    "-ar",
                    "32000",
                    "-f",
                    "f32le",
                    "-",
                ]
            )
            clips.extend(
                np.frombuffer(pcm, dtype="<f4", count=count * 160000).reshape(
                    count, 160000
                )
            )
            sources.extend(f"{name} @ {i * 5}s" for i in range(count))
        return np.stack(clips), sources
    names = list(PHOTOS[:limit])
    verify_assets(assets, names)
    side = {"dinov3-vits16": 224, SPECIESNET: 480, "yolo26n-seg": 640}[model]
    photos = []
    for name in names:
        with Image.open(assets / name) as image:
            photo = (
                np.asarray(
                    image.convert("RGB").resize((side, side), Image.Resampling.BICUBIC),
                    dtype=np.float32,
                )
                / 255
            )
        if model == "dinov3-vits16":
            photo = (
                photo - np.array([0.485, 0.456, 0.406], dtype=np.float32)
            ) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        photos.append(photo)
    # Preserve the original four inputs and use flipped views for batch 8.
    extra = limit - len(photos)
    photos.extend([photo[:, ::-1] for photo in photos[:extra]])
    names.extend([f"{name} (horizontal flip)" for name in names[:extra]])
    pixels = np.stack(photos)
    if model != SPECIESNET:
        pixels = pixels.transpose(0, 3, 1, 2)
    return np.ascontiguousarray(pixels), names


def link_or_copy(source, destination):
    """Stage a read-only asset. Never write through a link left by another run."""
    destination.unlink(missing_ok=True)
    try:
        destination.hardlink_to(source)
    except OSError:
        shutil.copyfile(source, destination)


def stage_text(path, batches, cache):
    from text_inputs import text_inputs

    verify_gemma(path)
    ids, mask, names = text_inputs(path, max(batches))
    sources = {}
    for batch in batches:
        folder = cache / str(batch)
        folder.mkdir(exist_ok=True, parents=True)
        (folder / "model.onnx").unlink(missing_ok=True)
        shutil.copyfile(path / "model.onnx", folder / "model.onnx")
        weights = folder / "model.onnx_data"
        link_or_copy(path / weights.name, weights)
        (folder / "input.bin").unlink(missing_ok=True)
        x, m = ids[:batch], mask[:batch]
        (folder / "input-shape.json").write_text(json.dumps(list(x.shape)))
        x.tofile(folder / "input-ids.bin")
        m.tofile(folder / "attention-mask.bin")
        sources[batch] = {
            "model_sha256": GEMMA_FILES["model.onnx"]["sha256"],
            "external_sha256": GEMMA_FILES[weights.name]["sha256"],
            "tokenizer_sha256": GEMMA_FILES["tokenizer.json"]["sha256"],
            "input_sha256": sha256(x.tobytes() + m.tobytes()).hexdigest(),
            "samples": names[:batch],
            "shape": list(x.shape),
            "inputs": ["input_ids", "attention_mask"],
            "tokens_per_passage": m.sum(axis=1).tolist(),
            "dtype": "int64",
        }

    def reference(batches=batches):
        import onnxruntime as rt

        opts = rt.SessionOptions()
        opts.intra_op_num_threads = THREADS
        ref = rt.InferenceSession(
            str(path / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        if [v.name for v in ref.get_inputs()] != ["input_ids", "attention_mask"]:
            raise ValueError("Unexpected text input names or order")
        expected = {
            b: ref.run(None, {"input_ids": ids[:b], "attention_mask": mask[:b]})
            for b in batches
        }
        return expected, [out.name for out in ref.get_outputs()]

    return sources, reference


def export_signature(blob):
    """Keep operator definitions, initializers, types and IR semantics in the pin."""
    import onnx

    model = onnx.load_from_string(blob)
    # Definitions outside GraphProto could change execution under the same
    # graph digest. This export only carries descriptive metadata alongside it.
    descriptive = {
        "producer_name",
        "producer_version",
        "domain",
        "model_version",
        "doc_string",
        "metadata_props",
    }
    if (
        {f.name for f, _ in model.ListFields()}
        - descriptive
        - {"graph", "ir_version", "opset_import"}
    ):
        raise ValueError("Unexpected ONNX model definitions outside GraphProto")
    return {
        "graph_sha256": sha256(
            model.graph.SerializeToString(deterministic=True)
        ).hexdigest(),
        "ir_version": model.ir_version,
        "opsets": sorted([o.domain, o.version] for o in model.opset_import),
    }


def stage(model, args, *, batches=None, cache=None, link=False):
    """Prepare the exact input bytes before deciding whether to run the CPU reference."""
    cache = cache or CACHE
    batches = BATCHES if batches is None else batches
    if model == GEMMA:
        return stage_text(args.text, batches, cache)

    path = args.yolo if model == "yolo26n-seg" else args.models / f"{model}.onnx"
    exported = model == "yolo26n-seg"
    # Hard-link a pinned graph without reading it into a Python
    # bytes object or writing another copy for every batch.
    data = path if link and not exported else path.read_bytes()
    if not exported:
        digest = file_digest(data) if isinstance(data, Path) else sha256(data).hexdigest()
        if digest != PINNED_MODELS[model]["sha256"]:
            raise ValueError(f"{path.name} differs from study.json")
    x, names = samples(model, args.assets, max(batches))
    sources = {}
    for batch in batches:
        folder = cache / str(batch)
        folder.mkdir(exist_ok=True, parents=True)
        graph = specialize(data, batch) if exported else data
        destination = folder / "model.onnx"
        if isinstance(graph, Path):
            link_or_copy(graph, destination)
        else:
            destination.unlink(missing_ok=True)
            destination.write_bytes(graph)
        (folder / "input-shape.json").write_text(json.dumps(list(x[:batch].shape)))
        for filename in ("input-ids.bin", "attention-mask.bin", "model.onnx_data"):
            (folder / filename).unlink(missing_ok=True)
        x[:batch].tofile(folder / "input.bin")
        sources[batch] = {
            "model_sha256": sha256(graph).hexdigest() if exported else digest,
            "input_sha256": sha256(x[:batch].tobytes()).hexdigest(),
            "samples": names[:batch],
            "shape": list(x[:batch].shape),
        }
        if exported:
            sources[batch].update(export_signature(graph))

    def reference(batches=batches):
        import numpy as np
        import onnxruntime as rt

        opts = rt.SessionOptions()
        opts.intra_op_num_threads = THREADS
        ref = rt.InferenceSession(data, opts, providers=["CPUExecutionProvider"])

        single = [
            ref.run(None, {ref.get_inputs()[0].name: sample[None]})
            for sample in x[: max(batches)]
        ]
        expected = {
            b: [np.concatenate(parts) for parts in zip(*single[:b])] for b in batches
        }
        return expected, [out.name for out in ref.get_outputs()]

    return sources, reference


def prepare(model, args, *, batches=None, cache=None):
    import quick

    sources, answers = quick.prepare("suite", model, batches or BATCHES, cache or CACHE, None,
                                     paths=args, references=quick.reference_dir("suite", model))
    names = [name for name, _ in next(iter(answers.values()))]
    expected = {b: [x for _, x in rows] for b, rows in answers.items()}
    return sources, expected, names


class UnsupportedGpu(RuntimeError):
    """ONNX Runtime refused GPU-only execution at session creation."""


def launch(
    model, binary, batch, backend, mode, runs, save=False, *, asan=None,
    cache=CACHE, warmup=WARMUP, webgpu=None, profile=False, require_joint=True, control=False,
    shader_cache=None, webgpu_defaults=False, sequential=False,
):
    env = runner_env()
    if asan:
        env["PATH"] = str(asan.parent) + os.pathsep + env["PATH"]
        # The heap pass counts requests. Stack traces would dominate its cost.
        env["ASAN_OPTIONS"] = "malloc_context_size=1"
        env.pop("ASAN_WIN_CONTINUE_ON_INTERCEPTION_FAILURE", None)
    # Isolate test shader caches from a full desktop driver cache. Both
    # runners inherit this path, including the accuracy pass that primes it.
    shader_cache = shader_cache or cache / "shader-cache"
    shader_cache.mkdir(exist_ok=True, parents=True)
    env["__GL_SHADER_DISK_CACHE_PATH"] = str(shader_cache)
    env["BENCH_WARMUP"] = str(1 if save and mode != "memory" else warmup)
    folder = cache / str(batch)
    if sequential and binary.name.startswith("ort-"):
        env["ORT_SEQUENTIAL"] = "1"
    if backend == "wgpu" and binary.name.startswith("ort-"):
        if webgpu_defaults:
            env["ORT_WEBGPU_DEFAULTS"] = "1"
        if webgpu:
            env["ORT_WEBGPU_API"] = webgpu
    if profile and save and backend in ("wgpu", "cuda") and binary.name.startswith("ort-"):
        env["ORT_PROFILE_PATH"] = str(folder / "trace")
    if control:
        if not (save and backend == "cpu" and binary.name.startswith("ort-")):
            raise ValueError("Optimizer control requires an ORT CPU accuracy pass")
        env["ORT_CPU_NO_OPT"] = "1"
    if save:
        env["SAVE_OUTPUTS"] = "1"
        (folder / "outputs.json").unlink(missing_ok=True)
    result = subprocess.run(
        [binary, folder, backend, str(THREADS), str(runs), mode],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        if (save and backend == "wgpu" and binary.name.startswith("ort-")
                and webgpu_trace.ORT_CPU_REQUIRED in result.stderr):
            raise UnsupportedGpu(webgpu_trace.UNSUPPORTED)
        raise RuntimeError(f"{model} {result.args}: {result.stderr}")
    info = json.loads(result.stdout)
    if not valid_timing(info, runs):
        raise ValueError("Incomplete trial")
    if "ORT_PROFILE_PATH" in env:
        (trace,) = [line.removeprefix("profile=") for line in result.stderr.splitlines() if line.startswith("profile=")]
        info["profile"] = trace
    if "ORT_WEBGPU_DEFAULTS" in env:
        info["cpu_fallback_allowed"] = True
    if binary.name.startswith("steelix-"):
        (n,) = [int(line.removeprefix("execution_batch=")) for line in result.stderr.splitlines() if line.startswith("execution_batch=")]
        if require_joint and n != batch:
            raise ValueError("Expected native batch execution")
        info["execution_batch"] = n
    if asan:
        counts = info["allocation_counters"]["heap"]
        # Windows can load a DLL from the executable directory before PATH.
        counts["runtime_sha256"] = file_digest(Path(counts.pop("module")))
        if counts["runtime_sha256"] != file_digest(asan):
            raise ValueError("Unexpected ASan library loaded")
        counts["collector"] = heap_counts.COLLECTOR
        heap_counts.counts(counts, runs)
    return info, ort_build(result.stderr) if binary.name.startswith("ort-") else None


def min_cosine(x, y):
    import numpy as np

    norm = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    if np.any(norm == 0):
        raise ValueError("Unexpected empty vector")
    similarity = np.sum(x * y, axis=-1) / norm
    return float(np.clip(similarity.min(), -1.0, 1.0))


def vector_errors(actual, reference):
    """Apply the FP32 allowance to each vector, including padding positions."""
    import numpy as np

    x = actual.astype(np.float64)
    y = reference.astype(np.float64)

    def rms(a):
        return np.sqrt(np.mean(a * a, axis=-1))

    errors = rms(x - y)
    allowance = 1e-4 + 1e-4 * rms(y)
    return {
        "vectors": int(errors.size),
        "outside_vector_tolerance": int(np.count_nonzero(errors > allowance)),
        "max_vector_rms_error": float(errors.max()),
        "max_vector_error_fraction": float((errors / allowance).max()),
        "min_cosine": min_cosine(x, y),
    }


def check_options(model, batch, cache, source, names):
    options = dict(classification=model in (SPECIESNET, "magika", "silero-vad"), cache=cache)
    if model == "yolo26n-seg":
        options["detector"] = "segment"
    if model in other.MODELS and names[0] == "last_hidden_state":
        options["mask"] = other.pooling_mask(source, cache / str(batch))
    return options


def check(batch, expected, names, *, classification=False, cache=None, mask=None, detector=None):
    import numpy as np

    checks = []
    folder = (cache or CACHE) / str(batch)
    references = zip(names, expected[batch], strict=True)
    for (name, reference), actual in checked_outputs(folder, references):
        shape = list(actual.shape)
        if not np.isfinite(reference).all():
            raise ValueError(f"Non-finite reference for {name}")
        errors = np.abs(actual - reference)
        outside = ~np.isclose(actual, reference, rtol=1e-4, atol=1e-4)
        checks.append(
            {
                "name": name,
                "shape": shape,
                "max_abs": float(errors.max(initial=0)),
                "mean_abs": float(errors.mean(dtype=np.float64)) if errors.size else 0.,
                "outside_tolerance": int(outside.sum()),
                **(
                    vector_errors(actual, reference)
                    if name in ("last_hidden_state", "sentence_embedding")
                    and names[0] == "last_hidden_state"
                    else {}
                ),
            }
        )
        if detector and name == names[0]:
            from benchmark_models import dense_errors

            checks[-1].update(dense_errors(detector, actual, reference, outside))
        if (classification and name == names[0]) or name == "logits":
            def labels(x):
                return x >= .5 if x.shape[-1] == 1 else x.argmax(axis=-1)
            checks[-1]["changed_labels"] = int(np.count_nonzero(labels(actual) != labels(reference)))
        if mask is not None and name == "last_hidden_state":
            # Cosine is invariant to dividing each masked sum by its token count.
            pooled = (np.einsum("bs,bsh->bh", mask, x, dtype=np.float64) for x in (actual, reference))
            checks[-1]["min_pooled_cosine"] = min_cosine(*pooled)
        if name == "waveform":
            centered = (x - x.mean(axis=-1, keepdims=True, dtype=np.float64) for x in (actual, reference))
            checks[-1]["correlation"] = min_cosine(*centered)
    return checks


def routes(data, binaries, windows, backend, trial=0):
    """Rotate all three graphics paths so each goes first once."""
    api = "vulkan" if backend == "wgpu" and data["host"].get("ort_webgpu") == "Vulkan" else None
    paths = [(rt, binaries, api if rt == "ort" else None, data) for rt in RUNTIMES]
    if backend == "wgpu" and windows:
        paths.append(("ort", windows, "d3d12", data["windows_webgpu"]))
    start = trial % len(paths)
    return paths[start:] + paths[:start]


def suite_routes(data, binaries, windows, cuda, group, trial=None, batch_index=0):
    """Interleave CUDA without changing the order of the other graphics paths."""
    paths = [(group, *p) for p in routes(data, binaries, windows, group, trial or 0)]
    if cuda and group == "wgpu":
        # Check WGPU first to identify the adapter. Vary CUDA's position
        # across both trials and batches, including both ends of a round.
        index = len(paths) if trial is None else (trial + batch_index) % (len(paths) + 1)
        paths.insert(index, ("cuda", "steelix", cuda, None, data["cuda"]))
    # Apply the same decision to accuracy, profiling, timing, memory and heap passes.
    return [route for route in paths if not (
        ("ort_control" in data and route[1] == "ort")
        or ("steelix_control" in data and route[1] == "steelix" and route[0] != "cuda")
        or (route[0] == "cuda" and "revision" in data["cuda"])
    )]


def verify_device(host, runtime, backend, device):
    if backend == "cpu":
        return
    expected = (hardware_name(host["steelix_gpu"]) + " (CUDA)" if backend == "cuda"
                else host.setdefault(runtime + "_gpu", device))
    if device != expected:
        raise ValueError(f"Selected GPU changed during the comparison: expected {expected}, got {device}")


def webgpu_libraries(host):
    """The release folder can also contain unrelated CUDA and DirectML providers."""
    libraries = host["libraries"]
    if not host["platform"].startswith("Windows"):
        return libraries
    return {k: v for k, v in libraries.items() if k in ("webgpu_dawn.dll", "dxcompiler.dll")}


def restore_controls(data, saved, args, *, windows, other_study):
    """Keep a model's original controls, even when other models or Steelix change."""
    from copy import deepcopy
    import iteration_cache

    name = data["model"]
    iteration_cache.validate_control(
        saved, model=name, sources=data["inputs"], host=data["host"],
        dawn_vulkan=args.dawn_vulkan, windows=windows, other_study=other_study,
    )
    fields = ("graph_validation", "reference", "methodology", "onnx", "numpy", "pillow")
    if any(saved[k] != data[k] for k in fields):
        raise ValueError(f"{name} no longer matches the recorded inputs or settings")
    if not args.probe and data["binaries"].get("msvc-asan") != saved["binaries"].get("msvc-asan"):
        raise ValueError(f"{name} needs the same heap collector as the recorded comparison")

    original = {key: saved[key] for key in ("revision", "created_utc")}
    data["ort_control"] = saved.get("ort_control", original)
    data["ort_build"] = saved["ort_build"]
    for key in ("libraries", "ort_gpu", "ort_webgpu", "steelix_gpu"):
        if key in saved["host"]:
            data["host"][key] = saved["host"][key]
    data["binaries"].update({k: v for k, v in saved["binaries"].items() if k.startswith("ort-")})
    if windows:
        data["windows_webgpu"] = deepcopy(saved["windows_webgpu"])
    if "ort_cpu_no_opt" in saved:
        data["ort_cpu_no_opt"] = deepcopy(saved["ort_cpu_no_opt"])

    if not args.probe and data["binaries"] == saved["binaries"]:
        data["steelix_control"] = saved.get("steelix_control", original)
    for key in ("checks", "trials"):
        data[key] = [row for row in saved[key] if row["runtime"] == "ort" or "steelix_control" in data]
    if (not args.probe and "cuda" in data and "cuda" in saved
            and data["cuda"]["binaries"] == saved["cuda"]["binaries"]
            and data["cuda"]["precision"] == saved["cuda"]["precision"]
            and not any(k in os.environ for k in iteration_cache.ENVIRONMENT["cuda"])):
        import cuda_report

        cuda_report.cuda_metrics(saved)
        data["cuda"] = {**original, **deepcopy(saved["cuda"])}
    print(f"{name} · reusing ONNX Runtime controls from {data['ort_control']['revision'][:7]}", flush=True)


def measure(model, args, binaries, windows=None, cuda=None, *, baseline=None):
    """Keep the per-model staging area disposable, including traces and shader caches."""
    directory = other.ROOT if model in MANIFEST["other"]["models"] else CACHE
    directory.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory) as tmp:
        return _measure(model, args, binaries, windows, cuda, baseline, Path(tmp), directory)


def _measure(model, args, binaries, windows, cuda, baseline, cache, directory):
    import numpy as np
    import PIL
    import benchmark_ort_cuda as supplement
    from performance_gate import valid_outputs, validate_inputs

    import onnx

    spec = MANIFEST["other"]["models"].get(model)
    if spec:
        import quick

        batches = other.batches(model)
        sources, reference = other.prepare(model, batches, cache)
        answers = quick.cached_references(quick.reference_dir("other", model), model, sources, reference)
        names = [name for name, _ in answers[1]]
        expected = {b: [x for _, x in answers[b]] for b in batches}
        del reference, answers
        methods = dict.fromkeys(map(str, batches), "file_sha256")
    else:
        batches = BATCHES
        sources, expected, names = prepare(model, args, cache=cache)
        methods = validate_inputs(model, {str(b): v for b, v in sources.items()})
    sources = {str(b): v for b, v in sources.items()}
    if spec and windows:
        shapes = {b: [(n, list(x.shape)) for n, x in zip(names, expected[b], strict=True)] for b in batches}
        other.verify_signature(model, sources, shapes)

    def run(model, binary, batch, *args, **kw):
        fixed = bool(spec and spec.get("fixed") and batch > 1)
        info, version = launch(model, binary, batch, *args, cache=cache,
                               sequential=fixed, require_joint=not fixed, webgpu_defaults=True, **kw)
        if binary.name.startswith("ort-"):
            info["execution_batch"] = 1 if fixed else batch
        return info, version

    host = host_identity(None if baseline is not None else binaries["ort", "timing"].parent)
    host["libraries"] = webgpu_libraries(host)
    if args.dawn_vulkan:
        host["ort_webgpu"] = "Vulkan"
    data = {
        "model": model,
        "created_utc": datetime.now(UTC).isoformat(),
        "revision": command("git", "rev-parse", "HEAD"),
        "host": {
            **host,
            "rust": command("rustc", "-V"),
        },
        "inputs": sources,
        "graph_validation": methods,
        "reference": host["reference"],
        "onnx": onnx.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "methodology": {
            "repeats": TRIALS,
            "warmup": WARMUP,
            "runs": RUNS,
            "threads": THREADS,
            "batch_sizes": list(batches),
            "precision": "as exported" if spec else "FP32",
            "percentile": "nearest rank within trial, then median across trials",
        },
        "binaries": {
            f"{k}-{m}": file_digest(p)
            for (k, m), p in binaries.items() if k != "ort" or baseline is None
        },
        "checks": [],
        "trials": [],
    }
    if windows and baseline is None:
        libraries = webgpu_libraries(host_identity(windows["ort", "timing"].parent))
        if (not libraries.get("webgpu_dawn.dll")
                or libraries["webgpu_dawn.dll"] == host["libraries"]["webgpu_dawn.dll"]):
            raise ValueError("The packaged and Vulkan Dawn libraries must be separate")
        for (rt, mode), exe in windows.items():
            if rt == "ort" and file_digest(exe) != data["binaries"]["ort-" + mode]:
                raise ValueError("The two WebGPU paths need identical ONNX Runtime executables")
        data["windows_webgpu"] = dict(libraries=libraries, api="D3D12", checks=[], trials=[])
    # CUDA is a separate Steelix build. Keep the paired graphics path
    # rotation and both ONNX Runtime executables identical to an ordinary run.
    if cuda:
        from cuda_report import PRECISION

        data["cuda"] = dict(precision=PRECISION, checks=[], trials=[], binaries={
            f"{k}-{m}": file_digest(p) for (k, m), p in cuda.items()
        })
    progress = None
    if baseline is not None:
        restore_controls(data, baseline, args, windows=bool(windows), other_study=bool(spec))
    else:
        from iteration_cache import ControlProgress

        progress = ControlProgress(directory / f"{model}.pending.json.gz", data)

    unsupported = set()
    for batch in batches:
        options = check_options(model, batch, cache, sources[str(batch)], names)
        control = False
        for group in ("cpu", "wgpu"):
            paths = suite_routes(data, binaries, windows, cuda, group)
            for backend, runtime, runners, graphics, result in paths:
                check_row = dict(batch=batch, backend=backend, runtime=runtime)
                if graphics:
                    check_row["webgpu_api"] = graphics
                if runtime == "ort":
                    previous = next((r for r in result["checks"] if check_row.items() <= r.items()), None)
                    if previous is not None:
                        if "error" in previous:
                            unsupported.add((batch, backend, runtime, graphics))
                        elif spec and other.differs(previous["outputs"]):
                            control = True
                        continue
                try:
                    info, version = run(
                        model, runners[runtime, "timing"], batch, backend, "timing",
                        1, True, webgpu=graphics, profile=backend == "wgpu",
                    )
                except UnsupportedGpu as exc:
                    result["checks"].append(dict(check_row, error=str(exc)))
                    unsupported.add((batch, backend, runtime, graphics))
                    progress.save()
                    print(model, batch, graphics, exc, flush=True)
                    continue
                if (
                    runtime == "ort"
                    and data.setdefault("ort_build", version) != version
                ):
                    raise ValueError("ORT build changed during the comparison")
                verify_device(data["host"], runtime, backend, info["device"])
                checks = check(batch, expected, names, **options)
                if spec and other.differs(checks):
                    control = True
                print(
                    model,
                    batch,
                    backend,
                    runtime,
                    graphics or "",
                    "max", max(c["max_abs"] for c in checks),
                    "outside", sum(c["outside_tolerance"] for c in checks),
                    "changed labels", sum(c.get("changed_labels", 0) for c in checks),
                    flush=True,
                )
                check_row.update(outputs=checks, execution_batch=info["execution_batch"])
                if backend == "cuda":
                    check_row["device"] = info["device"]
                if "profile" in info:
                    check_row["cpu_fallback_allowed"] = info["cpu_fallback_allowed"]
                    webgpu_trace.consume(info["profile"], check_row, (model, batch, graphics))
                result["checks"].append(check_row)
                if not spec and not valid_outputs(model, batch, checks):
                    unmatched = checks[0].get("unmatched_anchors")
                    detail = f" ({unmatched} unmatched detector anchors)" if unmatched else ""
                    raise ValueError(f"{model} reference check failed{detail}")
                if runtime == "ort":
                    progress.save()
        if control and str(batch) not in data.get("ort_cpu_no_opt", {}):
            if baseline is not None:
                raise ValueError(f"{model} batch {batch} differs without a saved CPU optimizer control")
            info, version = run(model, binaries["ort", "timing"], batch, "cpu", "timing", 1, True, control=True)
            if version != data["ort_build"] or info["device"] != "CPU":
                raise ValueError("ORT optimizer control changed build or device")
            data.setdefault("ort_cpu_no_opt", {})[str(batch)] = check(batch, expected, names, **options)
            progress.save()
    if args.probe:
        return data
    del expected
    for batch_index, batch in enumerate(batches):
        for group in ("cpu", "wgpu"):
            passes = [("timing", RUNS)] * TRIALS + [
                ("memory", 40),
                ("allocations", 100),
            ]
            for trial, (mode, runs) in enumerate(passes):
                paths = suite_routes(data, binaries, windows, cuda, group, trial, batch_index)
                for backend, runtime, runners, graphics, result in paths:
                    if (batch, backend, runtime, graphics) in unsupported:
                        continue
                    trial_id = trial + 1 if mode == "timing" else 1
                    if runtime == "ort" and any(
                        (r["runtime"], r["backend"], r["batch"], r["mode"], r["trial"])
                        == (runtime, backend, batch, mode, trial_id) for r in result["trials"]
                    ):
                        continue
                    build_mode = "allocations" if mode == "allocations" else "timing"
                    def execute():
                        return run(model, runners[runtime, build_mode], batch, backend, mode, runs, webgpu=graphics)

                    if mode == "timing":
                        (record, version), activity = benchmark_load.run(execute, gpu=backend != "cpu")
                        benchmark_load.validate_activity(activity, gpu=backend != "cpu")
                        record["activity"] = activity
                    else:
                        record, version = execute()
                    if runtime == "ort" and data["ort_build"] != version:
                        raise ValueError("ORT build changed during the comparison")
                    verify_device(data["host"], runtime, backend, record["device"])
                    if mode == "allocations" and ("msvc", "asan") in binaries:
                        # Keep Rust and provider pool counts from the regular build.
                        # ASan uses a different heap and is run in its own process.
                        sample, build_id = run(
                            model,
                            runners[runtime, "heap"],
                            batch,
                            backend,
                            mode,
                            runs,
                            asan=binaries["msvc", "asan"],
                            webgpu=graphics,
                        )
                        if build_id != version or sample["device"] != record["device"]:
                            raise ValueError(
                                "Windows heap pass changed provider or device"
                            )
                        counts = sample["allocation_counters"]["heap"]
                        if counts["runtime_sha256"] != data["binaries"]["msvc-asan"]:
                            raise ValueError("ASan library changed during the comparison")
                        record["allocation_counters"]["heap"] = counts
                    record.update(
                        model=model,
                        runtime=runtime,
                        backend=backend,
                        batch=batch,
                        mode=mode,
                        trial=trial_id,
                    )
                    if graphics and backend == "wgpu":
                        record["webgpu_api"] = graphics
                    result["trials"].append(record)
                    print(
                        model,
                        batch,
                        backend,
                        runtime,
                        graphics or "",
                        mode,
                        round(record["elapsed_ns"] / runs / 1e6, 3),
                        flush=True,
                    )
                    if runtime == "ort":
                        progress.save()
    if progress is not None:
        if progress.original:
            data["ort_control"] = progress.original
        supplement.save(data, directory / f"{model}.json")
        progress.path.unlink(missing_ok=True)
    return data


def read_study(path):
    import gzip

    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def recorded_study(path, *, other_study=False):
    """Charting never needs a local executable, dataset, model runtime or driver."""
    data = read_study(path)
    if other_study or not any("cuda" in m for m in data["models"]):
        return data
    import benchmark_ort_cuda as supplement

    return supplement.complete_study(data, (supplement.PUBLISHED, *supplement.local_studies()))


def recorded_models(args, directory, names):
    """Look up controls by model, independently of the current list and its order."""
    import benchmark_ort_cuda as supplement

    published = ROOT / "docs/other.json.gz" if args.study == "other" else supplement.PUBLISHED
    # Missing history must never turn every known model into a new measurement.
    if not published.is_file():
        raise FileNotFoundError(f"Restore {published} before scheduling new models")
    saved = {}
    local = directory / RAW.name
    needed = set(names)
    for path in (published, local, local.with_suffix(".dev.json"), supplement.DEFAULT):
        if not needed or not path.is_file():
            continue
        models = read_study(path)["models"]
        if len({m["model"] for m in models}) != len(models):
            raise ValueError(f"Duplicate model in {path}")
        for model in models:
            name = model["model"]
            if name in needed:
                # Retain even a narrower record so missing providers never make an old model look new.
                saved.setdefault(name, model)
                if not args.windows_control or "windows_webgpu" in model:
                    saved[name] = model
                    needed.remove(name)
    for name in set(names) - saved.keys():
        path = directory / f"{name}.json"
        if path.is_file():
            saved[name] = read_study(path)
    return saved


def new_model_runners(args, binaries, saved):
    """Use the verified WebGPU executables only for newly added models."""
    suffix = ".exe" if os.name == "nt" else ""
    modes = [mode for runtime, mode in binaries if runtime == "steelix"]
    missing = "original ONNX Runtime WebGPU executables"
    for build_dir in (BUILD_CACHE, WEBGPU_BUILD_CACHE):
        release = build_dir / "release"
        paths = {("ort", m): release / f"ort-{m}{suffix}" for m in modes}
        if not all(p.is_file() and file_digest(p) == saved["binaries"].get(f"ort-{m}")
                   for (_, m), p in paths.items()):
            continue
        if (args.windows_control
                and webgpu_libraries(host_identity(release)) != saved["windows_webgpu"]["libraries"]):
            missing = "original packaged WebGPU libraries"
            continue
        break
    else:
        raise ValueError(f"New models need the {missing} from the recorded comparison")
    runners = {**binaries, **paths}
    windows = runners.copy() if args.windows_control else None
    if saved["host"].get("ort_webgpu") == "Vulkan":
        if not args.dawn_vulkan or file_digest(args.dawn_vulkan) != saved["host"]["libraries"]["webgpu_dawn.dll"]:
            raise ValueError("New models need the original --dawn-vulkan library")
    if args.dawn_vulkan:
        folder = vulkan_runners(release, args.dawn_vulkan, paths.values())
        runners.update({key: folder / path.name for key, path in paths.items()})
    return runners, windows


def same_inputs(data, args):
    """Check current graphs and feeds without evaluating the CPU reference."""
    import performance_gate as gate

    CACHE.mkdir(parents=True, exist_ok=True)
    for model in data["models"]:
        name = model["model"]
        with TemporaryDirectory(dir=CACHE) as tmp:
            sources, _ = stage(name, args, cache=Path(tmp), link=True)
            inputs = {str(b): row for b, row in sources.items()}
            gate.validate_inputs(name, inputs)
            if inputs != model["inputs"]:
                return False
    return True


def paired_study(args, binaries, windows, cuda):
    """Reuse the complete paired study only when the live run would measure the same work."""
    import benchmark_ort_cuda as supplement
    import iteration_cache
    import performance_gate as gate
    import performance_report as report

    ort = binaries.get(("ort", "timing"))
    host = host_identity(ort.parent if ort else None)
    for path in (RAW, RAW.with_suffix(".dev.json"), supplement.PUBLISHED, supplement.DEFAULT):
        if not path.is_file():
            continue
        data = read_study(path)
        if not iteration_cache.matches_comparison(
            data, binaries=binaries, windows=windows, cuda=cuda, host=host, dawn_vulkan=args.dawn_vulkan,
        ):
            continue
        # A match must have every trial, reference check, control and correctly labelled batch.
        first = data["models"][0]
        for model in data["models"]:
            gate.validate_protocol(model)
            gate.validate_build(model, first)
        report.collect(data, pinned=bool(windows))
        if cuda:
            import cuda_report

            cuda_report.collect(data)
        if same_inputs(data, args):
            print(f"Reusing paired measurements from {first['revision'][:7]} ({path})")
            return supplement.restore_study(data, (supplement.PUBLISHED, supplement.DEFAULT)) if cuda else data
    return None


def finish_study(result, output, *, cuda, windows, existing=False):
    """Keep accepted controls through interruptions. Only missing new batches can run."""
    import benchmark_ort_cuda as supplement

    development = output.with_suffix(".dev.json")
    if cuda:
        result = supplement.recorded_controls(
            result, [m["model"] for m in result["models"]], BATCHES,
            (supplement.PUBLISHED, supplement.DEFAULT, output, development),
        )
    missing = [m["model"] for m in result["models"]
               if cuda and not supplement.covers(result, [m["model"]], BATCHES)]
    if not existing or (missing and windows):
        # Keep the broader local study intact. Its new models may have no published controls yet.
        if output.is_file() and not (cuda and windows):
            previous = read_study(output)
            if any(("cuda" in m and not cuda) or ("windows_webgpu" in m and not windows)
                   for m in previous["models"]):
                output = development
        output.parent.mkdir(exist_ok=True, parents=True)
        supplement.save(result, output)
    if missing and windows:
        result = supplement.measure(result, None, output, missing)
    if missing and not windows:
        # A development comparison can omit a partial supplemental series.
        # Its accepted measurements remain in the local archive.
        return supplement.without_cuda(result)
    return result


def collect_measurements(args, directory):
    """Only explicit measurement and accuracy checks enter this path."""
    models = tuple(MANIFEST["other"]["models"]) if args.study == "other" else MODELS
    saved = recorded_models(args, directory, models)
    if not saved:
        raise ValueError("No previous controls found for this comparison")
    first = next(iter(saved.values()))
    new = [name for name in models if name not in saved]
    if new and "windows_webgpu" in first and not args.windows_control:
        # Record both WebGPU paths together once, even in a local development report.
        args = argparse.Namespace(**{**vars(args), "windows_control": True})
    if args.dawn_vulkan:
        os.environ["WGPU_BACKEND"] = "vulkan"
    elif first["host"].get("wgpu_backend"):
        os.environ.setdefault("WGPU_BACKEND", first["host"]["wgpu_backend"])
    cuda = build(timing_only=args.probe, cuda=True) if args.cuda else None
    binaries = build(timing_only=args.probe, steelix_only=True)
    windows = binaries.copy() if args.windows_control else None
    if not args.probe and args.study == "suite":
        existing = paired_study(args, binaries, windows, cuda)
        if existing is not None:
            return finish_study(existing, directory / RAW.name, cuda=cuda, windows=windows, existing=True)

    if new:
        print(f"New ONNX Runtime controls for {', '.join(new)}")
        fresh = new_model_runners(args, binaries, first)
    result = {
        "schema": "steelix-inference-comparison-v3" if windows else "steelix-inference-comparison-v2",
        "models": [],
    }
    for name in models:
        main, stock = fresh if name in new else (binaries, windows)
        result["models"].append(measure(name, args, main, stock, cuda, baseline=saved.get(name)))
    if args.probe:
        return result
    return finish_study(result, directory / RAW.name, cuda=cuda, windows=windows)


def preserves_ort_controls(previous, current):
    """Keep archived ONNX Runtime evidence intact when a Steelix report is published."""
    for key in ("inputs", "graph_validation", "reference", "onnx", "numpy", "pillow", "methodology",
                "ort_build", "ort_cpu_no_opt", "windows_webgpu", "ort_cuda"):
        if key in previous and previous[key] != current.get(key):
            return False

    def evidence(model):
        host = {k: v for k, v in model["host"].items() if k not in ("rust", "steelix_gpu")}
        binaries = {k: v for k, v in model["binaries"].items() if k.startswith("ort-") or k == "msvc-asan"}
        checks = [row for row in model["checks"] if row["runtime"] == "ort"]
        trials = [row for row in model["trials"] if row["runtime"] == "ort"]
        return host, binaries, checks, trials

    old = previous.get("ort_control", previous)
    new = current.get("ort_control", current)
    if old["created_utc"] != new["created_utc"]:
        return False
    # A standalone redraw may change the report revision without changing any control.
    if ("ort_control" in previous or "ort_control" in current) and old["revision"] != new["revision"]:
        return False
    return evidence(previous) == evidence(current)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw comparison charts from recorded measurements.")
    parser.add_argument("selected", nargs="*", help="README models to compare, default is the full report")
    parser.add_argument("--batches", nargs="+", type=int, choices=BATCHES, help="Limit the selected model comparison")
    parser.add_argument("--study", choices=("suite", "other"), default="suite")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--render", type=Path, help="Use a specific study JSON instead of the published one")
    action.add_argument("--measure", action="store_true", help="Check the current release build and measure missing comparisons")
    action.add_argument("--probe", action="store_true", help="Run the output checks only")
    parser.add_argument("--cuda", action="store_true", help="Require Steelix CUDA on the five-model suite")
    parser.add_argument("--windows-control", action="store_true", help="Include the packaged Direct3D 12 control")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--dawn-vulkan", type=Path, help="Windows Vulkan build of webgpu_dawn.dll")
    parser.add_argument("--text", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--yolo", type=Path)
    args = parser.parse_args(argv)
    other_study = args.study == "other"
    selection = args.selected or args.batches
    live = args.measure or args.probe
    if selection and (other_study or live):
        parser.error("Choose individual models and batches for the README comparison only")
    if unknown := set(args.selected) - set(MODELS):
        parser.error(f"Unknown README models: {sorted(unknown)}")
    if args.cuda and other_study:
        parser.error("--cuda requires --study suite")
    if not live and any((args.assets, args.text, args.models, args.yolo)):
        parser.error("Custom input files require --measure or --probe")

    from performance_report import compare_models, publish

    directory = other.ROOT if other_study else CACHE
    docs = ROOT / "docs"
    if live:
        if args.windows_control and os.name != "nt":
            parser.error("--windows-control requires Windows for measurements")
        args.assets = args.assets or ASSETS
        args.text = args.text or GEMMA_DIR
        args.models = args.models or DIRECTORY / "models"
        args.yolo = args.yolo or SUITE / "yolo26n-seg.onnx"
        result = collect_measurements(args, directory)
        if args.probe:
            failed = [m["model"] for m in result["models"] if m.get("ort_cpu_no_opt")]
            if failed:
                raise SystemExit("Output differences on " + ", ".join(failed))
            return 0
    else:
        path = args.render or docs / ("other.json.gz" if other_study else "performance-comparison.json")
        result = recorded_study(path, other_study=other_study)
        if args.cuda and any("cuda" not in m for m in result["models"]):
            parser.error("The selected comparison has no complete Steelix CUDA series")
        if args.windows_control and any("windows_webgpu" not in m for m in result["models"]):
            parser.error("The selected comparison has no complete Windows control")
        if args.dawn_vulkan:
            digest = file_digest(args.dawn_vulkan)
            if any(m["host"].get("ort_webgpu") != "Vulkan" or
                   m["host"]["libraries"].get("webgpu_dawn.dll") != digest for m in result["models"]):
                parser.error("The requested Vulkan library differs from the comparison. Use --measure for a new build.")
        first = result["models"][0]
        print(f"Using recorded comparison from {first['revision'][:7]} ({path})")
        if selection:
            compare_models(result, args.selected or MODELS, args.batches or BATCHES, CACHE / "comparison.csv")
            return 0

    # Development measurements must never replace a more complete publication.
    final = not live or args.windows_control
    if final and (live or args.render):
        current = docs / ("other.json.gz" if other_study else "performance-comparison.json")
        if current.exists():
            previous = read_study(current)["models"]
            fresh = {m["model"]: m for m in result["models"]}
            for old in previous:
                name = old["model"]
                new = fresh.get(name)
                if (new is None or ("cuda" in old and "cuda" not in new)
                        or not preserves_ort_controls(old, new)):
                    print(f"Keeping the published comparison. {name} has missing or changed results.")
                    final = False
                    break
    out = docs if final else directory / "report"
    publish(result, out, other=other_study, pinned=final)
    print(out / ("other.md" if other_study else "performance-comparison.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
