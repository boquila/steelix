"""Use the recorded inputs and trial counts for ONNX Runtime CUDA outside the README."""
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import benchmark_load
import benchmark_ort_cuda as cuda
import benchmark_performance as suite
from benchmark_io import valid_timing
import iteration_cache
import other
import point_cloud_report
import quick
import study
import webgpu_trace
from tools.ultralytics import records

ARCHIVE = study.ROOT / "docs/ort-cuda.json.gz"


def _hub():
    for name, model in suite.read_study(quick.hub.PUBLISHED).items():
        spec = study.MODELS[name]
        if any(model[k] != spec[k] for k in ("native", "sha256", "shape")):
            raise ValueError(f"{name} differs from study.json")
        for batch in study.BATCHES:
            row = model[f"ort-cpu-{batch}"]
            execution = row["execution_batch"]
            fallback = study.BROADCAST_ERROR.fullmatch(row.get("native_error", ""))
            if execution != (batch if model["native"] and not fallback else 1):
                raise ValueError(f"Unexpected execution batch for {name}")
            inputs = dict(model=name, sha256=model["sha256"], shape=[batch, *model["shape"][1:]],
                          input_sha256=model["input_sha256"][str(batch)])
            runs, = {len(t["latency_ns"]) for t in row["trials"]}
            yield name, batch, inputs, execution, runs, row["warmup"], len(row["trials"])


def _profiles(source):
    clouds = source == "hub"
    path = point_cloud_report.DATA if clouds else study.ROOT / "docs/other.json.gz"
    for model in suite.read_study(path)["models"]:
        name, method = model["model"], model["methodology"]
        checks = [r for r in model["checks"] if (r["runtime"], r["backend"]) == ("ort", "cpu")]
        if clouds:
            point_cloud_report.check_inputs(model, study.PROFILE_MODELS[name])
        else:
            signatures = {r["batch"]: [(o["name"], o["shape"]) for o in r["outputs"]] for r in checks}
            other.verify_signature(name, model["inputs"], signatures)
        for row in checks:
            batch = row["batch"]
            inputs = model["inputs"][str(batch)]
            execution = 1 if clouds else row["execution_batch"]
            if not clouds:
                spec = other.MODELS[name]
                if inputs["model_sha256"] != spec["sha256"] or execution != (1 if spec.get("fixed") else batch):
                    raise ValueError(f"{name} graph or execution batch differs from study.json")
            yield name, batch, inputs, execution, method["runs"], method["warmup"], method["repeats"]


def _ultralytics():
    groups = {}
    for row in suite.read_study(study.ROOT / "docs/ultralytics.json.gz")["rows"]:
        case = row["case"]
        if (case["backend"], case["mode"]) != ("ort-cpu", "timing"):
            continue
        records.validate_run(case, row["result"])
        key = case["model"], case["batch"]
        inputs = {k: case[k] for k in ("model", "batch", "task", "shape", "graph", "input")}
        fields = inputs, case["runs"], case["warmup"]
        previous, trials = groups.setdefault(key, (fields, []))
        if fields != previous or case["images"] != records.REVISION:
            raise ValueError(f"Changed Ultralytics timing inputs for {key}")
        trials.append(case["trial"])
    for (name, batch), ((inputs, runs, warmup), trials) in groups.items():
        if sorted(trials) != list(range(1, records.PASSES["timing"][0] + 1)):
            raise ValueError(f"Missing or duplicate Ultralytics trials for {name} batch {batch}")
        yield name, batch, inputs, batch, runs, warmup, len(trials)


@cache
def _published(source):
    if source not in ("hub", "other", "ultralytics"):
        raise ValueError(f"Unknown study {source}")
    cases = {}
    groups = [_ultralytics()] if source == "ultralytics" else [_profiles(source)]
    if source == "hub":
        groups.append(_hub())
    for group in groups:
        for name, batch, inputs, execution, runs, warmup, repeats in group:
            key = source, name, batch
            hashes = (inputs.get("sha256") or inputs.get("model_sha256") or inputs.get("graph"),
                      inputs.get("input_sha256") or inputs.get("input"))
            if (key in cases or execution not in (1, batch)
                    or not all(type(n) is int and n > 0 for n in (batch, execution, runs, warmup, repeats))
                    or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes)):
                raise ValueError(f"Invalid or duplicate published case {key}")
            cases[key] = dict(inputs=inputs, execution_batch=execution, runs=runs, warmup=warmup, repeats=repeats)
    return cases


def catalog(sources):
    """Keep only case metadata, and open only the requested studies."""
    return {key: case.copy() for source in dict.fromkeys(sources) for key, case in _published(source).items()}


def protocol(source, name, batch):
    """Prefer actual ORT execution, including a recorded serial broadcast fallback."""
    saved = _published(source).get((source, name, batch))
    if saved:
        return {k: v for k, v in saved.items() if k != "inputs"}
    if source == "ultralytics":
        repeats, runs, warmup = records.PASSES["timing"]
        return dict(execution_batch=batch, runs=runs, warmup=warmup, repeats=repeats)
    if source == "other":
        execution = 1 if other.MODELS[name].get("fixed") else batch
        return dict(execution_batch=execution, runs=suite.RUNS, warmup=suite.WARMUP, repeats=suite.TRIALS)
    if name in study.PROFILE_MODELS:
        return dict(execution_batch=1, runs=10, warmup=2, repeats=3)
    execution = batch if study.MODELS[name]["native"] else 1
    return dict(execution_batch=execution, runs=5, warmup=2, repeats=study.REPEATS)


def _identity(anchor):
    pinned = anchor["ort_cuda"]
    build = {k: pinned[k] for k in ("binary_sha256", "libraries", "device", "precision", "provider_options")}
    host = {k: anchor["host"][k] for k in (*iteration_cache.HOST_FIELDS, "ort_gpu")}
    return dict(schema="steelix-ort-cuda-v1", host=host, build=build, ort_build=pinned["ort_build"])


def _archived(identity):
    data = iteration_cache.read(ARCHIVE)
    if data is None:
        return {}
    rows = data.pop("cases", None)
    if data != identity or not isinstance(rows, list):
        raise ValueError(f"Incompatible ONNX Runtime CUDA archive {ARCHIVE}")
    index = {}
    for row in rows:
        key = row["study"], row["check"]["model"], row["check"]["batch"]
        if key in index or len(row["trials"]) != row["methodology"]["repeats"]:
            raise ValueError(f"Duplicate or incomplete archived CUDA control for {key}")
        index[key] = row
    return index


def archive(*, partial=False):
    """Publish checked cases without staging a graph or launching a runner."""
    models = suite.read_study(iteration_cache.PUBLISHED)["models"]
    cuda.validate(models)
    anchor = models[0]
    identity = _identity(anchor)
    selected = {}
    for source, name, batch in sorted(catalog(("hub", "ultralytics", "other"))):
        selected.setdefault((source, name), (None, []))[1].append(batch)
    completed = {}
    for source, name, series, check, reused in controls(selected, anchor, None, plan=True):
        if not reused:
            if not partial:
                raise ValueError(f"Incomplete CUDA controls for {source}/{name}")
            continue
        series.pop("warmup")  # Already stored in the original methodology.
        completed[source, name, check["batch"]] = series
    previous = _archived(identity)
    if not completed or not previous.keys() <= completed.keys():
        raise ValueError("Refusing to publish an empty archive or drop recorded CUDA controls")
    if completed != previous:
        iteration_cache.write(ARCHIVE, dict(identity, cases=list(completed.values())))
    return len(completed)


def _validate_outputs(source, name, check):
    outputs = check.get("outputs")
    if (type(check.get("outputs_valid")) is not bool or not isinstance(outputs, list)
            or not outputs or any(not isinstance(o, dict) or not o for o in outputs)):
        raise ValueError(f"Incomplete CUDA output check for {name}")
    if source == "hub" and name in study.PROFILE_MODELS:
        expected = study.PROFILE_MODELS[name]["outputs"]
        result = point_cloud_report.check_outputs(check, expected)
        if check["outputs_valid"] != (result == "matched"):
            raise ValueError(f"Inconsistent CUDA output check for {name}")


def controls(selected, anchor, runner, *, plan, diagnostics=None, archived_only=False):
    """Resolve local and published controls before staging only missing batches."""
    if archived_only and not plan:
        raise ValueError("An archived comparison cannot run a control")
    pinned = anchor["ort_cuda"]
    identity = _identity(anchor)
    archived = _archived(identity)
    build = identity["build"]
    key = cuda.digest([build, pinned["ort_build"], cuda.control_host(anchor)])
    published = catalog(source for source, _ in selected)

    @cache
    def collectors():
        return cuda.allocation_runners(diagnostics, anchor, runner)

    live = None
    for (source, name), (assets, batches) in selected.items():
        pending = {}
        for batch in batches:
            path = iteration_cache.ROOT / source / name / "ort-cuda" / f"{batch}.json.gz"
            original = archived.get((source, name, batch))
            saved = original if archived_only else iteration_cache.read(path)
            if original is not None and saved != original:
                # A local interruption may have left a strict prefix of these same trials.
                if saved is not None and saved != dict(original, trials=original["trials"][:len(saved["trials"])]):
                    raise ValueError(f"Conflicting local and archived CUDA controls at {path}")
                saved = original
            method = protocol(source, name, batch)
            inputs = published.get((source, name, batch), {}).get("inputs")
            if saved:
                check, trials = saved["check"], saved["trials"]
                inputs = inputs or saved["inputs"]
                token = cuda.digest([key, source, method, inputs])
                if (saved["key"] != cuda.digest([token, name, batch, check["reference_sha256"]])
                        or saved["inputs"] != inputs or saved["methodology"] != method
                        or any(saved[k] != pinned[k] for k in ("ort_build", "binary_sha256", "device"))
                        or len(trials) > method["repeats"] or check["execution_batch"] != method["execution_batch"]
                        or (saved["study"], check["model"], check["batch"]) != (source, name, batch)):
                    raise ValueError(f"Recorded CUDA control changed at {path}")
                if "memory" in saved:
                    cuda.validate_memory(source, saved["memory"], method["warmup"])
                if "allocations" in saved:
                    cuda.allocation_summary(source, saved["allocations"], method["warmup"],
                                            pinned["binary_sha256"], pending=not trials)
                webgpu_trace.validate(check, (source, name, batch), gpu=cuda.PROVIDER)
                _validate_outputs(source, name, check)
                for i, row in enumerate(trials, 1):
                    benchmark_load.validate_activity(row["activity"])
                    if (row.get("mode") != "timing" or "profile" in row or "error" in row
                            or type(row.get("trial")) is not int or row["trial"] != i
                            or not valid_timing(row, method["runs"])
                            or row.get("memory") is not None or row.get("allocation_counters") is not None
                            or (row["model"], row["batch"], row["backend"], row["runtime"]) != (name, batch, "cuda", "ort")
                            or row["device"] != "CUDA device 0" or row["execution_batch"] != method["execution_batch"]):
                        raise ValueError(f"Incomplete CUDA trial at {path}")
                if len(trials) == method["repeats"]:
                    yield source, name, dict(saved, warmup=method["warmup"]), check, True
                    continue
            if plan:
                yield source, name, None, None, False
            else:
                pending[batch] = path, method, inputs
        if not pending:
            continue
        if live is None:
            runner = runner.resolve(strict=True)
            stamp = cuda.runner_stamp(runner)
            live = cuda.identity(runner, anchor)
            if any(live[k] != v for k, v in build.items()):
                raise ValueError("ONNX Runtime CUDA runner or libraries changed")
        references = quick.reference_dir(source, name)
        iteration_cache.ROOT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=iteration_cache.ROOT) as tmp:
            folder = Path(tmp)
            cases, answers = quick.prepare(source, name, tuple(pending), folder, assets, references=references)
            for batch, (path, method, inputs) in pending.items():
                if inputs is not None and cases[batch] != inputs:
                    raise ValueError(f"Changed graph or inputs for {source}/{name} batch {batch}")
                record = dict(live, ort_build=pinned["ort_build"], created_utc=datetime.now(UTC).isoformat(),
                              warmup=method["warmup"], checks=[], trials=[])
                model = dict(model=name, methodology=method, inputs={str(batch): cases[batch]}, ort_cuda=record)
                reference = references / str(batch) / f"{name}.ort-cpu.npz"
                token = cuda.digest([key, source, method, cases[batch]])
                cuda.run_case(model, batch, runner, folder, answers[batch], reference, path, token,
                              source=source, stamp=stamp, diagnostics=collectors if diagnostics else None)
                yield source, name, record, record["checks"][0], False
