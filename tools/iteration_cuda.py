"""The non-README Steelix CUDA study. Consume recorded controls only."""
from collections import Counter
from datetime import UTC, datetime
from math import isfinite, prod
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import benchmark_ort_cuda as cuda
import benchmark_performance as suite
import cuda_study_native as native
from cuda_report import recorded_precision
import iteration_cache as cache
import iteration_cases as cases
import performance_report as report
import quick
import study

ARCHIVE = study.ROOT / "docs/steelix-cuda.json.gz"
LOCAL = study.DATA / "steelix-cuda"
SCHEMA = "steelix-cuda-v1"
SOURCES = ("hub", "ultralytics", "other")
UNSUPPORTED = ("CUDA does not support ", "backend does not support data-dependent shapes",
               "unsupported dynamic CUDA operation ", "unsupported CUDA operation ",
               "unsupported CUDA loop operation ", "unsupported operator ", "tensor exceeds storage limit")


def runners(args, anchor, host_settings):
    folder = args.diagnostics or suite.BUILD_CACHE / "release"
    files = {f"steelix-{k}": (folder / f"steelix-cuda-{k}.exe").resolve(strict=True)
             for k in ("timing", "allocations", "heap")}
    files["msvc-asan"] = suite.heap_counts.runtime()
    if not files["msvc-asan"]:
        raise ValueError("Missing MSVC ASan runtime")
    stamps = {k: cuda.runner_stamp(f) for k, f in files.items()}
    hashes = {k: study.digest(f) for k, f in files.items()}
    if len(set(hashes.values())) != len(files):
        raise ValueError("Expected distinct timing, allocation and heap executables")
    host = host_settings("cuda")
    if (host["environment"] or host["steelix_gpu"] != anchor["host"]["ort_gpu"]
            or any(host[k] != anchor["host"][k] for k in cache.HOST_FIELDS)):
        raise ValueError("Use the original host, driver, GPU, reference and thread settings")
    precision = None
    if hashes == anchor["cuda"]["binaries"]:
        precision = recorded_precision(anchor["cuda"])
        revision = report.provenance(anchor, "cuda")["revision"]
    elif folder.resolve() == (suite.BUILD_CACHE / "release").resolve():
        raise ValueError("The original benchmark runners differ from the published CUDA build")
    elif args.revision:
        revision = suite.command("git", "rev-parse", "--verify", args.revision + "^{commit}")
    else:
        raise ValueError("Specify --revision for the supplied Steelix CUDA executables")
    return SimpleNamespace(files=files, stamps=stamps, hashes=hashes, host=host, revision=revision,
                           precision=precision)


def stage(src, name, batch, assets, folder, control, *, need_answer=True):
    refs = quick.reference_dir(src, name)
    reference = refs / str(batch) / f"{name}.ort-cpu.npz"
    if need_answer and (not reference.is_file() or study.digest(reference) != control["check"]["reference_sha256"]):
        raise ValueError(f"Missing or changed CPU reference at {reference}")
    inputs, _ = quick.stage(src, name, (batch,), folder, assets)
    if inputs[batch] != control["inputs"]:
        raise ValueError("Graph or feed differs from the CUDA control")
    if need_answer:
        return quick.cached_references(refs, name, inputs, None)[batch]


def accuracy(src, name, batch, check, inputs):
    """Apply the same output rules to fresh, interrupted and archived measurements."""
    cases._validate_outputs(src, name, check)
    outputs = check["outputs"]
    outside = [o.get("outside_tolerance", o.get("outside")) for o in outputs]
    if (len({o["name"] for o in outputs}) != len(outputs)
            or any(not o["name"] or not isinstance(o["shape"], list)
                   or any(type(d) is not int or d < 0 for d in o["shape"])
                   or type(n) is not int or not 0 <= n <= prod(o["shape"])
                   or not isfinite(o["max_abs"]) or o["max_abs"] < 0
                   or src == "other" and not cases.other.valid_metrics(name, batch, o)
                   for o, n in zip(outputs, outside))):
        raise ValueError(f"Incomplete output checks for {src}/{name}")
    if src == "ultralytics":
        cases.records.validate_outputs(outputs, batch, inputs["task"])
        failed = any(outside) or any(quick.accuracy.decision_changes(o) for o in outputs)
    elif src == "hub" and name not in study.PROFILE_MODELS:
        for o in outputs:
            if o["shape"][1:] == [300, 6]:
                counts = ("outside_rows", "rows_above_0.001", "threshold_crossings", "rows_outside_above_0.001")
                if (o["shape"][0] != batch or any(type(o.get(k)) is not int or not 0 <= o[k] <= batch * 300
                                                 for k in counts)
                        or o["threshold_crossings"] > o["rows_above_0.001"]
                        or o["rows_outside_above_0.001"] > min(o["outside_rows"], o["rows_above_0.001"])
                        or any(type(o.get(k)) not in (int, float) or not isfinite(o[k]) or o[k] < 0
                               for k in ("max_score_error", "highest_affected_score"))):
                    raise ValueError(f"Incomplete Hub detector check for {name}")
        failed = quick.hub.failed(check)
    else:
        failed = cases.other.differs(outputs)
    if check["outputs_valid"] == failed:
        raise ValueError(f"Recorded pass flag disagrees with saved output checks for {src}/{name}")
    return max(o["max_abs"] for o in outputs), sum(outside)


def _unsupported(reason):
    return isinstance(reason, str) and any(marker in reason.strip() for marker in UNSUPPORTED)


def verify_output(src, name, data, control):
    if "unsupported" in data:
        if (not _unsupported(data["unsupported"]) or data.get("trials") != []
                or {"check", "execution_batch", "memory", "allocations"} & data.keys()):
            raise ValueError(f"Conflicting unsupported record for {src}/{name}")
        return
    check = data["check"]
    accuracy(src, name, data["config"]["batch"], check, control["inputs"])
    signatures = [[(o["name"], o["shape"]) for o in c["outputs"]] for c in (check, control["check"])]
    if signatures[0] != signatures[1]:
        raise ValueError(f"Output signatures differ for {src}/{name}")


def verify_trials(config, rows, n):
    if (type(n) is not int or n < 1 or config["batch"] % n
            or config["study"] == "ultralytics" and n != config["batch"]
            or any(t["execution_batch"] != n or t.get("cpu_fallback_allowed")
                   or {"profile", "error", "webgpu_api"} & t.keys() for t in rows)):
        raise ValueError("Unexpected Steelix CUDA execution or profiling metadata")
    if rows:
        cache._validate_rows(config, rows, partial=True)


def check_origin(row, *, external=False):
    revision, created = row.get("revision"), row.get("created_utc")
    if (not isinstance(revision, str)
            or not (external and revision == "external" or re.fullmatch("[a-f0-9]{40}", revision))
            or not isinstance(created, str) or datetime.fromisoformat(created).tzinfo != UTC):
        raise ValueError("Invalid benchmark revision or UTC timestamp")


def origin(build):
    return dict(revision=build.revision, created_utc=datetime.now(UTC).isoformat())


def verify(key, case, data, control, host):
    """Reject changed links, inputs, hosts, binaries, probes and incomplete timing rows."""
    src, name, batch = key
    c, builds = data["config"], data["binaries"]
    expected = dict(schema=1, study=src, model=name, batch=batch, inputs=cache.key(case["inputs"]),
                    mode="timing", backend="cuda", binary=builds["steelix-timing"],
                    **{k: case[k] for k in ("runs", "warmup", "repeats")})
    machine = c["host"]
    if (any(c[k] != v for k, v in expected.items()) or machine["environment"]
            or machine["steelix_gpu"] != host["ort_gpu"] or any(machine[k] != host[k] for k in cache.HOST_FIELDS)
            or set(builds) != {"steelix-timing", "steelix-allocations", "steelix-heap", "msvc-asan"}
            or len(set(builds.values())) != 4 or any(not re.fullmatch("[a-f0-9]{64}", s)
                                                    for s in (*builds.values(), c["reference"]))):
        raise ValueError(f"Different Steelix case or build at {key}")
    if (not control or data["ort_sha256"] != cache.key(control) or data["ort_key"] != control["key"]
            or c["reference"] != control["check"]["reference_sha256"]
            or control.get("allocations", {}).get("asan_runtime_sha256", builds["msvc-asan"]) != builds["msvc-asan"]):
        raise ValueError(f"Different ONNX Runtime control at {key}")
    verify_measurements(key, data, control)


def verify_measurements(key, data, control):
    """Check trial, output and collector records from either archive format."""
    src, name, _ = key
    c, builds = data["config"], data["binaries"]
    check_origin(data)
    if isinstance(data, native.Case):
        for trial in data["trials"]:
            check_origin(trial["source"])
    if "reused_timing_trials" in data:
        reused = data["reused_timing_trials"]
        if type(reused) is not int or not 1 <= reused <= len(data["trials"]):
            raise ValueError(f"Invalid number of reused trials at {key}")
    if "timing_origin" in data:
        if data.get("reused_timing_trials") != c["repeats"]:
            raise ValueError(f"Expected a complete cached timing at {key}")
        check_origin(data["timing_origin"], external=True)
    for mode in ("memory", "allocations"):
        if {"revision", "created_utc"} & data.get(mode, {}).keys():
            check_origin(data[mode], external=True)
    if "heap_origin" in data:
        if "heap" not in data.get("allocations", {}).get("counters", {}):
            raise ValueError(f"No heap counters at {key}")
        check_origin(data["heap_origin"])
    verify_output(src, name, data, control)
    if "unsupported" in data:
        return
    verify_trials(c, data["trials"], data["execution_batch"])
    if "memory" in data:
        cuda.validate_memory(src, data["memory"], c["warmup"])
    if "allocations" in data:
        a = data["allocations"]
        counts = a["counters"]
        if not isinstance(counts, dict) or (a["runs"], a["warmup"]) != (cuda.ALLOCATION_RUNS[src], c["warmup"]):
            raise ValueError("Allocation protocol changed")
        cache.validate_counters(dict(memory=None, allocation_counters=counts))
        if "heap" in counts:
            sample = counts["heap"]
            if not isinstance(sample, dict) or sample.get("runtime_sha256") != builds["msvc-asan"]:
                raise ValueError("Changed ASan runtime")
            suite.heap_counts.counts(sample, a["runs"])


def reuse(data):
    """Import only exact iterate.py hits, retaining each collector's identity."""
    config = data["config"]
    src, batch = config["study"], config["batch"]
    directory = cache.ROOT / src / config["model"] / "cuda" / str(batch)
    previous = cache.cached(directory, config)
    prefix = previous["trials"] if previous else cache.progress(directory, config)

    def inherit(record):
        borrowed = dict(outputs_valid=record["passed"], outputs=record["outputs"])
        if data.setdefault("check", borrowed) != borrowed:
            raise ValueError(f"Cached output checks disagree at {directory}")

    rows = data["trials"]
    shared = min(len(rows), len(prefix))
    if rows[:shared] != prefix[:shared]:
        raise ValueError("Conflicting timing records in the iteration cache")
    if len(prefix) > len(rows):
        rows.extend(prefix[len(rows):])
        verify_trials(config, rows, data.setdefault("execution_batch", rows[0]["execution_batch"]))
        data["reused_timing_trials"] = len(prefix)
        if previous:
            data["timing_origin"] = {k: previous[k] for k in ("created_utc", "revision")}
            inherit(previous)
    for mode, runs in (("memory", cuda.MEMORY_RUNS[src]), ("allocations", cuda.ALLOCATION_RUNS[src])):
        if mode in data or mode == "allocations" and "check" not in data:
            continue
        sha = data["binaries"]["steelix-allocations"] if mode == "allocations" else config["binary"]
        record = cache.cached(directory, dict(config, mode=mode, runs=runs, repeats=1, binary=sha))
        if not record:
            continue
        row, = record["trials"]
        if data.setdefault("execution_batch", row["execution_batch"]) != row["execution_batch"]:
            raise ValueError("Execution batch changed across cached passes")
        counters = row["memory" if mode == "memory" else "allocation_counters"]
        if counters is None or mode == "allocations" and "heap" in counters:
            raise ValueError("Unexpected iteration counters")
        inherit(record)
        data[mode] = dict(runs=runs, warmup=config["warmup"], counters=counters,
                          revision=record["revision"], created_utc=record["created_utc"])


def measure(path, src, assets, control, build, checked_trial):
    check, method = control["check"], control["methodology"]
    name, batch, warm = check["model"], check["batch"], method["warmup"]
    if "allocations" in control and control["allocations"]["asan_runtime_sha256"] != build.hashes["msvc-asan"]:
        raise ValueError("Use the same ASan collector as the CUDA control")
    config = dict(schema=1, study=src, model=name, batch=batch, backend="cuda", host=build.host,
                  inputs=cache.key(control["inputs"]), reference=check["reference_sha256"],
                  mode="timing", runs=method["runs"], repeats=method["repeats"],
                  binary=build.hashes["steelix-timing"], warmup=warm)
    identity = dict(config=config, binaries=build.hashes, ort_key=control["key"], ort_sha256=cache.key(control))
    data = cache.read(path)
    if data is None:
        data = dict(identity, **origin(build), trials=[])
        if (policy := getattr(build, "precision", None)) is not None:
            data["precision"] = policy
    elif any(data[k] != v for k, v in identity.items()):
        raise ValueError(f"{path} belongs to a different study or build. Keep each sweep in a separate directory.")
    elif "check" not in data and "unsupported" not in data:
        raise ValueError(f"{path} has no verified output check")
    before = cache.key(data)
    if "unsupported" not in data:
        reuse(data)
    if "check" in data or "unsupported" in data:
        verify((src, name, batch), dict(method, inputs=control["inputs"]), data, control,
               dict(build.host, ort_gpu=build.host["steelix_gpu"]))
        if before != cache.key(data):
            cache.write(path, data)
        if "unsupported" in data:
            return data
    rows = data["trials"]
    count = cuda.ALLOCATION_RUNS[src]
    allocation = data.get("allocations", {})
    heap = allocation.get("counters", {}).get("heap")
    if heap and len(rows) == method["repeats"] and "memory" in data:
        return data

    def unchanged(runner, asan):
        for key in ((runner, "msvc-asan") if asan else (runner,)):
            if build.stamps[key] != cuda.runner_stamp(build.files[key]):
                raise ValueError("Steelix runner or collector changed during sweep")

    def launch(mode, runs, *, save=False, asan=False):
        runner = "steelix-heap" if asan else "steelix-" + ("allocations" if mode == "allocations" else "timing")
        unchanged(runner, asan)
        try:
            info, _ = suite.launch(name, build.files[runner], batch, "cuda", mode, runs, save=save,
                                   cache=folder, warmup=warm, require_joint=src == "ultralytics",
                                   asan=build.files["msvc-asan"] if asan else None)
        finally:
            unchanged(runner, asan)
        n = info["execution_batch"]
        if (info["device"] != build.host["steelix_gpu"] + " (CUDA)" or type(n) is not int or n < 1 or batch % n
                or data.setdefault("execution_batch", n) != n
                or (info["memory"] is not None) != (mode == "memory")
                or (info["allocation_counters"] is not None) != (mode == "allocations")):
            raise ValueError("Unexpected device, execution batch or counters")
        cache.validate_counters(info)
        return info

    with TemporaryDirectory(dir=study.DATA) as tmp:
        folder = Path(tmp)
        answers = stage(src, name, batch, assets, folder, control, need_answer="check" not in data)
        if "check" not in data:
            try:
                launch("timing", 1, save=True)
            except RuntimeError as err:
                reason = str(err).split(": Error: ", 1)[-1].strip()[:1500]
                if rows or not _unsupported(reason):
                    raise
                data["unsupported"] = reason
                cache.write(path, data)
                return data
            passed, outputs = quick.check(src, name, batch, folder, control["inputs"], answers)
            data["check"] = dict(outputs_valid=passed, outputs=outputs)
            verify_output(src, name, data, control)
            cache.write(path, data)
        del answers
        if "memory" not in data:
            runs = cuda.MEMORY_RUNS[src]
            data["memory"] = dict(runs=runs, warmup=warm, counters=launch("memory", runs)["memory"], **origin(build))
            cuda.validate_memory(src, data["memory"], warm)
            cache.write(path, data)
        if not allocation:
            counters = launch("allocations", count)["allocation_counters"]
            if "heap" in counters:
                raise ValueError("Unexpected heap counters in the plain allocation pass")
            allocation = data["allocations"] = dict(runs=count, warmup=warm, counters=counters, **origin(build))
            cache.write(path, data)
        if not heap:
            heap = launch("allocations", count, asan=True)["allocation_counters"]["heap"]
            if heap["runtime_sha256"] != build.hashes["msvc-asan"]:
                raise ValueError("Unexpected ASan runtime")
            allocation["counters"]["heap"] = heap
            data["heap_origin"] = origin(build)
            cache.write(path, data)
        while len(rows) < method["repeats"]:
            job = src, name, batch, "cuda"
            rows.append(checked_trial(job, "timing", len(rows) + 1,
                                      lambda: launch("timing", method["runs"]), quick=True))
            verify_trials(config, rows, data["execution_batch"])
            cache.write(path, data)
    return data


def complete(row):
    return bool(row) and ("unsupported" in row or
                          len(row["trials"]) == row["config"]["repeats"] and "memory" in row
                          and row.get("allocations", {}).get("counters", {}).get("heap") is not None)


def archived():
    data = cache.read(ARCHIVE)
    if data is None:
        return {}
    if data.get("schema") == native.SCHEMA:
        return native.index(data, cases.ARCHIVE)
    if data.get("schema") != SCHEMA or not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError("Incompatible Steelix CUDA archive")
    rows = {}
    for row in data["cases"]:
        cfg = row["config"]
        key = cfg["study"], cfg["model"], cfg["batch"]
        if key in rows or not complete(row):
            raise ValueError(f"Duplicate or unfinished archived case at {key}")
        rows[key] = row
    return rows


def resolve(selected, anchor, *, folder, published_controls=False):
    """Read both sides before running anything. A report passes folder=None."""
    cuda.validate_build(anchor, anchor["ort_cuda"])
    published = archived()
    controls = cases.controls(selected, anchor, None, plan=True,
                              archived_only=published_controls or folder is None)
    jobs = ((s, n, b) for (s, n), (_, batches) in selected.items() for b in batches)
    rows, builds, precision = {}, None, None
    for key, (src, name, control, check, reused) in zip(jobs, controls, strict=True):
        batch = key[2]
        if (src, name) != key[:2] or reused and check["batch"] != batch:
            raise ValueError(f"Unexpected CUDA control order for {key}")
        if control:
            check_origin(control)
            accuracy(src, name, batch, check, control["inputs"])
        row = published.get(key)
        if folder is not None:
            local = cache.read(folder / src / name / f"{batch}.json.gz")
            # Only ignore an earlier checkpoint if the native report imported
            # that exact file, including its original per-pass provenance.
            if isinstance(row, native.Case) and local and cache.key(local) == row["original_record"]:
                local = None
            if local is not None:
                if row is not None and row != local:
                    raise ValueError(f"Conflicting local and archived Steelix results for {key}")
                row = local
        if row is not None:
            if not control:
                raise ValueError(f"No matching ONNX Runtime CUDA control for {key}")
            if isinstance(row, native.Case):
                if row["ort_key"] != control["key"]:
                    raise ValueError(f"Different ONNX Runtime CUDA control for {key}")
                verify_measurements(key, row, control)
            else:
                verify(key, dict(inputs=control["inputs"], **control["methodology"]), row, control, anchor["host"])
            if builds is not None and builds != row["binaries"]:
                raise ValueError("Refusing to combine different Steelix CUDA builds")
            builds = row["binaries"]
            if builds == anchor.get("cuda", {}).get("binaries"):
                precision = recorded_precision(anchor["cuda"]) or precision
            label = recorded_precision(row)
            if label and precision and label != precision:
                raise ValueError("Conflicting Steelix CUDA precision for one build")
            precision = label or precision
        rows[key] = control, row
    return rows, builds


def archive(folder=None, *, partial=False):
    """Only publish whole cases linked to already published ONNX Runtime records."""
    selected = {}
    for source, name, batch in sorted(cases.catalog(SOURCES)):
        selected.setdefault((source, name), (None, []))[1].append(batch)
    anchor = suite.read_study(cache.PUBLISHED)["models"][0]
    rows, _ = resolve(selected, anchor, folder=LOCAL if folder is None else folder, published_controls=True)
    done = {k: row for k, (_, row) in rows.items() if complete(row)}
    previous = archived()
    if not done or not partial and len(done) != len(rows):
        raise ValueError(f"Incomplete Steelix CUDA study, {len(done)} of {len(rows)} cases")
    if any(done.get(k) != row for k, row in previous.items()):
        raise ValueError("Refusing to change an archived measurement")
    if done != previous:
        if any(isinstance(row, native.Case) for row in previous.values()):
            raise ValueError("Keep the original standalone CUDA report intact")
        cache.write(ARCHIVE, dict(schema=SCHEMA, cases=list(done.values())))
    return len(done)


def run(args, selected, anchor, host_settings, checked_trial):
    selected = {k: v for k, v in selected.items() if k[0] in SOURCES}
    rows, builds = resolve(selected, anchor, folder=LOCAL)
    missing = sum(not control for control, _ in rows.values())
    pending = sum(not complete(row) for _, row in rows.values())
    if args.plan:
        print(f"Steelix CUDA | {len(rows)} cases | {len(rows)-pending} recorded | {pending} pending"
              f" | {missing} missing ONNX Runtime controls")
        return 0
    if missing:
        raise ValueError(f"Missing {missing} ONNX Runtime CUDA controls. Run --backend ort-cuda --plan first.")
    if pending or args.diagnostics:
        build = runners(args, anchor, host_settings)
        if builds is not None and build.hashes != builds:
            raise ValueError("CUDA runners differ from the recorded study")
    totals = Counter()
    ort_diffs = passed = 0
    for (src, name, batch), (control, row) in rows.items():
        if not complete(row):
            path = LOCAL / src / name / f"{batch}.json.gz"
            row = measure(path, src, selected[src, name][0], control, build, checked_trial)
        status = "unsupported"
        if "check" in row:
            status = "PASS" if row["check"]["outputs_valid"] else "DIFF"
        totals[status] += 1
        verified = control["check"]["outputs_valid"]
        ort_diffs += not verified
        passed += status == "PASS" and verified
        warning = "" if verified else " | ONNX Runtime CUDA DIFF"
        print(f"{src}/{name} batch {batch} | Steelix CUDA {status}{warning}", flush=True)
    print(f"{len(rows)} cases | {passed} passed both checks | {totals['DIFF']} Steelix CUDA DIFF"
          f" | {ort_diffs} ONNX Runtime CUDA DIFF | {totals['unsupported']} unsupported")
    return int(bool(totals["DIFF"] or totals["unsupported"]))
