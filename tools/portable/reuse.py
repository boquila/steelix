"""Persist finished worker calls before launching the next process.

The launcher revision and unrelated workers are deliberately absent from the
key. Each entry keeps its original date, worker and revision. SQLite commits
one pass at a time. Only CPU reference tensors need to survive a restart.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import zipfile

import numpy as np

from assets import digest
from benchmark_io import read_outputs, valid_timing


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def fingerprint(value):
    return sha256(encode(value)).hexdigest()


@contextmanager
def session(args):
    folder = args.cache / "measurements"
    folder.mkdir(parents=True, exist_ok=True)
    # The OS releases this lock even when the launcher is killed.
    with (folder / "active.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another benchmark is using this cache") from exc
        args.db = sqlite3.connect(folder / "passes.sqlite")
        try:
            args.db.execute("CREATE TABLE IF NOT EXISTS passes (id TEXT PRIMARY KEY, body BLOB, checksum TEXT)")
            args.db.execute("CREATE TABLE IF NOT EXISTS reports (digest TEXT PRIMARY KEY)")
            args.db.execute("CREATE TABLE IF NOT EXISTS recorded (id TEXT PRIMARY KEY)")
            args.reuse = {"saved": 0, "reused": 0}
            yield
        finally:
            args.db.close()


def load(args, key):
    row = args.db.execute("SELECT body, checksum FROM passes WHERE id=?", (key,)).fetchone()
    if row is None:
        if args.db.execute("SELECT 1 FROM recorded WHERE id=?", (key,)).fetchone():
            raise ValueError(f"Missing recorded pass {key}. Restore the measurements cache.")
        return None
    body, checksum = row
    if sha256(key.encode() + body).hexdigest() != checksum:
        raise ValueError(f"Damaged measurement {key}. Restore the cache from backup.")
    args.reuse["reused"] += 1
    return json.loads(body)


def save(args, key, record):
    body = encode(record)
    with args.db:
        args.db.execute("INSERT OR IGNORE INTO recorded VALUES (?)", (key,))
        args.db.execute("INSERT INTO passes VALUES (?,?,?)",
                        (key, body, sha256(key.encode() + body).hexdigest()))
    args.reuse["saved"] += 1


def reported_passes(value):
    """Refuse to silently repeat work when a report survives a lost cache."""
    if isinstance(value, dict):
        if "pass_id" in value:
            yield value["pass_id"]
        for child in value.values():
            yield from reported_passes(child)
    elif isinstance(value, list):
        for child in value:
            yield from reported_passes(child)


def require_passes(args, keys):
    """Stop before rewriting the only surviving copy of a partial measurement."""
    for key in keys:
        row = args.db.execute("SELECT body, checksum FROM passes WHERE id=?", (key,)).fetchone()
        if row is None or sha256(key.encode() + row[0]).hexdigest() != row[1]:
            raise ValueError(f"Missing or damaged measurement {key}. Restore the measurements cache.")


def remember(args, report):
    # A report copied or edited independently of this cache cannot attest to a run.
    with args.db:
        args.db.execute("INSERT OR IGNORE INTO reports VALUES (?)", (fingerprint(report),))


def confirmed(args, report):
    return args.db.execute("SELECT 1 FROM reports WHERE digest=?", (fingerprint(report),)).fetchone() is not None


def identity(args, exe, side):
    files = args.build["files_sha256"]
    path = exe.relative_to(args.bundle).as_posix()
    folder = path.split("/")[0]
    # The WebGPU and CUDA packages ship separate ORT builds. A change to
    # Dawn cannot invalidate CPU or CUDA numbers, even in a shared folder.
    deps = {}
    for name, value in files.items():
        parent, _, base = name.partition("/")
        if parent != folder or not base.endswith((".dll", ".dylib")) and ".so" not in base:
            continue
        if "dawn" in base and side not in ("ort-metal", "ort-vulkan", "ort-d3d12"):
            continue
        if side.startswith("steelix-") and ("onnxruntime" in base or "dawn" in base):
            continue
        deps[name] = value
    return dict(binary=files[path], libraries=deps)


def source(args, binaries):
    return dict(revision=args.build["revision"], created_utc=datetime.now(timezone.utc).isoformat(),
                binary_sha256=binaries["binary"], dependencies_sha256=fingerprint(binaries["libraries"]))


def run(invoke, case, side, mode, runs, warmup, work, args, policy, control, shader, verified=None,
        live_probe=False):
    import runner

    def validate_execution(data):
        if verified is not None:
            for field in runner.EXECUTION_FIELDS:
                if data.get(field) != verified.get(field):
                    raise ValueError(f"{side}: {field} changed during measurement")

    reference = side == "ort-cpu" and not control
    verify = mode == "verify"
    binaries = identity(args, runner.worker(side, mode, args), side)
    inputs = {k: v for k, v in case.items() if k not in ("app", "photo_feed")}
    if case["study"] == "local":
        # A renamed local file is still the same verified graph and input.
        inputs.pop("model")
    if verify and not reference and (task := runner.hub_detector(case)):
        inputs["detector_check"] = task
    key = fingerprint(dict(hardware=args.hardware, inputs=inputs, side=side, mode=mode,
                           trial="verify" if verify else args.trial, runs=runs, warmup=warmup,
                           threads=args.threads, policy=policy, control=control, binaries=binaries,
                           cpu_isa=args.cpu_isa if side == "steelix-cpu" else None,
                           asan=args.asan_sha256 if mode == "heap" else None,
                           reference=args.reference_hash if verify and not reference else None))
    record = load(args, key)
    if record is not None:
        if "unsupported" in record:
            raise runner.Unsupported(record["unsupported"])
        data = record["data"]
        if not valid_timing(data, runs):
            raise ValueError(f"Invalid saved {side} {mode} pass")
        validate_execution(data)
        policy.update(record["policy"])
        if verify and live_probe:
            # A prior success can't prove today's driver can start the worker.
            # Validate fresh tensors without replacing any recorded measurement.
            current = invoke(case, side, mode, runs, warmup, work, args, policy, control, shader)
            for field in runner.EXECUTION_FIELDS:
                if current.get(field) != data.get(field):
                    raise ValueError(f"{side}: {field} changed since the saved startup check")
            current["source"] = dict(source(args, binaries), live_probe=True)
            args.pending = None
            return current
        if verify:
            args.pending = (key, record, True)
        return data

    if key in getattr(args, "reported_passes", set()):
        raise ValueError(f"Previously recorded {side} {mode} pass is missing from the cache. "
                         "Restore the measurements directory to continue without repeating work.")
    try:
        data = invoke(case, side, mode, runs, warmup, work, args, policy, control, shader)
    except runner.Unsupported as exc:
        # A failed startup check, including a provider that placed no work on
        # the GPU, must not prevent a later live retry on the same host.
        if case["study"] != "smoke":
            save(args, key, dict(unsupported=str(exc), source=source(args, binaries)))
        raise
    validate_execution(data)
    data["source"] = dict(source(args, binaries), pass_id=key)
    if shader:
        data["shader_cache_bytes"] = sum(f.stat().st_size for f in shader.rglob("*") if f.is_file())
    record = dict(data=data, policy=policy.copy())
    if verify:
        # Store verification only after validating the worker's tensor files.
        args.pending = (key, record, False)
    else:
        save(args, key, record)
    return data


def outputs(work, args):
    key, record, saved = args.pending
    dest = args.cache / "measurements" / (key + ".npz")
    if saved:
        if digest(dest) != record["sha256"]:
            raise ValueError("Damaged ONNX Runtime CPU reference")
        with np.load(dest, allow_pickle=False) as arrays:
            values = {name: arrays[f"arr_{i}"] for i, name in enumerate(record["names"])}
    else:
        values = dict(read_outputs(work))
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            tmp = Path(out.name)
            try:
                np.savez_compressed(out, *values.values())
                out.close()
                tmp.replace(dest)
            finally:
                out.close()
                tmp.unlink(missing_ok=True)
        record.update(sha256=digest(dest), names=list(values))
        save(args, key, record)
    args.reference_hash = fingerprint([record["names"], record["sha256"]])
    return values


def errors(work, args, compare):
    if args.pending is None:
        return compare(dict(read_outputs(work)))
    key, record, saved = args.pending
    if not saved:
        record["errors"] = compare(dict(read_outputs(work)))
        save(args, key, record)
    return record["errors"]


def save_app(args, key, folder):
    dest = args.cache / "measurements" / (key + ".zip")
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.iterdir()):
            archive.write(path, path.name)
    return digest(dest)


def restore_app(args, key, folder, expected):
    dest = args.cache / "measurements" / (key + ".zip")
    if digest(dest) != expected:
        raise ValueError("Damaged application reference")
    with zipfile.ZipFile(dest) as archive:
        archive.extractall(folder)
