"""Verified, content-addressed model mirror. No executable code comes from the mirror."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import urllib.parse

import numpy as np

from catalog import SMOKE_INPUT
from sources import copy_object, graph_sources, transfer


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def required(case):
    keys = ["graph", "external", "app", "photo_feed"]
    if case["study"] != "hub":
        keys.append("feed")
    return {case[k] for k in keys if k in case}


def fetch(base, cache, sha):
    dest = cache / sha
    if dest.is_file() and digest(dest) == sha:
        return 0
    source = None if base else graph_sources().get(sha)
    if not base and not source:
        issue = "SHA-256 mismatch" if dest.is_file() else "Missing file"
        raise ValueError(f"{issue} in cache for {sha}. No model mirror configured. "
                         "Set --base-url to a directory or HTTPS mirror, or run --study smoke offline.")
    if base:
        url = urllib.parse.urlsplit(str(base))
        if url.scheme in ("https", "http"):
            if not url.hostname or url.fragment:
                raise ValueError("Expected a mirror URL with a host and no fragment")
            source = url._replace(path=url.path.rstrip("/") + "/" + sha).geturl()
        elif "://" in str(base):
            raise ValueError("Expected a local directory or HTTPS mirror")
    with tempfile.NamedTemporaryFile(dir=cache, prefix=f".steelix-download-{sha}-",
                                     suffix=".part", delete=False) as out:
        tmp = Path(out.name)
        try:
            if source:
                size = transfer(source, out, sha)
            else:
                with (Path(base) / sha).open("rb") as stream:
                    size = copy_object(stream, out)
            out.close()
            if not size or digest(tmp) != sha:
                raise ValueError(f"SHA-256 mismatch for {sha}")
            tmp.replace(dest)
            return size
        finally:
            out.close()
            tmp.unlink(missing_ok=True)


def download(cases, base, cache):
    cache.mkdir(parents=True, exist_ok=True)
    # reuse.session holds the exclusive cache lock. Only reclaim interrupted
    # transfers in our own namespace, never verified objects or user files.
    for path in cache.glob(".steelix-download-*.part"):
        if re.fullmatch(r"\.steelix-download-[0-9a-f]{64}-[a-z0-9_]+\.part", path.name) and path.is_file():
            path.unlink()
    ids = sorted(set().union(*(required(case) for case in cases)))
    sources = graph_sources()
    known = sum(sources[key]["length"] for key in ids if not (cache / key).exists()
                and isinstance(sources.get(key), dict))
    if known and shutil.disk_usage(cache).free < known + (64 << 20):
        raise OSError(f"Insufficient free space in cache for {known} bytes of model downloads")
    total = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(fetch, base, cache, key) for key in ids]
        try:
            for i, job in enumerate(as_completed(pending), 1):
                total += job.result()
                print(f"Verified {i}/{len(ids)} files", file=sys.stderr)
        finally:
            for job in pending:
                job.cancel()
    return dict(files=len(ids), downloaded_bytes=total)


def link(src, dest):
    try:
        dest.hardlink_to(src)
    except OSError:
        shutil.copyfile(src, dest)


def stage_named(case, source, work):
    """Unpack the exact byte stream hashed by other.prepare, with no executable metadata."""
    header = json.dumps(case["feeds"]).encode()
    widths = {"bool": 1, "i32": 4, "i64": 8, "f32": 4}
    with source.open("rb") as stream:
        if stream.read(len(header)) != header:
            raise ValueError("Named inputs do not match the catalog")
        (work / "inputs.json").write_bytes(header)
        for i, (name, dtype, shape) in enumerate(case["feeds"]):
            size = math.prod(shape) * widths[dtype]
            raw = stream.read(size)
            if len(raw) != size:
                raise ValueError(f"Truncated input {name}")
            (work / f"in{i}.bin").write_bytes(raw)
        if stream.read(1):
            raise ValueError("Unexpected trailing input bytes")


def stage(case, cache, work, bundled=None):
    work.mkdir(parents=True)
    graph = work / "model.onnx"
    link(bundled or cache / case["graph"], graph)
    if "feeds" in case:
        stage_named(case, cache / case["feed"], work)
        return
    if case["study"] == "clouds":
        (work / "unbatched").touch()
    shape = case["shape"]
    (work / "input-shape.json").write_text(json.dumps(shape))
    data = work / "input.bin"
    if bundled:
        data.write_bytes(SMOKE_INPUT)
        if digest(graph) != case["graph"]:
            raise ValueError("Damaged preflight graph")
    else:
        if case["study"] == "hub" and case["feed"] != case.get("photo_feed"):
            # Same seed and normalization as tools/benchmark_models.py.
            x = np.random.default_rng(42).random(shape, dtype=np.float32)
            if len(shape) == 2:
                x = x * 2 - 1
            x.tofile(data)
        elif "external" in case:
            link(cache / case["external"], work / "model.onnx_data")
            raw = (cache / case["feed"]).read_bytes()
            stride = math.prod(shape) * 8
            if len(raw) != stride * 2:
                raise ValueError("Invalid token feed")
            (work / "input-ids.bin").write_bytes(raw[:stride])
            (work / "attention-mask.bin").write_bytes(raw[stride:])
            return
        else:
            link(cache / case["feed"], data)
    if data.stat().st_size != 4 * math.prod(shape) or digest(data) != case["feed"]:
        raise ValueError("FP32 feed does not match the catalog")
