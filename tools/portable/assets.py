"""Verified, content-addressed model mirror. No executable code comes from the mirror."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import ssl
import sys
import tempfile
import urllib.parse
import urllib.request

import certifi
import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def required(case):
    keys = ["graph", "external", "app"]
    if case["study"] != "hub":
        keys.append("feed")
    return {case[k] for k in keys if k in case}


def fetch(base, cache, sha):
    dest = cache / sha
    if dest.is_file() and digest(dest) == sha:
        return 0
    if not base:
        raise ValueError("No mirror configured. Supply --base-url or use --study smoke.")
    source = base.rstrip("/") + "/" + sha
    # Each transfer has a private temporary file, including concurrent invocations.
    if urllib.parse.urlsplit(base).scheme in ("https", "http"):
        context = ssl.create_default_context(cafile=certifi.where())
        stream = urllib.request.urlopen(source, context=context, timeout=120)
    else:
        stream = (Path(base) / sha).open("rb")
    with stream, tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
        tmp = Path(out.name)
        try:
            checksum = hashlib.sha256()
            while chunk := stream.read(1024 * 1024):
                checksum.update(chunk)
                out.write(chunk)
            size = out.tell()
            if not size or checksum.hexdigest() != sha:
                raise ValueError(f"SHA-256 mismatch for {sha}")
            out.close()
            tmp.replace(dest)
            return size
        finally:
            out.close()
            tmp.unlink(missing_ok=True)


def download(cases, base, cache):
    cache.mkdir(parents=True, exist_ok=True)
    ids = sorted(set().union(*(required(case) for case in cases)))
    total = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, size in enumerate(pool.map(lambda key: fetch(base, cache, key), ids), 1):
            total += size
            print(f"Verified {i}/{len(ids)} files", file=sys.stderr)
    return dict(files=len(ids), downloaded_bytes=total)


def link(src, dest):
    try:
        dest.hardlink_to(src)
    except OSError:
        shutil.copyfile(src, dest)


def stage(case, cache, work, bundled=None):
    work.mkdir(parents=True)
    shape = case["shape"]
    (work / "input-shape.json").write_text(json.dumps(shape))
    data = work / "input.bin"
    graph = work / "model.onnx"
    if bundled:
        link(bundled, graph)
        data.write_bytes(bytes.fromhex("0000803f00000040"))
        if digest(graph) != case["graph"]:
            raise ValueError("Damaged preflight graph")
    else:
        link(cache / case["graph"], graph)
        if case["study"] == "hub":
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
