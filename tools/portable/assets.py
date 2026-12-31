"""Verified, content-addressed model mirror. No executable code comes from the mirror."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import http.client
from pathlib import Path
import shutil
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import certifi
import numpy as np

from catalog import SMOKE_INPUT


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
    if not base:
        issue = "SHA-256 mismatch" if dest.is_file() else "Missing file"
        raise ValueError(f"{issue} in cache for {sha}. No model mirror configured. "
                         "Set --base-url to a directory or HTTPS mirror, or run --study smoke offline.")
    remote = urllib.parse.urlsplit(base).scheme in ("https", "http")
    # A temporary file per transfer avoids cross-talk between concurrent invocations.
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
        tmp = Path(out.name)
        try:
            if remote:
                size = transfer(base.rstrip("/") + "/" + sha, out, sha)
            else:
                with (Path(base) / sha).open("rb") as stream:
                    shutil.copyfileobj(stream, out)
                size = out.tell()
            out.close()
            if not size or digest(tmp) != sha:
                raise ValueError(f"SHA-256 mismatch for {sha}")
            tmp.replace(dest)
            return size
        finally:
            out.close()
            tmp.unlink(missing_ok=True)


def transfer(source, out, sha):
    """Retry a broken connection from the last received byte if the server supports ranges."""
    context = ssl.create_default_context(cafile=certifi.where())
    transferred = 0
    for attempt in range(3):
        offset = out.tell()
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        request = urllib.request.Request(source, headers=headers)
        try:
            with urllib.request.urlopen(request, context=context, timeout=120) as stream:
                if stream.status == 206:
                    if not stream.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError(f"Unexpected download range for {sha}")
                else:
                    out.seek(0)
                    out.truncate()
                before = out.tell()
                while chunk := stream.read(1024 * 1024):
                    out.write(chunk)
                    transferred += len(chunk)
                length = stream.headers.get("Content-Length")
                if length is not None and out.tell() - before != int(length):
                    raise ConnectionError("Server closed the connection early")
                return transferred
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as exc:
            if attempt == 2 or (isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code != 429):
                raise RuntimeError(f"Download failed for {sha}: {exc}") from exc
            time.sleep(2**attempt)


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
