"""Download whole mirror objects or just the pinned ONNX bytes of a public source."""
from email.utils import parsedate_to_datetime
from functools import cache
import http.client
import json
from pathlib import Path
import random
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.request

import certifi


def copy_object(stream, out, length=None, deadline=None):
    """Keep enough space for reports while four downloads can be writing."""
    before = out.tell()
    check_at = before
    while length is None or out.tell() - before < length:
        if deadline is not None and time.monotonic() >= deadline:
            raise RuntimeError("Download exceeded the one-hour transfer limit")
        if out.tell() >= check_at and hasattr(out, "name"):
            free = shutil.disk_usage(Path(out.name).parent).free
            if free < (64 << 20) + (0 if length is None else length - (out.tell() - before)):
                raise OSError("Insufficient free space in the model cache")
            check_at = out.tell() + (8 << 20)
        limit = 1 << 20 if length is None else min(1 << 20, length - (out.tell() - before))
        # read1 returns after a socket read so slow proxies cannot continually
        # extend a single large read past the transfer deadline.
        chunk = stream.read1(limit)
        if not chunk:
            break
        out.write(chunk)
    return out.tell() - before


def retry_delay(exc, attempt):
    delay = 2 ** attempt
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code < 500 and exc.code not in (408, 429):
            return None
        value = (exc.headers or {}).get("Retry-After")
        if value:
            try:
                hint = int(value) if value.isdecimal() else parsedate_to_datetime(value).timestamp() - time.time()
                delay = max(delay, hint)
            except (TypeError, ValueError, OverflowError, OSError):
                pass
    # Do not retry earlier than a long server-requested pause.
    if delay > 120:
        return None
    return delay + random.uniform(0, min(delay, 10))


@cache
def graph_sources():
    """Resolve by digest so model names and case selection cannot change a download."""
    tools = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    manifest = json.loads((tools / "study.json").read_bytes())
    return {spec["sha256"]: spec for spec in manifest["models"].values()
            if spec["source"].startswith("https://") and "length" in spec}


def transfer(source, out, sha):
    """Resume at the absolute source offset. The caller verifies the final graph hash."""
    public = isinstance(source, dict)
    if public:
        url, start, size = source["source"], source["offset"], source["length"]
    else:
        url, start, size = source, 0, graph_sources().get(sha, {}).get("length")
    # Keep enterprise roots from the host alongside the bundled public ones.
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    transferred = 0
    deadline = time.monotonic() + 3600
    for attempt in range(3):
        offset = start + out.tell()
        end = "" if size is None else start + size - 1
        headers = {"Range": f"bytes={offset}-{end}"} if offset or public else {}
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, context=context, timeout=120) as stream:
                if stream.status == 206:
                    if not stream.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError(f"Unexpected download range for {sha}")
                else:
                    # The server ignored Range. Skip the container header, then
                    # read only the graph, even if the package has a trailer.
                    out.seek(0)
                    out.truncate()
                    if start:
                        skipped = len(stream.read(start))
                        if skipped != start:
                            raise ConnectionError("Truncated model header")
                        transferred += skipped
                before = out.tell()
                declared = stream.headers.get("Content-Length")
                remaining = None if size is None else size - before
                if declared is not None and remaining is not None and not public and int(declared) > remaining:
                    raise ValueError(f"Oversized mirror object for {sha}")
                received = copy_object(stream, out, remaining, deadline)
                transferred += received
                expected = declared if remaining is None else remaining
                if expected is not None and received != int(expected):
                    raise ConnectionError("Server closed the connection early")
                if not public and remaining is not None and declared is None and stream.read(1):
                    raise ValueError(f"Oversized mirror object for {sha}")
                return transferred
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as exc:
            delay = None if attempt == 2 else retry_delay(exc, attempt)
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            if delay is None or time.monotonic() + delay >= deadline:
                reason = f"HTTP {exc.code}" if isinstance(exc, urllib.error.HTTPError) else type(exc).__name__
                raise RuntimeError(f"Download failed for {sha}: {reason}") from exc
            time.sleep(delay)
