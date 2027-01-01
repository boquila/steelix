"""Download whole mirror objects or just the pinned ONNX bytes of a public source."""
from functools import cache
import http.client
import json
from pathlib import Path
import ssl
import sys
import time
import urllib.error
import urllib.request

import certifi


@cache
def graph_sources():
    """Resolve by digest so model names and case selection cannot change a download."""
    tools = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    manifest = json.loads((tools / "study.json").read_bytes())
    return {spec["sha256"]: spec for spec in manifest["models"].values()
            if spec["source"].startswith("https://") and "length" in spec}


def transfer(source, out, sha):
    """Resume at the absolute source offset. The caller verifies the final graph hash."""
    if isinstance(source, dict):
        url, start, size = source["source"], source["offset"], source["length"]
    else:
        url, start, size = source, 0, None
    context = ssl.create_default_context(cafile=certifi.where())
    transferred = 0
    for attempt in range(3):
        offset = start + out.tell()
        end = "" if size is None else start + size - 1
        headers = {"Range": f"bytes={offset}-{end}"} if offset or size is not None else {}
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
                while size is None or out.tell() < size:
                    limit = 1 << 20 if size is None else min(1 << 20, size - out.tell())
                    chunk = stream.read(limit)
                    if not chunk:
                        break
                    out.write(chunk)
                    transferred += len(chunk)
                expected = stream.headers.get("Content-Length") if size is None else size - before
                if expected is not None and out.tell() - before != int(expected):
                    raise ConnectionError("Server closed the connection early")
                return transferred
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as exc:
            if attempt == 2 or (isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code != 429):
                raise RuntimeError(f"Download failed for {sha}: {exc}") from exc
            time.sleep(2**attempt)
