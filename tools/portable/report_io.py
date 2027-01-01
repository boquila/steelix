"""Own a report path through final publication, independently of the worker cache."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import tempfile


class OutputError(OSError):
    """Report reservation or publication failed."""


_held = ContextVar("steelix_report", default=None)
_marker = b"steelix-bench output lock v1\n"


def _signature(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or not os.access(path, os.W_OK):
        raise OutputError(f"Expected a writable regular report file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _reserve(sidecar):
    # Keep the lock next to the report even when different users or services
    # have different temporary directories. Never open an existing file for writing.
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
    if os.name == "nt":
        # Delete on last close, including on process termination.
        return os.open(sidecar, flags | os.O_TEMPORARY, 0o600)

    import fcntl
    try:
        fd = os.open(sidecar, flags, 0o600)
        created = True
    except FileExistsError:
        # An abnormal termination may have left an unlocked sidecar.
        fd = os.open(sidecar, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        created = False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if created:
            os.write(fd, _marker)
        elif (not stat.S_ISREG(os.fstat(fd).st_mode)
              or os.read(fd, len(_marker) + 1) != _marker
              or not os.path.samestat(os.fstat(fd), sidecar.lstat())):
            raise OutputError(f"Unrecognized or replaced lock: {sidecar}")
        return fd
    except BaseException:
        try:
            if created and os.path.samestat(os.fstat(fd), sidecar.lstat()):
                sidecar.unlink()
        finally:
            os.close(fd)
        raise


@contextmanager
def lock(path):
    """Acquire before checking for resumable results and hold through the last write."""
    if str(path) == "-":
        yield
        return
    try:
        path = Path(path).absolute()
        path.parent.mkdir(parents=True, exist_ok=True)
        key = sha256(os.fsencode(path.name.casefold())).hexdigest()
        sidecar = path.with_name(f".steelix-bench-{key}.lock")
        fd = _reserve(sidecar)
    except OSError as exc:
        raise OutputError(f"Cannot reserve {path}. Check for another writer or a read-only folder: {exc}") from exc
    try:
        try:
            token = _held.set({path: _signature(path)})
        except OSError as exc:
            raise OutputError(f"Cannot open report {path}: {exc}") from exc
        try:
            yield
        finally:
            _held.reset(token)
    finally:
        try:
            # Unlink while the inode is locked. A contender with the old inode
            # must check that the name still refers to it before proceeding.
            if os.name != "nt" and os.path.samestat(os.fstat(fd), sidecar.lstat()):
                sidecar.unlink()
        except OSError as exc:
            raise OutputError(f"Cannot release report lock {sidecar}: {exc}") from exc
        finally:
            os.close(fd)


def write(path, report):
    """Atomically publish a new file, or update the unchanged report under lock."""
    tmp = None
    try:
        raw = json.dumps(report, allow_nan=False, ensure_ascii=True, separators=(",", ":")) + "\n"
        if str(path) == "-":
            print(raw, end="", flush=True)
            return
        path = Path(path).absolute()
        held = _held.get()
        expected = held.get(path) if held else None
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as file:
            tmp = Path(file.name)
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        if expected is not None:
            if _signature(path) != expected:
                raise OutputError(f"Report changed during the run: {path}")
            tmp.replace(path)
            tmp = None
        elif os.name == "nt":
            tmp.rename(path)  # On Windows rename refuses an existing destination.
            tmp = None
        else:
            os.link(tmp, path)  # Atomic no-clobber, including for archives.
        if held and path in held:
            held[path] = _signature(path)
    except (OSError, ValueError, TypeError) as exc:
        raise OutputError(f"Cannot write report {path}: {exc}") from exc
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError as exc:
                raise OutputError(f"Cannot clean up temporary report {tmp}: {exc}") from exc
