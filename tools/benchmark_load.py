"""Wait for a quiet machine and record aggregate utilization around a benchmark."""

import ctypes
from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys
import threading
import time

try:
    import psutil
except (ImportError, OSError):
    psutil = None


INTERVAL = 0.35
LIMITS = {"cpu_pct": 20, "gpu_pct": 5}


class Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


@contextmanager
def _nvml(index):
    """Keep the driver loaded only while sampling. A missing counter stays unknown."""
    lib = None
    reader = None
    try:
        if index is not None:
            try:
                if os.name == "nt":
                    path = Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"
                    driver = ctypes.WinDLL(str(path))
                elif sys.platform.startswith("linux"):
                    driver = ctypes.CDLL("libnvidia-ml.so.1")
                else:
                    driver = None
                if driver and driver.nvmlInit_v2() == 0:
                    lib = driver
                    handle = ctypes.c_void_p()
                    if lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) == 0:
                        query = lib.nvmlDeviceGetUtilizationRates

                        def reader():
                            util = Utilization()
                            if query(handle, ctypes.byref(util)) == 0 and util.gpu <= 100:
                                return util.gpu
            except (AttributeError, KeyError, OSError):
                pass
        yield reader
    finally:
        if lib is not None:
            lib.nvmlShutdown()


def _sample(gpu):
    values = {}
    for key, read in (("cpu_pct", psutil and psutil.cpu_percent), ("gpu_pct", gpu)):
        try:
            values[key] = read() if read else None
        except OSError:
            values[key] = None
    return values


def _busy(sample):
    return {key for key, limit in LIMITS.items() if sample[key] is not None and sample[key] > limit}


def _summary(samples):
    result = {"samples": len(samples)}
    for key in LIMITS:
        values = [s[key] for s in samples if s[key] is not None]
        result[key] = dict(mean=round(sum(values) / len(values), 2), max=max(values)) if values else None
    return result


def _quiet(read, timeout):
    start = time.monotonic()
    samples = []
    quiet = 0
    while quiet < 3:
        if time.monotonic() - start + INTERVAL > timeout:
            raise TimeoutError(f"No quiet interval within {timeout:g}s. Last load samples {samples[-3:]}")
        time.sleep(INTERVAL)
        samples.append(read())
        quiet = 0 if _busy(samples[-1]) else quiet + 1
    return samples, round(time.monotonic() - start, 3)


def _measure(fn, read):
    samples = []
    stop = threading.Event()

    def monitor():
        read()  # psutil tracks the CPU interval separately on each thread.
        while not stop.wait(INTERVAL):
            samples.append(read())

    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        result = fn()
    finally:
        stop.set()
        thread.join()
    samples.append(read())  # Also cover callbacks shorter than one interval.
    return result, samples


def _after(read, during):
    # Peaks during inference are expected. Only flag activity that continues
    # after the runner exits, allowing a full second for NVML's trailing window.
    overlap = set().union(*map(_busy, during))
    samples = []
    while True:
        time.sleep(INTERVAL)
        samples.append(read())
        overlap &= _busy(samples[-1])
        if not overlap or len(samples) >= (4 if "gpu_pct" in overlap else 2):
            return samples, sorted(overlap)


def run(fn, *, gpu=True, device=0, timeout=60, retries=1):
    """Return (last result, JSON-safe activity). Only repeat on possible overlap.

    The callback must tolerate repetition. Timeout bounds each wait for idle,
    not execution. Unavailable counters never count as evidence of contention.
    """
    if not math.isfinite(timeout) or timeout < 0 or retries < 0 or device < 0:
        raise ValueError("Expected a finite timeout and nonnegative retries and device")
    attempts = []
    requested = {"cpu_pct", "gpu_pct"} if gpu else {"cpu_pct"}
    with _nvml(device if gpu else None) as counter:
        def read():
            return _sample(counter)

        initial = read()  # Prime the first CPU interval.
        if all(initial[k] is None for k in requested):
            return fn(), dict(status="unmonitored", attempts=[])
        for _ in range(retries + 1):
            before, wait = _quiet(read, timeout)
            result, during = _measure(fn, read)
            after, overlap = _after(read, during)
            attempts.append(dict(before=_summary(before), during=_summary(during), after=_summary(after),
                                 wait_s=wait, overlap=overlap))
            if not overlap:
                break
    status = "possible_conflict" if overlap else "quiet"
    if not overlap and any(s[k] is None for s in before + during + after for k in requested):
        status = "unmonitored"
    return result, dict(status=status, attempts=attempts)
