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
LIMITS = {"cpu_pct": 20, "gpu_pct": 5, "gpu_power_pct": 20}


class Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _FieldValue(ctypes.Structure):
    """NVML nvmlFieldValue_t with the unsigned 32-bit member of nvmlValue_t."""

    _fields_ = [
        ("field_id", ctypes.c_uint), ("scope_id", ctypes.c_uint),
        ("timestamp", ctypes.c_longlong), ("latency", ctypes.c_longlong),
        ("kind", ctypes.c_int), ("status", ctypes.c_int),
        ("value", ctypes.c_uint), ("_padding", ctypes.c_uint),
    ]


def _instant_power(lib, handle):
    query = getattr(lib, "nvmlDeviceGetFieldValues", None)
    if query:
        field = _FieldValue(field_id=186)  # NVML_FI_DEV_POWER_INSTANT, GPU scope
        if (query(handle, 1, ctypes.byref(field)) == 0 and field.status == 0
                and field.kind == 1 and 0 < field.value < 0xFFFFFFFF):
            return field.value


def _gpu_readers(lib, handle):
    readers = {}
    utilization = getattr(lib, "nvmlDeviceGetUtilizationRates", None)
    if utilization:
        def gpu_pct():
            util = Utilization()
            if utilization(handle, ctypes.byref(util)) == 0 and util.gpu <= 100:
                return util.gpu

        readers["gpu_pct"] = gpu_pct

    # Board power is an independent signal when WDDM reports flat utilization.
    power = getattr(lib, "nvmlDeviceGetPowerUsage", None)
    default = getattr(lib, "nvmlDeviceGetPowerManagementDefaultLimit", None)
    limit = ctypes.c_uint()
    if power and default and default(handle, ctypes.byref(limit)) == 0 and 0 < limit.value < 0xFFFFFFFF:
        def gpu_power_pct():
            # The rolling average can peak after a short benchmark exits.
            # Prefer the live reading when supported. Keep the aggregate
            # counter for drivers without the field interface.
            if (milliwatts := _instant_power(lib, handle)) is not None:
                return 100 * milliwatts / limit.value
            usage = ctypes.c_uint()
            if power(handle, ctypes.byref(usage)) == 0 and usage.value < 0xFFFFFFFF:
                return 100 * usage.value / limit.value

        readers["gpu_power_pct"] = gpu_power_pct
    return readers


@contextmanager
def _nvml(index):
    """Keep the driver loaded only while sampling. A missing counter stays unknown."""
    lib = None
    readers = None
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
                        readers = _gpu_readers(lib, handle)
            except (AttributeError, KeyError, OSError):
                pass
        yield readers
    finally:
        if lib is not None:
            lib.nvmlShutdown()


def _sample(gpu):
    readers = dict(gpu or {})
    if psutil:
        readers["cpu_pct"] = psutil.cpu_percent
    values = dict.fromkeys(LIMITS)
    for key, read in readers.items():
        try:
            values[key] = read()
        except OSError:
            pass
    return values


def _busy(sample):
    return {key for key, limit in LIMITS.items() if sample[key] is not None and sample[key] > limit}


def _summary(samples):
    result = {"samples": len(samples)}
    for key in LIMITS:
        values = [s[key] for s in samples if s[key] is not None]
        result[key] = dict(mean=round(sum(values) / len(values), 2), max=max(values)) if values else None
    return result


def _quiet(read, timeout, interval):
    start = time.monotonic()
    samples = []
    quiet = 0
    while quiet < 3:
        if time.monotonic() - start + interval > timeout:
            raise TimeoutError(f"No quiet interval within {timeout:g}s. Last load samples {samples[-3:]}")
        time.sleep(interval)
        samples.append(read())
        quiet = 0 if _busy(samples[-1]) else quiet + 1
    return samples, round(time.monotonic() - start, 3)


def _measure(fn, read, interval):
    samples = []
    stop = threading.Event()

    def monitor():
        read()  # psutil tracks the CPU interval separately on each thread.
        while not stop.wait(interval):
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


def _power_settled(read, during, samples, interval):
    # NVML board power can trail a heavy run by about two seconds. Only
    # extend a clear decline from load, with every other counter quiet.
    power = "gpu_power_pct"
    if any(None in s.values() for s in during + samples) or any(_busy(s) != {power} for s in samples):
        return False
    if any(s["cpu_pct"] > LIMITS["cpu_pct"] for s in during):
        return False
    tail = [s[power] for s in samples]
    # Adjacent polls can repeat one NVML reading. Require a drop since
    # the end of the first half, with no rebound anywhere in the window.
    if tail[-1] >= tail[(len(tail) - 1) // 2] or any(b > a for a, b in zip(tail, tail[1:])):
        return False

    quiet = 0
    while len(samples) * interval < 2.8:
        time.sleep(interval)
        sample = read()
        samples.append(sample)
        if None in sample.values() or _busy(sample) - {power}:
            return False
        if sample[power] <= LIMITS[power]:
            quiet += 1
            if quiet == 3:
                return True
        elif sample[power] >= samples[-2][power]:
            return False
    return False


def _after(read, during, interval):
    # Allow NVML's trailing readings to settle even when polling more often.
    overlap = set().union(*map(_busy, during))
    samples = []
    while True:
        time.sleep(interval)
        samples.append(read())
        overlap &= _busy(samples[-1])
        window = 1.4 if overlap & {"gpu_pct", "gpu_power_pct"} else 0.7
        if not overlap or len(samples) * interval >= window:
            if overlap == {"gpu_power_pct"} and _power_settled(read, during, samples, interval):
                overlap.clear()
            return samples, sorted(overlap)


def _cpu_peak_limit(threads):
    # Leave 35 percentage points beyond the runner's share of logical CPUs
    # for the driver, input preparation and ordinary desktop activity.
    logical = os.cpu_count() or threads
    return min(100, max(60, 100 * threads / logical + 35))


def run(fn, *, gpu=True, device=0, timeout=60, retries=1, threads=8, quick=False):
    """Return (last result, JSON-safe activity). Only repeat on possible overlap.

    The callback must tolerate repetition. Timeout bounds each wait for idle,
    not execution. Set threads to the runner's CPU thread budget. Unavailable
    counters and a flat GPU reading never count as evidence of contention.
    Use quick=True for shorter polling intervals during development.
    """
    if not math.isfinite(timeout) or timeout < 0 or retries < 0 or device < 0 or threads < 1:
        raise ValueError("Expected nonnegative timeout, retries and device, and a positive thread count")
    interval = 0.1 if quick else INTERVAL
    attempts = []
    peak_limit = _cpu_peak_limit(threads) if gpu else None
    requested = {"cpu_pct", "gpu_pct"} if gpu else {"cpu_pct"}
    with _nvml(device if gpu else None) as counter:
        def read():
            return _sample(counter)

        initial = read()  # Prime the first CPU interval.
        if all(value is None for value in initial.values()):
            return fn(), dict(status="unmonitored", attempts=[])
        for attempt in range(retries + 1):
            before, wait = _quiet(read, timeout, interval)
            result, during = _measure(fn, read, interval)
            after, overlap = _after(read, during, interval)
            measured = _summary(during)
            if gpu and measured["cpu_pct"] and measured["cpu_pct"]["max"] > peak_limit:
                overlap.append("cpu_peak")
            record = dict(before=_summary(before), during=measured, after=_summary(after),
                          wait_s=wait, overlap=overlap, cpu_peak_limit_pct=peak_limit)
            attempts.append(record)
            if not overlap:
                break
            action = "Waiting to retry." if attempt < retries else "No retries left."
            print(f"Possible benchmark overlap ({', '.join(overlap)}) on attempt {attempt + 1}. "
                  f"During {measured}, after {record['after']}. {action}", file=sys.stderr, flush=True)
    status = "possible_conflict" if overlap else "quiet"
    missing = any(s[k] is None for s in before + during + after for k in requested)
    # WDDM can report 0% even across a complete CUDA workload.
    flat_gpu = gpu and len(during) > 1 and all(s["gpu_pct"] == 0 for s in during)
    if not overlap and (missing or flat_gpu):
        status = "unmonitored"
    return result, dict(status=status, attempts=attempts)


def validate_activity(activity, *, gpu=True):
    """Reject malformed or disputed timings, allowing older records without power."""
    def number(value):
        return type(value) in (int, float) and 0 <= value < math.inf

    if not isinstance(activity, dict) or activity.get("status") not in ("quiet", "unmonitored"):
        raise ValueError("Invalid benchmark activity or possible workload conflict")
    attempts = activity.get("attempts")
    quiet = activity["status"] == "quiet"
    if not isinstance(attempts, list) or (quiet and not attempts):
        raise ValueError("Missing benchmark activity attempts")
    required = ("cpu_pct", "gpu_pct") if gpu else ("cpu_pct",)
    for i, attempt in enumerate(attempts):
        last = i == len(attempts) - 1
        if not isinstance(attempt, dict) or not number(attempt.get("wait_s")):
            raise ValueError("Invalid benchmark activity wait")
        overlap = attempt.get("overlap")
        if (not isinstance(overlap, list) or bool(overlap) == last
                or any(k not in (*LIMITS, "cpu_peak") for k in overlap)):
            raise ValueError("Invalid retry history or unresolved benchmark overlap")
        for phase, minimum in (("before", 3), ("during", 1), ("after", 1)):
            row = attempt.get(phase)
            if not isinstance(row, dict) or type(row.get("samples")) is not int or row["samples"] < minimum:
                raise ValueError(f"Invalid {phase} benchmark sample count")
            for key in LIMITS:
                counter = row.get(key)
                if counter is None and not (last and quiet and key in required):
                    continue
                if not isinstance(counter, dict) or not all(number(counter.get(k)) for k in ("mean", "max")):
                    raise ValueError(f"Missing or invalid {phase} {key} reading")
                peak = counter["max"]
                # Mean is rounded to two decimals. Board power may exceed the default limit.
                if counter["mean"] > max(peak, round(peak, 2)) or (key != "gpu_power_pct" and peak > 100):
                    raise ValueError(f"Invalid {phase} {key} range")
        during = attempt["during"]
        limit = attempt.get("cpu_peak_limit_pct")
        if limit is not None:
            if not number(limit) or not 60 <= limit <= 100:
                raise ValueError("Invalid CPU peak limit")
            if last and gpu and during.get("cpu_pct") and during["cpu_pct"]["max"] > limit:
                raise ValueError("CPU peak exceeded the benchmark activity limit")
        if last and quiet and gpu and during["samples"] > 1 and during["gpu_pct"]["max"] == 0:
            raise ValueError("Repeated zero GPU readings cannot verify quiet activity")
