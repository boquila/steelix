"""Exercise the load guard without a driver, hardware counters or timed sleeps."""

from contextlib import nullcontext
from io import StringIO
import json
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import benchmark_load as load

QUIET = (20, 5)
CPU = (21, 0)
GPU = (2, 95)
POWER = (12, 0, 27.5)


class LoadTests(unittest.TestCase):
    def simulate(self, *samples, logical=32, **options):
        readings = iter(samples)
        interval = 0.1 if options.get("quick") else load.INTERVAL
        main = threading.current_thread()
        self.worker = None

        def sample(counter):
            if threading.current_thread() is not main:
                self.worker = threading.current_thread()
                return dict(cpu_pct=0, gpu_pct=0, gpu_power_pct=None)
            cpu, gpu, *power = next(readings)
            return dict(cpu_pct=cpu, gpu_pct=gpu, gpu_power_pct=power[0] if power else None)

        with (
            patch.object(load, "_nvml", return_value=nullcontext(None)) as nvml,
            patch.object(load, "_sample", sample),
            patch.object(load.os, "cpu_count", return_value=logical),
            patch.object(load.sys, "stderr", new_callable=StringIO) as errors,
            patch.object(load, "time") as clock,
        ):
            clock.monotonic.side_effect = lambda: clock.sleep.call_count * interval
            result, activity = load.run(self.callback, **options)
            self.log = errors.getvalue()
            nvml.assert_called_once_with(options.get("device", 0) if options.get("gpu", True) else None)
            for args, _ in clock.sleep.call_args_list:
                self.assertEqual(args, (interval,))
        self.assertIsNone(next(readings, None))
        json.dumps(activity, allow_nan=False)
        if activity["status"] == "possible_conflict":
            with self.assertRaises(ValueError):
                load.validate_activity(activity, gpu=options.get("gpu", True))
        else:
            load.validate_activity(activity, gpu=options.get("gpu", True))
        return result, activity

    def setUp(self):
        self.callback = Mock(side_effect=["first", "second"])

    def test_waits_for_three_consecutive_quiet_samples(self):
        result, record = self.simulate(QUIET, CPU, QUIET, QUIET, GPU, QUIET, QUIET, QUIET, GPU, QUIET)
        self.assertEqual((result, record["status"]), ("first", "quiet"))
        attempt, = record["attempts"]
        self.assertEqual(attempt["before"]["samples"], 7)
        self.assertEqual(attempt["before"]["cpu_pct"]["max"], 21)
        self.assertAlmostEqual(attempt["wait_s"], 7 * load.INTERVAL)
        self.assertFalse(self.worker.is_alive())

    def test_quick_polls_three_times_before_and_once_after_a_quiet_run(self):
        _, record = self.simulate(*[QUIET] * 6, quick=True)
        attempt, = record["attempts"]
        self.assertEqual(attempt["before"]["samples"], 3)
        self.assertEqual(attempt["wait_s"], 0.3)
        self.assertEqual(attempt["after"]["samples"], 1)
        self.callback.assert_called_once()

    def test_quick_preserves_sustained_load_windows_before_retry(self):
        for sample, counter, count in ((GPU, "gpu_pct", 14), (POWER, "gpu_power_pct", 14), (CPU, "cpu_pct", 7)):
            with self.subTest(counter=counter):
                self.callback = Mock(side_effect=["first", "second"])
                result, record = self.simulate(*[QUIET] * 4, *[sample] * (count + 1), *[QUIET] * 5, quick=True)
                first, second = record["attempts"]
                self.assertEqual(first["after"]["samples"], count)
                self.assertEqual(first["overlap"], [counter])
                self.assertEqual(second["wait_s"], 0.3)
                self.assertEqual((result, record["status"]), ("second", "quiet"))

    def test_trailing_gpu_utilization_is_not_enough_to_retry(self):
        _, record = self.simulate(*[QUIET] * 4, GPU, GPU, GPU, GPU, QUIET)
        attempt, = record["attempts"]
        self.assertEqual(attempt["during"]["gpu_pct"]["max"], 95)
        self.assertEqual(attempt["after"]["samples"], 4)
        self.assertEqual(attempt["overlap"], [])
        self.callback.assert_called_once()

    def test_only_retry_after_overlap_and_another_quiet_window(self):
        result, record = self.simulate(*[QUIET] * 4, *[GPU] * 5, CPU, *[QUIET] * 5, device=1)
        first, second = record["attempts"]
        self.assertEqual(first["overlap"], ["gpu_pct"])
        self.assertEqual(second["before"]["samples"], 4)
        self.assertEqual(second["overlap"], [])
        self.assertEqual((result, record["status"]), ("second", "quiet"))

    def test_repeated_conflict_is_flagged_and_retries_are_bounded(self):
        attempt = [QUIET] * 3 + [CPU] * 3
        result, record = self.simulate(QUIET, *attempt, *attempt)
        self.assertEqual((result, record["status"]), ("second", "possible_conflict"))
        self.assertEqual([a["overlap"] for a in record["attempts"]], [["cpu_pct"], ["cpu_pct"]])

    def test_activity_after_exit_alone_does_not_repeat_the_benchmark(self):
        self.simulate(*[QUIET] * 4, CPU, GPU)
        self.callback.assert_called_once()

    def test_gpu_timing_retries_on_cpu_peak_even_if_it_ends_with_the_runner(self):
        result, record = self.simulate(*[QUIET] * 4, (90.2, 0), QUIET, *[QUIET] * 3, (60, 25), QUIET)
        first, second = record["attempts"]
        self.assertEqual((result, record["status"]), ("second", "quiet"))
        self.assertEqual(first["overlap"], ["cpu_peak"])
        self.assertEqual(first["cpu_peak_limit_pct"], 60)
        self.assertEqual(second["overlap"], [])
        self.assertIn("cpu_peak", self.log)
        self.assertIn("90.2", self.log)

    def test_cpu_peak_allows_runner_threads_and_does_not_apply_to_cpu_runs(self):
        for logical, peak, expected in ((8, 100, 100), (16, 85, 85), (None, 100, 100)):
            self.callback = Mock(return_value="ok")
            _, record = self.simulate(*[QUIET] * 4, (peak, 8), QUIET, logical=logical)
            self.assertEqual(record["attempts"][0]["cpu_peak_limit_pct"], expected)
            self.callback.assert_called_once()
        _, record = self.simulate(*[(1, None)] * 4, (100, None), (1, None), gpu=False)
        self.assertEqual(record["status"], "quiet")

    def test_flat_utilization_keeps_raw_zero_without_retrying_or_claiming_idle(self):
        def measure(fn, read, interval):
            return fn(), [read(), read()]

        with patch.object(load, "_measure", measure):
            _, record = self.simulate(*[QUIET] * 4, POWER, POWER, QUIET)
        self.assertEqual(record["status"], "unmonitored")
        self.assertEqual(record["attempts"][0]["during"]["gpu_pct"], {"mean": 0, "max": 0})
        self.callback.assert_called_once()

    def test_power_waits_above_twenty_percent_and_allows_trailing_samples(self):
        _, record = self.simulate(QUIET, POWER, *[(0, 0, 20)] * 3, *[POWER] * 4, QUIET)
        attempt, = record["attempts"]
        self.assertEqual(attempt["before"]["samples"], 4)
        self.assertEqual(attempt["after"]["samples"], 4)
        self.assertEqual(attempt["overlap"], [])
        self.callback.assert_called_once()

    def test_sustained_power_can_flag_conflict_when_utilization_is_zero(self):
        _, record = self.simulate(*[QUIET] * 4, *[POWER] * 5, retries=0)
        self.assertEqual(record["status"], "possible_conflict")
        self.assertEqual(record["attempts"][0]["overlap"], ["gpu_power_pct"])
        self.assertIn("No retries left", self.log)

    def test_decaying_power_needs_three_quiet_readings_by_2_8_seconds(self):
        for quick, tail in ((False, [77, 52, 33, 27, 24]), (True, list(range(45, 20, -1)))):
            with self.subTest(quick=quick):
                self.callback = Mock(return_value="first")
                samples = [(12, 0, power) for power in [90, *tail, 20, 19, 19]]
                _, record = self.simulate(*[QUIET] * 4, *samples, quick=quick)
                attempt, = record["attempts"]
                self.assertEqual(attempt["after"]["samples"], 28 if quick else 8)
                self.assertEqual(attempt["overlap"], [])
                self.callback.assert_called_once()

    def test_power_can_peak_after_exit_only_with_quiet_cpu(self):
        tail = [(12, 0, power) for power in (58, 42, 28, 22)]
        _, record = self.simulate(*[QUIET] * 4, (21, 0, 32), *tail, retries=0)
        self.assertEqual(record["status"], "possible_conflict")
        self.callback = Mock(return_value="first")
        _, record = self.simulate(*[QUIET] * 4, (20, 0, 32), *tail, *[(10, 0, 15)] * 3, retries=0)
        self.assertEqual(record["status"], "quiet")

    def test_repeated_last_power_reading_still_requires_a_quiet_machine(self):
        samples = [(10, 0, power) for power in (54, 56, 31, 24, 24, 16, 11, 9)]
        _, record = self.simulate(*[QUIET] * 4, *samples, retries=0)
        self.assertEqual(record["status"], "quiet")
        self.assertEqual(record["attempts"][0]["after"]["samples"], 7)
        self.callback.assert_called_once()

    def test_power_extension_rejects_plateaus_rebounds_and_incomplete_quiet_windows(self):
        for powers in ([90, 60, 25, 25, 25], [90, 60, 32, 35, 25],
                       [90, 60, 43, 35, 27, 27], [90, 60, 43, 35, 27, 20, 22],
                       [90, 60, 43, 35, 27, 26, 23, 19, 18]):
            with self.subTest(powers=powers):
                self.callback = Mock(return_value="first")
                samples = [(12, 0, power) for power in powers]
                _, record = self.simulate(*[QUIET] * 4, *samples, retries=0)
                self.assertEqual(record["status"], "possible_conflict")

    def test_power_extension_requires_complete_readings_and_quiet_cpu_and_gpu(self):
        for reading in ((21, 0, 18), (12, 6, 18), (None, 0, 18), (12, None, 18), (12, 0, None)):
            with self.subTest(reading=reading):
                self.callback = Mock(return_value="first")
                samples = [(12, 0, power) for power in (90, 60, 43, 35, 27, 20)]
                _, record = self.simulate(*[QUIET] * 4, *samples, reading, retries=0)
                self.assertEqual(record["status"], "possible_conflict")

    def test_missing_counters_are_unknown_and_never_delay_the_run(self):
        result, record = self.simulate((None, None))
        self.assertEqual((result, record), ("first", dict(status="unmonitored", attempts=[])))
        self.assertIsNone(self.worker)
        with patch.object(load, "psutil", None):
            self.assertEqual(load._sample(None), dict(cpu_pct=None, gpu_pct=None, gpu_power_pct=None))

    def test_missing_gpu_counter_is_only_required_for_gpu_runs(self):
        for gpu, expected in ((True, "unmonitored"), (False, "quiet")):
            _, record = self.simulate(*[(1, None)] * 6, gpu=gpu)
            self.assertEqual(record["status"], expected)
            self.assertIsNone(record["attempts"][0]["before"]["gpu_pct"])

    def test_validate_accepts_historical_and_partially_observed_runs(self):
        _, record = self.simulate(*[QUIET] * 6)
        attempt, = record["attempts"]
        del attempt["cpu_peak_limit_pct"]
        for phase in ("before", "during", "after"):
            del attempt[phase]["gpu_power_pct"]
        load.validate_activity(record)
        del attempt["during"]["gpu_pct"]
        load.validate_activity(record, gpu=False)
        with self.assertRaises(ValueError):
            load.validate_activity(record)
        record["status"] = "unmonitored"
        attempt["before"]["cpu_pct"] = None
        attempt["after"]["gpu_power_pct"] = {"mean": 103.46, "max": 103.456}
        load.validate_activity(record)

    def test_validate_rejects_malformed_or_disputed_activity(self):
        _, record = self.simulate(*[QUIET] * 6)
        attempt, = record["attempts"]
        for bad in (None, {}, dict(record, attempts=[]), dict(record, status="possible_conflict"),
                    dict(record, attempts=[None]), dict(record, attempts="quiet")):
            with self.subTest(activity=bad), self.assertRaises(ValueError):
                load.validate_activity(bad)
        for bad in (dict(overlap=["cpu_pct"]), dict(overlap=None), dict(wait_s=-1),
                    dict(before=None), dict(cpu_peak_limit_pct=101)):
            with self.subTest(attempt=bad), patch.dict(attempt, bad), self.assertRaises(ValueError):
                load.validate_activity(record)
        for bad in (dict(samples=0), dict(samples=True), dict(cpu_pct=None), dict(gpu_pct={}),
                    dict(cpu_pct=dict(mean=1, max=61)), dict(gpu_pct=dict(mean=0, max=101)),
                    dict(cpu_pct=dict(mean=3, max=1)), dict(gpu_pct=dict(mean=float("nan"), max=3)),
                    dict(gpu_power_pct=dict(mean=20, max=float("inf"))),
                    dict(samples=2, gpu_pct=dict(mean=0, max=0))):
            with self.subTest(readings=bad), patch.dict(attempt["during"], bad), self.assertRaises(ValueError):
                load.validate_activity(record)

    def test_busy_machine_times_out_before_launch(self):
        with self.assertRaises(TimeoutError):
            self.simulate(*[GPU] * 4, timeout=1.1)
        self.callback.assert_not_called()

    def test_callback_failure_stops_the_monitor_and_propagates(self):
        self.callback.side_effect = OSError("runner failed")
        with self.assertRaisesRegex(OSError, "runner failed"):
            self.simulate(*[QUIET] * 4)
        self.assertFalse(self.worker.is_alive())
        self.callback.assert_called_once()

    def test_driver_shutdown_on_lookup_failure_and_callback_error(self):
        with (
            patch.object(load, "os", SimpleNamespace(name="posix")),
            patch.object(load, "sys", SimpleNamespace(platform="linux")),
            patch.object(load.ctypes, "CDLL") as open_driver,
        ):
            lib = open_driver.return_value
            lib.nvmlInit_v2.return_value = 0
            lib.nvmlDeviceGetHandleByIndex_v2.return_value = 1
            with load._nvml(0) as read:
                self.assertIsNone(read)
            open_driver.assert_called_once_with("libnvidia-ml.so.1")
            lib.nvmlShutdown.assert_called_once()
            lib.nvmlDeviceGetHandleByIndex_v2.return_value = 0
            lib.nvmlDeviceGetUtilizationRates.return_value = 3
            with self.assertRaisesRegex(OSError, "runner failed"), load._nvml(0) as readers:
                self.assertIsNone(readers["gpu_pct"]())
                self.assertNotIn("gpu_power_pct", readers)
                raise OSError("runner failed")
            self.assertEqual(lib.nvmlShutdown.call_count, 2)

    def test_windows_uses_system_driver_and_never_treats_invalid_values_as_idle(self):
        windows = SimpleNamespace(name="nt", environ={"SystemRoot": "Windows"})
        values = iter((0, 62, 0xFFFFFFFF))

        def utilization(handle, util):
            util._obj.gpu = next(values)
            return 0

        with (
            patch.object(load, "os", windows),
            patch.object(load.ctypes, "WinDLL", create=True) as open_driver,
        ):
            lib = open_driver.return_value
            lib.nvmlInit_v2.return_value = 0
            lib.nvmlDeviceGetHandleByIndex_v2.return_value = 0
            lib.nvmlDeviceGetUtilizationRates.side_effect = utilization
            with load._nvml(1) as readers:
                read = readers["gpu_pct"]
                self.assertEqual([read(), read(), read()], [0, 62, None])
            self.assertEqual(open_driver.call_args.args[0].replace("\\", "/"), "Windows/System32/nvml.dll")
            lib.nvmlShutdown.assert_called_once()
            open_driver.side_effect = OSError("no driver")
            with load._nvml(1) as read:
                self.assertIsNone(read)

    def test_power_uses_default_limit_and_tolerates_unsupported_counters(self):
        def output(value):
            def read(device, ptr):
                ptr._obj.value = value
                return 0
            return read

        driver = SimpleNamespace(nvmlDeviceGetPowerUsage=output(99000))
        self.assertEqual(load._gpu_readers(driver, None), {})
        driver.nvmlDeviceGetPowerManagementDefaultLimit = output(0)
        self.assertEqual(load._gpu_readers(driver, None), {})
        driver.nvmlDeviceGetPowerManagementDefaultLimit = output(360000)
        readers = load._gpu_readers(driver, None)
        self.assertEqual(readers["gpu_power_pct"](), 27.5)
        driver.nvmlDeviceGetPowerUsage = Mock(return_value=3)
        self.assertIsNone(load._gpu_readers(driver, None)["gpu_power_pct"]())

    def test_live_gpu_power_precedes_stale_averages_and_checks_field_status(self):
        def read_field(handle, count, ptr):
            self.assertEqual((count, ptr._obj.field_id, ptr._obj.scope_id), (1, 186, 0))
            ptr._obj.kind, ptr._obj.status, ptr._obj.value = sample
            return result

        def limit(handle, ptr):
            ptr._obj.value = 360_000
            return 0

        def average(handle, ptr):
            ptr._obj.value = 216_000
            return 0

        driver = SimpleNamespace(nvmlDeviceGetFieldValues=read_field,
                                 nvmlDeviceGetPowerUsage=Mock(side_effect=average),
                                 nvmlDeviceGetPowerManagementDefaultLimit=limit)
        power = load._gpu_readers(driver, None)["gpu_power_pct"]
        sample, result = (1, 0, 36_000), 0
        self.assertEqual(power(), 10)
        driver.nvmlDeviceGetPowerUsage.assert_not_called()
        for sample in ((1, 3, 36_000), (0, 0, 36_000), (1, 0, 0), (1, 0, 0xFFFFFFFF)):
            self.assertEqual(power(), 60)
        sample, result = (1, 0, 36_000), 3
        self.assertEqual(power(), 60)


if __name__ == "__main__":
    unittest.main()
