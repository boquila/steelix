"""Small fixtures for the public-image benchmark. No external graphs or devices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.ultralytics import accuracy
from tools.ultralytics.compare import compare
from tools.webgpu_trace import summarize
from tools.ultralytics.accuracy import detector_matches, matching


class Predictions(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, name, *examples):
        path = self.root / name
        path.mkdir(exist_ok=True)
        records = []
        for i, example in enumerate(examples):
            row = dict(image=[8, 8], input=[4, 4], path=f"{i}.jpg")
            for key, data in example.items():
                a = np.array(data, dtype="<u2" if key == "semantic_mask" else "<f4")
                row[key] = list(a.shape)
                a.tofile(path / f"{i}-{key}.bin")
            records.append(row)
        (path / "results.json").write_text(json.dumps(records))
        return path

    def test_box_reordering_moves_the_matching_mask(self):
        a = dict(boxes=[[0, 0, 1, 1, .9, 0], [1, 0, 2, 1, .9, 0]], masks=[[[0, 1]], [[1, 0]]])
        reference = self.save("cpu", a)
        b = {k: v[::-1] for k, v in a.items()}
        self.assertEqual(compare(reference, self.save("test", b))["mask_error"], 0)
        b["masks"] = a["masks"]
        self.assertEqual(compare(reference, self.save("test", b))["mask_error"], 1)
        b["boxes"][0][-1] = 2
        with self.assertRaisesRegex(ValueError, "class"):
            compare(reference, self.save("test", b))

    def test_every_image_and_value_is_checked(self):
        a = {"probs": [.0001, .9999]}
        reference = self.save("cpu", a, a)
        for bad in ({"probs": [1., 0.]}, {"probs": [np.nan, 1.]}, {}, {"probs": [1.]}):
            with self.assertRaises(ValueError):
                compare(reference, self.save("test", a, bad))
        with self.assertRaises(ValueError):
            compare(reference, self.save("test", a))
        empty = self.save("empty", {})
        with self.assertRaises(ValueError):
            compare(empty, empty)

    def test_changed_pixel_fraction(self):
        a = self.save("a", dict(semantic_mask=[[301, 1], [401, 3]]))
        b = self.save("b", dict(semantic_mask=[[301, 1], [145, 3]]))
        self.assertEqual(compare(a, b)["changed_labels"], .25)


    def test_empty_pose_frame_needs_no_boxes(self):
        empty = dict(keypoints=np.empty((0, 17, 3)))
        pose = dict(boxes=[[0, 0, 1, 1, .9, 0]], keypoints=np.ones((1, 17, 3)))
        ref = self.save("ref", pose, empty)
        self.assertEqual(compare(ref, self.save("same", pose, empty))["keypoint_px"], 0)
        with self.assertRaises(ValueError):
            compare(ref, self.save("dropped", empty, empty))

    def test_tied_classifier_uses_the_app_winner(self):
        ref = self.save("ref", {"probs": [.5, .5]})
        with self.assertRaisesRegex(ValueError, "winning class"):
            compare(ref, self.save("test", {"probs": [.50001, .49999]}))

    def test_ambiguous_boxes_use_scores_and_payloads(self):
        a = dict(boxes=[[10, 0, 20, 1, .9, 0], [10.008, 0, 20, 1, .901, 0]])
        b = dict(boxes=[[10.008, 0, 20, 1, .9, 0], [10, 0, 20, 1, .901, 0]])
        self.assertEqual(compare(self.save("ref", a), self.save("test", b))["score"], 0)
        a["boxes"][1] = a["boxes"][0]
        a["masks"] = [[[1, 0]], [[0, 1]]]
        b = dict(boxes=a["boxes"], masks=a["masks"][::-1])
        self.assertEqual(compare(self.save("ref", a), self.save("test", b))["mask_error"], 0)


class Execution(unittest.TestCase):
    def test_build_keeps_the_existing_ort_runner_and_original_provider(self):
        from unittest.mock import call, patch
        from tools.ultralytics import benchmark

        root = Path(self.enterContext(TemporaryDirectory()))
        release = root / "release"
        release.mkdir()
        stock, vulkan = root / "raw-stock", root / "raw-vulkan"
        runner, steelix = release / "ort-timing.exe", release / "steelix-timing.exe"
        dll, dawn = release / "webgpu_dawn.dll", root / "dawn.dll"
        for path in (runner, steelix, dll, dawn):
            path.write_text(path.name)
        files = {("steelix", "timing"): steelix}
        with (patch.object(benchmark, "runtime_digest", return_value="a" * 64),
              patch.object(benchmark, "runtime_revision", return_value=None),
              patch.object(benchmark, "build", side_effect=[{**files, ("ort", "timing"): runner}, files, files]) as build):
            benchmark.binaries(root, dawn, need_vulkan=False)
            self.assertFalse((vulkan / runner.name).exists())
            for path in (runner, steelix, dll):
                path.write_text("changed")
            benchmark.binaries(root, dawn)
            self.assertEqual((vulkan / runner.name).read_text(), runner.name)
            (vulkan / runner.name).write_text("preserved")
            benchmark.binaries(root, dawn)
            self.assertEqual((vulkan / runner.name).read_text(), "preserved")
        self.assertEqual(build.call_args_list, [call(cache=benchmark.WEBGPU_BUILD_CACHE, steelix_only=flag)
                                               for flag in (False, True, True)])
        self.assertEqual((stock / runner.name).read_text(), runner.name)
        self.assertEqual((stock / steelix.name).read_text(), "changed")
        self.assertEqual((stock / dll.name).read_text(), dll.name)
        self.assertEqual((vulkan / dll.name).read_text(), dawn.name)

    def test_timing_keeps_and_checks_the_execution_batch(self):
        from argparse import Namespace
        from unittest.mock import patch
        from tools.ultralytics import benchmark

        case = dict(model="example", batch=4, backend="steelix-cpu", mode="timing", runs=1, warmup=1)
        with TemporaryDirectory() as tmp, patch("subprocess.run") as run:
            args = Namespace(cache=Path(tmp))
            dest = args.cache / "trial.json"
            binary = Path("steelix-timing.exe")
            run.return_value.returncode = 0
            run.return_value.stdout = json.dumps(dict(
                latency_ns=[2], elapsed_ns=3, load_ns=12, load_first_ns=16,
            ))
            run.return_value.stderr = "execution_batch=4\n"
            benchmark.execute(args, case, binary, dest, None)
            self.assertEqual(json.loads(dest.read_bytes())["result"]["execution_batch"], 4)

            run.return_value.stderr = "execution_batch=1\n"
            with self.assertRaisesRegex(ValueError, "batch"):
                benchmark.execute(args, case, binary, dest, None)
            self.assertIn("error", json.loads(dest.read_bytes()))

    def test_dense_detection_checks_small_class_and_confidence_changes(self):
        ref = np.zeros((2, 6, 8), np.float32)
        ref[0, 4:, 0] = .5
        ref[1, 4:, 6] = .00099
        candidate = ref.copy()
        candidate[0, 5, 0] += .00001
        candidate[1, 4, 6] += .00002
        row, = accuracy.compare("detect", {"out": candidate}, {"out": ref})
        self.assertEqual(row["outside"], 0)
        self.assertEqual(row["changed_decisions"], 1)
        self.assertEqual(row["threshold_crossings"], 1)
        self.assertEqual(accuracy.decision_changes(row), 2)

    def test_dense_head_keeps_masks_angles_and_keypoints_out_of_the_score(self):
        for task, tail in (("pose", 51), ("segment", 32), ("obb", 1)):
            ref = np.zeros((1, 5+tail, 64), np.float32)
            ref[0, 4, 5] = .8
            candidate = ref.copy()
            candidate[0, -1, :] = 4
            row, = accuracy.compare(task, {"out": candidate}, {"out": ref})
            self.assertEqual(row["rows_above_0.001"], 1)
            self.assertEqual(row["threshold_crossings"], 0)
            self.assertEqual(accuracy.decision_changes(row), 1)

    def test_raw_classification_matches_app_ties(self):
        ref = {"out": np.array([[.5, .5]], np.float32)}
        out = {"out": np.array([[.50001, .49999]], np.float32)}
        row, = accuracy.compare("classify", out, ref)
        self.assertEqual(accuracy.decision_changes(row), 1)
        row, = accuracy.compare("orientation", out, ref)
        self.assertEqual(accuracy.decision_changes(row), 0)

    def test_transfers_do_not_count_as_compute(self):
        def event(provider, op):
            return dict(cat="Node", name=f"{op}_kernel_time",
                        args=dict(node_index=op, op_name=op, provider=provider))

        gpu = "WebGpuExecutionProvider"
        events = [event(gpu, "MemcpyFromHost"), event("CPUExecutionProvider", "Add")]
        with self.assertRaisesRegex(ValueError, "no WebGPU"):
            summarize(events)
        result = summarize((events + [event(gpu, "Conv")]) * 2)
        self.assertEqual(result["cpu_ops"], {"Add": 1})
        self.assertEqual(result["provider_nodes"][gpu], 1)
        self.assertEqual(result["transfer_nodes"][gpu], 1)

    def test_reordering_cannot_hide_duplication_or_threshold_crossings(self):
        a = np.array([[[1, 2, 3, 4, .0011, 0], [4, 3, 2, 1, .0011, 0]]], np.float32)
        b = a[:, ::-1].copy()
        self.assertEqual(sum(detector_matches(b, a).values()), 0)
        b[0, 1] = b[0, 0]
        self.assertEqual(sum(detector_matches(b, a).values()), 2)
        b[0, 1, 4] = .00099
        self.assertEqual(sum(detector_matches(b, a).values()), 1)
        b[0, 0, 5] = 1
        self.assertEqual(sum(detector_matches(b, a).values()), 3)
        self.assertEqual(matching([[1, 2], [1, 3], [1, 3]]), {0: 2, 1: 3, 2: 1})


class MeasurementPairs(unittest.TestCase):
    def setUp(self):
        import hashlib
        from tools.ultralytics import records

        self.records = records
        host = dict(cpu="CPU", threads=8, wgpu_backend="vulkan", vulkan="0"*64,
                    libraries={"webgpu_dawn.dll": "f"*64})
        digest = hashlib.sha256((json.dumps(host)+"\n").encode()).hexdigest()
        self.data = dict(host=host, rows=[], controls=[])
        self.rows = {}
        for side in records.SIDES:
            rt, dev = side.split("-")
            for mode, (trials, runs, warmup) in records.PASSES.items():
                if mode in records.COLD and dev != "vulkan":
                    continue
                target = mode if mode in ("heap", "allocations") else "timing"
                binary = hashlib.sha256((rt + target).encode()).hexdigest()
                for i in range(trials):
                    c = dict(model="yolo26n-cls", batch=1, task="classify", shape=[1, 3, 32, 32],
                             threads=8, mode=mode, backend=side, trial=i+1, runs=runs, warmup=warmup,
                             graph="4"*64, input="6"*64, images=records.REVISION, binary=binary, host=digest)
                    r = dict(execution_batch=1, device="CPU" if dev == "cpu" else
                             ("GPU" if rt == "ort" else "GPU (Vulkan HAL)"),
                             load_ns=8, load_first_ns=9,
                             ort_build="Release", elapsed_ns=runs*100,
                             latency_ns=list(range(i*runs+1, (i+1)*runs+1)))
                    if mode == "verify":
                        c["reference"] = hashlib.sha256(b"orttiming").hexdigest()
                        r.update(outputs=[dict(name="output", shape=[1, 2], outside=0, max_abs=0., changed_decisions=0)],
                                 provider_nodes={"WebGpuExecutionProvider": 5}, cpu_ops={})
                    if mode in records.COLD:
                        r["shader_cache_bytes"] = 512
                    if mode in ("memory", "cold-memory"):
                        r["memory"] = dict(peak_rss_bytes=1024, peak_dedicated_vram_bytes=1024,
                                           gpu_samples=2)
                    if mode in ("allocations", "heap"):
                        a = r["allocation_counters"] = dict(allocations=0, deallocations=0, reallocations=0,
                                                            bytes_allocated=0, native_before=None, native_after=None)
                        if mode == "heap":
                            c["asan"] = "b"*64
                            a["heap"] = dict(runs=runs, collector=records.heap_counts.COLLECTOR,
                                             runtime_sha256=c["asan"], controls=records.heap_counts.CONTROLS,
                                             requests=0, frees=0, bytes=0, rust_requests=0, rust_frees=0)
                    order = records.SIDES[::-1 if i % 2 else 1]
                    offset = i * len(order) + order.index(side)
                    row = dict(case=c, result=r, utc=f"2026-01-01T12:00:{offset:02}+00:00")
                    self.data["rows"].append(row)
                    self.rows[side, mode, i+1] = row

    def audit(self):
        return self.records.audit(self.data, names=["yolo26n-cls"], batches=[1])

    def test_image_api_and_benchmark_must_use_the_same_runtime(self):
        binaries = {m: self.rows["steelix-cpu", m, 1]["case"]["binary"]
                    for m in ("timing", "allocations", "heap")}
        self.data["app"] = [dict(build=dict(runtime="d"*64))]
        with self.assertRaisesRegex(ValueError, "same Steelix sources"):
            self.audit()
        self.data["build"] = dict(runtime="d"*64, binaries=binaries)
        self.audit()
        self.data["build"]["revision"] = "untagged"
        with self.assertRaisesRegex(ValueError, "Steelix revision"):
            self.audit()
        self.data["build"]["revision"] = "e"*40
        self.audit()
        self.data["build"]["runtime"] = "b"*64
        with self.assertRaisesRegex(ValueError, "same Steelix sources"):
            self.audit()
        self.data["build"]["runtime"] = "d"*64
        binaries["timing"] = "a"*64
        with self.assertRaisesRegex(ValueError, "Different Steelix timing build"):
            self.audit()

    def test_webgpu_verification_and_trials_must_match(self):
        self.rows["ort-vulkan", "timing", 1]["result"]["cpu_fallback_allowed"] = True
        with self.assertRaisesRegex(ValueError, "WebGPU policy"):
            self.audit()

    def test_gpu_only_unavailable_does_not_create_a_timing(self):
        from unittest.mock import patch
        from tools.ultralytics import benchmark
        from tools.webgpu_trace import UNSUPPORTED
        key = ("yolo26n-cls", 1, "ort-vulkan")
        row = self.rows["ort-vulkan", "verify", 1]
        row.pop("result")
        row["error"] = UNSUPPORTED
        with self.assertRaises(ValueError):
            self.audit()
        self.data["rows"] = [r for r in self.data["rows"] if r is row or r["case"]["backend"] != "ort-vulkan"]
        cases = self.audit()
        self.assertEqual(self.records.quality(cases[key]), "missing")
        self.assertNotIn("samples_per_second", self.records.measurements(key, cases[key]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ort-vulkan-verify-1.json"
            benchmark.write(path, row)
            case = dict(model="yolo26n-cls", batch=1)
            with patch.object(benchmark, "measurement", return_value=(row["case"], None, path)):
                prior = benchmark.recorded_vulkan(None, case, path.parent, {}, "verify", 1)
                self.assertTrue(self.records.unsupported(prior))
                benchmark.write(path, dict(row, case=dict(row["case"], binary="different")))
                with self.assertRaisesRegex(ValueError, "differs from"):
                    benchmark.recorded_vulkan(None, case, path.parent, {}, "verify", 1)
        row["error"] = "unexpected"
        with self.assertRaises(ValueError):
            self.audit()

    def test_only_new_model_launches_vulkan_in_every_pass(self):
        import gzip
        import os
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from tools.ultralytics import benchmark

        old, new = "yolo26n-cls", "yolo26n-seg"
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "study.json.gz"
        path.write_bytes(gzip.compress(json.dumps(self.data).encode()))
        sample = self.rows["ort-vulkan", "verify", 1]["case"]
        launches = []

        def prepare(folder, cache, name, batch):
            return dict(model=name, batch=batch, **{k: sample[k] for k in ("input", "graph", "task", "shape")})

        def execute(args, case, binary, dest, ref, *, recorded_control=False):
            self.assertFalse(recorded_control)
            key = case["backend"], case["mode"], case["trial"]
            launches.append((case["model"], *key))
            return self.rows[key]["result"], ref

        def digest(file):
            if file.name.startswith("ort-"):
                return self.rows["ort-vulkan", file.stem.removeprefix("ort-"), 1]["case"]["binary"]
            return "b" * 64 if file.name == "asan" else sample["reference"]

        argv = ["benchmark", "--dir", str(root), "--models", old, new, "--batches", "1",
                "--backends", "ort-vulkan", "steelix-vulkan"]
        with (patch.dict(os.environ), patch("builtins.print"), patch.object(sys, "argv", argv),
              patch.dict(sys.modules, {"tools.ultralytics.cases": SimpleNamespace(prepare=prepare)}),
              patch.object(benchmark.heap_counts, "runtime", return_value=root / "asan"),
              patch.multiple(benchmark, PUBLISHED=path, execute=execute, sha=digest,
                             host_identity=lambda _: dict(self.data["host"]),
                             digest=lambda _: sample["host"],
                             launch=lambda *a, **k: self.fail("unexpected native process"))):
            self.assertEqual(benchmark.main(), 0)
        self.assertEqual([(n, mode, i) for n, rt, mode, i in launches if rt == "ort-vulkan"],
                         [(new, mode, i) for rt, mode, i in self.rows if rt == "ort-vulkan"])
        self.assertEqual({name for name, rt, *_ in launches if rt == "steelix-vulkan"}, {old, new})
        for (rt, mode, trial), row in self.rows.items():
            if rt == "ort-vulkan":
                dest = root / "results" / old / "1" / f"{rt}-{mode}-{trial}.json"
                self.assertEqual(json.loads(dest.read_bytes()), dict(row, recorded_control=True))

    def test_archived_vulkan_timing_needs_no_runner_but_live_builds_must_match(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from tools.ultralytics import benchmark

        root = Path(self.enterContext(TemporaryDirectory()))
        sample = self.rows["ort-vulkan", "verify", 1]["case"]
        case = {k: sample[k] for k in ("model", "batch", "task", "shape", "input", "graph")}
        rows = {(1, mode, i): r for (side, mode, i), r in self.rows.items() if side == "ort-vulkan"}
        builds = {mode: rows[1, mode, 1]["case"]["binary"] for mode in ("timing", "allocations", "heap")}
        args = SimpleNamespace(bin=root, passes=["timing"], runs=20, warmup=3, samples=10,
                               host=sample["host"], ort_binaries=builds)
        with patch.object(benchmark, "sha", side_effect=AssertionError("unexpected binary lookup")):
            for mode in ("verify", "timing"):
                saved = benchmark.recorded_vulkan(args, case, root, {sample["model"]: rows}, mode, 1)
                self.assertEqual(saved, dict(rows[1, mode, 1], recorded_control=True))
        with patch.object(benchmark, "sha", return_value="0" * 64):
            for mode in builds:
                with self.assertRaisesRegex(ValueError, "recorded ONNX Runtime build"):
                    benchmark.measurement(args, case, "ort-cpu", mode, 1, root)

    def test_interrupted_vulkan_pass_measures_only_the_suffix_and_still_audits(self):
        import os
        import sys
        from datetime import datetime
        from types import SimpleNamespace
        from unittest.mock import patch
        from tools.ultralytics import benchmark

        root = Path(self.enterContext(TemporaryDirectory()))
        side, modes = "ort-vulkan", ("timing", "cold-load")
        verify = self.rows[side, "verify", 1]
        sample = verify["case"]
        dest = root / "results" / sample["model"] / "1"
        dest.mkdir(parents=True)
        (root / "results/work").mkdir()
        benchmark.write(dest / "ort-vulkan-verify-1.json", verify)
        for mode in modes:
            benchmark.write(dest / f"ort-vulkan-{mode}-1.json", self.rows[side, mode, 1])
        case = {k: sample[k] for k in ("model", "batch", "task", "shape", "input", "graph")}
        calls = []

        def launch(*args, shader_cache, **kw):
            mode = "cold-load" if shader_cache else "timing"
            if shader_cache:
                (shader_cache / "entry").write_bytes(b"cache")
            calls.append(mode)
            return dict(self.rows[side, mode, calls.count(mode) + 1]["result"]), "Release"

        def digest(file):
            self.assertEqual(file.parent.name, "raw-vulkan")
            return self.data["host"]["vulkan"] if file.suffix == ".dll" else sample["binary"]

        argv = ["benchmark", "--dir", str(root), "--models", sample["model"], "--batches", "1",
                "--backends", side, "--passes", *modes]
        with (patch.dict(os.environ), patch("builtins.print"), patch.object(sys, "argv", argv),
              patch.object(benchmark, "datetime", wraps=datetime) as clock,
              patch.dict(sys.modules, {"tools.ultralytics.cases": SimpleNamespace(prepare=lambda *a: case)}),
              patch.multiple(benchmark, vulkan_controls=lambda path: {}, launch=launch, sha=digest,
                             host_identity=lambda _: dict(self.data["host"]), digest=lambda _: sample["host"])):
            # Mock processes can finish within the same tick of the Windows clock.
            clock.now.side_effect = [
                datetime.fromisoformat(self.rows[side, mode, i]["utc"])
                for mode in modes for i in range(2, self.records.PASSES[mode][0] + 1)
            ]
            self.assertEqual(benchmark.main(), 0)
            for (rt, mode, trial), row in self.rows.items():
                if rt == side and mode in modes:
                    saved = json.loads((dest / f"{side}-{mode}-{trial}.json").read_bytes())
                    if trial == 1:
                        self.assertEqual(saved, dict(row, recorded_control=True))
                    row.update(saved)
            self.audit()
            self.assertEqual(benchmark.main(), 0)
        self.assertEqual(calls, ["timing"] * 4 + ["cold-load"] * 2)

    def test_separate_controls_retain_their_own_order(self):
        for (side, _, _), row in self.rows.items():
            if side == "ort-vulkan":
                row["recorded_control"] = True
                row["utc"] = row["utc"].replace("2026", "2025")
        self.audit()
        a = self.rows["ort-vulkan", "timing", 1]
        b = self.rows["ort-vulkan", "timing", 2]
        a["utc"], b["utc"] = b["utc"], a["utc"]
        with self.assertRaisesRegex(ValueError, "did not alternate"):
            self.audit()

    def test_verify_uses_the_planned_task_and_cpu_output_as_reference(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from tools.ultralytics import benchmark

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "1").mkdir()
            (root / "1/outputs.json").write_text(json.dumps([["classes", [1, 2]]]))
            np.array([.3, .7], "<f4").tofile(root / "1/out0.bin")
            args = SimpleNamespace(cache=root)
            ref = None
            for side in ("ort-cpu", "steelix-cpu"):
                row = self.rows[side, "verify", 1]
                raw = dict(row["result"], memory=None, allocation_counters=None)
                dest = root / (side + ".json")
                with patch.object(benchmark, "launch", return_value=(raw, "Release")):
                    info, ref = benchmark.execute(args, row["case"], Path(side), dest, ref)
                self.assertEqual(info["outputs"][0]["changed_decisions"], 0)
                self.assertEqual(json.loads(dest.read_bytes())["result"]["outputs"], info["outputs"])
                self.assertEqual(ref["classes"].argmax(), 1)

    def test_resume_requires_both_runtimes_in_the_planned_order(self):
        with TemporaryDirectory() as tmp:
            plan = {}
            for side in self.records.SIDES:
                item = self.rows[side, "timing", 1]
                path = Path(tmp) / side
                plan[side] = (item["case"], None, path)
                self.assertFalse(self.records.reusable(plan))
                path.write_text(json.dumps(item))
            self.assertEqual(len(self.records.reusable(plan)), 4)
            self.assertFalse(self.records.reusable(dict(reversed(plan.items()))))
            plan["steelix-cpu"][0]["binary"] = "0"*64
            self.assertFalse(self.records.reusable(plan))

    def test_incomplete_measurements_are_neither_saved_as_success_nor_reused(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from tools.ultralytics import benchmark

        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "trial.json"
            args = SimpleNamespace(cache=dest.parent)
            for mode, error in (("timing", "full batch"), ("memory", "RAM or VRAM")):
                row = self.rows["steelix-vulkan", mode, 1]
                case, result = row["case"], row["result"]
                if mode == "timing":
                    case["batch"] = 4
                else:
                    result["memory"]["gpu_samples"] = 0
                plan = {1: (case, None, dest)}
                with patch.object(benchmark, "launch", return_value=(result, None)):
                    with self.assertRaisesRegex(ValueError, error):
                        benchmark.execute(args, *plan[1], None)
                self.assertIn(error, json.loads(dest.read_bytes())["error"])
                dest.write_text(json.dumps(row))  # Earlier runners saved these as successes.
                self.assertFalse(self.records.reusable(plan))

    def test_resume_needs_complete_timings_and_memory_samples(self):
        with TemporaryDirectory() as tmp:
            for side, mode, field in (("ort-cpu", "timing", "latency_ns"),
                                      ("steelix-cpu", "memory", "peak_rss_bytes"),
                                      ("ort-vulkan", "cold-memory", "peak_dedicated_vram_bytes")):
                row = self.rows[side, mode, 1]
                path = Path(tmp) / "trial.json"
                plan = {1: (row["case"], None, path)}
                path.write_text(json.dumps(row))
                self.assertTrue(self.records.reusable(plan))
                fields = row["result"].get("memory", row["result"])
                value = fields.pop(field)
                path.write_text(json.dumps(row))
                self.assertFalse(self.records.reusable(plan))
                with self.assertRaisesRegex(ValueError, "RAM or VRAM|sample count"):
                    self.audit()
                fields[field] = value

    def test_timing_pairs_must_alternate(self):
        a = self.rows["steelix-cpu", "timing", 3]
        b = self.rows["ort-cpu", "timing", 3]
        a["utc"], b["utc"] = b["utc"], a["utc"]
        with self.assertRaisesRegex(ValueError, "did not alternate"):
            self.audit()

    def test_timed_calls_have_to_fit_the_clock(self):
        result = self.rows["ort-vulkan", "timing", 2]["result"]
        result["elapsed_ns"] = sum(result["latency_ns"]) - 1
        with self.assertRaisesRegex(ValueError, "Inconsistent timing"):
            self.audit()

    def test_first_use_requires_separate_active_caches_and_alternating_order(self):
        item = self.rows["ort-vulkan", "cold-memory", 1]
        item["result"]["shader_cache_bytes"] = 0
        with self.assertRaisesRegex(ValueError, "driver writes"):
            self.audit()
        item["result"]["shader_cache_bytes"] = 1024
        a = self.rows["steelix-vulkan", "cold-load", 2]
        b = self.rows["ort-vulkan", "cold-load", 2]
        a["utc"], b["utc"] = b["utc"], a["utc"]
        with self.assertRaisesRegex(ValueError, "did not alternate"):
            self.audit()

    def test_first_use_is_scored_separately_and_only_for_vulkan(self):
        from tools.ultralytics import summary

        self.rows["ort-vulkan", "cold-load", 2]["result"]["load_ns"] = 20
        self.rows["ort-vulkan", "cold-load", 3]["result"]["load_ns"] = 15
        for i in (2, 3):
            self.rows["ort-vulkan", "cold-load", i]["result"]["load_first_ns"] = 24
        pairs = self.audit()
        entries = []
        for label, device in (("CPU", "cpu"), ("GPU", "vulkan")):
            pair = {}
            for rt in ("ort", "steelix"):
                key = "yolo26n-cls", 1, f"{rt}-{device}"
                pair[rt] = self.records.measurements(key, pairs[key])
            entries.append((label, 1, pair))
        self.assertEqual(entries[1][2]["ort"]["cold_load_ms"], 15 / 1e6)
        self.assertEqual(entries[1][2]["ort"]["load_ms"], 8 / 1e6)
        results = [(dict(model="yolo26n-cls"), entries)]
        cold = [(device, key, winner) for _, device, _, key, winner in summary.scores(results)
                if key.startswith("cold_")]
        self.assertEqual(len(cold), 4)
        self.assertIn(("GPU", "cold_load_ms", "steelix"), cold)

    def test_startup_charts_pair_cache_states_without_counting_a_second_warm_run(self):
        from tools.ultralytics import figures, summary

        row = dict(backend="cpu", load_ms=2., load_first_ms=3., median_ms=1., ram=5., alloc={})
        models = []
        for load, first, ram, vram in [(1., 4., 4., 2.), (9., 16., 2., 6.)]:
            gpu = dict(row, backend="WGPU", vram=1., cold_load_ms=load, cold_first_ms=first,
                       cold_ram_mib=ram, cold_vram_mib=vram)
            groups = [("CPU", 1, dict(steelix=row, ort=row)), ("GPU", 1, dict(steelix=gpu, ort=gpu))]
            models.append((dict(model="sample", host={}), groups))
        _, rows = summary.overview({"classify": models})
        cpu, shared, empty = figures.cache_rows(rows)[0][1]
        self.assertEqual(len(rows[0][1]), 2)
        self.assertEqual([cpu[1], shared[1], empty[1]], [1, "1 · Shared", "1 · Empty"])
        for rt, fresh in empty[2].items():
            self.assertAlmostEqual(fresh["load_ms"], 3.)
            self.assertAlmostEqual(fresh["load_first_ms"], 8.)
            self.assertEqual((fresh["ram"], fresh["vram"]), (3., 4.))
            self.assertIsNone(fresh["median_ms"])
            self.assertGreater(shared[2][rt]["median_ms"], 0)

    def test_tail_times_use_every_call(self):
        pairs = self.audit()
        key = ("yolo26n-cls", 1, "steelix-vulkan")
        row = self.records.measurements(key, pairs[key])
        self.assertEqual(row["p95_ms"], 95 / 1e6)
        self.assertEqual(row["p99_ms"], 99 / 1e6)
        self.assertEqual(row["alloc"]["asan_requests_per_call"], 0)

    def test_reject_stale_trials_or_mixed_devices(self):
        import copy
        for side, mode, section, field, invalid in [
            ("ort-vulkan", "timing", "case", "input", "f"*64),
            ("steelix-vulkan", "verify", "case", "binary", "a"*64),
            ("ort-vulkan", "memory", "result", "device", "another GPU"),
            ("steelix-vulkan", "timing", "result", "device", "GPU (Vulkan)"),
            ("ort-vulkan", "verify", "result", "provider_nodes", {"CPUExecutionProvider": 1}),
            ("ort-cpu", "timing", "result", "ort_build", "other"),
            ("steelix-cpu", "heap", "case", "asan", "d"*64),
        ]:
            with self.subTest(field=field):
                row = self.rows[side, mode, 1][section]
                original = copy.deepcopy(row[field])
                row[field] = invalid
                with self.assertRaises(ValueError):
                    self.audit()
                row[field] = original
        rows = self.data["rows"]
        rows.append(rows[0])
        with self.assertRaises(ValueError):
            self.audit()
        del rows[-2:]
        with self.assertRaises(ValueError):
            self.audit()

    def test_changes_require_a_matching_optimizer_control(self):
        row = self.rows["steelix-vulkan", "verify", 1]
        row["result"]["outputs"][0]["changed_decisions"] = 1
        with self.assertRaisesRegex(ValueError, "optimizer controls"):
            self.audit()
        c = dict(self.rows["ort-cpu", "verify", 1]["case"], optimization="disabled")
        self.data["controls"].append(dict(case=c, result=self.rows["ort-cpu", "verify", 1]["result"]))
        self.audit()
        c["binary"] = "d"*64
        with self.assertRaises(ValueError):
            self.audit()


    def test_control_must_confirm_instability_on_the_same_output(self):
        from tools.ultralytics.records import quality, validate_outputs

        row = dict(name="boxes", shape=[1, 300, 6], outside=4, max_abs=.01,
                   missing_above_0_001=0, extra_above_0_001=0,
                   max_score_error=1.e-6, outside_rows=2, threshold_crossings=0,
                   highest_affected_score=.0003,
                   **{"rows_outside_above_0.001": 0, "rows_above_0.001": 2})
        check = {"outputs": [row]}
        pair = {("verify", 1): check}
        self.assertEqual(quality(pair), "raw difference")
        pair["control", 1] = {"outputs": [dict(row, outside=0, outside_rows=0)]}
        self.assertEqual(quality(pair), "raw difference")
        pair["control", 1] = {"outputs": [dict(row, name="different")]}
        self.assertEqual(quality(pair), "raw difference")
        pair["control", 1] = {"outputs": [dict(row)]}
        self.assertEqual(quality(pair), "control confirms low scores")
        validate_outputs([row], 1, "detect")
        for field in ("missing_above_0_001", "max_score_error", "threshold_crossings"):
            corrupt = row.copy()
            del corrupt[field]
            with self.assertRaises(ValueError):
                validate_outputs([corrupt], 1, "detect")
        row["rows_outside_above_0.001"] = 1
        self.assertEqual(quality(pair), "raw difference")
        row["rows_outside_above_0.001"] = 2
        self.assertEqual(quality(pair), "reordered detections")
        row["missing_above_0_001"] = 1
        self.assertEqual(quality(pair), "decision change")

    def test_image_api_needs_the_expected_fields_and_real_batch_size(self):
        from tools.ultralytics import records

        name = "yolo26n-seg"
        spec = dict(shape=[1, 3, 640, 640], task="segment", graph="f"*64)
        build = dict(stock="a"*64, adapter="b"*64, runtime="d"*64, revision=records.REVISION)
        for key, file in (("patch", "steelix.patch"), ("verifier", "verify.rs"), ("manifest", "Cargo.toml.in")):
            build[key] = records.text_digest(records.HERE / file)
        rows = []
        order = ["bus.jpg", "zidane.jpg", "boats.jpg"]
        for b in records.BATCHES:
            cpu = dict(batch=b, shape=[640, 640], provider="CPUExecutionProvider")
            row = dict(model=name, batch=b, graph=records.FILES[f"{name}.onnx"],
                       build=build, padding="fixed", images=(order*3)[:b], cpu=cpu)
            for backend, device in [("cpu", "CPU"), ("wgpu", "GPU (Vulkan)")]:
                row["steelix-"+backend] = dict(cpu, provider=f"Steelix {device} (batch {b})",
                                              errors=dict(box_px=0, score=0, mask_error=0))
            rows.append(row)

        def validate():
            records.validate_app(rows, {name: spec}, "GPU (Vulkan)", [name])

        validate()
        for change in ({"provider": "Steelix CPU (batch 1)"}, {"errors": {"box_px": 0}},
                       {"errors": dict(box_px=0, score=0, mask_error=.01)}):
            old = rows[-1]["steelix-cpu"]
            rows[-1]["steelix-cpu"] = dict(old, **change)
            with self.assertRaises(ValueError):
                validate()
            rows[-1]["steelix-cpu"] = old
        build["patch"] = "0"*64
        with self.assertRaises(ValueError):
            validate()


class StudyPairs(unittest.TestCase):
    def test_combined_plot_labels_the_shared_vulkan_api(self):
        from unittest.mock import patch
        from tools.ultralytics import summary

        host = dict(cpu="CPU", libraries={"webgpu_dawn.dll": "abc"}, ort_webgpu="Vulkan")
        row = dict(host=host, **{"steelix-wgpu-1": {"device": "GPU (Vulkan)"}})
        source = dict(host=dict(cpu="CPU", vulkan="abc"), rows=[])
        results = [(dict(host=dict(steelix_gpu="GPU (Vulkan HAL)")),
                    [(d, b, {"steelix": dict(backend="CPU", samples_per_second=1, median_ms=1),
                             "ort": dict(backend="CPU", samples_per_second=1, median_ms=1)})
                     for d in ("CPU", "GPU") for b in summary.BATCHES])]
        with patch.object(summary, "validate_coverage"), patch.object(summary, "split_hub",
                return_value={"joint": [], "serial": []}):
            _, plot = summary.cross_study(results, source, {"a": row})
            self.assertEqual(plot[0][1][-1][2]["steelix"]["backend"], "WGPU (Vulkan)")
            row["binaries"] = {"steelix": "a" * 64, "ort": "b" * 64}
            source["rows"] = [dict(case=dict(backend="steelix-cpu", mode="timing", binary="c" * 64), result={})]
            with self.assertRaisesRegex(ValueError, "binary changed"):
                summary.cross_study(results, source, {"a": row})
            results[0][0]["revision"] = "e" * 40
            snapshot = dict(revision="d" * 40, binaries=row["binaries"])
            source["hub_snapshot"] = snapshot
            with self.assertRaisesRegex(ValueError, "Unverified"):
                summary.cross_study(results, source, {"a": row})
            labels, _ = summary.cross_study(results, source, {"a": row}, paired_snapshot=snapshot)
            self.assertIn("eeeeeee", labels["ultra"][1])
            source["rows"] = [dict(case=dict(backend="ort-cpu", mode="timing", binary="c" * 64),
                                   result=dict(ort_build="changed"))]
            row["ort_build"] = "old"
            with self.assertRaisesRegex(ValueError, "binary changed"):
                summary.cross_study(results, source, {"a": row}, paired_snapshot=snapshot)
            row["steelix-wgpu-1"]["device"] = "Other (Vulkan)"
            with self.assertRaisesRegex(ValueError, "adapter changed"):
                summary.cross_study(results, source, {"a": row})

    def test_missing_hub_outputs_fail_the_combined_gate(self):
        from tools.ultralytics.report import exceptions
        failures = list(exceptions([], {}, {"example": {}}))
        self.assertEqual(len(failures), 2)
        self.assertIn("example (Steelix)", failures[0])
        self.assertIn("example (ONNX Runtime)", failures[1])

    def test_incomplete_pairs_and_silent_serial_fallbacks_never_look_joint(self):
        from tools.ultralytics.summary import split_hub

        item = {f"{rt}-{dev}-{b}": {"execution_batch": b, "trials": [1]}
                for rt in ("ort", "steelix") for dev in ("cpu", "wgpu") for b in (1, 4, 8)}
        hub = {"example": item}
        self.assertEqual(split_hub(hub), {"joint": [item], "serial": []})
        item["ort-wgpu-8"]["execution_batch"] = 1
        self.assertEqual(split_hub(hub), {"joint": [], "serial": [item]})
        item["steelix-cpu-4"]["execution_batch"] = 1
        with self.assertRaisesRegex(ValueError, "example steelix-cpu-4"):
            split_hub(hub)
        item["ort-cpu-4"]["error"] = "run failed"
        with self.assertRaisesRegex(ValueError, "example ort-cpu-4"):
            split_hub(hub)


class PublishedStudy(unittest.TestCase):
    def test_archive_reproduces_the_catalog_and_every_plotted_rate(self):
        import gzip
        import re
        from tools.ultralytics import records, report, summary

        docs = Path(__file__).resolve().parents[1] / "docs"
        card = (docs / "ultralytics.md").read_text(encoding="utf-8")
        data = json.loads(gzip.decompress(report.DATA.read_bytes()))
        hub = json.loads((docs / "hub-results.json").read_bytes())
        results, labels, _, cases = report.study(data, hub)
        self.assertEqual(len(cases), 1_320)
        self.assertEqual(len(data["rows"]), 14_520)
        self.assertEqual(len(data["app"]), 276)
        scores = list(summary.scores(results))
        self.assertEqual(len(scores), 11_990)
        self.assertEqual(sum(m == "batch_scaling" for _, _, _, m, _ in scores), 440)
        self.assertEqual(sum(m in records.COLD_FIELDS for _, _, _, m, _ in scores), 1_320)
        rows = list(summary.csv_rows(results, cases))
        checks = {key: group["verify", 1] for key, group in cases.items()}
        self.assertEqual(len(rows), sum("error" not in check for check in checks.values()))
        for r in rows:
            check = checks[r["model"], r["batch"], f"{r['runtime']}-{r['api']}"]
            self.assertEqual(r["cpu_nodes_in_webgpu"] or 0, sum(check.get("cpu_ops", {}).values()))
        self.assertEqual(card, report.document(results, cases, hub))
        self.assertEqual(
            (docs / "ultralytics.csv").read_text(encoding="utf-8"),
            summary.csv_text(rows),
        )
        for asset in re.findall(r"\((assets/[^)]+)\)", card):
            self.assertTrue((docs / asset.partition("?")[0]).is_file(), asset)
        parts = summary.tasks(results)
        self.assertEqual(parts.keys(), summary.TASKS.keys())
        self.assertEqual(set(labels), set(records.MODELS))
        self.assertEqual(sum(map(len, parts.values())), len(labels))
        _, grouped = summary.overview(parts)
        from collections import Counter
        import xml.etree.ElementTree as ET
        catalog = "assets/ultralytics-all.svg"
        svg = ET.parse(docs / catalog)
        self.assertIn(catalog, card)
        self.assertIn(catalog, (docs.parent / "README.md").read_text(encoding="utf-8"))
        self.assertCountEqual([e.get("id") for e in svg.iter() if e.get("id", "").startswith("model-")],
                              ["model-" + name for name in labels])
        text = [e.text for e in svg.findall(".//{*}text")]
        for batch in records.BATCHES:
            self.assertEqual(text.count(f"Batch {batch}"), len(labels))
        rates = Counter(f"{item['samples_per_second']:.1f}" for _, group in results
                        for _, _, pair in group for item in pair.values() if "samples_per_second" in item)
        self.assertFalse(rates - Counter(text))
        for task in [*parts, "overview"]:
            file = f"assets/ultralytics-{task}.png"
            self.assertTrue((docs / file).is_file())
            self.assertIn(file, card)
        for _, group in [*grouped, *results]:
            self.assertEqual([(d, b) for d, b, _ in group],
                             [(d, b) for d in ("CPU", "GPU") for b in (1, 4, 8)])
