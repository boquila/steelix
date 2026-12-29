"""Exercise saved suite results and cache hits without a driver or inference runtime."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import benchmark_performance as suite
import iterate
import iteration_cache as cache
from performance_gate import valid_outputs
import study
import text_inputs


class SavedSeriesTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(cache, "ROOT", root))
        self.output = self.enterContext(patch("sys.stdout", new_callable=io.StringIO))
        for target in ("iterate.build", "iterate.host_settings", "iterate.supplement.device_zero",
                       "iterate.supplement.measure", "iterate.quick.prepare", "iterate.suite.launch",
                       "iterate.benchmark_load.run", "iterate.study.host_identity"):
            self.enterContext(patch(target, side_effect=AssertionError(f"Unexpected {target}")))

    def saved(self, *args):
        self.assertEqual(iterate.main(["--saved", *args]), 0)
        with (cache.ROOT / "latest.csv").open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_saved_rates_and_output_checks_match_all_seven_paths(self):
        def case(record):
            return record["runtime"], record["backend"], record["batch"]

        paths = {
            "Steelix CPU": (None, "steelix", "cpu"),
            "ONNX Runtime CPU": (None, "ort", "cpu"),
            "Steelix WGPU/Vulkan": (None, "steelix", "wgpu"),
            "Steelix CUDA": ("cuda", "steelix", "cuda"),
            "ONNX Runtime WebGPU/Vulkan": (None, "ort", "wgpu"),
            "ONNX Runtime WebGPU/D3D12": ("windows_webgpu", "ort", "wgpu"),
            "ONNX Runtime CUDA": ("ort_cuda", "ort", "cuda"),
        }
        models = json.loads(cache.PUBLISHED.read_bytes())["models"]
        rows = self.saved(*suite.MODELS, "--batches", "1", "4", "8")
        indexed = {(r["model"], int(r["batch"]), r["backend"]): r for r in rows}
        self.assertEqual(len(rows), len(indexed))
        self.assertEqual(len(indexed), 5 * 3 * 7)
        failed = 0
        for model in models:
            name = model["model"]
            for label, (source, runtime, backend) in paths.items():
                series = model[source] if source else model
                for batch in (1, 4, 8):
                    with self.subTest(model=name, batch=batch, backend=label):
                        row = indexed[name, batch, label]
                        key = runtime, backend, batch
                        rates = [batch * len(t["latency_ns"]) * 1e9 / t["elapsed_ns"]
                                 for t in series["trials"] if t["mode"] == "timing" and case(t) == key]
                        check, = [c for c in series["checks"] if case(c) == key]
                        passed = valid_outputs(name, batch, check["outputs"])
                        failed += not passed
                        for field in ("revision", "created_utc"):
                            self.assertEqual(row[field], series.get(field, model[field]))
                        self.assertEqual(row["outputs_passed"], str(passed))
                        self.assertEqual(row["device"], "CPU" if backend == "cpu" else "GPU")
                        self.assertEqual(float(row["samples_per_second"]), median(rates))
                        self.assertEqual(float(row["low_inputs_s"]), min(rates))
                        self.assertEqual(float(row["high_inputs_s"]), max(rates))
        self.assertEqual(sum(line.endswith("DIFF") for line in self.output.getvalue().splitlines()), failed)

    def test_saved_limits_the_selection_and_rejects_live_options(self):
        rows = self.saved("perch-v2", "--batches", "4")
        self.assertEqual([(r["model"], r["batch"]) for r in rows], [("perch-v2", "4")] * 7)
        for option in (["--runner", "steelix-bench"], ["--allocations"], ["--backend", "cuda"],
                       ["--runs", "7"], ["--repeats", "1"]):
            with self.subTest(option=option), patch("sys.stderr"), self.assertRaises(SystemExit):
                iterate.main(["perch-v2", "--saved", *option])


class SuiteCacheTests(unittest.TestCase):
    def setUp(self):
        self.models = {m["model"]: m for m in json.loads(cache.PUBLISHED.read_bytes())["models"]}
        self.refs = Path(self.enterContext(TemporaryDirectory()))
        self.ort = SimpleNamespace(__version__="test", get_build_info=lambda: "build")
        self.enterContext(patch.dict(sys.modules, onnxruntime=self.ort))
        self.enterContext(patch.object(suite, "stage", side_effect=AssertionError("unexpected staging")))
        self.files = {}
        self.digest = study.digest
        self.hashes = self.enterContext(patch.object(
            study, "digest", side_effect=lambda p: self.digest(p) if p.suffix == ".npz" else self.files[p]))

    def prepare(self, name):
        model = self.models[name]
        for check in model["ort_cuda"]["checks"]:
            batch = str(check["batch"])
            path = self.refs / batch / f"{name}.ort-cpu.npz"
            path.parent.mkdir(exist_ok=True)
            key = [model["inputs"][batch], study.THREADS, self.ort.__version__, self.ort.get_build_info()]
            np.savez(path, key=json.dumps(key, sort_keys=True))
            check["reference_sha256"] = self.digest(path)
        return model

    def test_missing_pin_or_pass_skips_all_file_reads(self):
        model = self.models[study.GEMMA]
        probe = Mock(return_value=None)
        with patch.dict(model, ort_cuda={}):
            self.assertIsNone(cache.cached_suite(model, (1,), self.refs, probe))
        probe.assert_not_called()
        self.assertIsNone(cache.cached_suite(model, (1,), self.refs, probe))
        self.hashes.assert_not_called()

    def prepare_gemma(self):
        # Exercise the staging preprocessor without loading a real tokenizer.
        module = Mock()
        module.Tokenizer.from_file.return_value.encode.side_effect = lambda text: SimpleNamespace(
            ids=[len(text)] * text_inputs.WIDTH, attention_mask=[1] * text_inputs.WIDTH)
        self.enterContext(patch.dict(sys.modules, tokenizers=module))
        self.enterContext(patch.dict(text_inputs.TEXT_HASHES))
        self.files.update({study.GEMMA_DIR / k: v["sha256"] for k, v in study.GEMMA_FILES.items()})
        ids, mask, _ = text_inputs.text_inputs(study.GEMMA_DIR, max(suite.BATCHES))
        self.hashes.reset_mock()
        for batch in suite.BATCHES:
            digest = sha256(ids[:batch].tobytes() + mask[:batch].tobytes()).hexdigest()
            text_inputs.TEXT_HASHES[batch] = digest
            self.models[study.GEMMA]["inputs"][str(batch)]["input_sha256"] = digest
        return self.prepare(study.GEMMA)

    def test_all_batches_share_one_verification_of_graph_weights_and_tokenizer(self):
        model = self.prepare_gemma()
        pins = {c["batch"]: c["reference_sha256"] for c in model["ort_cuda"]["checks"]}
        rows = cache.cached_suite(model, (8, 1, 4), self.refs, lambda *args: args)
        self.assertEqual(rows, [(b, model["inputs"][str(b)], pins[b]) for b in (8, 1, 4)])
        reads = [c.args[0] for c in self.hashes.call_args_list if c.args[0].suffix != ".npz"]
        self.assertCountEqual(reads, self.files.keys())

    def test_edited_passage_invalidates_only_batches_that_contain_it(self):
        model = self.prepare_gemma()
        second = list(text_inputs.PASSAGES)[1]
        probe = Mock(return_value=True)
        with patch.dict(text_inputs.PASSAGES, {second: text_inputs.PASSAGES[second] + " changed"}):
            self.assertEqual(cache.cached_suite(model, (1,), self.refs, probe), [True])
            self.assertIsNone(cache.cached_suite(model, (1, 4), self.refs, probe))

    def test_reference_bytes_and_cpu_build_must_both_match(self):
        model = self.prepare(study.GEMMA)
        args = model, (1,), self.refs, Mock(return_value=True)
        with patch.object(self.ort, "__version__", "different"):
            self.assertIsNone(cache.cached_suite(*args))
        with (self.refs / "1" / f"{study.GEMMA}.ort-cpu.npz").open("ab") as stream:
            stream.write(b"changed")
        self.assertIsNone(cache.cached_suite(*args))

    def test_specialized_batch_checks_original_graph_and_consumed_photos(self):
        model = self.prepare("yolo26n-seg")
        graph = study.SUITE / "yolo26n-seg.onnx"
        self.files.update({suite.ASSETS / k: study.MANIFEST["assets"][k]["sha256"] for k in study.PHOTOS})
        self.files[graph] = model["inputs"]["1"]["model_sha256"]
        args = model, (8,), self.refs, Mock(return_value=True)
        self.assertEqual(cache.cached_suite(*args), [True])
        reads = [c.args[0] for c in self.hashes.call_args_list if c.args[0].suffix != ".npz"]
        self.assertCountEqual(reads, self.files.keys())
        self.files[graph] = "0" * 64
        self.assertIsNone(cache.cached_suite(*args))
