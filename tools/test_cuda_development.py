"""Reconcile the published development charts and CSVs with the saved trials."""

import csv
import gzip
import json
import unittest
from collections import defaultdict
from statistics import median
from xml.etree import ElementTree

from performance_gate import valid_outputs
from performance_report import trial_row
from study import GEMMA, ROOT, SPECIESNET, hardware_name

DOCS = ROOT / "docs"
RATE = "samples_per_second"
LABELS = ("initial", "cuda", "wgpu")
FIRST_REVISION = "9f2cae8defe4fc02507d99868d5e1888176ecccc"
FIRST_BINARY = "b6581c1f84a283fe4b977337f200bacd0e4cc6e6510f2b02e106198c87f52899"
NAMES = {"yolo26n-seg": "YOLO26n-seg", SPECIESNET: "SpeciesNet", "dinov3-vits16": "DINOv3",
         "perch-v2": "Perch v2", GEMMA: "EmbeddingGemma"}


def table(name):
    with (DOCS / f"cuda-{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def bars(name):
    svg = ElementTree.parse(DOCS / f"assets/cuda-{name}.svg")
    return iter(svg.findall(".//{*}g[{*}title]"))


class CudaDevelopment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(DOCS / "cuda-development.json.gz") as file:
            cls.data = json.load(file)
        # A future README benchmark can replace the live study independently.
        revision = cls.data["progress"]["config"]["revisions"]["current"]
        study = json.loads((DOCS / "performance-comparison.json").read_bytes())
        cls.live = [m for m in study["models"] if m["revision"] == revision]

    def test_cuda_followup_uses_checked_timings_and_identical_image_outputs(self):
        import benchmark_load
        import heap_counts

        data = json.loads(gzip.decompress((DOCS / "cuda-followup.json.gz").read_bytes()))
        builds = {key: value["binaries"] for key, value in data["revisions"].items()}
        self.assertCountEqual([(c["model"], c["batch"]) for c in data["images"]],
                              [(model, b) for model in ("u2netp", "realesrgan") for b in (4, 8)])
        text = data["text"]
        self.assertEqual((text["model"], text["batch"]), (GEMMA, 4))
        self.assertEqual([t["label"] for t in text["timing"]], ["old", "updated", "updated", "old"] * 2)
        for case in [text, *data["images"]]:
            trials = case["timing"]
            self.assertCountEqual([t["label"] for t in trials], ["old", "updated"] * 4)
            for t in trials:
                benchmark_load.validate_activity(t["activity"])
                self.assertLessEqual(t["activity"]["attempts"][-1]["during"]["cpu_pct"]["max"], 20)
                self.assertEqual(t["sha256"], builds[t["label"]]["steelix-timing"])
                self.assertEqual(len(t["latency_ns"]), 100 if case is text else 50)

        for case in data["images"]:
            old, updated = case["memory"]
            self.assertEqual(old["check"]["digests"], updated["check"]["digests"])
            self.assertEqual(len(old["check"]["digests"]), 7 if case["model"] == "u2netp" else 1)
            self.assertTrue(old["check"]["passed"] and updated["check"]["passed"])
            self.assertEqual(old["execution_batch"], 1)
            self.assertEqual(updated["execution_batch"], 2 if case["model"] == "u2netp" else 4)
            rust = case["updated_allocations"]["allocation_counters"]
            self.assertEqual((rust["allocations"], rust["reallocations"]), (0, 0))
            heap = case["updated_heap"]["allocation_counters"]["heap"]
            self.assertEqual(heap["runtime_sha256"], builds["updated"]["msvc-asan"])
            self.assertEqual(heap_counts.counts(heap, 100)["asan_requests_per_call"], 0)

    def test_default_throughput(self):
        old = self.data["defaults"]
        self.assertEqual(list(old), ["initial", "retest", "focus"])
        self.assertEqual([len(s["cases"]) for s in old.values()], [30, 26, 14])
        self.check_defaults("defaults", old, "6fc5935")

    def test_current_default_throughput(self):
        current = self.data["defaults_current"]
        self.assertEqual(list(current), ["initial", "retest"])
        initial = current["initial"]
        config = initial["config"]
        revision = self.data["progress"]["config"]["revisions"]["current"]
        earlier = self.data["defaults"]["initial"]["config"]
        self.assertEqual(config["revisions"], dict(earlier["revisions"], feature=revision))
        self.assertEqual(config["binaries"]["main"], earlier["binaries"]["main"])
        self.assertEqual(config, current["retest"]["config"])
        self.assertEqual(config["binaries"]["feature"]["timing"],
                         self.data["progress"]["config"]["sha256"]["wgpu"])

        def key(case):
            return case["model"], case["batch"], case["backend"]

        cases = {key(c): c for c in initial["cases"]}
        self.assertEqual(len(cases), 30)
        self.assertEqual(len(initial["cases"]), len(cases))
        for case in self.data["defaults"]["initial"]["cases"]:
            self.assertEqual(cases[key(case)]["inputs"], case["inputs"])
        repeats = [k for k, c in cases.items()
                   if any(d["status"] in ("loss", "missing") for d in c["differences"])]
        self.assertCountEqual([key(c) for c in current["retest"]["cases"]], repeats)
        for c in current["retest"]["cases"]:
            self.assertEqual(c["order"], cases[key(c)]["order"][::-1])
            self.assertEqual(c["inputs"], cases[key(c)]["inputs"])
        for model in self.live:
            for mode, digest in config["binaries"]["feature"].items():
                if mode == "heap" and "msvc-asan" not in model["binaries"]:
                    continue
                self.assertEqual(digest, model["binaries"]["steelix-" + mode])
            if "msvc-asan" in model["binaries"]:
                self.assertEqual(config["asan_sha256"], model["binaries"]["msvc-asan"])
        self.check_defaults("defaults-current", current, revision[:7])

    def check_defaults(self, name, phases, revision):
        branch = "branch_" + revision
        svg = ElementTree.parse(DOCS / f"assets/cuda-{name}.svg")
        self.assertIn("branch " + revision, svg.getroot().findtext("{*}desc"))
        # Pool individual trials. Taking a median of phase medians gives different results.
        rates = defaultdict(list)
        rows = iter(table(name))
        for phase, run in phases.items():
            for case in run["cases"]:
                self.assertTrue(case["passed"] and all(case["checks"]["feature_vs_main"]["bitwise_equal"]))
                for t in case["trials"]:
                    if t["mode"] == "timing":
                        r = trial_row(t)
                        rates[r["model"], r["batch"], r["backend"], t["label"]].append(r[RATE])
                for d in case["differences"]:
                    row = next(rows)
                    self.assertEqual((row["phase"], row["model"], int(row["batch"]), row["steelix_backend"],
                                      row["metric"], row["outcome"], row["main_e1d5c50"], row[branch]),
                                     (phase, d["model"], d["batch"], d["backend"], d["metric"], d["status"],
                                      *("" if d[k] is None else str(d[k]) for k in ("main", "feature"))))
        plot = bars(name)
        for model, display in NAMES.items():
            for batch in (1, 4, 8):
                for backend in ("CPU", "WGPU (Vulkan HAL)"):
                    row, group = next(rows), next(plot)
                    self.assertEqual((row["phase"], row["model"], int(row["batch"]), row["steelix_backend"]),
                                     ("combined", model, batch, backend))
                    values = [median(rates[model, batch, backend, k]) for k in ("main", "feature")]
                    self.assertEqual([float(row[k]) for k in ("main_e1d5c50", branch)], values)
                    self.assertEqual(float(row["change_percent"]), 100 * (values[1] / values[0] - 1))
                    self.assertIn(f"{display}, batch {batch}, Steelix {backend.replace(' HAL', '')}",
                                  group.findtext("{*}title"))
                    limit = max(median(v) for (m, _, b, _), v in rates.items() if m == model and b == backend)
                    self.assertEqual([t.text for t in group.findall("{*}text")[:2]], [f"{v:,.2f}" for v in values])
                    for bar, v in zip(group.findall("{*}rect"), values, strict=True):
                        self.assertAlmostEqual(float(bar.get("width")), 192 * v / limit, delta=.00051)
        self.assertIsNone(next(rows, None))
        self.assertIsNone(next(plot, None))

    def test_instrumented_heap_repeats(self):
        from heap_counts import counts

        run = self.data["heap_repeats"]
        cfg = run["config"]
        base = self.data["defaults_current"]["initial"]["config"]
        self.assertEqual(cfg["binaries"], {k: v["heap"] for k, v in base["binaries"].items()})
        self.assertEqual(cfg["revisions"], base["revisions"])
        self.assertEqual(cfg["asan_sha256"], base["asan_sha256"])
        self.assertEqual((cfg["warmup"], cfg["calls"]), (10, 100))
        self.assertEqual({k: v["requests"] for k, v in cfg["original_heap"].items()}, {"4": 49, "8": 500})
        for row in run["trials"]:
            sample = row["allocation_counters"]["heap"]
            self.assertEqual((row["model"], row["backend"], row["device"]), ("perch-v2", "wgpu", cfg["device"]))
            self.assertEqual(row["binary_sha256"], cfg["binaries"][row["label"]])
            self.assertEqual(sample["runtime_sha256"], cfg["asan_sha256"])
            self.assertEqual(len(row["latency_ns"]), 100)
            self.assertFalse(any(counts(sample, 100).values()))
        self.assertEqual(
            [(t["batch"], t["trial"], t["label"]) for t in run["trials"]],
            [(b, trial, label) for i, b in enumerate((4, 8)) for trial in (1, 2)
             for label in (("main", "feature") if (trial + i) % 2 else ("feature", "main"))],
        )

    def test_cpu_repeats(self):
        run = self.data["cpu_repeats"]
        base = self.data["defaults_current"]["initial"]
        config = self.data["controls_current"]["config"]
        self.assertTrue(run["finished"])
        for field in ("host", "reference", "manifest_sha256", "baseline_sha256"):
            self.assertEqual(run[field], config[field])
        settings = [("revision", "perch-v2", 8), ("same-binary", "perch-v2", 8),
                    ("same-binary", GEMMA, 1), ("revision", GEMMA, 1)]
        for i, (case, (kind, name, batch)) in enumerate(zip(run["cases"], settings, strict=True)):
            self.assertEqual((case["comparison"], case["model"], case["batch"]), (kind, name, batch))
            self.assertEqual((case["backend"], case["pairs"], case["warmup"], case["calls"]), ("cpu", 4, 8, 100))
            original, = [c for c in base["cases"] if (c["model"], c["batch"], c["backend"]) == (name, batch, "cpu")]
            self.assertEqual(case["inputs"], original["inputs"])
            second = "main" if kind == "same-binary" else "feature"
            for key in ("revisions", "sha256"):
                self.assertEqual(case[key], dict(config[key], feature=config[key][second]))
            trials = {"main": [], "feature": []}
            for pos, t in zip(range(8), case["trials"], strict=True):
                pair, slot = divmod(pos, 2)
                side, arm = (i + pair + slot) % 2, pair // 2
                label = ("main", "feature")[side]
                self.assertEqual((t["trial"], t["position"], t["arm"], t["label"], t["exe"]),
                                 (pair + 1, slot + 1, arm, label, f"steelix-{'ab'[side ^ arm]}.exe"))
                self.assertEqual((t["runtime"], t["backend"], t["mode"], t["device"]),
                                 ("steelix", "cpu", "timing", original["trials"][0]["device"]))
                self.assertEqual((t["model"], t["batch"], t["execution_batch"]), (name, batch, batch))
                self.assertEqual((len(t["latency_ns"]), t["memory"], t["allocation_counters"]), (100, None, None))
                trials[label].append(trial_row(t))
            keys = ("load_ms", "load_first_ms", RATE, "mean_ms", "median_ms", "p95_ms", "p99_ms")
            main = "main_" + config["revisions"]["main"][:7]
            other = "also_" + main if second == "main" else "branch_" + config["revisions"]["feature"][:7]
            for metric, diff in zip(keys, case["differences"], strict=True):
                a, b = [[t[metric] for t in values] for values in trials.values()]
                changes = [100 * (y / x - 1) for x, y in zip(a, b, strict=True)]
                losses = sum(x < 0 if metric == RATE else x > 0 for x in changes)
                self.assertEqual(diff, dict(model=name, batch=batch, steelix_backend="CPU", pairs=4, warmup=8,
                    timed_calls=100, metric=metric, unit="inputs/s" if metric == RATE else "ms",
                    better="higher" if metric == RATE else "lower", pairs_lost=losses,
                    change_percent=100 * (median(b) / median(a) - 1), median_paired_change_percent=median(changes),
                    **{main: median(a), other: median(b)}))

    def test_controls(self):
        self.check_controls("controls", self.data["controls"], "6fc5935", 48)
        current = self.data["controls_current"]
        config = self.data["defaults_current"]["initial"]["config"]
        self.assertEqual(config["revisions"], current["config"]["revisions"])
        self.assertEqual({k: v["timing"] for k, v in config["binaries"].items()},
                         current["config"]["sha256"])
        self.check_controls("controls-current", {"control28": current}, "6100b83", 35)

    def check_controls(self, table_name, controls, revision, count):
        rows = table(table_name)
        self.assertEqual(len(rows), count)
        self.assertCountEqual(
            [(r["suite"], r["model"], int(r["batch"]), r["steelix_backend"], r["metric"]) for r in rows],
            [(name, d["model"], d["batch"], d["steelix_backend"], d["metric"])
             for name, run in controls.items() for c in run["cases"] for d in c["differences"]],
        )
        for row in rows:
            suite = row["suite"]
            revisions = controls[suite]["config"]["revisions"]
            self.assertEqual((row["main_revision"], row["second_revision"]),
                             (revisions["main"], revisions["feature"]))
            same = suite == "same-binary"
            self.assertEqual(row["main_revision"] == row["second_revision"], same)
            self.assertEqual(bool(row["also_main_e1d5c50"]), same)
            self.assertNotEqual(bool(row["branch_" + revision]), same)
            case, = [c for c in controls[suite]["cases"]
                     if c["model"] == row["model"] and c["batch"] == int(row["batch"])
                     and row["steelix_backend"].lower().startswith(c["backend"])]
            difference, = [d for d in case["differences"] if d["metric"] == row["metric"]]
            self.assertEqual({k: row[k] for k in difference}, {k: str(v) for k, v in difference.items()})
            for label, column in (("main", "main_trials"), ("feature", "second_trials")):
                values = [trial_row(t)[row["metric"]] for t in case["trials"] if t["label"] == label]
                self.assertEqual(json.loads(row[column]), values)

    def test_cuda_progress_identity_and_order(self):
        progress = self.data["progress"]
        config = progress["config"]
        self.assertEqual(config["revisions"]["initial"], FIRST_REVISION)
        self.assertEqual(config["sha256"]["initial"], FIRST_BINARY)
        self.assertEqual((config["warmup"], config["trials"], config["calls"]), (8, 3, 60))
        defaults = self.data["defaults_current"]["initial"]
        for field in ("reference", "manifest_sha256"):
            self.assertEqual(config[field], defaults["config"][field])
        sources = {(c["model"], c["batch"]): c["inputs"] for c in defaults["cases"]}
        vulkan, = {c["checks"]["feature"]["check_trial"]["device"] for c in defaults["cases"]
                   if c["backend"] == "wgpu"}
        self.assertTrue(vulkan.endswith((" (Vulkan)", " (Vulkan HAL)")))
        self.assertEqual(defaults["gpu"], hardware_name(vulkan))
        if self.live:
            self.assertEqual([m["model"] for m in self.live], list(NAMES))
        for model in self.live:
            if "cuda" in model:
                self.assertEqual(config["sha256"]["cuda"], model["cuda"]["binaries"]["steelix-timing"])
            self.assertEqual(vulkan, model["host"]["steelix_gpu"])
            self.assertEqual(config["reference"][:2], [model["host"]["threads"], model["reference"]])
            for b in (1, 4, 8):
                self.assertEqual(sources[model["model"], b]["source"], model["inputs"][str(b)])
        for case in progress["cases"]:
            name, batch = case["model"], case["batch"]
            self.assertEqual(case["inputs"], sources[name, batch])
            self.assertEqual(case["gpu"], defaults["gpu"])
            self.assertEqual(set(case["checks"]), set(LABELS))
            order = []
            for trial in range(3):
                start = (list(NAMES).index(name) + (1, 4, 8).index(batch) + trial) % 3
                labels = LABELS[start:] + LABELS[:start]
                order.extend((trial + 1, i, label) for i, label in enumerate(labels, 1))
            self.assertEqual([(t["trial"], t["position"], t["label"]) for t in case["timing"]], order)
            for t in case["timing"]:
                backend = "wgpu" if t["label"] == "wgpu" else "cuda"
                device = vulkan if backend == "wgpu" else case["gpu"] + " (CUDA)"
                self.assertEqual((t["model"], t["batch"], t["execution_batch"]), (name, batch, batch))
                self.assertEqual((t["runtime"], t["backend"], t["device"]), ("steelix", backend, device))
                self.assertEqual(case["checks"][t["label"]]["device"], device)
                self.assertEqual((t["mode"], trial_row(t)["calls"]), ("timing", 60))
                self.assertIsNone(t["memory"])
                self.assertIsNone(t["allocation_counters"])

    def test_cuda_progress(self):
        progress = self.data["progress"]
        rev = progress["config"]["revisions"]
        columns = ("initial_Steelix_CUDA_" + rev["initial"][:8], "Steelix_CUDA_" + rev["current"][:8],
                   "Steelix_WGPU_Vulkan_" + rev["current"][:8])
        keys = [(m, b) for m in NAMES for b in (1, 4, 8)]
        self.assertEqual([(c["model"], c["batch"]) for c in progress["cases"]], keys)
        rows = table("development")
        warm = {}
        for case in progress["cases"]:
            model, batch = case["model"], case["batch"]
            saved = [r for r in rows if (r["model"], int(r["batch"])) == (model, batch)]
            for label, column in zip(LABELS, columns, strict=True):
                check = case["checks"][label]
                self.assertEqual([o["name"] for o in check["outputs"]], case["inputs"]["names"])
                if model == "yolo26n-seg":
                    boxes = check["outputs"][0]
                    self.assertGreater(boxes["rows_above_0.001"], 0)
                    for field in ("threshold_crossings", "changed_decisions", "rows_outside_above_0.001",
                                  "unmatched_anchors"):
                        self.assertEqual(boxes[field], 0, (model, batch, label, field))
                valid = valid_outputs(model, batch, check["outputs"])
                self.assertIs(check["valid"], valid, (model, batch, label))
                self.assertTrue(valid, (model, batch, label))
                outputs = {(o["name"], k): str(v) for o in check["outputs"] for k, v in o.items()
                           if k not in ("name", "shape")}
                outputs["", "valid"] = str(check["valid"])
                self.assertEqual({(r["output"], r["metric"]): r[column] for r in saved if r["trial"] == "check"},
                                 outputs)
            runs = [[trial_row(t) for t in case["timing"] if t["label"] == k] for k in LABELS]
            self.assertEqual([len(series) for series in runs], [3, 3, 3])
            orders = {str(i): " ".join(t["label"] for t in case["timing"] if t["trial"] == i)
                      for i in range(1, 4)}
            orders["median"] = ""
            timing = [r for r in saved if r["trial"] != "check"]
            metrics = (RATE, "load_ms", "load_first_ms", "mean_ms", "median_ms", "p95_ms", "p99_ms")
            self.assertCountEqual([(r["trial"], r["metric"]) for r in timing],
                                  [(trial, metric) for trial in orders for metric in metrics])
            for row in timing:
                metric, trial = row["metric"], row["trial"]
                self.assertEqual((row["order"], row["calls_per_trial"]), (orders[trial], "60"))
                values = [median(t[metric] for t in series) if trial == "median" else series[int(trial) - 1][metric]
                          for series in runs]
                self.assertEqual([float(row[k]) for k in columns], values)
                for name, old in (("initial", values[0]), ("wgpu", values[2])):
                    self.assertEqual(float(row[f"cuda_minus_{name}"]), values[1] - old)
                    self.assertEqual(float(row[f"cuda_vs_{name}_percent"]), 100 * (values[1] / old - 1))
                if (metric, trial) == ("median_ms", "median"):
                    warm[model, batch] = values[:2]
        plot = bars("development")
        for model, batch in keys:
            values = warm[model, batch]
            limit = max(max(warm[model, b]) for b in (1, 4, 8))
            for backend, v in zip(("CUDA · first", "CUDA · tuned"), values, strict=True):
                group = next(plot)
                title = group.findtext("{*}title")
                self.assertIn(f"{NAMES[model]}, batch {batch}, Steelix {backend}", title)
                self.assertEqual(title.endswith(", fastest"), v == min(values))
                self.assertIn(group.findtext("{*}text"), (f"{v:.2f}", f"{v:.3f}"))
                self.assertAlmostEqual(float(group.find("{*}rect").get("width")), 131 * v / limit, delta=.000051)
        self.assertIsNone(next(plot, None))
