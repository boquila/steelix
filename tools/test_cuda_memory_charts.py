"""Check the two CUDA memory charts using only their published measurements."""

import csv
import unittest
from itertools import permutations
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

DOCS = Path(__file__).resolve().parents[1] / "docs"


class CudaMemoryCharts(unittest.TestCase):
    def chart(self, name):
        svg = ElementTree.parse(DOCS / f"assets/cuda-{name}.svg")
        with (DOCS / f"cuda-{name}.csv").open(encoding="utf-8", newline="") as src:
            return list(csv.DictReader(src)), svg, [t.text for t in svg.findall(".//{*}text")]

    def check_scale(self, bars, values):
        widths = [float(b.get("width")) for b in bars]
        self.assertEqual(len(widths), len(values))
        scale = max(widths) / max(values)
        self.assertGreater(scale, 0)
        for width, value in zip(widths, values):
            self.assertAlmostEqual(width, scale * value, delta=.0001)

    def test_pinned_input(self):
        rows, svg, labels = self.chart("pinned-input")
        modes = ("vec", "pinned_prefilled", "vec_to_pinned")
        values = []
        self.assertEqual(len(rows), 54)
        self.assertIn(rows[0]["revision"][:8], " ".join(labels))
        for batch in ("1", "4", "8"):
            group = [r for r in rows if r["batch"] == batch]
            orders = [tuple(r["mode"] for r in group if int(r["round"]) == i) for i in range(1, 7)]
            self.assertCountEqual(orders, permutations(modes))
            for r in group:
                block = median(int(r[f"call_{i}_ns"]) for i in range(1, int(r["timed_calls"]) + 1))
                self.assertEqual(block, float(r["block_median_ns"]))
                self.assertEqual(r["last_output_check"], "byte-identical")
            times = [median(float(r["block_median_ns"]) for r in group if r["mode"] == mode)
                     for mode in modes]
            values.extend(times)
            for mode, t in zip(modes, times):
                change = t / times[0] - 1
                for r in (r for r in group if r["mode"] == mode):
                    self.assertEqual(float(r["median_of_block_medians_ns"]), t)
                    self.assertAlmostEqual(float(r["time_change_vs_vec_pct"]), 100 * change)
                self.assertIn(f"{t / 1e6:.6f}", labels)
                if mode != "vec":
                    self.assertIn(f"{change:+.2%}".replace("-", "−"), labels)
        self.check_scale(svg.findall(".//{*}rect[{*}title]"), values)

    def test_buffer_reuse(self):
        rows, svg, labels = self.chart("buffer-reuse")
        values = []
        models = dict.fromkeys(r["model"] for r in rows)
        self.assertEqual(len(models), 5)
        for model in models:
            group = [r for r in rows if r["model"] == model]
            order = [r["series"] for r in group]
            self.assertCountEqual(order[:2], ["before", "after"])
            self.assertEqual(order[2:], order[:2][::-1])
            for metric in ("peak_dedicated_vram_bytes", "peak_rss_bytes"):
                for series in ("before", "after"):
                    pair = [r for r in group if r["series"] == series]
                    peak = median(int(r[metric]) for r in pair)
                    self.assertTrue(all(int(r[f"median_{metric}"]) == peak for r in pair))
                    values.append(peak / 2**20)
            before, after, ram0, ram1 = values[-4:]
            for text in (f"{before:g}", f"{after:g}", f"{ram0:.2f}", f"{ram1:.2f}",
                         "Tie" if before == after else f"{after - before:+g}".replace("-", "−")):
                self.assertIn(text, labels)
        self.check_scale(svg.findall('.//{*}rect[@height="14"]'), values)
