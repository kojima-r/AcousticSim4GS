import json
import tempfile
import unittest
from pathlib import Path

import torch

from acousticsim.benchmark.ablation_benchmark import _path_stats, _ray_stats
from acousticsim.report.ablation_report import write_report
from acousticsim.core.data import SimulationConfig
from acousticsim.core.scenes import shoebox_gaussians


class AblationBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.surface = shoebox_gaussians(spacing=.6, seed=3)
        self.origin = torch.tensor([3., 2.5, 1.5])

    def test_ray_stats_reports_hits_and_timing(self):
        directions = torch.nn.functional.normalize(
            torch.randn(32, 3, generator=torch.Generator().manual_seed(0)), dim=-1,
        )
        stats = _ray_stats(self.surface, self.origin, directions, 16, SimulationConfig())
        self.assertEqual(stats["gaussians"], len(self.surface.centers))
        self.assertAlmostEqual(
            stats["hitRatePercent"] + stats["transmissionPercent"], 100., places=4,
        )
        self.assertGreater(stats["softHitMs"], 0)
        self.assertGreaterEqual(stats["candidatesPerRay"], 0)

    def test_path_stats_counts_orders(self):
        stats = _path_stats(
            self.surface, torch.tensor([1.2, 1.5, 1.4]),
            torch.tensor([4.7, 3.6, 1.2]), max_order=1,
        )
        self.assertGreaterEqual(stats["paths"], 1)
        self.assertEqual(sum(stats["orderCounts"]), stats["paths"])
        self.assertEqual(stats["orderCounts"][0], 1)
        self.assertGreater(stats["pathSearchMs"], 0)

    def test_write_report_embeds_data(self):
        bundle = {
            "schemaVersion": 1,
            "config": {
                "device": "cpu", "rays": 8, "seed": 7, "spacingM": .3,
                "defaultSigmaM": .174,
            },
            "axes": [{
                "id": "demo", "title": "demo", "description": "d",
                "xKey": "x", "xLabel": "x", "xLog": False,
                "charts": [{"metric": "y", "label": "y", "zero": True}],
                "columns": [{"key": "x", "label": "x", "fmt": "f1"}],
                "series": [{"id": "s", "label": "s", "samples": [{"x": 1., "y": 2.}]}],
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            json_path, html_path = write_report(
                bundle, Path(tmp) / "r.json", Path(tmp) / "r.html",
            )
            self.assertEqual(json.loads(json_path.read_text())["schemaVersion"], 1)
            html = html_path.read_text(encoding="utf-8")
            self.assertNotIn("__DATA__", html)
            self.assertIn('"demo"', html)


if __name__ == "__main__":
    unittest.main()
