import json
import tempfile
import unittest
from pathlib import Path

from acousticsim.benchmark.density_benchmark import run_density_benchmark
from acousticsim.report.density_report import write_report


class DensityBenchmarkTests(unittest.TestCase):
    def test_density_sweep_and_html_report(self):
        from acousticsim.benchmark.density_benchmark import SCENES
        bundle = run_density_benchmark(
            spacings=(.2, .6), rays=32, ray_batch=8,
            footprint_spacing=.15, reference_spacing=.15,
            scenes=SCENES[:5],
        )
        self.assertEqual(bundle["schemaVersion"], 1)
        self.assertEqual(
            [scene["id"] for scene in bundle["scenes"]],
            ["rectangle", "combined-rectangles", "cylinder-room", "baffle-room", "sphere"],
        )
        for scene in bundle["scenes"]:
            self.assertEqual(len(scene["samples"]), 2)
            dense, sparse = scene["samples"]
            self.assertGreater(dense["gaussians"], sparse["gaussians"])
            for sample in scene["samples"]:
                self.assertEqual(
                    sample["hits"] + sample["transmitted"], 32,
                )
                self.assertGreaterEqual(sample["transmissionPercent"], 0)
                self.assertLessEqual(sample["transmissionPercent"], 100)

        with tempfile.TemporaryDirectory() as directory:
            json_path, html_path = write_report(
                bundle,
                Path(directory) / "density.json",
                Path(directory) / "density.html",
            )
            decoded = json.loads(json_path.read_text(encoding="utf-8"))
            html = html_path.read_text(encoding="utf-8")
            self.assertEqual(len(decoded["scenes"]), 5)
            self.assertIn("3DGS密度と", html)
            self.assertIn("transmissionPercent", html)
            self.assertNotIn("__DATA__", html)


if __name__ == "__main__":
    unittest.main()
