import json
import tempfile
import unittest
from pathlib import Path

import torch

from acousticsim.core.scenes import shoebox_gaussians
from acousticsim.core.simulator import AcousticSimulator
from acousticsim.report.viewer import viewer_path_indices, viewer_payload, write_viewer_data


class ViewerTests(unittest.TestCase):
    def test_payload_and_export(self):
        surface = shoebox_gaussians(spacing=.6, bands=2)
        bands = torch.tensor([500., 1000.])
        source = torch.tensor([1., 1., 1.])
        receiver = torch.tensor([4., 3., 1.2])
        paths = AcousticSimulator(surface, bands).paths(source, receiver)
        payload = viewer_payload(surface, paths, source, receiver, bands)
        self.assertEqual(len(payload["paths"]), 7)
        self.assertEqual(payload["pathSelection"]["simulatedCount"], 7)
        self.assertEqual(payload["pathSelection"]["displayedCount"], 7)
        self.assertEqual(len(payload["gaussians"]["basis"]), len(payload["gaussians"]["centers"]))
        self.assertEqual(len(payload["paths"][0]["vertices"]), 2)
        self.assertTrue(all(len(path["bandGains"]) == 2 for path in payload["paths"]))
        with tempfile.TemporaryDirectory() as directory:
            output = write_viewer_data(payload, Path(directory) / "scene.js")
            text = output.read_text(encoding="utf-8")
            decoded = json.loads(
                text.removeprefix("window.ACOUSTIC_SIM_DATA=").removesuffix(";\n")
            )
            self.assertEqual(decoded["schemaVersion"], 1)

    def test_path_display_sampling_limits(self):
        cases = {
            0: 0, 7: 7, 10: 10, 11: 10,
            999: 10, 1001: 11, 10_000: 100, 20_000: 100,
        }
        for simulated, displayed in cases.items():
            with self.subTest(simulated=simulated):
                indices = viewer_path_indices(simulated, "cpu")
                self.assertEqual(indices.numel(), displayed)
                self.assertEqual(torch.unique(indices).numel(), displayed)
        indices = viewer_path_indices(1001, "cpu")
        self.assertEqual(int(indices[0]), 0)
        self.assertEqual(int(indices[-1]), 1000)


if __name__ == "__main__":
    unittest.main()
