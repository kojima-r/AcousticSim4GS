import json
import tempfile
import unittest
from pathlib import Path

import torch

from acousticsim.report.cluster_report import build_report, scene_payload, write_report
from acousticsim.core.scenes import shoebox_gaussians


class ClusterReportTests(unittest.TestCase):
    def test_scene_payload_matches_surface_clusters(self):
        surface = shoebox_gaussians(spacing=.6)
        payload = scene_payload("rectangle", "長方形", "テスト", surface)
        self.assertEqual(payload["gaussians"], surface.centers.shape[0])
        self.assertEqual(payload["displayed"], surface.centers.shape[0])
        self.assertEqual(payload["clusterCount"], int(torch.unique(surface.cluster).numel()))
        self.assertEqual(len(payload["centers"]), payload["displayed"])
        self.assertEqual(len(payload["cluster"]), payload["displayed"])
        self.assertEqual(
            sum(entry["count"] for entry in payload["clusters"]),
            payload["gaussians"],
        )

    def test_scene_payload_subsamples(self):
        surface = shoebox_gaussians(spacing=.6)
        payload = scene_payload("rectangle", "長方形", "テスト", surface, display_max_points=50)
        self.assertEqual(payload["displayed"], 50)
        self.assertEqual(payload["gaussians"], surface.centers.shape[0])

    def test_build_and_write_report(self):
        bundle = build_report(spz_path=None, spacing=.6, display_max_points=200,
                              thin_pillar_radii=(.10,))
        ids = [scene["id"] for scene in bundle["scenes"]]
        self.assertEqual(
            ids,
            ["rectangle", "combined-rectangles", "cylinder-room", "baffle-room",
             "thin-pillar-r10", "sphere", "sphere-hifi"],
        )
        sphere = next(s for s in bundle["scenes"] if s["id"] == "sphere")
        hifi = next(s for s in bundle["scenes"] if s["id"] == "sphere-hifi")
        self.assertEqual(sphere["clusterCount"], 24)
        self.assertEqual(hifi["clusterCount"], 96)
        with tempfile.TemporaryDirectory() as tmp:
            json_path, html_path = write_report(
                bundle, Path(tmp) / "r.json", Path(tmp) / "r.html",
            )
            saved = json.loads(json_path.read_text())
            self.assertEqual(len(saved["scenes"]), 7)
            html = html_path.read_text()
            self.assertNotIn("__DATA__", html)
            self.assertIn("sphere-hifi", html)
            self.assertIn("クラスタリング可視化", html)


if __name__ == "__main__":
    unittest.main()
