import json
import tempfile
import unittest
from pathlib import Path

from acousticsim.benchmark.mesh_comparison import build_report, export_meshes
from acousticsim.report.mesh_comparison import write_report


class MeshComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.mesh_dir = Path(cls.tmp.name) / "meshes"
        cls.manifest = export_meshes(
            cls.mesh_dir, spz_path=None, spacing=.5, voxel=.15,
            scene_ids=[
                "rectangle", "combined-rectangles", "cylinder-room",
                "thin-pillar-r15", "thin-pillar-r06", "baffle-room", "sphere",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_export_writes_manifest_and_plys(self):
        self.assertEqual(len(self.manifest["scenes"]), 7)
        for scene in self.manifest["scenes"]:
            self.assertTrue(Path(scene["ply"]).exists())
            self.assertIsNotNone(scene["geometryError"])
            # Thin features are voxel-limited at the coarse test voxel; the
            # production run (voxel .05) is where their failure is measured.
            limit = .6 if scene["id"].startswith("thin-pillar") else .2
            self.assertLess(scene["geometryError"]["rmsM"], limit)
            self.assertGreater(scene["meshStats"]["faces"], 100)
        saved = json.loads((self.mesh_dir / "manifest.json").read_text())
        self.assertEqual(len(saved["scenes"]), 7)

    def test_report_with_synthetic_acoustix_results(self):
        # Fabricate a minimal AcoustiX mesh-run payload so the report path
        # (metrics, TOA matching, re-meshing deltas) can run without Sionna.
        fs, samples = 48_000, 24_000
        def fake_ir(delay_ms):
            ir = [0.] * samples
            ir[int(delay_ms / 1000 * fs)] = 1.
            return ir
        rect = self.manifest["scenes"][0]
        mesh_json = {
            "schemaVersion": 1,
            "config": {"sampleRate": fs, "maxDepth": 3, "speedOfSound": 343.},
            "scenes": [{
                "id": rect["id"], "label": rect["label"],
                "source": rect["source"], "receiver": rect["receiver"],
                "paths": 2, "arrivalTimesMs": [11.95, 14.2],
                "amplitudes": [1., -.8], "ir": fake_ir(11.95),
            }],
        }
        rooms_json = {
            "rooms": [{
                "id": rect["id"],
                "matched": {
                    "paths": 2, "arrivalTimesMs": [11.91, 14.11],
                    "amplitudes": [1., -.8], "ir": fake_ir(11.91),
                },
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            mesh_path = Path(tmp) / "mesh.json"
            rooms_path = Path(tmp) / "rooms.json"
            mesh_path.write_text(json.dumps(mesh_json))
            rooms_path.write_text(json.dumps(rooms_json))
            bundle = build_report(
                self.mesh_dir / "manifest.json", mesh_path, rooms_path,
                spz_path=None, spacing=.5,
            )
            self.assertEqual(len(bundle["scenes"]), 1)
            scene = bundle["scenes"][0]
            self.assertIn("axAnalytic", scene["engines"])
            display = scene["display"]
            self.assertLessEqual(display["mesh"]["shownFaces"], 30_000)
            self.assertEqual(
                len(display["points"]["centers"]), display["points"]["shown"],
            )
            self.assertEqual(
                len(display["mesh"]["faces"]), display["mesh"]["shownFaces"],
            )
            top_face_index = max(max(f) for f in display["mesh"]["faces"])
            self.assertLess(top_face_index, len(display["mesh"]["vertices"]))
            deviation = scene["remeshDeviation"]
            self.assertAlmostEqual(deviation["directToaDeltaMs"], .04, places=2)
            self.assertGreaterEqual(scene["matches"]["meshVsAnalytic"]["matched"], 2)
            json_path, html_path = write_report(
                bundle, Path(tmp) / "r.json", Path(tmp) / "r.html",
            )
            html = html_path.read_text()
            self.assertNotIn("__DATA__", html)
            self.assertIn("メッシュ再構成", html)


if __name__ == "__main__":
    unittest.main()
