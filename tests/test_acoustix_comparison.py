import json
import math
import tempfile
import unittest
from pathlib import Path

from acousticsim.report.acoustix_comparison import run_comparison, write_report


def _fake_acoustix_bundle():
    sample_rate, seconds = 48_000, .25
    samples = int(sample_rate * seconds)
    ir = [0.] * samples
    direct_ms = 11.917
    ir[int(direct_ms / 1000 * sample_rate)] = 1.
    mode = {
        "paths": 2,
        "arrivalTimesMs": [direct_ms, 14.1],
        "amplitudes": [.019, .012],
        "ir": ir,
    }
    return {
        "schemaVersion": 4,
        "engine": "AcoustiX (Sionna RT)",
        "config": {
            "matched": {"maxDepth": 1, "numSamples": 1000, "speedOfSound": 343.},
            "standard": {"maxDepth": 10, "numSamples": 50000, "speedOfSound": 343.8},
            "sampleRate": sample_rate, "irSeconds": seconds,
            "amplitudeReflection": math.sqrt(.72), "airAbsorption": 1e-4,
        },
        "rooms": [{
            "id": "rectangle", "label": "1) 長方形", "description": "test room",
            "source": [1.2, 1.5, 1.4], "receiver": [4.7, 3.6, 1.2],
            "matched": mode,
            "standard": {**mode, "paths": 3},
        }],
        "tofSweep": {
            "roomId": "rectangle", "roomLabel": "1) 長方形",
            "source": [1.2, 1.5, 1.4],
            "directions": [
                {"label": "基準受音点方向", "unit": [.856466, .513878, -.048941]},
                {"label": "x壁沿い", "unit": [.997743, .063686, .021229]},
            ],
            "distancesM": [1., 2.],
            "speedOfSound": 343.,
            "maxOrder": 1,
            "ordersMs": [
                [[2.9155, 5.8309], [2.9155, 5.8309]],
                [[9.2, 10.4], [9.3, 10.9]],
            ],
            "idealOrdersMs": [
                [[2.9155, 5.8309], [2.9155, 5.8309]],
                [[9.18, 10.38], [9.28, 10.88]],
            ],
        },
    }


class AcoustixComparisonTests(unittest.TestCase):
    def test_run_comparison_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            acoustix_path = Path(tmp) / "acoustix.json"
            acoustix_path.write_text(json.dumps(_fake_acoustix_bundle()))
            bundle = run_comparison(
                acoustix_path, spacing=.6, max_order=1, rir_output=None,
                hifi_settings={"rectangle": {"max_order": 2}},
            )
            self.assertEqual(len(bundle["rooms"]), 1)
            room = bundle["rooms"][0]
            self.assertEqual(room["id"], "rectangle")
            engines = room["engines"]
            self.assertGreaterEqual(engines["gs"]["paths"], 1)
            self.assertEqual(engines["std"]["paths"], 3)
            # The high-fidelity setting enumerates deeper reflections and
            # must therefore find at least as many paths as the baseline.
            self.assertEqual(engines["gshi"]["maxOrder"], 2)
            self.assertGreater(engines["gshi"]["paths"], engines["gs"]["paths"])
            self.assertIn("toaMatchHifi", room)
            self.assertEqual(len(room["toa"]["gshi"]), engines["gshi"]["paths"])
            self.assertEqual(
                bundle["gsConfig"]["hifi"], {"rectangle": {"max_order": 2}},
            )
            # The direct path must agree between engines to sub-millisecond.
            self.assertLess(room["directToaDeltaMs"], .5)
            self.assertGreaterEqual(room["toaMatch"]["matched"], 1)
            self.assertEqual(len(engines["gs"]["bandsDb"]), 6)
            self.assertTrue(all(v <= 0 for v in engines["gs"]["bandsDb"]))
            self.assertIn("RT60_s", engines["gs"])
            self.assertTrue(room["wave"]["gs"] and room["edc"]["ax"])
            self.assertTrue(room["spectrum"]["std"])
            self.assertEqual(max(p["db"] for p in room["spectrum"]["gs"]), 0)
            tof = bundle["tof"]
            self.assertEqual(len(tof["directionLabels"]), 2)
            self.assertEqual(tof["maxOrder"], 1)
            self.assertEqual(len(tof["gs"]["ordersMs"]), 2)
            # 3DGS direct TOF must track the geometric distance/c line
            # for every bearing measured at the same distance.
            for j, row in enumerate(tof["gs"]["ordersMs"][0]):
                self.assertEqual(len(row), 2)
                for direct, ideal in zip(row, tof["idealOrdersMs"][0][j]):
                    self.assertAlmostEqual(direct, ideal, delta=.05)
            json_path, html_path = write_report(
                bundle, Path(tmp) / "out.json", Path(tmp) / "out.html",
            )
            html = html_path.read_text(encoding="utf-8")
            self.assertNotIn("__DATA__", html)
            self.assertIn("rectangle", html)
            self.assertTrue(json_path.exists())


if __name__ == "__main__":
    unittest.main()
