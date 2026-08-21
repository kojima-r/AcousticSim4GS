import json
import tempfile
import unittest
from pathlib import Path

import torch

from acousticsim.benchmark.music_localization import build_report
from acousticsim.core.music import music_spectrum
from acousticsim.report.music_report import write_report

TAMAGO_ZIP = Path(__file__).resolve().parent.parent / "tools" / "tamago_rectf.zip"


class MusicSpectrumTests(unittest.TestCase):
    def test_localizes_synthetic_plane_wave(self):
        # Free-field plane wave on a circular array must peak at its DOA.
        from acousticsim.core.receivers import circular_array
        receiver = circular_array(channels=8, radius=.0365)
        fs, nfft, hop = 48_000, 512, 256
        bins = torch.arange(nfft // 2 + 1) * fs / nfft
        grid = torch.arange(0., 360., 5.)
        directions = torch.stack((
            torch.cos(torch.deg2rad(grid)), torch.sin(torch.deg2rad(grid)),
            torch.zeros_like(grid),
        ), -1)
        steering = receiver.response(directions, bins).permute(1, 0, 2)
        true_deg = 65.
        doa = torch.tensor([[
            torch.cos(torch.deg2rad(torch.tensor(true_deg))),
            torch.sin(torch.deg2rad(torch.tensor(true_deg))), 0.,
        ]])
        # Synthesize the recording: noise through the array's full-band
        # per-channel delay filters.
        generator = torch.Generator().manual_seed(3)
        noise = torch.randn(fs // 2, generator=generator)
        kernel = torch.fft.irfft(
            receiver.response(doa, torch.linspace(0, fs / 2, fs // 2 + 1))[:, 0],
            n=fs,
        )
        length = noise.numel() + fs - 1
        recording = torch.fft.irfft(
            torch.fft.rfft(noise, n=length)[None] * torch.fft.rfft(kernel, n=length),
            n=length,
        )[:, :noise.numel()]
        band = torch.where((bins >= 500) & (bins <= 5500))[0]
        db = music_spectrum(recording, steering, band, nfft, hop)
        estimated = float(grid[int(db.argmax())])
        self.assertLess(abs(estimated - true_deg), 5.01)


@unittest.skipUnless(TAMAGO_ZIP.exists(), "tamago_rectf.zip not available")
class MusicReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = build_report(
            source_count=3, diffuse_rays=64, noise_seconds=.25,
            grid_degrees=5., rir_seconds=.15, example_index=0,
            tamago_zip=TAMAGO_ZIP, scene_ids=["rectangle"],
        )

    def test_structure_and_determinism_inputs(self):
        self.assertEqual(
            [scene["id"] for scene in self.bundle["scenes"]], ["rectangle"],
        )
        scene = self.bundle["scenes"][0]
        self.assertEqual(
            [arr["id"] for arr in scene["arrays"]],
            ["circular", "tamago-nearest", "tamago-sh"],
        )
        self.assertTrue(self.bundle["config"]["diffuse"]["enabled"])
        for stats in scene["pathStats"]:
            self.assertGreater(stats["diffusePaths"], 0)
        for arr in scene["arrays"]:
            for signal in ("impulse", "noise"):
                self.assertEqual(len(arr["results"][signal]), 3)
                for row in arr["results"][signal]:
                    self.assertTrue(abs(row["errorDeg"]) <= 180)
            self.assertEqual(len(arr["example"]["gridDeg"]), 72)

    def test_scene_selection_validates(self):
        with self.assertRaises(ValueError):
            build_report(scene_ids=["nonexistent"], tamago_zip=TAMAGO_ZIP)

    def test_matched_steering_localizes_accurately(self):
        # With matched steering and a dominant direct path, the error should
        # stay within a few grid steps even with diffuse reverberation.
        circular = self.bundle["scenes"][0]["arrays"][0]
        for signal in ("impulse", "noise"):
            self.assertLessEqual(circular["summary"][signal]["meanAbsDeg"], 10.)

    def test_write_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path, html_path = write_report(
                self.bundle, Path(tmp) / "m.json", Path(tmp) / "m.html",
            )
            saved = json.loads(json_path.read_text())
            self.assertEqual(len(saved["scenes"][0]["arrays"]), 3)
            html = html_path.read_text()
            self.assertNotIn("__DATA__", html)
            self.assertIn("MUSIC音源定位", html)


if __name__ == "__main__":
    unittest.main()
