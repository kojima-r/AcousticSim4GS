import math
import unittest
from pathlib import Path

import torch

from acousticsim import AcousticSimulator, SimulationConfig, make_receiver, receiver_rir
from acousticsim.core.acoustics import microphone_array_rir
from acousticsim.core.receivers import circular_array, linear_array
from acousticsim.core.scenes import shoebox_gaussians

BANDS = torch.tensor([125., 250., 500., 1000., 2000., 4000.])
SOURCE = torch.tensor([1.5, 1.2, 1.1])
RECEIVER = torch.tensor([4.2, 3.4, 1.6])
TAMAGO_ZIP = Path(__file__).resolve().parent.parent / "tools" / "tamago_rectf.zip"


def _paths(config):
    surface = shoebox_gaussians(spacing=.4, bands=BANDS.numel())
    simulator = AcousticSimulator(surface, BANDS, config)
    return simulator.paths(SOURCE, RECEIVER, max_order=1)


class ReceiverFactoryTests(unittest.TestCase):
    def test_kinds_and_channels(self):
        self.assertEqual(make_receiver("mono").channels, 1)
        self.assertEqual(make_receiver("hrtf").channels, 2)
        self.assertEqual(make_receiver("circular", channels=6).channels, 6)
        self.assertEqual(make_receiver("linear", channels=4).channels, 4)
        with self.assertRaises(ValueError):
            make_receiver("cardioid")

    def test_mono_response_is_uniform(self):
        receiver = make_receiver("mono")
        directions = torch.nn.functional.normalize(torch.randn(5, 3), dim=-1)
        f = torch.linspace(0, 24_000, 33)
        response = receiver.response(directions, f)
        torch.testing.assert_close(response.abs(), torch.ones(1, 5, 33))


class GeometricArrayTests(unittest.TestCase):
    def test_matches_microphone_array_rir(self):
        # The geometric receivers must reproduce the plane-wave array path.
        # With the ideal delay kernel both formulations are exact phases, so
        # the results must agree to numerical precision (the FIR kernels
        # differ slightly: microphone_array_rir filters the combined delay
        # while the receiver applies its channel delay as exact phase).
        config = SimulationConfig(rir_seconds=.15, fractional_delay="ideal")
        paths = _paths(config)
        for factory in (
            lambda: circular_array(channels=4, radius=.05),
            lambda: linear_array(channels=3, spacing=.04),
        ):
            receiver = factory()
            expected = microphone_array_rir(paths, BANDS, receiver.positions, config)
            actual = receiver_rir(paths, BANDS, receiver, config)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-3)

    def test_geometry_layout(self):
        circular = circular_array(channels=8, radius=.0365)
        radii = circular.geometry().norm(dim=-1)
        torch.testing.assert_close(radii, torch.full((8,), .0365))
        linear = linear_array(channels=5, spacing=.02)
        torch.testing.assert_close(linear.geometry()[:, 1].diff(), torch.full((4,), .02))
        self.assertTrue((linear.geometry().sum(0).abs() < 1e-6).all())


class HrtfTests(unittest.TestCase):
    def test_lateral_source_produces_itd_and_ild(self):
        receiver = make_receiver("hrtf")
        f = torch.linspace(0, 24_000, 1025)
        # Source on the left (+y): the left ear (channel 0) leads and is
        # brighter at high frequency than the shadowed right ear.
        left_doa = torch.tensor([[0., 1., 0.]])
        response = receiver.response(left_doa, f)
        high = f > 4000
        self.assertGreater(
            float(response[0, 0, high].abs().mean()),
            float(response[1, 0, high].abs().mean()),
        )
        phase_slope = torch.angle(response[:, 0, 1]) - torch.angle(response[:, 0, 0])
        left_delay = -float(phase_slope[0]) / (2 * math.pi * float(f[1]))
        right_delay = -float(phase_slope[1]) / (2 * math.pi * float(f[1]))
        self.assertLess(left_delay, right_delay)
        itd = right_delay - left_delay
        self.assertGreater(itd, .0004)
        self.assertLess(itd, .0012)

    def test_frontal_source_is_symmetric(self):
        receiver = make_receiver("hrtf")
        f = torch.linspace(0, 24_000, 257)
        response = receiver.response(torch.tensor([[1., 0., 0.]]), f)
        torch.testing.assert_close(response[0], response[1])


@unittest.skipUnless(TAMAGO_ZIP.exists(), "tamago_rectf.zip not available")
class TamagoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receiver = make_receiver("tamago_rectf", tf_path=TAMAGO_ZIP)

    def test_loads_eight_channels_and_directions(self):
        self.assertEqual(self.receiver.channels, 8)
        self.assertEqual(self.receiver.azimuths.numel(), 72)
        self.assertGreater(self.receiver.bulk_delay, .001)

    def test_response_shape_band_limit_and_normalization(self):
        directions = torch.nn.functional.normalize(torch.randn(7, 3), dim=-1)
        f = torch.linspace(0, 24_000, 2049)
        response = self.receiver.response(directions, f)
        self.assertEqual(tuple(response.shape), (8, 7, 2049))
        self.assertTrue(torch.isfinite(response.real).all())
        measured = f <= 7000
        self.assertTrue((response[..., f > 8000].abs() < 1e-6).all())
        mean_gain = float(response[..., measured].abs().mean())
        self.assertGreater(mean_gain, .2)
        self.assertLess(mean_gain, 5.)

    def test_transfer_rir_end_to_end(self):
        config = SimulationConfig(rir_seconds=.15)
        surface = shoebox_gaussians(spacing=.4, bands=BANDS.numel())
        simulator = AcousticSimulator(surface, BANDS, config)
        rir, paths = simulator.transfer_rir(
            SOURCE, RECEIVER, self.receiver, max_order=1,
        )
        self.assertEqual(rir.shape[0], 8)
        self.assertEqual(rir.shape[1], int(config.sample_rate * config.rir_seconds))
        self.assertTrue(torch.isfinite(rir).all())
        self.assertGreater(float(rir.abs().max()), 0)


@unittest.skipUnless(TAMAGO_ZIP.exists(), "tamago_rectf.zip not available")
class TamagoSphericalHarmonicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nearest = make_receiver("tamago_rectf", tf_path=TAMAGO_ZIP)
        cls.sh = make_receiver(
            "tamago_rectf", tf_path=TAMAGO_ZIP,
            interpolation="spherical-harmonics",
        )

    def test_invalid_interpolation_raises(self):
        with self.assertRaises(ValueError):
            make_receiver("tamago_rectf", tf_path=TAMAGO_ZIP, interpolation="cubic")

    def test_fit_reconstructs_measured_directions(self):
        recon = self.sh._direction_spectra(self.sh.directions)
        error = float(
            (recon - self.sh.spectra).abs().square().sum().sqrt()
            / self.sh.spectra.abs().square().sum().sqrt()
        )
        self.assertLess(error, .3)
        # Low frequencies reconstruct much more accurately.
        low = self.sh.bin_frequencies < 3000
        low_error = float(
            (recon[..., low] - self.sh.spectra[..., low]).abs().square().sum().sqrt()
            / self.sh.spectra[..., low].abs().square().sum().sqrt()
        )
        self.assertLess(low_error, .1)

    def test_agrees_with_nearest_on_measured_ring(self):
        f = torch.linspace(0, 24_000, 513)
        directions = self.sh.directions[::9]
        sh = self.sh.response(directions, f)
        nearest = self.nearest.response(directions, f)
        low = f < 3000
        error = float(
            (sh[..., low] - nearest[..., low]).abs().square().sum().sqrt()
            / nearest[..., low].abs().square().sum().sqrt()
        )
        self.assertLess(error, .12)

    def test_interpolates_smoothly_between_measurements(self):
        # Halfway between two measured azimuths the SH response must differ
        # from both neighbours (true interpolation) while staying bounded.
        import math as m
        elevation = m.asin(float(self.sh.directions[0, 2]))
        mid = (self.sh.azimuths[10] + self.sh.azimuths[11]) / 2
        direction = torch.tensor([[
            m.cos(float(mid)) * m.cos(elevation),
            m.sin(float(mid)) * m.cos(elevation),
            m.sin(elevation),
        ]])
        f = torch.linspace(0, 24_000, 513)
        sh_mid = self.sh.response(direction, f)
        near_mid = self.nearest.response(direction, f)
        self.assertFalse(torch.allclose(sh_mid, near_mid, atol=1e-4))
        measured_max = float(self.sh.spectra.abs().max())
        self.assertLess(float(sh_mid.abs().max()), 2 * measured_max)
        self.assertTrue(torch.isfinite(sh_mid.real).all())

    def test_transfer_rir_with_sh_interpolation(self):
        config = SimulationConfig(rir_seconds=.15)
        surface = shoebox_gaussians(spacing=.4, bands=BANDS.numel())
        simulator = AcousticSimulator(surface, BANDS, config)
        rir, _ = simulator.transfer_rir(SOURCE, RECEIVER, self.sh, max_order=1)
        self.assertEqual(rir.shape[0], 8)
        self.assertTrue(torch.isfinite(rir).all())
        self.assertGreater(float(rir.abs().max()), 0)


if __name__ == "__main__":
    unittest.main()
