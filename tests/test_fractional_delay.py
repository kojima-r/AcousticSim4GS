import unittest

import torch

from acousticsim import (
    AcousticPaths, SimulationConfig, delay_response, fractional_delay_taps,
)
from acousticsim.core.acoustics import paths_to_rir

BANDS = torch.tensor([125., 250., 500., 1000., 2000., 4000.])

MODES = ("linear", "lagrange", "windowed-sinc")


def _single_path(delay_samples: float, config: SimulationConfig) -> AcousticPaths:
    arrival = torch.tensor([delay_samples / config.sample_rate])
    length = arrival * config.speed_of_sound
    return AcousticPaths(
        lengths=length,
        arrival_times=arrival,
        directions=torch.tensor([[1., 0., 0.]]),
        band_gains=torch.ones(1, BANDS.numel()),
        reflection_orders=torch.zeros(1, dtype=torch.long),
        cluster_history=torch.full((1, 1), -1, dtype=torch.long),
    )


class FractionalDelayTapTests(unittest.TestCase):
    def test_default_mode_is_windowed_sinc(self):
        self.assertEqual(SimulationConfig().fractional_delay, "windowed-sinc")

    def test_integer_delays_give_unit_impulse(self):
        delays = torch.tensor([5., 120., 3000.])
        for mode in MODES:
            config = SimulationConfig(fractional_delay=mode)
            offsets, taps = fractional_delay_taps(delays, config)
            positions = torch.round(delays).long() - offsets
            for row in range(delays.numel()):
                expected = torch.zeros(taps.shape[1])
                expected[positions[row]] = 1
                torch.testing.assert_close(
                    taps[row], expected, atol=1e-6, rtol=0,
                    msg=f"mode={mode}",
                )

    def test_taps_have_unity_dc_gain(self):
        delays = torch.tensor([10.25, 77.5, 512.9])
        for mode in MODES:
            config = SimulationConfig(fractional_delay=mode)
            _, taps = fractional_delay_taps(delays, config)
            torch.testing.assert_close(
                taps.sum(-1), torch.ones(delays.numel()),
                atol=1e-5, rtol=0, msg=f"mode={mode}",
            )

    def test_invalid_configs_raise(self):
        delays = torch.tensor([10.5])
        with self.assertRaises(ValueError):
            fractional_delay_taps(delays, SimulationConfig(fractional_delay="cubic"))
        with self.assertRaises(ValueError):
            fractional_delay_taps(
                delays, SimulationConfig(fractional_delay="windowed-sinc", sinc_taps=8),
            )
        with self.assertRaises(ValueError):
            fractional_delay_taps(
                delays, SimulationConfig(fractional_delay="lagrange", lagrange_order=0),
            )


class FractionalDelayRirTests(unittest.TestCase):
    def test_rir_peaks_at_expected_sample(self):
        delay = 480.  # integer sample delay: all modes must place a clean peak
        for mode in ("ideal",) + MODES:
            config = SimulationConfig(rir_seconds=.05, fractional_delay=mode)
            rir = paths_to_rir(_single_path(delay, config), BANDS, config)[0]
            self.assertEqual(int(rir.abs().argmax()), int(delay), msg=f"mode={mode}")

    def test_windowed_sinc_matches_ideal_for_fractional_delay(self):
        delay = 480.37
        ideal_cfg = SimulationConfig(rir_seconds=.05, fractional_delay="ideal")
        sinc_cfg = SimulationConfig(rir_seconds=.05, fractional_delay="windowed-sinc")
        ideal = paths_to_rir(_single_path(delay, ideal_cfg), BANDS, ideal_cfg)[0]
        sinc = paths_to_rir(_single_path(delay, sinc_cfg), BANDS, sinc_cfg)[0]
        self.assertEqual(int(ideal.abs().argmax()), int(sinc.abs().argmax()))
        correlation = torch.dot(ideal, sinc) / (ideal.norm() * sinc.norm())
        self.assertGreater(float(correlation), .99)

    def test_mode_accuracy_ordering(self):
        # Windowed-sinc should track the ideal response at least as well as
        # linear interpolation for a fractional delay.
        delay = 480.5
        ideal_cfg = SimulationConfig(rir_seconds=.05, fractional_delay="ideal")
        ideal = paths_to_rir(_single_path(delay, ideal_cfg), BANDS, ideal_cfg)[0]
        errors = {}
        for mode in MODES:
            config = SimulationConfig(rir_seconds=.05, fractional_delay=mode)
            rir = paths_to_rir(_single_path(delay, config), BANDS, config)[0]
            errors[mode] = float((rir - ideal).norm() / ideal.norm())
        self.assertLess(errors["windowed-sinc"], errors["linear"])
        self.assertLess(errors["lagrange"], errors["linear"])

    def test_delay_response_ideal_matches_exact_phase(self):
        config = SimulationConfig(fractional_delay="ideal")
        arrivals = torch.tensor([.001, .0123])
        f = torch.linspace(0, config.sample_rate / 2, 257)
        expected = torch.exp(-2j * torch.pi * arrivals[:, None] * f[None])
        torch.testing.assert_close(delay_response(arrivals, f, config), expected)

    def test_acoustix_mode_applies_fractional_factor(self):
        config = SimulationConfig(fractional_delay="acoustix")
        f = torch.linspace(0, config.sample_rate / 2, 257)
        # Integer sample delays keep the exact phase (factor is 1).
        integer = torch.tensor([480.]) / config.sample_rate
        ideal = SimulationConfig(fractional_delay="ideal")
        torch.testing.assert_close(
            delay_response(integer, f, config), delay_response(integer, f, ideal),
        )
        # Fractional delays are scaled by |cos(pi*frac)|; frac=0.5 vanishes.
        for frac, magnitude in ((.25, abs(torch.cos(torch.tensor(.25 * torch.pi)))), (.5, 0.)):
            arrivals = torch.tensor([(480. + frac) / config.sample_rate])
            response = delay_response(arrivals, f, config)
            torch.testing.assert_close(
                response.abs(), torch.full_like(response.abs(), float(magnitude)),
                atol=1e-3, rtol=0,
            )


class ExcitationAndReflectionTests(unittest.TestCase):
    def test_acoustix_sinc_excitation_shapes_spectrum(self):
        # The template rings at excitation_frequency*10/T = 400 Hz for the
        # published 0.5 s configuration, suppressing high frequencies.
        base = SimulationConfig(rir_seconds=.5, excitation_kernel="none")
        shaped = SimulationConfig(rir_seconds=.5, excitation_kernel="acoustix-sinc")
        path = _single_path(480., base)
        flat = paths_to_rir(path, BANDS, base)[0]
        low = paths_to_rir(path, BANDS, shaped)[0]
        def band_energy(rir, lo, hi):
            spectrum = torch.fft.rfft(rir).abs().square()
            f = torch.linspace(0, base.sample_rate / 2, spectrum.numel())
            return float(spectrum[(f >= lo) & (f < hi)].sum())
        flat_ratio = band_energy(flat, 4000, 24000) / band_energy(flat, 0, 400)
        low_ratio = band_energy(low, 4000, 24000) / band_energy(low, 0, 400)
        self.assertLess(low_ratio, flat_ratio * 1e-3)
        with self.assertRaises(ValueError):
            bad = SimulationConfig(rir_seconds=.05, excitation_kernel="gauss")
            paths_to_rir(path, BANDS, bad)

    def test_signed_reflection_flips_sign_per_order(self):
        from acousticsim import AcousticSimulator
        from acousticsim.core.scenes import shoebox_gaussians
        surface = shoebox_gaussians(spacing=.4, bands=BANDS.numel())
        source = torch.tensor([1.5, 1.2, 1.1])
        receiver = torch.tensor([4.2, 3.4, 1.6])
        energy = AcousticSimulator(
            surface, BANDS, SimulationConfig(rir_seconds=.15),
        ).paths(source, receiver, max_order=2)
        signed = AcousticSimulator(
            surface, BANDS, SimulationConfig(rir_seconds=.15, reflection_model="signed"),
        ).paths(source, receiver, max_order=2)
        expected_sign = (-1.) ** signed.reflection_orders.float()
        torch.testing.assert_close(
            signed.band_gains, energy.band_gains * expected_sign[:, None, None].squeeze(-1),
        )


if __name__ == "__main__":
    unittest.main()
