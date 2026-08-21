import json
import tempfile
import unittest
from pathlib import Path

import torch

from acousticsim import AcousticSimulator, SimulationConfig, path_signs
from acousticsim.core.scenes import shoebox_gaussians

BANDS = torch.tensor([125., 250., 500., 1000., 2000., 4000.])
SOURCE = torch.tensor([1.5, 1.2, 1.1])
RECEIVER = torch.tensor([4.2, 3.4, 1.6])


def _config(**overrides) -> SimulationConfig:
    defaults = dict(rir_seconds=0.15, diffuse_rays=256, diffuse_max_bounces=3)
    defaults.update(overrides)
    return SimulationConfig(**defaults)


class DiffuseScatteringTests(unittest.TestCase):
    def setUp(self):
        self.surface = shoebox_gaussians(spacing=.4, bands=BANDS.numel())

    def test_disabled_matches_specular_only(self):
        specular = AcousticSimulator(self.surface, BANDS, _config()).paths(SOURCE, RECEIVER, max_order=2)
        self.assertFalse(bool(specular.diffuse_mask().any()))
        enabled = AcousticSimulator(self.surface, BANDS, _config(diffuse_enabled=True)).paths(
            SOURCE, RECEIVER, max_order=2,
        )
        mask = enabled.diffuse_mask()
        self.assertTrue(bool(mask.any()))
        torch.testing.assert_close(enabled.lengths[~mask], specular.lengths)
        torch.testing.assert_close(enabled.band_gains[~mask], specular.band_gains)

    def test_diffuse_paths_are_valid(self):
        simulator = AcousticSimulator(self.surface, BANDS, _config(diffuse_enabled=True))
        paths = simulator.paths(SOURCE, RECEIVER, max_order=1)
        mask = paths.diffuse_mask()
        self.assertTrue(bool(mask.any()))
        self.assertTrue((paths.reflection_orders[mask] >= 1).all())
        self.assertTrue((paths.reflection_orders[mask] <= simulator.config.diffuse_max_bounces).all())
        self.assertTrue((paths.band_gains[mask] >= 0).all())
        self.assertTrue(torch.isfinite(paths.band_gains[mask]).all())
        direct = paths.lengths[paths.reflection_orders == 0]
        self.assertTrue((paths.lengths[mask] > direct.min()).all())
        # Diffuse energy stays below the direct-sound energy for this room.
        direct_energy = paths.band_gains[paths.reflection_orders == 0].square().sum()
        diffuse_energy = paths.band_gains[mask].square().sum()
        self.assertLess(float(diffuse_energy), float(direct_energy))

    def test_seeded_reproducibility(self):
        config = _config(diffuse_enabled=True)
        first = AcousticSimulator(self.surface, BANDS, config).mono_rir(SOURCE, RECEIVER, max_order=1)[0]
        second = AcousticSimulator(self.surface, BANDS, config).mono_rir(SOURCE, RECEIVER, max_order=1)[0]
        torch.testing.assert_close(first, second)
        other_seed = _config(diffuse_enabled=True, diffuse_ray_seed=7)
        third = AcousticSimulator(self.surface, BANDS, other_seed).mono_rir(SOURCE, RECEIVER, max_order=1)[0]
        self.assertFalse(torch.allclose(first, third))


class SignRandomizationTests(unittest.TestCase):
    def setUp(self):
        self.surface = shoebox_gaussians(spacing=.4, bands=BANDS.numel())

    def test_direct_and_early_specular_keep_sign(self):
        config = _config(
            diffuse_enabled=True, high_order_sign_randomization=True,
            diffuse_sign_randomization=True,
        )
        paths = AcousticSimulator(self.surface, BANDS, config).paths(SOURCE, RECEIVER, max_order=2)
        signs = path_signs(paths, config)
        early = ~paths.diffuse_mask() & (paths.reflection_orders < config.sign_random_min_order)
        self.assertTrue(bool(early.any()))
        self.assertTrue((signs[early] == 1).all())

    def test_diffuse_signs_randomize_and_toggle(self):
        config = _config(diffuse_enabled=True, diffuse_sign_randomization=True)
        paths = AcousticSimulator(self.surface, BANDS, config).paths(SOURCE, RECEIVER, max_order=1)
        mask = paths.diffuse_mask()
        signs = path_signs(paths, config)
        self.assertTrue(bool((signs[mask] == 1).any()) and bool((signs[mask] == -1).any()))
        torch.testing.assert_close(signs, path_signs(paths, config))
        disabled = _config(diffuse_enabled=True, diffuse_sign_randomization=False)
        self.assertTrue((path_signs(paths, disabled) == 1).all())

    def test_high_order_specular_signs_toggle(self):
        config = _config(high_order_sign_randomization=True, sign_random_min_order=2)
        paths = AcousticSimulator(self.surface, BANDS, config).paths(SOURCE, RECEIVER, max_order=3)
        signs = path_signs(paths, config)
        high = paths.reflection_orders >= 2
        self.assertTrue(bool(high.any()))
        self.assertTrue(bool((signs[high] == -1).any()))
        default = _config()
        self.assertTrue((path_signs(paths, default) == 1).all())


class ConfigFileTests(unittest.TestCase):
    def test_from_file_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({
                "diffuse_enabled": True, "diffuse_rays": 64,
                "high_order_sign_randomization": True, "sign_random_min_order": 5,
            }))
            config = SimulationConfig.from_file(path)
            self.assertTrue(config.diffuse_enabled)
            self.assertEqual(config.diffuse_rays, 64)
            self.assertTrue(config.high_order_sign_randomization)
            self.assertEqual(config.sign_random_min_order, 5)
            self.assertEqual(config.sample_rate, 48_000)
            path.write_text(json.dumps({"not_a_field": 1}))
            with self.assertRaises(ValueError):
                SimulationConfig.from_file(path)


if __name__ == "__main__":
    unittest.main()
