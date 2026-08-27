import itertools
import math
import unittest

import torch

from acousticsim.core.acoustics import real_sh
from acousticsim.core.calibration_grad import calibrate_grad
from acousticsim.core.inference import EstimationProblem, ForwardModel
from acousticsim.core.data import GaussianSurface, SimulationConfig
from acousticsim.core.geometry import GaussianIndex, soft_hit
from acousticsim.core.scenes import shoebox_gaussians
from acousticsim.core.simulator import AcousticSimulator, crossfade_rir, plane_sequences


class AcousticSimTests(unittest.TestCase):
    def setUp(self):
        self.surface = shoebox_gaussians(spacing=.4, seed=3)
        self.cfg = SimulationConfig(rir_seconds=.1)
        self.bands = torch.tensor([125., 250., 500., 1000., 2000., 4000.])

    def test_material_energy_conservation(self):
        self.assertTrue(torch.allclose(self.surface.material.sum(-1), torch.ones_like(self.surface.material[..., 0])))

    def test_soft_hit_plane(self):
        origin = torch.tensor([[3., 2.5, 1.5]])
        direction = torch.tensor([[0., 0., -1.]])
        index = GaussianIndex(self.surface)
        hit = soft_hit(self.surface, origin, direction, self.cfg, index.ray_candidates(origin, direction))
        self.assertTrue(bool(hit.valid[0]))
        self.assertLess(abs(float(hit.position[0, 2])), .01)
        self.assertGreater(float(hit.confidence[0]), 0)
        self.assertTrue(torch.isfinite(hit.weights).all())

    def test_sh_channels(self):
        directions = torch.nn.functional.normalize(torch.randn(8, 3), dim=-1)
        self.assertEqual(real_sh(directions, 3).shape, (8, 16))

    def test_image_source_and_outputs(self):
        sim = AcousticSimulator(self.surface, self.bands, self.cfg)
        source, receiver = torch.tensor([1., 1., 1.]), torch.tensor([4., 3., 1.2])
        rir, paths = sim.mono_rir(source, receiver)
        self.assertEqual(len(paths), 7)
        self.assertEqual(rir.shape, (4800,))
        self.assertEqual(sim.ambisonics_rir(source, receiver, order=2).shape, (9, 4800))
        microphones = torch.tensor([[-.05, 0., 0.], [.05, 0., 0.]])
        self.assertEqual(sim.array_rir(source, receiver, microphones).shape, (2, 4800))
        dims = (6., 5., 3.)
        refs = [(source - receiver).norm()]
        for axis in range(3):
            for wall in (0., dims[axis]):
                image = source.clone()
                image[axis] = 2 * wall - source[axis]
                refs.append((image - receiver).norm())
        self.assertLess(float((torch.sort(paths.lengths).values - torch.sort(torch.stack(refs)).values).abs().max()), 1e-5)

    def test_third_order_search_reaches_target(self):
        sim = AcousticSimulator(self.surface, self.bands, self.cfg)
        source = torch.tensor([1., 1., 1.])
        receiver = torch.tensor([4., 3., 1.2])
        paths = sim.paths(source, receiver, max_order=3, max_paths=50)
        self.assertEqual(len(paths), 50)
        self.assertLessEqual(int(paths.reflection_orders.max()), 3)
        self.assertEqual(paths.cluster_history.shape[1], 3)
        self.assertEqual(paths.vertices.shape[1], 5)
        self.assertTrue(torch.isfinite(paths.lengths).all())
        self.assertTrue(torch.isfinite(paths.band_gains).all())

    def test_plane_sequences_match_filtered_product(self):
        for num_planes, order in ((5, 1), (4, 3), (3, 4)):
            expected = [
                list(sequence)
                for sequence in itertools.product(range(num_planes), repeat=order)
                if all(sequence[i] != sequence[i - 1] for i in range(1, order))
            ]
            total = num_planes * (num_planes - 1) ** (order - 1)
            self.assertEqual(len(expected), total)
            decoded = plane_sequences(num_planes, order, 0, total, "cpu").tolist()
            self.assertEqual(decoded, expected)
            # Chunked decoding must concatenate to the same enumeration.
            split = total // 2
            chunked = (
                plane_sequences(num_planes, order, 0, split, "cpu").tolist()
                + plane_sequences(num_planes, order, split, total, "cpu").tolist()
            )
            self.assertEqual(chunked, expected)

    def test_high_order_matches_box_image_lattice(self):
        sim = AcousticSimulator(self.surface, self.bands, self.cfg)
        source = torch.tensor([1., 1., 1.])
        receiver = torch.tensor([4., 3., 1.2])
        max_order = 5
        paths = sim.paths(source, receiver, max_order=max_order)
        # Shoebox image-source lattice: per axis the images sit at
        # 2*m*L + s (|2m| walls) and 2*m*L - s (|2m - 1| walls).
        dims = (6., 5., 3.)
        axis_images = []
        for axis in range(3):
            options = []
            for m in range(-max_order, max_order + 1):
                for sign, count in ((1, abs(2 * m)), (-1, abs(2 * m - 1))):
                    if count <= max_order:
                        options.append(
                            (2 * m * dims[axis] + sign * float(source[axis]), count)
                        )
            axis_images.append(options)
        expected = []
        for (x, cx), (y, cy), (z, cz) in itertools.product(*axis_images):
            if cx + cy + cz <= max_order:
                image = torch.tensor([x, y, z])
                expected.append(float((image - receiver).norm()))
        self.assertEqual(len(paths), len(expected))
        got = torch.sort(paths.lengths).values
        want = torch.sort(torch.tensor(expected)).values
        self.assertLess(float((got - want).abs().max()), 1e-4)
        by_order = torch.bincount(paths.reflection_orders, minlength=max_order + 1)
        self.assertEqual(by_order.tolist(), [1, 6, 18, 38, 66, 102])

    def test_covariance_conversion_and_dynamic_transform(self):
        centers = torch.zeros(1, 3)
        covariance = torch.diag(torch.tensor([1., .5, .01]))[None]
        material = torch.ones(1, 2, 4)
        surface = GaussianSurface.from_covariances(centers, covariance, material, torch.zeros(1, dtype=torch.long))
        self.assertGreater(float(surface.confidence[0]), .5)
        surface.dynamic[:] = True
        moved = surface.transformed(torch.eye(3), torch.tensor([1., 2., 3.]))
        self.assertTrue(torch.equal(moved.centers[0], torch.tensor([1., 2., 3.])))

    def test_calibration_and_crossfade(self):
        # Full-simulator material calibration: the forward model in
        # gain_model="simulator" reproduces AcousticSimulator's own gains,
        # and calibrate_grad fits the material against a simulator IR.
        surface = shoebox_gaussians(spacing=.4, dtype=torch.float64)
        model = ForwardModel(
            surface, torch.tensor([1.2, 1.5, 1.4], dtype=torch.float64),
            torch.tensor([4.7, 3.6, 1.2], dtype=torch.float64),
            SimulationConfig(rir_seconds=.1), self.bands, max_order=2,
            gain_model="simulator",
        )
        true_reflect = torch.full((6,), .65, dtype=torch.float64)
        true_share = torch.full((6,), 1 / 9, dtype=torch.float64)
        observed = model.rir(
            true_reflect, true_share, torch.tensor(1e-4), torch.tensor(1.))
        problem = EstimationProblem.from_observation(model, observed)
        result = calibrate_grad(problem, steps=500)
        history = result.diagnostics["losses"]
        self.assertLess(history[-1], history[0])
        self.assertLess(
            float((result.parameters.rho - .7601).abs().mean()), .05)
        old, new = torch.zeros(10), torch.ones(10)
        mixed = crossfade_rir(old, new, 5)
        self.assertEqual(float(mixed[0]), 0.)
        self.assertEqual(float(mixed[4]), 1.)


if __name__ == "__main__":
    unittest.main()
