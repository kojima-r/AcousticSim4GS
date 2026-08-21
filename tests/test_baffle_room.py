import unittest

import torch

from acousticsim import AcousticSimulator, SimulationConfig
from acousticsim.core.meshing import baffle_room_sdf
from acousticsim.core.scenes import (
    BAFFLE_LAYOUT, BAFFLE_PLANE_X, BAFFLE_THICKNESS, baffle_room_gaussians,
)

BANDS = torch.tensor([125., 250., 500., 1000., 2000., 4000.])
SOURCE = torch.tensor([1.2, 1.6, 1.3])
RECEIVER = torch.tensor([4.8, 3.4, 1.6])


class BaffleRoomSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = baffle_room_gaussians(spacing=.30, seed=7)

    def test_cluster_layout(self):
        # 6 shoebox wall clusters + 2 faces per slat.
        expected = 6 + 2 * len(BAFFLE_LAYOUT)
        self.assertEqual(int(torch.unique(self.surface.cluster).numel()), expected)

    def test_slat_faces_are_thin_and_opposed(self):
        x = self.surface.centers[:, 0]
        front = (x - (BAFFLE_PLANE_X - BAFFLE_THICKNESS / 2)).abs() < 1e-4
        back = (x - (BAFFLE_PLANE_X + BAFFLE_THICKNESS / 2)).abs() < 1e-4
        self.assertGreater(int(front.sum()), 100)
        self.assertGreater(int(back.sum()), 100)
        self.assertTrue((self.surface.normals[front, 0] < 0).all())
        self.assertTrue((self.surface.normals[back, 0] > 0).all())
        # Slat splats stay fine enough that their 3-sigma support does not
        # bridge the 0.4 m gaps between slats.
        sigma = torch.sqrt(self.surface.variances[front | back].mean(-1))
        self.assertLessEqual(float(sigma.max()), .05 + 1e-6)

    def test_direct_path_through_gap_and_reflections(self):
        simulator = AcousticSimulator(
            self.surface, BANDS, SimulationConfig(rir_seconds=.15),
        )
        paths = simulator.paths(SOURCE, RECEIVER, max_order=2)
        orders = paths.reflection_orders
        self.assertEqual(int((orders == 0).sum()), 1)
        self.assertGreater(int((orders == 1).sum()), 0)

    def test_slat_faces_reflect_to_same_side_receiver(self):
        # Slat front faces only mirror back to the source side, so a
        # same-side receiver must see slat-cluster reflections (>= 6).
        simulator = AcousticSimulator(
            self.surface, BANDS, SimulationConfig(rir_seconds=.15),
        )
        same_side = torch.tensor([1.6, 1.0, 1.4])
        paths = simulator.paths(SOURCE, same_side, max_order=2)
        slat_touch = (paths.cluster_history >= 6).any(-1)
        self.assertGreater(int(slat_touch.sum()), 0)

    def test_sdf_zero_on_surfaces(self):
        sdf = baffle_room_sdf()
        y0, y1 = BAFFLE_LAYOUT[0]
        points = torch.tensor([
            [BAFFLE_PLANE_X - BAFFLE_THICKNESS / 2, (y0 + y1) / 2, 1.5],
            [BAFFLE_PLANE_X + BAFFLE_THICKNESS / 2, (y0 + y1) / 2, 1.5],
            [3., 2.5, 0.],  # floor
            [0., 2.5, 1.5],  # wall
        ])
        torch.testing.assert_close(sdf(points), torch.zeros(4), atol=1e-6, rtol=0)
        # Centre of the middle gap is clear of every surface.
        self.assertGreater(float(sdf(torch.tensor([[3., 2.5, 1.5]]))[0]), .15)


if __name__ == "__main__":
    unittest.main()
