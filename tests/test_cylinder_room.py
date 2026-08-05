import unittest

import torch

from acousticsim import AcousticSimulator, SimulationConfig
from acousticsim.meshing import (
    cylinder_room_sdf, mesh_surface_error, reconstruct_mesh,
)
from acousticsim.scenes import CYLINDER_LAYOUT, cylinder_room_gaussians

BANDS = torch.tensor([125., 250., 500., 1000., 2000., 4000.])
SOURCE = torch.tensor([1.2, 1.5, 1.4])
RECEIVER = torch.tensor([5.4, 5.2, 1.2])


class CylinderRoomSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = cylinder_room_gaussians(spacing=.30, seed=7)

    def test_cluster_layout(self):
        # 8 L-room wall clusters + 17 pillars x 6 azimuthal sectors.
        self.assertEqual(int(torch.unique(self.surface.cluster).numel()), 110)
        self.assertEqual(len(CYLINDER_LAYOUT), 17)

    def test_pillar_normals_point_outward(self):
        for cx, cy, radius in CYLINDER_LAYOUT:
            offsets = self.surface.centers[:, :2] - torch.tensor([cx, cy])
            near = (offsets.norm(dim=-1) - radius).abs() < 1e-3
            self.assertGreater(int(near.sum()), 10)
            outward = (offsets[near] * self.surface.normals[near, :2]).sum(-1)
            self.assertTrue((outward > 0).all())

    def test_direct_path_and_reflections_exist(self):
        simulator = AcousticSimulator(
            self.surface, BANDS, SimulationConfig(rir_seconds=.5),
        )
        paths = simulator.paths(SOURCE, RECEIVER, max_order=2)
        orders = paths.reflection_orders
        self.assertEqual(int((orders == 0).sum()), 1)
        self.assertGreater(int((orders == 1).sum()), 0)
        self.assertGreater(int((orders == 2).sum()), 0)

    def test_sdf_zero_on_surfaces(self):
        sdf = cylinder_room_sdf()
        cx, cy, radius = CYLINDER_LAYOUT[0]
        points = torch.tensor([
            [3., 2., 0.],            # floor
            [cx + radius, cy, 1.5],  # pillar surface
            [0., 2., 1.5],           # wall
        ])
        torch.testing.assert_close(sdf(points), torch.zeros(3), atol=1e-6, rtol=0)
        # A point in the open aisle stays clear of every wall and pillar.
        self.assertGreater(float(sdf(torch.tensor([[2.0, 3.3, 1.5]]))[0]), .5)

    def test_mesh_reconstruction(self):
        vertices, faces = reconstruct_mesh(self.surface, voxel=.1)
        error = mesh_surface_error(vertices, cylinder_room_sdf())
        self.assertLess(error["rmsM"], .08)
        self.assertGreater(faces.shape[0], 1000)


if __name__ == "__main__":
    unittest.main()
