import unittest

import torch

from acousticsim import AcousticSimulator, SimulationConfig
from acousticsim.core.meshing import (
    cylinder_room_sdf, mesh_surface_error, reconstruct_mesh,
)
from acousticsim.core.scenes import CYLINDER_LAYOUT, cylinder_room_gaussians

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
        # voxel .1 keeps the test fast but only spans 2 voxels per pillar
        # radius, so thin pillars are voxel-limited here; the production
        # mesh comparison (voxel .05) reaches rms ~0.023 m on this scene.
        vertices, faces = reconstruct_mesh(self.surface, voxel=.1)
        error = mesh_surface_error(vertices, cylinder_room_sdf())
        self.assertLess(error["rmsM"], .15)
        self.assertGreater(faces.shape[0], 1000)

    def test_pillar_splats_resolve_curvature(self):
        # Pillar splats must keep their 3-sigma support below the cylinder
        # radius; wall-sized splats would self-occlude every connection.
        wall_count = 0
        for cx, cy, radius in CYLINDER_LAYOUT:
            offsets = self.surface.centers[:, :2] - torch.tensor([cx, cy])
            near = (offsets.norm(dim=-1) - radius).abs() < 1e-3
            sigma = torch.sqrt(self.surface.variances[near].mean(-1))
            self.assertLessEqual(float(sigma.max()), radius / 3.5 + 1e-6)
            wall_count += int(near.sum())
        self.assertGreater(wall_count, 100)


class SelfOcclusionClipTests(unittest.TestCase):
    def test_min_t_skips_near_surface(self):
        from acousticsim.core.geometry import GaussianIndex, soft_hit
        from acousticsim.core.scenes import shoebox_gaussians
        surface = shoebox_gaussians(spacing=.4)
        config = SimulationConfig()
        origins = torch.tensor([[3., 2.5, 1.5]])
        directions = torch.tensor([[1., 0., 0.]])
        hit = soft_hit(surface, origins, directions, config)
        self.assertTrue(bool(hit.valid[0]))
        distance = float(hit.distance[0])
        skipped = soft_hit(
            surface, origins, directions, config,
            min_t=torch.tensor([distance + .5]),
        )
        self.assertFalse(bool(skipped.valid[0]))

    def test_near_clip_recovers_pillar_rain(self):
        # Receiver connections leaving a pillar must not be blocked by the
        # pillar's own neighbouring splats; the clip removes only those.
        from acousticsim.core.geometry import segment_occluded
        from acousticsim.core.simulator import _uniform_sphere
        surface = cylinder_room_gaussians(spacing=.30, seed=7)
        config = SimulationConfig()
        simulator = AcousticSimulator(surface, BANDS, config)
        generator = torch.Generator().manual_seed(0)
        directions = _uniform_sphere(256, generator, "cpu", torch.float32)
        valid, _, position, normal, _, clusters, local_sigma = (
            simulator._chunked_soft_hits(SOURCE.expand(256, 3), directions)
        )
        pillar = valid & (clusters >= 9)
        to_receiver = RECEIVER - position[pillar]
        unit = to_receiver / to_receiver.norm(dim=-1, keepdim=True)
        front = (normal[pillar] * unit).sum(-1) > 0
        self.assertGreater(int(front.sum()), 5)
        starts = (position[pillar] + 1e-3 * normal[pillar])[front]
        ends = RECEIVER.expand(starts.shape[0], 3)
        ignore = clusters[pillar][front]
        without = segment_occluded(simulator.index, starts, ends, config, ignore)
        with_clip = segment_occluded(
            simulator.index, starts, ends, config, ignore,
            self_clip=(normal[pillar][front], local_sigma[pillar][front]),
        )
        self.assertLess(int(with_clip.sum()), int(without.sum()))
        self.assertGreater(int((~with_clip).sum()), 0)


class ThinPillarForestTests(unittest.TestCase):
    def test_layout_constraints_hold_for_largest_radius(self):
        import math
        from acousticsim.core.scenes import THIN_PILLAR_POSITIONS, THIN_PILLAR_RADII
        self.assertEqual(len(THIN_PILLAR_POSITIONS), 29)
        # Uniform 0.01 m sweep from 0.15 down to 0.06.
        self.assertEqual(len(THIN_PILLAR_RADII), 10)
        self.assertEqual(THIN_PILLAR_RADII[0], 0.15)
        self.assertEqual(THIN_PILLAR_RADII[-1], 0.06)
        steps = {
            round(a - b, 3)
            for a, b in zip(THIN_PILLAR_RADII, THIN_PILLAR_RADII[1:])
        }
        self.assertEqual(steps, {0.01})
        r = max(THIN_PILLAR_RADII)
        source, receiver = (1.2, 1.5), (5.4, 5.2)
        for index, (x, y) in enumerate(THIN_PILLAR_POSITIONS):
            # Clear of the source->receiver direct line.
            dx, dy = receiver[0] - source[0], receiver[1] - source[1]
            t = max(0., min(1., ((x - source[0]) * dx + (y - source[1]) * dy)
                            / (dx * dx + dy * dy)))
            gap = math.hypot(x - (source[0] + t * dx), y - (source[1] + t * dy))
            self.assertGreater(gap, r + .2)
            # Clear of every other pillar at the largest radius.
            for ox, oy in THIN_PILLAR_POSITIONS[index + 1:]:
                self.assertGreater(math.hypot(x - ox, y - oy), 2 * r + .3)

    def test_variants_build_with_radius_scaled_splats(self):
        from acousticsim.core.scenes import THIN_PILLAR_RADII, thin_pillar_room_gaussians
        for radius in (THIN_PILLAR_RADII[0], THIN_PILLAR_RADII[-1]):
            surface = thin_pillar_room_gaussians(spacing=.30, seed=7, radius=radius)
            self.assertEqual(
                int(torch.unique(surface.cluster).numel()), 8 + 6 * 29,
            )
            pillar = surface.cluster >= 9
            sigma = torch.sqrt(surface.variances[pillar].mean(-1))
            self.assertLessEqual(float(sigma.max()), radius / 3.5 + 1e-6)


if __name__ == "__main__":
    unittest.main()
