import tempfile
import unittest
from pathlib import Path

import torch

from acousticsim.core.meshing import (
    box_sdf, l_room_sdf, marching_tetrahedra, mesh_stats, mesh_surface_error,
    reconstruct_mesh, sphere_sdf, splat_signed_distance_grid, write_ply,
)
from acousticsim.core.scenes import shoebox_gaussians, sphere_gaussians


class MarchingTetrahedraTests(unittest.TestCase):
    def test_recovers_plane(self):
        # Signed field of the plane z = 1.05 on a coarse grid.
        axis = torch.arange(9, dtype=torch.float32) * .25
        z = axis[None, None, :].expand(9, 9, 9)
        grid = 1.05 - z  # positive below the plane ("material" after negation)
        origin = torch.zeros(3)
        vertices, faces = marching_tetrahedra(-grid, origin, .25, 0.)
        self.assertGreater(faces.shape[0], 0)
        torch.testing.assert_close(
            vertices[:, 2], torch.full_like(vertices[:, 2], 1.05),
            atol=1e-5, rtol=0,
        )

    def test_nan_cells_emit_nothing(self):
        grid = torch.full((5, 5, 5), float("nan"))
        vertices, faces = marching_tetrahedra(grid, torch.zeros(3), .1, 0.)
        self.assertEqual(faces.shape[0], 0)


class ReconstructionTests(unittest.TestCase):
    def test_box_reconstruction_error(self):
        surface = shoebox_gaussians(spacing=.30, seed=7)
        vertices, faces = reconstruct_mesh(surface, voxel=.1)
        error = mesh_surface_error(vertices, box_sdf((6., 5., 3.)))
        self.assertLess(error["meanM"], .05)
        self.assertLess(error["rmsM"], .08)
        stats = mesh_stats(vertices, faces)
        self.assertGreater(stats["faces"], 1000)
        # Single-sided surface: area close to the true 126 m² wall area.
        self.assertLess(abs(stats["areaM2"] - 126.) / 126., .1)

    def test_sphere_reconstruction_error(self):
        surface = sphere_gaussians(spacing=.30, seed=7)
        vertices, _ = reconstruct_mesh(surface, voxel=.1)
        error = mesh_surface_error(vertices, sphere_sdf())
        self.assertLess(error["meanM"], .05)

    def test_signed_grid_marks_unsupported_cells(self):
        surface = shoebox_gaussians(spacing=.4, seed=7)
        grid, origin = splat_signed_distance_grid(surface, voxel=.2)
        self.assertTrue(torch.isnan(grid).any())
        self.assertTrue(torch.isfinite(grid).any())

    def test_faces_oriented_consistently(self):
        surface = sphere_gaussians(spacing=.30, seed=7)
        vertices, faces = reconstruct_mesh(surface, voxel=.1)
        center = torch.tensor([3., 3., 3.])
        normal = torch.cross(
            vertices[faces[:, 1]] - vertices[faces[:, 0]],
            vertices[faces[:, 2]] - vertices[faces[:, 0]], dim=-1,
        )
        toward_normal_side = (
            ((vertices[faces].mean(1) - center[None]) * normal).sum(-1) > 0
        ).float().mean()
        # Consistent orientation: (almost) all faces on the same side.
        self.assertGreater(float(torch.maximum(
            toward_normal_side, 1 - toward_normal_side,
        )), .99)

    def test_write_ply(self):
        surface = shoebox_gaussians(spacing=.5, seed=7)
        vertices, faces = reconstruct_mesh(surface, voxel=.15)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_ply(Path(tmp) / "room.ply", vertices, faces)
            text = path.read_text().splitlines()
            self.assertEqual(text[0], "ply")
            self.assertIn(f"element vertex {vertices.shape[0]}", text)
            self.assertIn(f"element face {faces.shape[0]}", text)
            self.assertEqual(len(text), 9 + vertices.shape[0] + faces.shape[0])


class SdfTests(unittest.TestCase):
    def test_analytic_sdfs(self):
        points = torch.tensor([[3., 2.5, 0.], [3., 2.5, 1.5], [0., 2.5, 1.5]])
        distances = box_sdf((6., 5., 3.))(points)
        torch.testing.assert_close(distances, torch.tensor([0., 1.5, 0.]))
        self.assertAlmostEqual(
            float(sphere_sdf()(torch.tensor([[5., 3., 3.]]))[0]), 0., places=6,
        )
        self.assertAlmostEqual(
            float(l_room_sdf()(torch.tensor([[3., 4., 1.5]]))[0]), 0., places=6,
        )


if __name__ == "__main__":
    unittest.main()
