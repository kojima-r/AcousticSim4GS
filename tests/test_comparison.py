import math
import tempfile
import unittest
from pathlib import Path

import torch

from acousticsim.benchmark.comparison_benchmark import run_comparison_benchmark
from acousticsim.core.scenes import combined_shoebox_gaussians, sphere_gaussians
from acousticsim.core.simulator import AcousticSimulator
from acousticsim.report.viewer import write_viewer_data
from tests.test_spz import _v4_fixture


class ComparisonBenchmarkTests(unittest.TestCase):
    def test_combined_rectangles_form_l_shape(self):
        surface = combined_shoebox_gaussians(spacing=.5, seed=3)
        self.assertTrue(torch.equal(surface.centers.amin(0), torch.tensor([0., 0., 0.])))
        self.assertTrue(torch.equal(surface.centers.amax(0), torch.tensor([6., 7., 3.])))
        self.assertEqual(torch.unique(surface.cluster).numel(), 8)
        shared_wall = (
            torch.isclose(surface.centers[:, 1], torch.tensor(4.))
            & (surface.centers[:, 0] >= 3.)
            & (surface.centers[:, 2] > 0.)
            & (surface.centers[:, 2] < 3.)
        )
        self.assertFalse(bool(shared_wall.any()))

    def test_l_shape_paths_stay_on_supported_visible_surfaces(self):
        surface = combined_shoebox_gaussians(spacing=.3, seed=7)
        bands = torch.tensor([125., 250., 500., 1000., 2000., 4000.])
        simulator = AcousticSimulator(surface, bands)
        paths = simulator.paths(
            torch.tensor([1.2, 1.5, 1.4]),
            torch.tensor([4.8, 5.8, 1.2]),
            max_order=3, max_paths=50,
        )
        self.assertGreaterEqual(len(paths), 40)
        self.assertTrue(bool((paths.reflection_orders == 0).any()))
        threshold = math.exp(-.5 * simulator.config.support_sigma**2)
        for index in range(len(paths)):
            order = int(paths.reflection_orders[index])
            clusters = paths.cluster_history[index, :order].flip(0)
            hits = paths.vertices[index, 1:order + 1]
            for cluster, hit in zip(clusters, hits):
                self.assertGreaterEqual(
                    float(simulator._surface_support(cluster, hit).max()), threshold,
                )
            vertices = paths.vertices[index, :order + 2]
            for start, end in zip(vertices[:-1], vertices[1:]):
                self.assertTrue(simulator._segment_is_clear(start, end))

    def test_sphere_geometry_and_tangent_basis(self):
        surface = sphere_gaussians(radius=2., spacing=.4)
        radial = surface.centers - torch.tensor([3., 3., 3.])
        expected_radius = torch.full((len(radial),), 2.)
        self.assertTrue(torch.allclose(radial.norm(dim=-1), expected_radius, atol=1e-5))
        self.assertLess(float((radial / 2 - surface.normals).abs().max()), 1e-5)
        tangent_dot = torch.einsum(
            "nd,ndk->nk", surface.normals, surface.basis,
        )
        self.assertLess(float(tangent_dot.abs().max()), 1e-5)

    def test_comparison_bundle_contains_four_switchable_scenes(self):
        with tempfile.TemporaryDirectory() as directory:
            spz = Path(directory) / "fixture.spz"
            spz.write_bytes(_v4_fixture())
            bundle = run_comparison_benchmark(
                spz, rays=8, ray_batch=4, repeats=1,
                spz_max_points=4, viewer_max_gaussians=4,
                thin_pillar_radii=(),
            )
            self.assertEqual(bundle["schemaVersion"], 2)
            self.assertEqual(bundle["benchmarkSuite"]["maxReflectionOrder"], 3)
            self.assertEqual(bundle["benchmarkSuite"]["targetPaths"], 50)
            self.assertEqual(bundle["benchmarkSuite"]["spzClusterBins"], 2)
            self.assertEqual(
                [scene["id"] for scene in bundle["scenes"]],
                ["rectangle", "combined-rectangles", "cylinder-room", "baffle-room", "sphere", "sample-spz"],
            )
            self.assertEqual(len(bundle["benchmarks"]), 6)
            for scene in bundle["scenes"]:
                self.assertIn("benchmark", scene)
                self.assertGreater(scene["benchmark"]["raysPerSecond"], 0)
                self.assertEqual(scene["benchmark"]["rays"], 8)
                self.assertEqual(scene["benchmark"]["maxReflectionOrder"], 3)
                self.assertEqual(scene["benchmark"]["targetPaths"], 50)
                self.assertEqual(scene["benchmark"]["boundaryMode"], "scan-faithful")
                self.assertGreaterEqual(len(scene["paths"]), 1)
            output = write_viewer_data(bundle, Path(directory) / "scene-data.js")
            text = output.read_text(encoding="utf-8")
            self.assertIn('"schemaVersion":2', text)
            self.assertIn('"scenes"', text)


if __name__ == "__main__":
    unittest.main()
