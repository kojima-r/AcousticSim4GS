from __future__ import annotations

import math
import torch

from .data import GaussianSurface


def shoebox_gaussians(
    dimensions=(6.0, 5.0, 3.0), spacing=0.35, bands=6, device="cpu",
    dtype=torch.float32, gap_probability=0.0, seed=0,
    gaussian_sigma: float | None = None,
) -> GaussianSurface:
    """Create a six-plane Gaussian room without constructing a triangle mesh."""
    gen = torch.Generator(device=device).manual_seed(seed)
    lx, ly, lz = dimensions
    planes = [
        (0, 0., (1., 0., 0.), (1, 2), (ly, lz)),
        (0, lx, (-1., 0., 0.), (1, 2), (ly, lz)),
        (1, 0., (0., 1., 0.), (0, 2), (lx, lz)),
        (1, ly, (0., -1., 0.), (0, 2), (lx, lz)),
        (2, 0., (0., 0., 1.), (0, 1), (lx, ly)),
        (2, lz, (0., 0., -1.), (0, 1), (lx, ly)),
    ]
    centers, bases, variances, normals, clusters = [], [], [], [], []
    sigma = spacing * .58 if gaussian_sigma is None else gaussian_sigma
    for cluster, (axis, value, normal, tangent_axes, extents) in enumerate(planes):
        a = torch.arange(spacing / 2, extents[0], spacing, device=device, dtype=dtype)
        b = torch.arange(spacing / 2, extents[1], spacing, device=device, dtype=dtype)
        aa, bb = torch.meshgrid(a, b, indexing="ij")
        xyz = torch.zeros(aa.numel(), 3, device=device, dtype=dtype)
        xyz[:, axis] = value
        xyz[:, tangent_axes[0]] = aa.flatten()
        xyz[:, tangent_axes[1]] = bb.flatten()
        keep = torch.rand(xyz.shape[0], generator=gen, device=device) >= gap_probability
        xyz = xyz[keep]
        basis = torch.zeros(xyz.shape[0], 3, 2, device=device, dtype=dtype)
        basis[:, tangent_axes[0], 0] = 1
        basis[:, tangent_axes[1], 1] = 1
        centers.append(xyz)
        bases.append(basis)
        variances.append(torch.full((xyz.shape[0], 2), sigma**2, device=device, dtype=dtype))
        normals.append(torch.tensor(normal, device=device, dtype=dtype).expand(xyz.shape[0], -1))
        clusters.append(torch.full((xyz.shape[0],), cluster, device=device, dtype=torch.long))
    centers = torch.cat(centers)
    count = centers.shape[0]
    # absorption/specular/diffuse/transmission
    material = torch.tensor([.18, .72, .09, .01], device=device, dtype=dtype).expand(count, bands, 4).clone()
    return GaussianSurface(
        centers, torch.cat(bases), torch.cat(variances), torch.cat(normals),
        torch.full((count,), .95, device=device, dtype=dtype), material, torch.cat(clusters)
    )


def _concatenate_surfaces(parts: list[GaussianSurface]) -> GaussianSurface:
    fields = ("centers", "basis", "variances", "normals", "confidence", "material", "cluster")
    values = {name: torch.cat([getattr(part, name) for part in parts]) for name in fields}
    return GaussianSurface(**values)


def combined_shoebox_gaussians(
    spacing=0.35, bands=6, device="cpu", dtype=torch.float32,
    gap_probability=0.0, seed=0, gaussian_sigma: float | None = None,
) -> GaussianSurface:
    """Create an L-shaped union of two connected rectangular prisms.

    The floor plan is [0,6]x[0,4] joined to [3,6]x[4,7]. The shared wall is
    removed to form a 3 m opening between the two rectangular volumes.
    """
    first = shoebox_gaussians(
        (6., 4., 3.), spacing, bands, device, dtype, gap_probability, seed, gaussian_sigma,
    )
    second = shoebox_gaussians(
        (3., 3., 3.), spacing, bands, device, dtype, gap_probability, seed + 1, gaussian_sigma,
    )
    second.centers = second.centers + torch.tensor(
        [3., 4., 0.], device=device, dtype=dtype
    )

    # Keep the full opening clear through each Gaussian's finite 3-sigma support.
    sigma = spacing * .58 if gaussian_sigma is None else gaussian_sigma
    opening_edge = 3. - 3. * sigma
    keep_first = ~((first.cluster == 3) & (first.centers[:, 0] >= opening_edge))
    keep_second = (
        (second.cluster != 2)
        & ~((second.cluster == 0) & (second.centers[:, 1] <= 4. + 3. * sigma))
    )
    first_values = {
        name: getattr(first, name)[keep_first]
        for name in ("centers", "basis", "variances", "normals", "confidence", "material", "cluster")
    }
    second_values = {
        name: getattr(second, name)[keep_second]
        for name in ("centers", "basis", "variances", "normals", "confidence", "material", "cluster")
    }
    first = GaussianSurface(**first_values)
    second = GaussianSurface(**second_values)

    # Preserve coplanar clusters for the long wall, floor, and ceiling.
    remap = torch.tensor([6, 1, 7, 8, 4, 5], device=device)
    second.cluster = remap[second.cluster]
    return _concatenate_surfaces([first, second])


def sphere_gaussians(
    radius=2.0, center=(3.0, 3.0, 3.0), spacing=0.35, bands=6,
    device="cpu", dtype=torch.float32, seed=0,
    gaussian_sigma: float | None = None, azimuth_clusters=8,
    elevation_clusters=3,
) -> GaussianSurface:
    """Create a uniformly sampled spherical Gaussian enclosure."""
    del seed  # Fibonacci sampling is deterministic by construction.
    if radius <= 0 or spacing <= 0:
        raise ValueError("radius and spacing must be positive")
    if azimuth_clusters <= 0 or elevation_clusters <= 0:
        raise ValueError("sphere cluster counts must be positive")
    count = max(12, math.ceil(4 * math.pi * radius**2 / spacing**2))
    index = torch.arange(count, device=device, dtype=dtype)
    z = 1 - 2 * (index + .5) / count
    radial = torch.sqrt((1 - z.square()).clamp_min(0))
    golden_angle = torch.pi * (
        3 - torch.sqrt(torch.tensor(5., device=device, dtype=dtype))
    )
    azimuth = index * golden_angle
    normals = torch.stack((
        radial * torch.cos(azimuth), radial * torch.sin(azimuth), z,
    ), -1)
    center_tensor = torch.tensor(center, device=device, dtype=dtype)
    centers = center_tensor + radius * normals

    reference = torch.zeros_like(normals)
    reference[:, 2] = 1
    polar = normals[:, 2].abs() > .9
    reference[polar] = torch.tensor([0., 1., 0.], device=device, dtype=dtype)
    tangent_u = torch.nn.functional.normalize(
        torch.cross(reference, normals, dim=-1), dim=-1,
    )
    tangent_v = torch.cross(normals, tangent_u, dim=-1)
    basis = torch.stack((tangent_u, tangent_v), -1)
    sigma = spacing * .58 if gaussian_sigma is None else gaussian_sigma
    variances = torch.full((count, 2), sigma**2, device=device, dtype=dtype)

    wrapped_azimuth = torch.atan2(normals[:, 1], normals[:, 0]) + torch.pi
    azimuth_bin = torch.floor(wrapped_azimuth / (2 * torch.pi) * azimuth_clusters).long()
    elevation_bin = torch.floor((normals[:, 2] + 1) * .5 * elevation_clusters).long()
    elevation_bin = elevation_bin.clamp_max(elevation_clusters - 1)
    cluster = elevation_bin * azimuth_clusters + azimuth_bin.clamp_max(azimuth_clusters - 1)
    material = torch.tensor([.18, .72, .09, .01], device=device, dtype=dtype)
    material = material.expand(count, bands, 4).clone()
    return GaussianSurface(
        centers, basis, variances, normals,
        torch.full((count,), .95, device=device, dtype=dtype), material, cluster,
    )
