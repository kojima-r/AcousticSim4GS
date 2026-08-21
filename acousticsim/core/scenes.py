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


# Pillar layout for the cylinder room: (x, y, radius). A staggered "pillar
# forest" (17 columns, radius 0.20 m) generated on a 0.78 m grid; positions
# keep the pillar surfaces clear of the walls and of the direct line between
# the scene's source (1.2, 1.5, 1.4) and receiver (5.4, 5.2, 1.2) by more
# than the 3-sigma splat support, so the direct path stays unoccluded.
CYLINDER_LAYOUT = (
    (2.36, 0.80, .20), (3.14, 0.80, .20), (3.92, 0.80, .20), (4.70, 0.80, .20),
    (2.75, 1.58, .20), (3.53, 1.58, .20), (4.31, 1.58, .20), (5.09, 1.58, .20),
    (0.80, 2.36, .20), (3.92, 2.36, .20), (4.70, 2.36, .20),
    (1.19, 3.14, .20), (4.31, 3.14, .20), (5.09, 3.14, .20),
    (3.92, 5.48, .20), (4.31, 6.26, .20), (5.09, 6.26, .20),
)


# "Thin-pillar forest" positions (x, y): the L-room with many slimmer
# pillars on a 0.74 m staggered grid. The same 29 positions serve three
# radius variants (0.15 / 0.10 / 0.06 m); constraints are validated for the
# LARGEST radius (clear of walls, of the source (1.2, 1.5, 1.4) ->
# receiver (5.4, 5.2, 1.2) direct line, and of each other), so every
# variant keeps the direct path unoccluded. The 0.06 m radius sits at ~2.4
# reconstruction voxels where TSDF fusion bloats the pillars (measured rms
# ~0.19 m), while splats auto-scale to the radius and stay exact.
THIN_PILLAR_POSITIONS = (
    (0.70, 0.70), (1.44, 0.70), (2.18, 0.70), (2.92, 0.70), (3.66, 0.70),
    (4.40, 0.70), (5.14, 0.70),
    (1.81, 1.44), (2.55, 1.44), (3.29, 1.44), (4.03, 1.44), (4.77, 1.44),
    (5.51, 1.44),
    (0.70, 2.18), (2.92, 2.18), (3.66, 2.18), (4.40, 2.18), (5.14, 2.18),
    (1.07, 2.92), (1.81, 2.92), (4.03, 2.92), (4.77, 2.92), (5.51, 2.92),
    (5.51, 4.40),
    (3.66, 5.14), (4.40, 5.14),
    (4.03, 5.88), (4.77, 5.88), (5.51, 5.88),
)

# Radius variants for the mesh-reconstruction comparison: a uniform sweep
# from 0.15 m (resolved cleanly at the 0.05 m voxel) down to 0.06 m
# (TSDF-band breakdown) in 0.01 m steps.
THIN_PILLAR_RADII = tuple(round(0.15 - 0.01 * step, 2) for step in range(10))


def cylinder_room_gaussians(
    spacing=0.35, bands=6, device="cpu", dtype=torch.float32,
    gap_probability=0.0, seed=0, gaussian_sigma: float | None = None,
    cylinders=CYLINDER_LAYOUT, angular_clusters=6, height=3.0,
    pillar_spacing: float | None = None, pillar_sigma: float | None = None,
) -> GaussianSurface:
    """L-room (`combined_shoebox_gaussians`) with floor-to-ceiling pillars.

    Each cylinder's lateral surface is sampled on a ring x height grid with
    outward normals (the air side) and split into ``angular_clusters``
    azimuthal sectors, so the image-source stage approximates the curved
    pillar with `angular_clusters` tangent planes per cylinder.

    Pillar splats must resolve the curvature: with wall-sized splats the
    tangent-plane support (3 sigma) extends far beyond a thin cylinder and
    the pillar occludes its own receiver/source connections. Unless
    overridden, each pillar therefore samples at ``min(spacing, radius / 2)``
    with ``sigma = min(wall sigma, radius / 3.5)`` so the 3-sigma support
    stays below the cylinder radius.
    """
    room = combined_shoebox_gaussians(
        spacing, bands, device, dtype, gap_probability, seed, gaussian_sigma,
    )
    if angular_clusters <= 0:
        raise ValueError("angular_clusters must be positive")
    wall_sigma = spacing * .58 if gaussian_sigma is None else gaussian_sigma
    base_cluster = int(room.cluster.max()) + 1
    parts = [room]
    for index, (cx, cy, radius) in enumerate(cylinders):
        if radius <= 0:
            raise ValueError("cylinder radius must be positive")
        step = min(spacing, radius / 2) if pillar_spacing is None else pillar_spacing
        sigma = min(wall_sigma, radius / 3.5) if pillar_sigma is None else pillar_sigma
        ring_count = max(angular_clusters, math.ceil(2 * math.pi * radius / step))
        theta = (torch.arange(ring_count, device=device, dtype=dtype) + .5) \
            * (2 * math.pi / ring_count)
        heights = torch.arange(step / 2, height, step, device=device, dtype=dtype)
        angle_grid, z_grid = torch.meshgrid(theta, heights, indexing="ij")
        angle, z = angle_grid.flatten(), z_grid.flatten()
        normals = torch.stack((torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)), -1)
        centers = torch.stack((
            cx + radius * torch.cos(angle), cy + radius * torch.sin(angle), z,
        ), -1)
        tangent = torch.stack((-torch.sin(angle), torch.cos(angle), torch.zeros_like(angle)), -1)
        vertical = torch.zeros_like(normals)
        vertical[:, 2] = 1
        basis = torch.stack((tangent, vertical), -1)
        count = centers.shape[0]
        if gap_probability > 0:
            generator = torch.Generator(device=device).manual_seed(seed + 101 + index)
            keep = torch.rand(count, generator=generator, device=device) >= gap_probability
            centers, basis, normals, angle = centers[keep], basis[keep], normals[keep], angle[keep]
            count = centers.shape[0]
        sector = torch.floor(angle / (2 * math.pi / angular_clusters)).long()
        sector = sector.clamp_max(angular_clusters - 1)
        cluster = base_cluster + index * angular_clusters + sector
        material = torch.tensor([.18, .72, .09, .01], device=device, dtype=dtype)
        parts.append(GaussianSurface(
            centers, basis,
            torch.full((count, 2), sigma**2, device=device, dtype=dtype),
            normals, torch.full((count,), .95, device=device, dtype=dtype),
            material.expand(count, bands, 4).clone(), cluster,
        ))
    return _concatenate_surfaces(parts)


# Thin-baffle screen across the shoebox room: (y0, y1) spans of vertical
# slats at x = BAFFLE_PLANE_X. The 0.06 m panel thickness is deliberately
# below the mesh-reconstruction voxel (0.05 m TSDF band): the two opposite
# signed-distance fields cancel inside a voxel, so re-meshing degrades or
# loses the screen while the surface-aligned splats represent it exactly.
# The source (1.2, 1.6, 1.3) and receiver (4.8, 3.4, 1.6) sit diagonally:
# their direct line crosses the screen plane exactly at the central gap
# (y = 2.5, clearance 0.2 m) so the direct path stays unoccluded, while all
# four lateral first-order wall reflections cross the screen off-gap and are
# blocked by the slats — the screen has a strong, measurable acoustic
# effect in the reference solution. (The asymmetric placement also avoids a
# Sionna 0.18 degeneracy that masks the LoS at max_depth >= 2 when source
# and receiver lie on the symmetry line of the facing slat edges.)
BAFFLE_PLANE_X = 3.0
BAFFLE_THICKNESS = 0.06
BAFFLE_LAYOUT = ((0.3, 1.1), (1.5, 2.3), (2.7, 3.5), (3.9, 4.7))


def baffle_room_gaussians(
    spacing=0.35, bands=6, device="cpu", dtype=torch.float32,
    gap_probability=0.0, seed=0, gaussian_sigma: float | None = None,
    baffles=BAFFLE_LAYOUT, plane_x=BAFFLE_PLANE_X,
    thickness=BAFFLE_THICKNESS, height=3.0,
    baffle_spacing: float | None = None, baffle_sigma: float | None = None,
) -> GaussianSurface:
    """Shoebox room (6 x 5 x 3 m) with a screen of thin vertical slats.

    Each slat contributes two opposing splat faces (one cluster per face);
    the 0.06 m edges are left unsplatted (acoustically negligible). Slat
    splats default to a finer scale than the walls so their finite support
    (3 sigma) stays well below the half-gap between slats — the same
    feature-resolving rule as the cylinder pillars.
    """
    room = shoebox_gaussians(
        (6., 5., 3.), spacing, bands, device, dtype, gap_probability, seed,
        gaussian_sigma,
    )
    wall_sigma = spacing * .58 if gaussian_sigma is None else gaussian_sigma
    step = min(spacing, .09) if baffle_spacing is None else baffle_spacing
    sigma = min(wall_sigma, .05) if baffle_sigma is None else baffle_sigma
    base_cluster = int(room.cluster.max()) + 1
    parts = [room]
    for index, (y0, y1) in enumerate(baffles):
        if y1 <= y0:
            raise ValueError("baffle spans must satisfy y1 > y0")
        ys = torch.arange(y0 + step / 2, y1, step, device=device, dtype=dtype)
        zs = torch.arange(step / 2, height, step, device=device, dtype=dtype)
        yy, zz = torch.meshgrid(ys, zs, indexing="ij")
        yy, zz = yy.flatten(), zz.flatten()
        for side, direction in enumerate((-1., 1.)):
            x_face = plane_x + direction * thickness / 2
            count = yy.numel()
            centers = torch.stack((
                torch.full_like(yy, x_face), yy, zz,
            ), -1)
            normals = torch.zeros(count, 3, device=device, dtype=dtype)
            normals[:, 0] = direction
            basis = torch.zeros(count, 3, 2, device=device, dtype=dtype)
            basis[:, 1, 0] = 1
            basis[:, 2, 1] = 1
            if gap_probability > 0:
                generator = torch.Generator(device=device).manual_seed(
                    seed + 211 + 2 * index + side,
                )
                keep = torch.rand(count, generator=generator, device=device) \
                    >= gap_probability
                centers, normals, basis = centers[keep], normals[keep], basis[keep]
                count = centers.shape[0]
            material = torch.tensor([.18, .72, .09, .01], device=device, dtype=dtype)
            parts.append(GaussianSurface(
                centers, basis,
                torch.full((count, 2), sigma**2, device=device, dtype=dtype),
                normals, torch.full((count,), .95, device=device, dtype=dtype),
                material.expand(count, bands, 4).clone(),
                torch.full(
                    (count,), base_cluster + 2 * index + side,
                    device=device, dtype=torch.long,
                ),
            ))
    return _concatenate_surfaces(parts)


def thin_pillar_room_gaussians(
    spacing=0.35, bands=6, device="cpu", dtype=torch.float32,
    gap_probability=0.0, seed=0, gaussian_sigma: float | None = None,
    angular_clusters=6, height=3.0, radius: float = 0.06,
) -> GaussianSurface:
    """L-room with the 29-column thin-pillar forest at the given radius."""
    cylinders = tuple((x, y, radius) for x, y in THIN_PILLAR_POSITIONS)
    return cylinder_room_gaussians(
        spacing, bands, device, dtype, gap_probability, seed, gaussian_sigma,
        cylinders=cylinders, angular_clusters=angular_clusters, height=height,
    )
