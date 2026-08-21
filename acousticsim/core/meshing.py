"""Mesh reconstruction from 3D Gaussian splats.

Image-based surface pipelines (GeoSVR, GS2Mesh, SVRaster) need the posed
source captures for their depth/voxel refinement stages. Starting from an
already-trained splat set, the applicable core step shared by those methods
is iso-surfacing a volumetric density field built from the Gaussians —
implemented here as a chunked density grid plus marching tetrahedra, both in
plain PyTorch so CPU/CUDA behave identically.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from .data import GaussianSurface

Tensor = torch.Tensor

# Cube corners in (x, y, z) bit order and the standard 6-tetrahedra
# decomposition along the 0-6 diagonal.
_CUBE_OFFSETS = torch.tensor([
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
], dtype=torch.long)
_TETRAHEDRA = torch.tensor([
    (0, 5, 1, 6), (0, 1, 2, 6), (0, 2, 3, 6),
    (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6),
], dtype=torch.long)
# Triangle emission per inside-mask (bit i = vertex i of the tetrahedron is
# inside). Each entry lists triangles as pairs of tetra-vertex indices whose
# connecting edge crosses the iso-surface; orientation keeps the face normal
# pointing away from the inside region.
_TET_TRIANGLES: dict[int, list[list[tuple[int, int]]]] = {
    0b0001: [[(0, 1), (0, 2), (0, 3)]],
    0b0010: [[(1, 0), (1, 3), (1, 2)]],
    0b0100: [[(2, 0), (2, 1), (2, 3)]],
    0b1000: [[(3, 0), (3, 2), (3, 1)]],
    0b0011: [[(0, 2), (0, 3), (1, 3)], [(0, 2), (1, 3), (1, 2)]],
    0b0101: [[(0, 1), (2, 3), (0, 3)], [(0, 1), (2, 1), (2, 3)]],
    0b1001: [[(0, 1), (0, 2), (3, 2)], [(0, 1), (3, 2), (3, 1)]],
    0b0110: [[(1, 0), (2, 0), (2, 3)], [(1, 0), (2, 3), (1, 3)]],
    0b1010: [[(1, 0), (1, 2), (3, 2)], [(1, 0), (3, 2), (3, 0)]],
    0b1100: [[(2, 0), (3, 0), (3, 1)], [(2, 0), (3, 1), (2, 1)]],
    0b0111: [[(3, 0), (3, 1), (3, 2)]],
    0b1011: [[(2, 0), (2, 3), (2, 1)]],
    0b1101: [[(1, 0), (1, 2), (1, 3)]],
    0b1110: [[(0, 1), (0, 3), (0, 2)]],
}


def splat_signed_distance_grid(
    surface: GaussianSurface, voxel: float, margin: float = .3,
    band: float | None = None, weight_floor: float = 1e-3, chunk: int = 2048,
) -> tuple[Tensor, Tensor]:
    """TSDF-style signed distance field fused from splat tangent planes.

    Every splat contributes its signed plane distance ``n·(x-c)`` weighted by
    confidence, the tangent-plane Gaussian (2D Mahalanobis of the stored
    ``variances``) and a normal-direction Gaussian of width ``band``; the grid
    holds the weighted mean. Cells whose total weight falls below
    ``weight_floor`` are NaN (no surface support). The zero level set is the
    reconstructed surface, positive on the normal (air) side.
    Returns ``(grid [X,Y,Z], origin [3])``.
    """
    if voxel <= 0:
        raise ValueError("voxel size must be positive")
    device, dtype = surface.device, surface.centers.dtype
    band = 3 * voxel if band is None else band
    low = surface.centers.amin(0) - margin
    high = surface.centers.amax(0) + margin
    counts = torch.ceil((high - low) / voxel).long() + 1
    axes = [
        low[i] + voxel * torch.arange(int(counts[i]), device=device, dtype=dtype)
        for i in range(3)
    ]
    grid_points = torch.cartesian_prod(*axes)
    signed = torch.full((grid_points.shape[0],), float("nan"), device=device, dtype=dtype)
    for start in range(0, grid_points.shape[0], chunk):
        points = grid_points[start:start + chunk]
        delta = points[:, None] - surface.centers[None]          # [P,N,3]
        uv = torch.einsum("ndk,pnd->pnk", surface.basis, delta)
        tangent = (uv.square() / surface.variances[None]).sum(-1)
        normal = torch.einsum("nd,pnd->pn", surface.normals, delta)
        weight = surface.confidence[None] * torch.exp(
            -.5 * (tangent + (normal / band).square())
        )
        total = weight.sum(-1)
        mean = (weight * normal).sum(-1) / total.clamp_min(1e-12)
        signed[start:start + chunk] = torch.where(
            total > weight_floor, mean, torch.full_like(mean, float("nan")),
        )
    return signed.reshape(*counts.tolist()), low


def marching_tetrahedra(
    grid: Tensor, origin: Tensor, voxel: float, iso: float,
) -> tuple[Tensor, Tensor]:
    """Extract the iso-surface as ``(vertices [V,3], faces [F,3])``.

    Splits every cell into six tetrahedra and emits interpolated triangles;
    duplicated vertices are merged. Face normals point away from the region
    with ``grid > iso``.
    """
    device = grid.device
    nx, ny, nz = grid.shape
    base = torch.stack(torch.meshgrid(
        torch.arange(nx - 1, device=device),
        torch.arange(ny - 1, device=device),
        torch.arange(nz - 1, device=device),
        indexing="ij",
    ), -1).reshape(-1, 3)                                        # [cells,3]
    corners = base[:, None] + _CUBE_OFFSETS.to(device)[None]     # [cells,8,3]
    values = grid[corners[..., 0], corners[..., 1], corners[..., 2]]
    # Only fully-supported cells whose values straddle the iso level can emit
    # triangles (NaN marks cells without surface support).
    active = (
        torch.isfinite(values).all(-1)
        & (values.amax(-1) > iso) & (values.amin(-1) <= iso)
    )
    corners, values = corners[active], values[active]

    tets = _TETRAHEDRA.to(device)
    tet_vals = values[:, tets]                                   # [cells,6,4]
    tet_corners = corners[:, tets]                               # [cells,6,4,3]
    inside = tet_vals > iso
    mask = (
        inside[..., 0].long()
        + 2 * inside[..., 1].long()
        + 4 * inside[..., 2].long()
        + 8 * inside[..., 3].long()
    )                                                            # [cells,6]
    tet_vals = tet_vals.reshape(-1, 4)
    tet_pos = tet_corners.reshape(-1, 4, 3).to(grid.dtype)
    mask = mask.reshape(-1)

    triangles = []
    for pattern, tris in _TET_TRIANGLES.items():
        selected = torch.where(mask == pattern)[0]
        if not selected.numel():
            continue
        vals = tet_vals[selected]
        pos = tet_pos[selected]
        for tri in tris:
            points = []
            for a, b in tri:
                va, vb = vals[:, a], vals[:, b]
                t = ((iso - va) / (vb - va)).clamp(0, 1)[:, None]
                points.append(pos[:, a] + t * (pos[:, b] - pos[:, a]))
            triangles.append(torch.stack(points, 1))             # [S,3,3]
    if not triangles:
        return (
            torch.zeros(0, 3, device=device, dtype=grid.dtype),
            torch.zeros(0, 3, device=device, dtype=torch.long),
        )
    soup = torch.cat(triangles)                                  # [F,3,3]
    # Merge duplicated vertices (grid-edge interpolations are exact matches).
    flat = soup.reshape(-1, 3)
    quantized = torch.round(flat * 1e5) / 1e5
    unique, index = torch.unique(quantized, dim=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    # Drop degenerate faces produced when the iso level grazes a vertex.
    valid = (
        (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    vertices = origin[None].to(unique.dtype) + unique * voxel
    return vertices, faces[valid]


def _orient_faces(
    vertices: Tensor, faces: Tensor, grid: Tensor, origin: Tensor, voxel: float,
) -> Tensor:
    """Flip faces so their normals point along the field gradient (air side)."""
    if not faces.numel():
        return faces
    filled = torch.nan_to_num(grid, nan=0.)
    centroid = vertices[faces].mean(1)
    index = torch.round((centroid - origin[None]) / voxel).long()
    for axis, size in enumerate(grid.shape):
        index[:, axis] = index[:, axis].clamp(1, size - 2)
    gradient = torch.stack([
        filled[index[:, 0] + (1 if a == 0 else 0), index[:, 1] + (1 if a == 1 else 0), index[:, 2] + (1 if a == 2 else 0)]
        - filled[index[:, 0] - (1 if a == 0 else 0), index[:, 1] - (1 if a == 1 else 0), index[:, 2] - (1 if a == 2 else 0)]
        for a in range(3)
    ], -1)
    normal = torch.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]], dim=-1,
    )
    flip = (normal * gradient).sum(-1) < 0
    oriented = faces.clone()
    oriented[flip] = faces[flip][:, [0, 2, 1]]
    return oriented


def reconstruct_mesh(
    surface: GaussianSurface, voxel: float = .05,
    margin: float = .3, band: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Zero level-set mesh of the fused signed distance field.

    Faces are oriented so their normals point toward the positive (air) side
    of the field.
    """
    grid, origin = splat_signed_distance_grid(surface, voxel, margin, band)
    vertices, faces = marching_tetrahedra(-grid, origin, voxel, 0.)
    return vertices, _orient_faces(vertices, faces, grid, origin, voxel)


def box_sdf(dimensions) -> callable:
    """|distance| to the inner wall surface of an axis-aligned box at origin."""
    size = torch.tensor(dimensions)

    def sdf(points: Tensor) -> Tensor:
        wall = torch.minimum(points, size.to(points.dtype)[None] - points)
        return wall.amin(-1).abs()
    return sdf


def l_room_sdf(height: float = 3.) -> callable:
    """|distance| to the union surface of the two L-room boxes."""
    boxes = (((0., 0., 0.), (6., 4., height)), ((3., 4., 0.), (6., 7., height)))

    def signed(points, low, high):
        low = torch.tensor(low, dtype=points.dtype)
        high = torch.tensor(high, dtype=points.dtype)
        inner = torch.minimum(points - low[None], high[None] - points).amin(-1)
        return inner  # >0 inside, <0 outside

    def sdf(points: Tensor) -> Tensor:
        union = torch.maximum(
            signed(points, *boxes[0]), signed(points, *boxes[1]),
        )
        return union.abs()
    return sdf


def cylinder_room_sdf(cylinders=None, height: float = 3.) -> callable:
    """|distance| to the union surface of the L-room walls and its pillars.

    Air = inside the L-room and outside every cylinder; the surface is the
    zero level of ``min(L_signed, min_i(|p - c_i|_xy - r_i))``.
    """
    if cylinders is None:
        from .scenes import CYLINDER_LAYOUT
        cylinders = CYLINDER_LAYOUT
    l_signed_abs = l_room_sdf(height)
    boxes = (((0., 0., 0.), (6., 4., height)), ((3., 4., 0.), (6., 7., height)))

    def signed(points, low, high):
        low = torch.tensor(low, dtype=points.dtype)
        high = torch.tensor(high, dtype=points.dtype)
        return torch.minimum(points - low[None], high[None] - points).amin(-1)

    def sdf(points: Tensor) -> Tensor:
        room = torch.maximum(
            signed(points, *boxes[0]), signed(points, *boxes[1]),
        )
        combined = room
        for cx, cy, radius in cylinders:
            axis = torch.tensor([cx, cy], dtype=points.dtype)
            lateral = (points[..., :2] - axis[None]).norm(dim=-1) - radius
            combined = torch.minimum(combined, lateral)
        return combined.abs()
    return sdf


def baffle_room_sdf(
    baffles=None, plane_x: float | None = None,
    thickness: float | None = None, height: float = 3.,
    dimensions=(6., 5., 3.),
) -> callable:
    """|distance| to the union surface of the shoebox walls and thin slats.

    Air = inside the box and outside every slat; the surface is the zero
    level of ``min(box_signed, min_i(slab_exterior_i))``.
    """
    if baffles is None:
        from .scenes import BAFFLE_LAYOUT, BAFFLE_PLANE_X, BAFFLE_THICKNESS
        baffles = BAFFLE_LAYOUT
        plane_x = BAFFLE_PLANE_X if plane_x is None else plane_x
        thickness = BAFFLE_THICKNESS if thickness is None else thickness
    size = torch.tensor(dimensions)

    def sdf(points: Tensor) -> Tensor:
        room = torch.minimum(points, size.to(points.dtype)[None] - points).amin(-1)
        combined = room
        for y0, y1 in baffles:
            centre = torch.tensor([
                plane_x, (y0 + y1) / 2, height / 2,
            ], dtype=points.dtype)
            half = torch.tensor([
                thickness / 2, (y1 - y0) / 2, height / 2,
            ], dtype=points.dtype)
            q = (points - centre[None]).abs() - half[None]
            outside = q.clamp_min(0).norm(dim=-1) + q.amax(-1).clamp_max(0)
            combined = torch.minimum(combined, outside)
        return combined.abs()
    return sdf


def thin_pillar_room_sdf(radius: float = 0.06, height: float = 3.) -> callable:
    """|distance| to the L-room walls and the thin-pillar forest."""
    from .scenes import THIN_PILLAR_POSITIONS
    cylinders = tuple((x, y, radius) for x, y in THIN_PILLAR_POSITIONS)
    return cylinder_room_sdf(cylinders=cylinders, height=height)


def sphere_sdf(radius: float = 2., center=(3., 3., 3.)) -> callable:
    def sdf(points: Tensor) -> Tensor:
        offset = points - torch.tensor(center, dtype=points.dtype)[None]
        return (offset.norm(dim=-1) - radius).abs()
    return sdf


def mesh_surface_error(vertices: Tensor, sdf) -> dict:
    """Distance statistics from mesh vertices to the analytic surface."""
    distance = sdf(vertices)
    return {
        "meanM": round(float(distance.mean()), 5),
        "rmsM": round(float(distance.square().mean().sqrt()), 5),
        "p95M": round(float(distance.quantile(.95)), 5),
        "maxM": round(float(distance.max()), 5),
    }


def mesh_stats(vertices: Tensor, faces: Tensor) -> dict:
    edges = torch.cat([
        (vertices[faces[:, a]] - vertices[faces[:, b]]).norm(dim=-1)
        for a, b in ((0, 1), (1, 2), (2, 0))
    ]) if faces.numel() else torch.zeros(1)
    cross = torch.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]], dim=-1,
    ) if faces.numel() else torch.zeros(1, 3)
    return {
        "vertices": int(vertices.shape[0]),
        "faces": int(faces.shape[0]),
        "meanEdgeM": round(float(edges.mean()), 5),
        "areaM2": round(float(cross.norm(dim=-1).sum() / 2), 3),
    }


def decimate_mesh(
    vertices: Tensor, faces: Tensor, cell: float,
) -> tuple[Tensor, Tensor]:
    """Vertex-clustering decimation: snap vertices to a ``cell`` grid,
    merge duplicates, and drop collapsed faces. Keeps the true mesh shape
    at a coarser resolution (used for the report viewers)."""
    if cell <= 0:
        raise ValueError("cell size must be positive")
    quantized = torch.round(vertices / cell)
    unique, index = torch.unique(quantized, dim=0, return_inverse=True)
    mapped = index[faces]
    valid = (
        (mapped[:, 0] != mapped[:, 1]) & (mapped[:, 1] != mapped[:, 2])
        & (mapped[:, 0] != mapped[:, 2])
    )
    # Cluster representative: mean of the original vertices in each cell.
    sums = torch.zeros(unique.shape[0], 3, dtype=vertices.dtype)
    counts = torch.zeros(unique.shape[0], dtype=vertices.dtype)
    sums.index_add_(0, index, vertices)
    counts.index_add_(0, index, torch.ones_like(counts[index]))
    return sums / counts.clamp_min(1)[:, None], mapped[valid]


def read_ply(path: str | Path) -> tuple[Tensor, Tensor]:
    """Read an ASCII PLY written by ``write_ply``."""
    lines = Path(path).read_text(encoding="ascii").splitlines()
    header_end = lines.index("end_header")
    counts = {}
    for line in lines[:header_end]:
        if line.startswith("element"):
            _, name, number = line.split()
            counts[name] = int(number)
    vertex_lines = lines[header_end + 1:header_end + 1 + counts["vertex"]]
    face_lines = lines[
        header_end + 1 + counts["vertex"]:
        header_end + 1 + counts["vertex"] + counts["face"]
    ]
    vertices = torch.tensor(
        [[float(v) for v in line.split()] for line in vertex_lines],
        dtype=torch.float32,
    )
    faces = torch.tensor(
        [[int(v) for v in line.split()[1:4]] for line in face_lines],
        dtype=torch.long,
    )
    return vertices, faces


def write_ply(path: str | Path, vertices: Tensor, faces: Tensor) -> Path:
    """ASCII PLY writer (matching tools/acoustix_rooms.py conventions)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "ply", "format ascii 1.0",
        f"element vertex {vertices.shape[0]}",
        "property float x", "property float y", "property float z",
        f"element face {faces.shape[0]}",
        "property list uchar int vertex_indices", "end_header",
    ]
    lines += [
        f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices.cpu().tolist()
    ]
    lines += [f"3 {a} {b} {c}" for a, b, c in faces.cpu().tolist()]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path
