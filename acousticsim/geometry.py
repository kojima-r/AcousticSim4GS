from __future__ import annotations

import math

import torch

from .data import GaussianSurface, SimulationConfig, SoftHit

Tensor = torch.Tensor


class GaussianIndex:
    """GPU-friendly AABB broad phase with separate static/dynamic storage.

    The implementation is tensorized and chunkable; it deliberately exposes the
    same interface on CPU and CUDA. A future CUDA BVH can replace this class.
    """

    def __init__(self, surface: GaussianSurface, support_sigma: float = 3.0):
        self.surface = surface
        radii = support_sigma * torch.sqrt(surface.variances)
        extent = (
            surface.basis[:, :, 0].abs() * radii[:, 0, None]
            + surface.basis[:, :, 1].abs() * radii[:, 1, None]
            + surface.normals.abs() * 1e-4
        )
        self.aabb_min = surface.centers - extent
        self.aabb_max = surface.centers + extent
        self.static_ids = torch.where(~surface.dynamic)[0]
        self.dynamic_ids = torch.where(surface.dynamic)[0]

    def ray_candidates(self, origins: Tensor, directions: Tensor, max_distance: float = float("inf")) -> Tensor:
        """Return [R,N] ray/AABB intersection mask."""
        inv = torch.where(directions.abs() > 1e-12, directions.reciprocal(), torch.full_like(directions, 1e12))
        t1 = (self.aabb_min[None] - origins[:, None]) * inv[:, None]
        t2 = (self.aabb_max[None] - origins[:, None]) * inv[:, None]
        near = torch.minimum(t1, t2).amax(-1)
        far = torch.maximum(t1, t2).amin(-1)
        return (far >= near.clamp_min(0)) & (near <= max_distance)

    def update_dynamic(self, rotation: Tensor, translation: Tensor) -> "GaussianIndex":
        return GaussianIndex(self.surface.transformed(rotation, translation), self.support_sigma)

    @property
    def support_sigma(self) -> float:
        delta = self.aabb_max - self.surface.centers
        sigma = torch.sqrt(self.surface.variances).amax().clamp_min(1e-8)
        return float(delta.amax() / sigma)


def soft_hit(
    surface: GaussianSurface,
    origins: Tensor,
    directions: Tensor,
    config: SimulationConfig | None = None,
    candidate_mask: Tensor | None = None,
    min_t: Tensor | None = None,
    clip_regions: list[tuple[Tensor, Tensor, Tensor, Tensor]] | None = None,
) -> SoftHit:
    """Integrate local Gaussian plane intersections for a batch of rays.

    ``min_t`` optionally raises the per-ray acceptance distance above the
    default 1e-4. ``clip_regions`` lists per-ray self-intersection regions
    ``(anchor [R,3], normal [R,3], radius [R], height [R])``: candidates
    within ``radius`` of the anchor AND at most ``height`` above the anchor's
    tangent plane are the anchor surface's own splat support (a convex body
    curving away, or a gently curved neighbourhood) and are skipped. Sharp
    concave features (e.g. a perpendicular wall at a corner) rise above the
    tangent plane and keep blocking.
    """
    cfg = config or SimulationConfig()
    directions = torch.nn.functional.normalize(directions, dim=-1)
    r, n = origins.shape[0], surface.centers.shape[0]
    denom = torch.einsum("nd,rd->rn", surface.normals, directions)
    numer = torch.einsum("nd,rnd->rn", surface.normals, surface.centers[None] - origins[:, None])
    t = numer / torch.where(denom.abs() > cfg.eps, denom, torch.ones_like(denom))
    x = origins[:, None] + t[..., None] * directions[:, None]
    uv = torch.einsum("ndk,rnd->rnk", surface.basis, x - surface.centers[None])
    mahal = (uv.square() / surface.variances[None]).sum(-1)
    accept_t = torch.full((r,), 1e-4, device=t.device, dtype=t.dtype)
    if min_t is not None:
        accept_t = torch.maximum(accept_t, min_t.to(device=t.device, dtype=t.dtype))
    valid = (t > accept_t[:, None]) & (denom.abs() >= 1e-6) & (mahal < cfg.support_sigma**2)
    if candidate_mask is not None:
        valid &= candidate_mask
    if clip_regions:
        for anchor, clip_normal, radius, height in clip_regions:
            offset = x - anchor[:, None]
            near = offset.norm(dim=-1) < radius[:, None]
            low = (offset * clip_normal[:, None]).sum(-1) < height[:, None]
            valid &= ~(near & low)

    masked_t = torch.where(valid, t, torch.full_like(t, torch.inf))
    seed_t, seed = masked_t.min(-1)
    any_hit = torch.isfinite(seed_t)
    safe_seed = seed.clamp_max(max(n - 1, 0))
    seed_normal = surface.normals[safe_seed]
    seed_cluster = surface.cluster[safe_seed]
    aligned_sign = torch.sign(torch.einsum("nd,rd->rn", surface.normals, seed_normal)).clamp(min=-1, max=1)
    aligned_sign = torch.where(aligned_sign == 0, torch.ones_like(aligned_sign), aligned_sign)
    normals = surface.normals[None] * aligned_sign[..., None]
    cos_angle = torch.einsum("rnd,rd->rn", normals, seed_normal).clamp(-1, 1)
    angle = torch.acos(cos_angle)
    local_size = torch.sqrt(surface.variances[safe_seed].mean(-1))
    sigma_t = torch.maximum(torch.full_like(local_size, cfg.depth_sigma_min), cfg.depth_sigma_scale * local_size)
    depth_gate = torch.exp(-0.5 * ((t - seed_t[:, None]) / sigma_t[:, None]).square())
    normal_sigma = math.radians(cfg.normal_sigma_degrees)
    normal_gate = torch.exp(-0.5 * (angle / normal_sigma).square())
    cluster_gate = torch.where(
        surface.cluster[None] == seed_cluster[:, None],
        torch.ones_like(t), torch.full_like(t, cfg.cluster_cross_weight),
    )
    raw = surface.confidence[None] * torch.exp(-0.5 * mahal) * depth_gate * normal_gate * cluster_gate
    raw = torch.where(valid & any_hit[:, None], raw, torch.zeros_like(raw))
    weights = raw / raw.sum(-1, keepdim=True).clamp_min(cfg.eps)
    distance = (weights * torch.where(valid, t, torch.zeros_like(t))).sum(-1)
    position = origins + distance[:, None] * directions
    normal_sum = (weights[..., None] * normals).sum(1)
    normal = torch.nn.functional.normalize(normal_sum, dim=-1)
    normal = torch.where((normal * directions).sum(-1, keepdim=True) > 0, -normal, normal)
    material = torch.einsum("rn,nbk->rbk", weights, surface.material)
    vt = (weights * (torch.where(valid, t, distance[:, None]) - distance[:, None]).square()).sum(-1)
    cover = 1 - torch.exp(-raw.sum(-1))
    depth_conf = torch.exp(-vt / (2 * sigma_t.square().clamp_min(cfg.eps)))
    normal_conf = normal_sum.norm(dim=-1)
    confidence = cover * depth_conf * normal_conf
    vn = (weights * (1 - torch.einsum("rnd,rd->rn", normals, normal).square())).sum(-1)
    geom_roughness = torch.sqrt((vn + 0.1 * vt / local_size.square().clamp_min(cfg.eps)).clamp_min(0))
    roughness = 0.8 * torch.einsum("rn,n->r", weights, surface.roughness) + 0.2 * geom_roughness
    final_valid = any_hit & (confidence >= cfg.min_hit_confidence)
    return SoftHit(
        final_valid, distance, position, normal, material, confidence,
        roughness, seed_cluster, weights, local_size,
    )


def segment_occluded(
    index: GaussianIndex, starts: Tensor, ends: Tensor, config: SimulationConfig,
    ignore_cluster: Tensor | None = None,
    self_clip: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """[R] mask of segments blocked by a soft hit strictly between endpoints.

    ``self_clip = (start_normals [R,3], local_sigma [R])`` marks candidates
    within ``self_occlusion_clip_sigma * local_sigma`` of the start AND at
    most half a ``local_sigma`` above its tangent plane as the starting
    surface's own splat support (self-intersections), not occluders.
    """
    delta = ends - starts
    length = delta.norm(dim=-1)
    direction = delta / length[:, None].clamp_min(config.eps)
    mask = index.ray_candidates(starts, direction, float(length.max()))
    regions = None
    if self_clip is not None:
        normals, local_sigma = self_clip
        regions = [(
            starts, normals,
            config.self_occlusion_clip_sigma * local_sigma, .5 * local_sigma,
        )]
    hit = soft_hit(index.surface, starts, direction, config, mask, clip_regions=regions)
    blocked = hit.valid & (hit.distance < length - 1e-3)
    if ignore_cluster is not None:
        blocked &= hit.cluster != ignore_cluster
    return blocked
