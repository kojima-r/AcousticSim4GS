"""Acceptance-oriented geometry quality measurements."""

from __future__ import annotations

import torch

from ..core.data import SimulationConfig
from ..core.geometry import GaussianIndex, soft_hit
from ..core.scenes import shoebox_gaussians


def geometry_quality(device: str, seed: int) -> dict[str, float]:
    cfg = SimulationConfig()
    sparse = shoebox_gaussians(
        spacing=.30, device=device, seed=seed, gap_probability=.35
    )
    floor = sparse.cluster == 4
    gx = torch.linspace(.05, 5.95, 96, device=device)
    gy = torch.linspace(.05, 4.95, 80, device=device)
    xx, yy = torch.meshgrid(gx, gy, indexing="ij")
    query = torch.stack((xx.flatten(), yy.flatten(), torch.zeros_like(xx.flatten())), -1)
    delta = query[:, None] - sparse.centers[floor][None]
    uv = torch.einsum("ndk,qnd->qnk", sparse.basis[floor], delta)
    mahal = (uv.square() / sparse.variances[floor][None]).sum(-1)
    kernels = torch.exp(-.5 * mahal) * sparse.confidence[floor][None]
    hard_detect = kernels.max(-1).values >= .5
    soft_detect = kernels.sum(-1) >= .5
    hard_leak = 1 - hard_detect.float().mean()
    soft_leak = 1 - soft_detect.float().mean()

    full = shoebox_gaussians(spacing=.30, device=device, seed=seed)
    index = GaussianIndex(full, cfg.support_sigma)
    moving = torch.stack((
        torch.linspace(.2, 5.8, 256, device=device),
        torch.full((256,), 2.5, device=device),
        torch.full((256,), 1.5, device=device),
    ), -1)
    down = torch.tensor([0., 0., -1.], device=device).expand_as(moving)
    move_hits = soft_hit(
        full, moving, down, cfg, index.ray_candidates(moving, down)
    ).valid
    continuity = (move_hits[1:] & move_hits[:-1]).float().mean()
    return {
        "hard_hit_false_leak_rate": float(hard_leak),
        "soft_hit_false_leak_rate": float(soft_leak),
        "false_leak_reduction_percent": float(
            (hard_leak - soft_leak) / hard_leak.clamp_min(1e-8) * 100
        ),
        "moving_receiver_hit_continuity": float(continuity),
    }
