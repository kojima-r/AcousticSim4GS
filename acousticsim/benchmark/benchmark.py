from __future__ import annotations

import argparse
import json
import math
import time

import torch

from ..core.acoustics import acoustic_metrics
from ..core.data import SimulationConfig
from ..core.geometry import GaussianIndex, soft_hit
from ..util.quality import geometry_quality
from ..core.scenes import shoebox_gaussians
from ..core.simulator import AcousticSimulator


def run_benchmark(device: str, rays: int, repeats: int, seed: int) -> dict:
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    cfg = SimulationConfig(rir_seconds=.25)
    surface = shoebox_gaussians(spacing=.30, device=device, seed=seed)
    index = GaussianIndex(surface, cfg.support_sigma)
    gen = torch.Generator(device=device).manual_seed(seed)
    origins = torch.tensor([3., 2.5, 1.5], device=device).expand(rays, -1).clone()
    directions = torch.randn(rays, 3, generator=gen, device=device)
    directions = torch.nn.functional.normalize(directions, dim=-1)

    # Warm-up and synchronized timing.
    mask = index.ray_candidates(origins[:min(rays, 256)], directions[:min(rays, 256)])
    soft_hit(surface, origins[:min(rays, 256)], directions[:min(rays, 256)], cfg, mask)
    if device == "cuda":
        torch.cuda.synchronize()
    timings = []
    valid = 0
    for _ in range(repeats):
        start = time.perf_counter()
        mask = index.ray_candidates(origins, directions)
        hit = soft_hit(surface, origins, directions, cfg, mask)
        if device == "cuda":
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
        valid = int(hit.valid.sum())

    bands = torch.tensor([125., 250., 500., 1000., 2000., 4000.], device=device)
    simulator = AcousticSimulator(surface, bands, cfg)
    source = torch.tensor([1.2, 1.5, 1.4], device=device)
    receiver = torch.tensor([4.7, 3.6, 1.2], device=device)
    # Warm up FFT/linalg kernels independently from steady-state RIR update.
    rir, paths = simulator.mono_rir(source, receiver)
    if device == "cuda":
        torch.cuda.synchronize()
    rir_timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        rir, paths = simulator.mono_rir(source, receiver)
        if device == "cuda":
            torch.cuda.synchronize()
        rir_timings.append(time.perf_counter() - start)
    rir_ms = 1e3 * sum(rir_timings) / len(rir_timings)

    # Image-source reference for six first-order shoebox reflections.
    dims = torch.tensor([6., 5., 3.], device=device)
    refs = [(source - receiver).norm()]
    for axis in range(3):
        for wall in (0., float(dims[axis])):
            image = source.clone()
            image[axis] = 2 * wall - source[axis]
            refs.append((image - receiver).norm())
    reference = torch.sort(torch.stack(refs)).values
    predicted = torch.sort(paths.lengths).values
    timing_error = (predicted / cfg.speed_of_sound - reference / cfg.speed_of_sound).abs()
    geometry_bytes = sum(x.numel() * x.element_size() for x in (
        surface.centers, surface.basis, surface.variances, surface.normals, surface.material,
        index.aabb_min, index.aabb_max,
    ))
    result = {
        **geometry_quality(device, seed),
        "device": device,
        "torch_version": torch.__version__,
        "gaussians": surface.centers.shape[0],
        "rays": rays,
        "valid_hits": valid,
        "soft_hit_ms_mean": 1000 * sum(timings) / len(timings),
        "rays_per_second": rays / (sum(timings) / len(timings)),
        "candidate_gaussians_per_ray": float(mask.sum(1).float().mean()),
        "geometry_memory_mb": geometry_bytes / 2**20,
        "rir_update_ms": rir_ms,
        "paths": len(paths),
        "first_order_toa_mae_ms": float(timing_error.mean() * 1e3),
        "first_order_toa_max_ms": float(timing_error.max() * 1e3),
        "rir_metrics": acoustic_metrics(rir, cfg.sample_rate),
        "reproducibility_checksum": float(rir.abs().sum()),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rays", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_benchmark(args.device, args.rays, args.repeats, args.seed)
    text = json.dumps(result, indent=2, allow_nan=True)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
