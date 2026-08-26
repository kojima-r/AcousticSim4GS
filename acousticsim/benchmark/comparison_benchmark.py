"""Benchmark rectangular, combined-rectangular, spherical, and SPZ scenes."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..core.acoustics import acoustic_metrics
from ..core.data import GaussianSurface, SimulationConfig
from ..core.geometry import GaussianIndex, soft_hit
from ..core.scenes import (
    baffle_room_gaussians, combined_shoebox_gaussians, cylinder_room_gaussians,
    shoebox_gaussians,
    sphere_gaussians,
    THIN_PILLAR_RADII, thin_pillar_room_gaussians,
)
from ..core.simulator import AcousticSimulator
from ..core.spz import SpzCloud, load_spz
from ..report.viewer import viewer_payload, write_viewer_data


BANDS = (125., 250., 500., 1000., 2000., 4000.)


def _synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _finite_metrics(values: dict[str, float]) -> dict[str, float | None]:
    return {
        key: value if math.isfinite(value) else None
        for key, value in values.items()
    }


def _geometry_memory_mb(surface: GaussianSurface, index: GaussianIndex) -> float:
    tensors = (
        surface.centers, surface.basis, surface.variances, surface.normals,
        surface.confidence, surface.material, surface.cluster,
        index.aabb_min, index.aabb_max,
    )
    return sum(t.numel() * t.element_size() for t in tensors) / 2**20


def _ray_benchmark(
    surface: GaussianSurface,
    origin: torch.Tensor,
    config: SimulationConfig,
    rays: int,
    ray_batch: int,
    repeats: int,
    seed: int,
) -> dict:
    device = surface.device.type
    generator = torch.Generator(device=device).manual_seed(seed)
    directions = torch.randn(rays, 3, generator=generator, device=device)
    directions = torch.nn.functional.normalize(directions, dim=-1)
    origins = origin.expand(rays, -1).clone()
    index = GaussianIndex(surface, config.support_sigma)

    warm_count = min(ray_batch, rays)
    warm_mask = index.ray_candidates(origins[:warm_count], directions[:warm_count])
    soft_hit(surface, origins[:warm_count], directions[:warm_count], config, warm_mask)
    _synchronize(device)

    timings = []
    valid_hits = 0
    candidates = 0
    for repeat in range(repeats):
        current_valid = 0
        current_candidates = 0
        start = time.perf_counter()
        for first in range(0, rays, ray_batch):
            last = min(rays, first + ray_batch)
            mask = index.ray_candidates(origins[first:last], directions[first:last])
            hit = soft_hit(
                surface, origins[first:last], directions[first:last], config, mask
            )
            current_valid += int(hit.valid.sum())
            current_candidates += int(mask.sum())
        _synchronize(device)
        timings.append(time.perf_counter() - start)
        if repeat == repeats - 1:
            valid_hits = current_valid
            candidates = current_candidates
    mean_seconds = sum(timings) / len(timings)
    return {
        "validHits": valid_hits,
        "hitRate": valid_hits / rays,
        "softHitMsMean": 1000 * mean_seconds,
        "raysPerSecond": rays / mean_seconds,
        "candidateGaussiansPerRay": candidates / rays,
        "geometryMemoryMB": _geometry_memory_mb(surface, index),
    }


def benchmark_scene(
    scene_id: str,
    label: str,
    description: str,
    surface: GaussianSurface,
    source: torch.Tensor,
    receiver: torch.Tensor,
    load_ms: float,
    device: str,
    rays: int,
    ray_batch: int,
    repeats: int,
    seed: int,
    viewer_max_gaussians: int,
    max_order: int,
    target_paths: int,
    source_format: dict | None = None,
    diffuse_enabled: bool = False,
    diffuse_rays: int = 2048,
    diffuse_max_bounces: int = 4,
    thin_pillar_radii: tuple = THIN_PILLAR_RADII,
) -> tuple[dict, dict]:
    config = SimulationConfig(
        rir_seconds=.5, diffuse_enabled=diffuse_enabled,
        diffuse_rays=diffuse_rays, diffuse_max_bounces=diffuse_max_bounces,
    )
    ray_result = _ray_benchmark(
        surface, source, config, rays, ray_batch, repeats, seed,
    )
    bands = torch.tensor(BANDS, device=device)
    simulator = AcousticSimulator(surface, bands, config)
    rir, paths = simulator.mono_rir(
        source, receiver, max_order=max_order, max_paths=target_paths,
    )
    _synchronize(device)
    rir_timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        rir, paths = simulator.mono_rir(
            source, receiver, max_order=max_order, max_paths=target_paths,
        )
        _synchronize(device)
        rir_timings.append(time.perf_counter() - start)

    benchmark = {
        "sceneId": scene_id,
        "label": label,
        "description": description,
        "device": device,
        "torchVersion": torch.__version__,
        "sceneLoadMs": load_ms,
        "gaussians": int(surface.centers.shape[0]),
        "clusters": int(torch.unique(surface.cluster).numel()),
        "rays": rays,
        "rayBatch": ray_batch,
        "repeats": repeats,
        **ray_result,
        "rirUpdateMs": 1000 * sum(rir_timings) / len(rir_timings),
        "paths": len(paths),
        "diffusePaths": int(paths.diffuse_mask().sum()),
        "diffuseEnabled": diffuse_enabled,
        "diffuseRays": diffuse_rays if diffuse_enabled else 0,
        "diffuseMaxBounces": diffuse_max_bounces if diffuse_enabled else 0,
        "maxReflectionOrder": max_order,
        "targetPaths": target_paths,
        "boundaryMode": config.boundary_mode,
        "rirMetrics": _finite_metrics(acoustic_metrics(rir, config.sample_rate)),
        "reproducibilityChecksum": float(rir.abs().sum()),
    }
    payload = viewer_payload(
        surface, paths, source, receiver, bands, viewer_max_gaussians,
    )
    payload.update({
        "id": scene_id,
        "label": label,
        "description": description,
        "benchmark": benchmark,
    })
    if source_format is not None:
        payload["sourceFormat"] = source_format
    return benchmark, payload


def run_comparison_benchmark(
    spz_path: str | Path,
    device: str = "cpu",
    rays: int = 1024,
    ray_batch: int = 64,
    repeats: int = 3,
    seed: int = 7,
    spz_max_points: int = 30_000,
    viewer_max_gaussians: int = 30_000,
    max_order: int = 3,
    target_paths: int = 50,
    spz_cluster_bins: int = 2,
    diffuse_enabled: bool = False,
    diffuse_rays: int = 2048,
    diffuse_max_bounces: int = 4,
    thin_pillar_radii: tuple = THIN_PILLAR_RADII,
) -> dict:
    if rays <= 0 or ray_batch <= 0 or repeats <= 0:
        raise ValueError("rays, ray_batch, and repeats must be positive")
    if target_paths <= 0:
        raise ValueError("target_paths must be positive")
    if spz_cluster_bins <= 0:
        raise ValueError("spz_cluster_bins must be positive")
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    scenarios = []
    start = time.perf_counter()
    rectangular = shoebox_gaussians(spacing=.30, device=device, seed=seed)
    scenarios.append((
        "rectangle", "1) 長方形", "6 × 5 × 3 m の単一直方体室",
        rectangular,
        torch.tensor([1.2, 1.5, 1.4], device=device),
        torch.tensor([4.7, 3.6, 1.2], device=device),
        1000 * (time.perf_counter() - start), None,
    ))

    start = time.perf_counter()
    combined = combined_shoebox_gaussians(spacing=.30, device=device, seed=seed)
    scenarios.append((
        "combined-rectangles", "2) 長方形の組み合わせ",
        "2つの直方体を3 m幅の開口で接続したL字室",
        combined,
        torch.tensor([1.2, 1.5, 1.4], device=device),
        torch.tensor([4.8, 5.8, 1.2], device=device),
        1000 * (time.perf_counter() - start), None,
    ))


    start = time.perf_counter()
    cylinder = cylinder_room_gaussians(spacing=.30, device=device, seed=seed)
    scenarios.append((
        "cylinder-room", "2b) 円柱付きL字室",
        "L字室に床から天井までの円柱17本（半径0.20 m・千鳥配置、各6セクタ）を立てた室",
        cylinder,
        torch.tensor([1.2, 1.5, 1.4], device=device),
        torch.tensor([5.4, 5.2, 1.2], device=device),
        1000 * (time.perf_counter() - start), None,
    ))

    start = time.perf_counter()
    baffle = baffle_room_gaussians(spacing=.30, device=device, seed=seed)
    scenarios.append((
        "baffle-room", "2c) 薄板スクリーン付き長方形室",
        "長方形室に厚さ0.06 mの薄板スラット4枚のスクリーン（中央ギャップ0.4 m）を立てた室",
        baffle,
        torch.tensor([1.2, 1.6, 1.3], device=device),
        torch.tensor([4.8, 3.4, 1.6], device=device),
        1000 * (time.perf_counter() - start), None,
    ))

    for index, radius in enumerate(thin_pillar_radii):
        start = time.perf_counter()
        thin = thin_pillar_room_gaussians(
            spacing=.30, device=device, seed=seed, radius=radius,
        )
        scenarios.append((
            f"thin-pillar-r{round(radius * 100):02d}",
            f"2d-{index + 1}) 細柱の森 r={radius:.2f}",
            f"L字室に29本の細柱（半径{radius:.2f} m・千鳥配置、各6セクタ）を立てた室",
            thin,
            torch.tensor([1.2, 1.5, 1.4], device=device),
            torch.tensor([5.4, 5.2, 1.2], device=device),
            1000 * (time.perf_counter() - start), None,
        ))

    start = time.perf_counter()
    sphere = sphere_gaussians(spacing=.30, device=device, seed=seed)
    scenarios.append((
        "sphere", "3) 球面", "半径2 mの球面Gaussian室",
        sphere,
        torch.tensor([2.2, 3., 3.], device=device),
        torch.tensor([3.8, 3.3, 3.1], device=device),
        1000 * (time.perf_counter() - start), None,
    ))

    start = time.perf_counter()
    cloud: SpzCloud = load_spz(spz_path, device=device)
    spz_surface = cloud.to_surface(
        bands=6, min_opacity=.02, max_points=spz_max_points,
        cluster_bins=spz_cluster_bins,
    )
    bounds_min, bounds_max = spz_surface.centers.amin(0), spz_surface.centers.amax(0)
    extent = bounds_max - bounds_min
    spz_format = {
        "type": "SPZ", "version": cloud.version,
        "shDegree": cloud.sh_degree, "antialiased": cloud.antialiased,
        "inputGaussians": cloud.num_points,
        "simulatedGaussians": int(spz_surface.centers.shape[0]),
        "clusterBins": spz_cluster_bins,
        "skippedExtensions": cloud.skipped_extensions,
    }
    scenarios.append((
        "sample-spz", "4) sample.spz", "実測3DGS SPZシーン",
        spz_surface, bounds_min + .30 * extent, bounds_min + .70 * extent,
        1000 * (time.perf_counter() - start), spz_format,
    ))

    results, payloads = [], []
    for (
        scene_id, label, description, surface, source, receiver, load_ms,
        source_format,
    ) in scenarios:
        benchmark, payload = benchmark_scene(
            scene_id, label, description, surface, source, receiver, load_ms,
            device, rays, ray_batch, repeats, seed,
            viewer_max_gaussians, max_order, target_paths, source_format,
            diffuse_enabled, diffuse_rays, diffuse_max_bounces,
        )
        results.append(benchmark)
        payloads.append(payload)
        print(
            f"{benchmark['label']}: {benchmark['gaussians']} Gaussians, "
            f"{benchmark['raysPerSecond']:.1f} rays/s, "
            f"{benchmark['paths']} paths, "
            f"RIR {benchmark['rirUpdateMs']:.3f} ms"
        )
    return {
        "schemaVersion": 2,
        "benchmarkSuite": {
            "device": device, "rays": rays, "rayBatch": ray_batch,
            "repeats": repeats, "seed": seed,
            "maxReflectionOrder": max_order,
            "targetPaths": target_paths,
            "spzClusterBins": spz_cluster_bins,
            "diffuseEnabled": diffuse_enabled,
            "diffuseRays": diffuse_rays if diffuse_enabled else 0,
            "diffuseMaxBounces": diffuse_max_bounces if diffuse_enabled else 0,
        },
        "benchmarks": results,
        "scenes": payloads,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spz", default="data/sample.spz")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rays", type=int, default=1024)
    parser.add_argument("--ray-batch", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--spz-max-points", type=int, default=30_000)
    parser.add_argument("--viewer-max-gaussians", type=int, default=30_000)
    parser.add_argument("--max-order", type=int, choices=range(4), default=3)
    parser.add_argument("--target-paths", type=int, default=50)
    parser.add_argument("--spz-cluster-bins", type=int, default=2)
    parser.add_argument("--diffuse", action="store_true",
                        help="確率的散乱レイによる拡散反射経路を含める")
    parser.add_argument("--diffuse-rays", type=int, default=2048)
    parser.add_argument("--diffuse-max-bounces", type=int, default=4)
    parser.add_argument("--output", default="results/benchmark-results.json")
    parser.add_argument("--viewer-output", default="viewer/scene-data.js")
    args = parser.parse_args()
    bundle = run_comparison_benchmark(
        args.spz, args.device, args.rays, args.ray_batch, args.repeats,
        args.seed, args.spz_max_points, args.viewer_max_gaussians,
        args.max_order, args.target_paths, args.spz_cluster_bins,
        args.diffuse, args.diffuse_rays, args.diffuse_max_bounces,
    )
    Path(args.output).write_text(
        json.dumps(bundle["benchmarks"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_viewer_data(bundle, args.viewer_output)
    print(f"Results -> {args.output}; viewer -> {args.viewer_output}")


if __name__ == "__main__":
    main()
