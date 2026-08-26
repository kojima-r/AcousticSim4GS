"""Measure ray transmission through procedural Gaussian scenes by density."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from ..core.data import SimulationConfig
from ..core.geometry import GaussianIndex, soft_hit
import functools

from ..core.rooms import thin_pillar_room_id
from ..core.scenes import (
    combined_shoebox_gaussians,
    baffle_room_gaussians,
    cylinder_room_gaussians,
    shoebox_gaussians,
    sphere_gaussians,
    THIN_PILLAR_RADII, thin_pillar_room_gaussians,
)


from ..report.density_report import write_report

SCENES = (
    (
        "rectangle", "1) 長方形", shoebox_gaussians,
        (3., 2.5, 1.5),
    ),
    (
        "combined-rectangles", "2) 長方形の組み合わせ",
        combined_shoebox_gaussians, (1.5, 2., 1.5),
    ),
    (
        "cylinder-room", "2b) 円柱付きL字室",
        cylinder_room_gaussians, (1.5, 2.8, 1.5),
    ),
    (
        "baffle-room", "2c) 薄板スクリーン付き長方形室",
        baffle_room_gaussians, (1.5, 2.5, 1.5),
    ),
    (
        "sphere", "3) 球面", sphere_gaussians, (3., 3., 3.),
    ),
) + tuple(
    (
        thin_pillar_room_id(radius),
        f"2d-{index + 1}) 細柱の森 r={radius:.2f}",
        functools.partial(thin_pillar_room_gaussians, radius=radius),
        (1.75, 2.3, 1.5),
    )
    for index, radius in enumerate(THIN_PILLAR_RADII)
)


def _target_directions(builder, source, rays, device, reference_spacing):
    reference = builder(
        spacing=reference_spacing, device=device,
        gaussian_sigma=reference_spacing * .58,
    )
    indices = torch.linspace(
        0, len(reference.centers) - 1, rays, device=device,
    ).round().long()
    targets = reference.centers[indices]
    directions = torch.nn.functional.normalize(targets - source, dim=-1)
    return directions


def _measure_surface(surface, source, directions, ray_batch, config):
    index = GaussianIndex(surface, config.support_sigma)
    valid = 0
    started = time.perf_counter()
    for first in range(0, len(directions), ray_batch):
        current = directions[first:first + ray_batch]
        origins = source.expand(len(current), -1)
        candidates = index.ray_candidates(origins, current)
        hit = soft_hit(surface, origins, current, config, candidates)
        valid += int(hit.valid.sum())
    if surface.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = 1000 * (time.perf_counter() - started)
    transmitted = len(directions) - valid
    return {
        "gaussians": len(surface.centers),
        "hits": valid,
        "transmitted": transmitted,
        "transmissionPercent": 100 * transmitted / len(directions),
        "elapsedMs": elapsed_ms,
    }


def run_density_benchmark(
    spacings=(.30, .45, .60, .90, 1.20),
    rays=1024,
    ray_batch=64,
    footprint_spacing=.30,
    reference_spacing=.10,
    device="cpu",
    seed=7,
    scenes=SCENES,
):
    if rays <= 0 or ray_batch <= 0:
        raise ValueError("rays and ray_batch must be positive")
    if footprint_spacing <= 0 or reference_spacing <= 0:
        raise ValueError("spacing values must be positive")
    if not spacings or any(spacing <= 0 for spacing in spacings):
        raise ValueError("spacings must contain positive values")
    torch.manual_seed(seed)
    config = SimulationConfig()
    sigma = footprint_spacing * .58
    scene_results = []
    for scene_id, label, builder, source_values in scenes:
        source = torch.tensor(source_values, device=device)
        directions = _target_directions(
            builder, source, rays, device, reference_spacing,
        )
        samples = []
        for spacing in sorted(spacings):
            surface = builder(
                spacing=spacing, device=device, seed=seed,
                gaussian_sigma=sigma,
            )
            result = _measure_surface(
                surface, source, directions, ray_batch, config,
            )
            result["spacingM"] = spacing
            samples.append(result)
            print(
                f"{label} spacing={spacing:.2f} m: "
                f"{result['gaussians']} points, "
                f"transmission={result['transmissionPercent']:.2f}%"
            )
        scene_results.append({
            "id": scene_id, "label": label, "samples": samples,
        })
    return {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "definition": "Soft Hit未検出レイ数 / 形状表面へ向けたレイ総数",
        "config": {
            "device": device, "rays": rays, "rayBatch": ray_batch,
            "seed": seed, "footprintSigmaM": sigma,
            "referenceSpacingM": reference_spacing,
        },
        "scenes": scene_results,
    }





def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spacings", nargs="+", type=float, default=[.30, .45, .60, .90, 1.20])
    parser.add_argument("--rays", type=int, default=1024)
    parser.add_argument("--ray-batch", type=int, default=64)
    parser.add_argument("--footprint-spacing", type=float, default=.30)
    parser.add_argument("--reference-spacing", type=float, default=.10)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-json", default="results/density-benchmark-results.json")
    parser.add_argument("--output-html", default="viewer/density-report.html")
    args = parser.parse_args()
    bundle = run_density_benchmark(
        args.spacings, args.rays, args.ray_batch, args.footprint_spacing,
        args.reference_spacing, args.device, args.seed,
    )
    json_path, html_path = write_report(bundle, args.output_json, args.output_html)
    print(f"Results -> {json_path}; report -> {html_path}")


if __name__ == "__main__":
    main()
