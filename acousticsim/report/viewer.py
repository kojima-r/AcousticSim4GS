from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from ..core.data import AcousticPaths, GaussianSurface, SimulationConfig
from ..core.scenes import shoebox_gaussians
from ..core.simulator import AcousticSimulator


def _list(tensor: torch.Tensor):
    return tensor.detach().cpu().tolist()


def viewer_path_indices(
    count: int,
    device: torch.device | str,
    fraction: float = .01,
    min_paths: int = 10,
    max_paths: int = 100,
) -> torch.Tensor:
    """Select deterministic, evenly distributed paths for visualization."""
    if count < 0:
        raise ValueError("path count must be non-negative")
    if not (0 < fraction <= 1) or min_paths <= 0 or max_paths < min_paths:
        raise ValueError("invalid viewer path selection limits")
    if count <= min_paths:
        return torch.arange(count, device=device, dtype=torch.long)
    display_count = min(max_paths, max(min_paths, math.ceil(count * fraction)))
    display_count = min(count, display_count)
    return torch.linspace(
        0, count - 1, display_count, device=device
    ).round().long()


def viewer_payload(
    surface: GaussianSurface,
    paths: AcousticPaths,
    source: torch.Tensor,
    receiver: torch.Tensor,
    band_frequencies: torch.Tensor,
    max_gaussians: int = 5000,
    path_fraction: float = .01,
    min_paths: int = 10,
    max_paths: int = 100,
) -> dict:
    count = surface.centers.shape[0]
    if count > max_gaussians:
        indices = torch.linspace(0, count - 1, max_gaussians, device=surface.device).long()
    else:
        indices = torch.arange(count, device=surface.device)
    diffuse_mask = paths.diffuse_mask()
    diffuse_total = int(diffuse_mask.sum())
    if 0 < diffuse_total < len(paths):
        # Diffuse paths usually dominate the count; keep the deterministic
        # specular structure visible by filling the display budget with
        # specular paths first, then subsampling the diffuse set evenly.
        budget = viewer_path_indices(
            len(paths), surface.device, path_fraction, min_paths, max_paths,
        ).numel()

        def _evenly(source: torch.Tensor, take: int) -> torch.Tensor:
            if take >= source.numel():
                return source
            picks = torch.linspace(0, source.numel() - 1, take, device=source.device)
            return source[picks.round().long()]

        specular = torch.where(~diffuse_mask)[0]
        diffuse = torch.where(diffuse_mask)[0]
        reserve = max(1, budget // 4)
        specular = _evenly(specular, max(1, budget - reserve))
        diffuse = _evenly(diffuse, budget - specular.numel())
        path_indices = torch.cat((specular, diffuse)).sort().values
    else:
        path_indices = viewer_path_indices(
            len(paths), surface.device, path_fraction, min_paths, max_paths,
        )
    selected_path_indices = [int(index) for index in _list(path_indices)]
    vertices = paths.vertices
    if vertices is None:
        vertices = torch.stack((
            receiver.expand(len(paths), -1),
            source.expand(len(paths), -1),
            source.expand(len(paths), -1),
        ), 1)
    return {
        "schemaVersion": 1,
        "bandsHz": _list(band_frequencies),
        "bounds": {
            "min": _list(surface.centers.amin(0)),
            "max": _list(surface.centers.amax(0)),
        },
        "source": _list(source),
        "receiver": _list(receiver),
        "gaussians": {
            "centers": _list(surface.centers[indices]),
            "basis": _list(surface.basis[indices]),
            "normals": _list(surface.normals[indices]),
            "scales": _list(torch.sqrt(surface.variances[indices])),
            "confidence": _list(surface.confidence[indices]),
            "cluster": _list(surface.cluster[indices]),
            "colors": _list(getattr(surface, "display_color", torch.full_like(surface.centers, .65))[indices]),
            "totalCount": count,
        },
        "pathSelection": {
            "simulatedCount": len(paths),
            "displayedCount": len(selected_path_indices),
            "simulatedDiffuseCount": diffuse_total,
            "displayedDiffuseCount": sum(
                bool(diffuse_mask[index]) for index in selected_path_indices
            ),
            "fraction": path_fraction,
            "minPaths": min_paths,
            "maxPaths": max_paths,
        },
        "paths": [
            {
                "id": index,
                "order": int(paths.reflection_orders[index]),
                "diffuse": bool(paths.diffuse_mask()[index]),
                "lengthM": float(paths.lengths[index]),
                "arrivalMs": float(paths.arrival_times[index] * 1000),
                "direction": _list(paths.directions[index]),
                "bandGains": _list(paths.band_gains[index]),
                "clusters": [
                    int(value) for value in _list(paths.cluster_history[index])
                    if value >= 0
                ],
                "vertices": _list(
                    vertices[index, :int(paths.reflection_orders[index]) + 2]
                ),
            }
            for index in selected_path_indices
        ],
    }


def write_viewer_data(payload: dict, output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    output.write_text("window.ACOUSTIC_SIM_DATA=" + text + ";\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an HTML viewer scene")
    parser.add_argument("--output", default="viewer/scene-data.js")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--spacing", type=float, default=.30)
    parser.add_argument("--max-gaussians", type=int, default=5000)
    parser.add_argument("--diffuse", action="store_true",
                        help="確率的散乱レイによる拡散反射経路を含める")
    parser.add_argument("--diffuse-rays", type=int, default=2048)
    parser.add_argument("--diffuse-max-bounces", type=int, default=4)
    args = parser.parse_args()
    surface = shoebox_gaussians(spacing=args.spacing, device=args.device)
    bands = torch.tensor([125., 250., 500., 1000., 2000., 4000.], device=args.device)
    source = torch.tensor([1.2, 1.5, 1.4], device=args.device)
    receiver = torch.tensor([4.7, 3.6, 1.2], device=args.device)
    config = SimulationConfig(
        diffuse_enabled=args.diffuse, diffuse_rays=args.diffuse_rays,
        diffuse_max_bounces=args.diffuse_max_bounces,
    )
    paths = AcousticSimulator(surface, bands, config).paths(source, receiver)
    path = write_viewer_data(
        viewer_payload(surface, paths, source, receiver, bands, args.max_gaussians),
        args.output,
    )
    print(f"Wrote {path} ({surface.centers.shape[0]} Gaussians, {len(paths)} paths)")


if __name__ == "__main__":
    main()
