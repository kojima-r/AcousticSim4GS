"""Run an acoustic simulation from SPZ and export the HTML viewer payload."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..core.data import SimulationConfig
from ..core.simulator import AcousticSimulator
from ..core.spz import load_spz
from .viewer import viewer_payload, write_viewer_data


def _point(values, fallback: torch.Tensor, device: str) -> torch.Tensor:
    if values is None:
        return fallback
    return torch.tensor(values, device=device, dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load SPZ, simulate acoustic paths, and export the HTML viewer"
    )
    parser.add_argument("spz", help="input .spz file (versions 1-4)")
    parser.add_argument("--output", default="viewer/scene-data.js")
    parser.add_argument("--result-json", help="optional acoustic path result JSON")
    parser.add_argument("--rir-output", help="optional mono RIR .pt output")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--source", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--receiver", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--world-scale", type=float, default=1.0)
    parser.add_argument("--min-opacity", type=float, default=0.02)
    parser.add_argument("--max-points", type=int)
    parser.add_argument("--viewer-max-gaussians", type=int, default=100_000)
    parser.add_argument("--max-order", type=int, choices=range(4), default=3)
    parser.add_argument("--max-paths", type=int, default=50)
    parser.add_argument("--cluster-bins", type=int, default=2)
    parser.add_argument("--sample-rate", type=int, default=48_000)
    parser.add_argument("--rir-seconds", type=float, default=.5)
    parser.add_argument("--diffuse", action="store_true",
                        help="確率的散乱レイによる拡散反射経路を含める")
    parser.add_argument("--diffuse-rays", type=int, default=2048)
    parser.add_argument("--diffuse-max-bounces", type=int, default=4)
    args = parser.parse_args()

    cloud = load_spz(args.spz, device=args.device)
    surface = cloud.to_surface(
        bands=6, min_opacity=args.min_opacity, max_points=args.max_points,
        world_scale=args.world_scale, cluster_bins=args.cluster_bins,
    )
    bounds_min, bounds_max = surface.centers.amin(0), surface.centers.amax(0)
    extent = bounds_max - bounds_min
    source = _point(args.source, bounds_min + .30 * extent, args.device)
    receiver = _point(args.receiver, bounds_min + .70 * extent, args.device)
    bands = torch.tensor(
        [125., 250., 500., 1000., 2000., 4000.],
        device=args.device,
    )
    config = SimulationConfig(
        sample_rate=args.sample_rate, rir_seconds=args.rir_seconds,
        diffuse_enabled=args.diffuse, diffuse_rays=args.diffuse_rays,
        diffuse_max_bounces=args.diffuse_max_bounces,
    )
    simulator = AcousticSimulator(surface, bands, config)
    paths = simulator.paths(
        source, receiver, max_order=args.max_order, max_paths=args.max_paths,
    )
    payload = viewer_payload(
        surface, paths, source, receiver, bands, args.viewer_max_gaussians
    )
    payload["sourceFormat"] = {
        "type": "SPZ",
        "version": cloud.version,
        "shDegree": cloud.sh_degree,
        "antialiased": cloud.antialiased,
        "inputGaussians": cloud.num_points,
        "simulatedGaussians": surface.centers.shape[0],
        "clusterBins": args.cluster_bins,
        "skippedExtensions": cloud.skipped_extensions,
    }
    output = write_viewer_data(payload, args.output)

    if args.rir_output:
        rir, _ = simulator.mono_rir(
            source, receiver, max_order=args.max_order,
            max_paths=args.max_paths,
        )
        torch.save(rir.detach().cpu(), args.rir_output)
    if args.result_json:
        result = {
            "spz": payload["sourceFormat"],
            "source": source.detach().cpu().tolist(),
            "receiver": receiver.detach().cpu().tolist(),
            "bandsHz": bands.detach().cpu().tolist(),
            "paths": payload["paths"],
        }
        Path(args.result_json).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        f"SPZ v{cloud.version}: {cloud.num_points} input / "
        f"{surface.centers.shape[0]} simulated Gaussians, "
        f"{len(paths)} paths -> {output}"
    )


if __name__ == "__main__":
    main()
