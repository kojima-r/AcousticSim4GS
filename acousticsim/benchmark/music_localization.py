"""MUSIC source-localization evaluation on simulated array recordings.

Simulates multi-channel recordings in every procedural room (rectangular,
L-shaped, pillar-forest cylinder room, sphere) with stochastic diffuse
scattering enabled, for impulse and white-noise source signals, then
localizes the source with broadband (SEVD) MUSIC using the same receiver
transfer function as steering vectors and reports the localization error
over a ring of source azimuths per scene.
"""

from __future__ import annotations

import functools
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

from ..core.acoustics import receiver_rir
from ..core.data import SimulationConfig
from ..core.music import _wrap_degrees, music_spectrum
from ..core.receivers import make_receiver
from ..core.scenes import (
    baffle_room_gaussians, combined_shoebox_gaussians, cylinder_room_gaussians,
    shoebox_gaussians, sphere_gaussians,
    THIN_PILLAR_RADII, thin_pillar_room_gaussians,
)
from ..core.simulator import AcousticSimulator

BANDS = (125., 250., 500., 1000., 2000., 4000.)


# (id, label, description, builder, receiver position, ring radius).
# Receivers keep the full source ring inside the room; the cylinder-room
# receiver was placed to maximize the ring's clearance from the pillars
# (min. 0.21 m), so several ring azimuths are partially pillar-shadowed —
# the intended occlusion stress for localization. The sphere receiver sits
# off-centre: at the exact centre every wall reflection refocuses onto the
# array simultaneously (degenerate focal point), which is a pathological
# coherent-interference condition rather than a representative room.
SCENES = (
    (
        "rectangle", "1) 長方形室 6 × 5 × 3 m",
        "単一直方体室。直接音が常に卓越する基準条件。",
        shoebox_gaussians, (3.0, 2.5, 1.5), 1.5,
    ),
    (
        "combined-rectangles", "2) L字室",
        "2直方体を3 m幅の開口で接続したL字室。音源リングは下翼に収まる。",
        combined_shoebox_gaussians, (3.0, 2.0, 1.5), 1.5,
    ),
    (
        "cylinder-room", "2b) 円柱付きL字室",
        "L字室に円柱17本（半径0.20 m、千鳥配置）。一部の音源方位は柱越しになり、"
        "遮蔽・柱間拡散を含む定位条件。",
        cylinder_room_gaussians, (1.75, 2.30, 1.5), 1.5,
    ),
    (
        "baffle-room", "2c) 薄板スクリーン付き長方形室",
        "長方形室に厚さ0.06 mの薄板スラット4枚のスクリーン（中央ギャップ0.4 m）。"
        "音源リングは全てスクリーン手前側にあり、スクリーンは反射・遮蔽体として働く。",
        baffle_room_gaussians, (1.6, 2.5, 1.5), 1.2,
    ),
    *[
        (
            f"thin-pillar-r{round(radius * 100):02d}",
            f"2d-{index + 1}) 細柱の森 r={radius:.2f}",
            f"L字室に29本の細柱（半径{radius:.2f} m、千鳥配置）。音源リングは柱の間を"
            "縫う配置（柱中心から最小0.47 m）で、多数の細柱による遮蔽・拡散を含む定位条件。",
            functools.partial(thin_pillar_room_gaussians, radius=radius),
            (1.60, 3.45, 1.5), 1.2,
        )
        for index, radius in enumerate(THIN_PILLAR_RADII)
    ],
    (
        "sphere", "3) 球面室",
        "半径2 mの球面室。受音点は焦点縮退（中心では全壁面反射が同時刻に集中する）を"
        "避けてオフセンターに配置。曲面反射が卓越する残響条件。",
        sphere_gaussians, (3.4, 2.7, 3.2), 1.2,
    ),
)


def _array_specs(tamago_zip: str | Path):
    return [
        (
            "circular", "8ch円形アレイ（幾何）",
            "半径3.65 cmの円形アレイ。収録・ステアリングとも平面波近似の幾何遅延。",
            lambda: make_receiver("circular", channels=8, radius=.0365),
        ),
        (
            "tamago-nearest", "8ch tamago_rectf（最近傍）",
            "HARK実測伝達関数（方位5°量子化の最近傍参照）。収録・ステアリングとも同一TF。",
            lambda: make_receiver("tamago_rectf", tf_path=tamago_zip),
        ),
        (
            "tamago-sh", "8ch tamago_rectf（球面調和補間）",
            "同じ実測TFを球面調和関数（次数12・正則化付き最小二乗）で方向補間。"
            "ステアリングが方位に対して滑らかになる。",
            lambda: make_receiver(
                "tamago_rectf", tf_path=tamago_zip,
                interpolation="spherical-harmonics",
            ),
        ),
    ]


def _white_noise_recording(
    rir: torch.Tensor, seconds: float, sample_rate: int, generator: torch.Generator,
) -> torch.Tensor:
    samples = int(seconds * sample_rate)
    noise = torch.randn(samples, generator=generator)
    length = samples + rir.shape[1] - 1
    spectrum = torch.fft.rfft(noise, n=length)[None] * torch.fft.rfft(rir, n=length)
    return torch.fft.irfft(spectrum, n=length)[:, :samples]


def build_report(
    device: str = "cpu",
    seed: int = 7,
    spacing: float = .30,
    max_order: int = 3,
    diffuse_rays: int = 1024,
    rir_seconds: float = .25,
    source_count: int = 12,
    source_distance: float | None = None,
    source_offset_degrees: float = 7.5,
    noise_seconds: float = 1.0,
    nfft: int = 512,
    hop: int = 256,
    band_hz: tuple[float, float] = (500., 5500.),
    grid_degrees: float = 1.0,
    tamago_zip: str | Path = Path("tools") / "tamago_rectf.zip",
    example_index: int = 2,
    scene_ids: list[str] | None = None,
) -> dict:
    config = SimulationConfig(
        rir_seconds=rir_seconds, diffuse_enabled=True,
        diffuse_rays=diffuse_rays, diffuse_max_bounces=4,
    )
    fs = config.sample_rate
    bands = torch.tensor(BANDS, device=device)

    # STFT-bin steering grid and transfer functions shared by all scenes.
    bin_freqs = torch.arange(nfft // 2 + 1) * fs / nfft
    band = torch.where((bin_freqs >= band_hz[0]) & (bin_freqs <= band_hz[1]))[0]
    grid = torch.arange(0., 360., grid_degrees)
    grid_dirs = torch.stack((
        torch.cos(torch.deg2rad(grid)), torch.sin(torch.deg2rad(grid)),
        torch.zeros_like(grid),
    ), -1)
    array_specs = [
        (aid, label, description, factory())
        for aid, label, description, factory in _array_specs(tamago_zip)
    ]
    steerings = {
        aid: transfer.response(grid_dirs, bin_freqs).permute(1, 0, 2)  # [Θ,C,F]
        for aid, _, _, transfer in array_specs
    }

    selected = [
        entry for entry in SCENES
        if scene_ids is None or entry[0] in scene_ids
    ]
    if not selected:
        raise ValueError(f"no scenes selected from {scene_ids!r}")

    scenes = []
    for (
        scene_id, scene_label, scene_description, builder, receiver_xyz,
        scene_radius,
    ) in selected:
        ring_radius = scene_radius if source_distance is None else source_distance
        surface = builder(spacing=spacing, device=device, seed=seed)
        simulator = AcousticSimulator(surface, bands, config)
        receiver_pos = torch.tensor(receiver_xyz, device=device)

        # Ring of source positions around the receiver at ear height. The
        # offset keeps the true azimuths off both the tamago measurement grid
        # (5°) and the MUSIC search grid, so steering interpolation matters.
        true_azimuths = [
            (source_offset_degrees + 360. * i / source_count) % 360.
            for i in range(source_count)
        ]
        sources = [
            torch.tensor([
                receiver_xyz[0] + ring_radius * math.cos(math.radians(az)),
                receiver_xyz[1] + ring_radius * math.sin(math.radians(az)),
                receiver_xyz[2],
            ], device=device)
            for az in true_azimuths
        ]

        # Path sets depend only on the source position; simulate once and
        # share across all arrays.
        position_paths = [
            simulator.paths(source, receiver_pos, max_order=max_order)
            for source in sources
        ]
        path_stats = [
            {
                "azimuthDeg": az, "paths": len(paths),
                "diffusePaths": int(paths.diffuse_mask().sum()),
            }
            for az, paths in zip(true_azimuths, position_paths)
        ]

        arrays = []
        for aid, label, description, transfer in array_specs:
            steering = steerings[aid]
            results = {"impulse": [], "noise": []}
            example = None
            for position, (true_az, paths) in enumerate(
                zip(true_azimuths, position_paths)
            ):
                rir = receiver_rir(paths, bands, transfer, config).cpu()
                generator = torch.Generator().manual_seed(seed + position)
                recordings = {
                    "impulse": rir,
                    "noise": _white_noise_recording(rir, noise_seconds, fs, generator),
                }
                spectra = {}
                for signal, recording in recordings.items():
                    floor = float(recording.abs().max()) * 1e-4
                    sensor = torch.Generator().manual_seed(seed * 1000 + position)
                    noisy = recording + floor * torch.randn(
                        recording.shape, generator=sensor,
                    )
                    db = music_spectrum(noisy, steering, band, nfft, hop)
                    estimated = float(grid[int(db.argmax())])
                    error = _wrap_degrees(estimated - true_az)
                    results[signal].append({
                        "trueAzimuthDeg": true_az,
                        "estimatedAzimuthDeg": estimated,
                        "errorDeg": round(error, 3),
                    })
                    spectra[signal] = db
                if position == example_index:
                    example = {
                        "trueAzimuthDeg": true_az,
                        "gridDeg": [round(float(v), 2) for v in grid.tolist()],
                        "impulseDb": [round(float(v), 2) for v in spectra["impulse"].tolist()],
                        "noiseDb": [round(float(v), 2) for v in spectra["noise"].tolist()],
                    }
            summary = {}
            for signal, rows in results.items():
                errors = torch.tensor([abs(row["errorDeg"]) for row in rows])
                summary[signal] = {
                    "meanAbsDeg": round(float(errors.mean()), 3),
                    "rmseDeg": round(float(errors.square().mean().sqrt()), 3),
                    "maxAbsDeg": round(float(errors.max()), 3),
                }
                print(f"[{scene_id}] {label} / {signal}: "
                      f"平均絶対誤差 {summary[signal]['meanAbsDeg']:.2f}°, "
                      f"最大 {summary[signal]['maxAbsDeg']:.2f}°")
            arrays.append({
                "id": aid, "label": label, "description": description,
                "channels": transfer.channels,
                "results": results, "summary": summary, "example": example,
            })

        scenes.append({
            "id": scene_id,
            "label": scene_label,
            "description": scene_description,
            "receiver": list(receiver_xyz),
            "sourceDistanceM": ring_radius,
            "sourceCount": source_count,
            "gaussians": int(surface.centers.shape[0]),
            "clusters": int(torch.unique(surface.cluster).numel()),
            "pathStats": path_stats,
            "arrays": arrays,
        })

    return {
        "schemaVersion": 2,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "config": {
            "device": device, "seed": seed, "spacingM": spacing,
            "maxOrder": max_order, "rirSeconds": rir_seconds,
            "sampleRate": fs, "bandsHz": list(BANDS),
            "diffuse": {
                "enabled": True, "rays": diffuse_rays,
                "maxBounces": config.diffuse_max_bounces,
                "signRandomization": config.diffuse_sign_randomization,
            },
            "stft": {"nfft": nfft, "hop": hop},
            "musicBandHz": list(band_hz),
            "gridDegrees": grid_degrees,
            "sourceOffsetDegrees": source_offset_degrees,
            "sourceCount": source_count,
            "noiseSeconds": noise_seconds,
            "sensorNoise": "ピーク比 1e-4 のガウス雑音",
            "sources": 1, "torchVersion": torch.__version__,
        },
        "scenes": scenes,
    }

