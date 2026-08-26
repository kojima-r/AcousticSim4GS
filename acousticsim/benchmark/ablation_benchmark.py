"""Ablation study over Gaussian footprint, cluster count, and Soft Hit gates."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from ..core.acoustics import acoustic_metrics
from ..core.data import GaussianSurface, SimulationConfig
from .density_benchmark import _target_directions
from ..core.geometry import GaussianIndex, soft_hit
from ..core.scenes import (
    baffle_room_gaussians, combined_shoebox_gaussians, cylinder_room_gaussians,
    shoebox_gaussians,
    sphere_gaussians,
    THIN_PILLAR_RADII, thin_pillar_room_gaussians,
)
from ..core.simulator import AcousticSimulator
from ..core.spz import load_spz

from ..report.ablation_report import write_report

BANDS = (125., 250., 500., 1000., 2000., 4000.)

# (id, label, builder, transmission origin, path source, path receiver)
SCENES = (
    (
        "rectangle", "1) 長方形", shoebox_gaussians,
        (3., 2.5, 1.5), (1.2, 1.5, 1.4), (4.7, 3.6, 1.2),
    ),
    (
        "combined-rectangles", "2) 長方形の組み合わせ", combined_shoebox_gaussians,
        (1.5, 2., 1.5), (1.2, 1.5, 1.4), (4.8, 5.8, 1.2),
    ),
    (
        "cylinder-room", "2b) 円柱付きL字室", cylinder_room_gaussians,
        (1.5, 2.8, 1.5), (1.2, 1.5, 1.4), (5.4, 5.2, 1.2),
    ),
    (
        "baffle-room", "2c) 薄板スクリーン付き長方形室", baffle_room_gaussians,
        (1.5, 2.5, 1.5), (1.2, 1.6, 1.3), (4.8, 3.4, 1.6),
    ),
    (
        "sphere", "3) 球面", sphere_gaussians,
        (3., 3., 3.), (2.2, 3., 3.), (3.8, 3.3, 3.1),
    ),
)

SIGMAS = (.06, .10, .174, .26, .35, .52)
SIGMA_SPACING = .60
SPHERE_CLUSTERS = ((4, 2), (6, 2), (8, 3), (12, 4), (16, 6))
SPZ_CLUSTER_BINS = (1, 2, 3, 4, 6)
SUPPORT_SIGMAS = (1.5, 2., 3., 4., 5.)
NORMAL_SIGMAS = (10., 25., 45., 90.)
MAX_ORDERS = (0, 1, 2, 3)
DIFFUSE_RAYS = (0, 512, 1024, 2048, 4096)


def _ray_stats(
    surface: GaussianSurface,
    origin: torch.Tensor,
    directions: torch.Tensor,
    ray_batch: int,
    config: SimulationConfig,
) -> dict:
    index = GaussianIndex(surface, config.support_sigma)
    hits = candidates = 0
    confidence_sum = 0.
    started = time.perf_counter()
    for first in range(0, len(directions), ray_batch):
        current = directions[first:first + ray_batch]
        origins = origin.expand(len(current), -1)
        mask = index.ray_candidates(origins, current)
        hit = soft_hit(surface, origins, current, config, mask)
        hits += int(hit.valid.sum())
        candidates += int(mask.sum())
        confidence_sum += float(hit.confidence[hit.valid].sum())
    if surface.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = 1000 * (time.perf_counter() - started)
    rays = len(directions)
    return {
        "gaussians": len(surface.centers),
        "hitRatePercent": 100 * hits / rays,
        "transmissionPercent": 100 * (rays - hits) / rays,
        "candidatesPerRay": candidates / rays,
        "meanHitConfidence": confidence_sum / hits if hits else None,
        "softHitMs": elapsed_ms,
    }


def _path_stats(
    surface: GaussianSurface,
    source: torch.Tensor,
    receiver: torch.Tensor,
    max_order: int,
    max_paths: int | None = None,
    config: SimulationConfig | None = None,
) -> dict:
    config = config or SimulationConfig(rir_seconds=.5)
    bands = torch.tensor(BANDS, device=surface.device)
    simulator = AcousticSimulator(surface, bands, config)
    started = time.perf_counter()
    try:
        rir, paths = simulator.mono_rir(source, receiver, max_order, max_paths)
    except RuntimeError:
        return {
            "paths": 0, "diffusePaths": 0,
            "pathSearchMs": 1000 * (time.perf_counter() - started),
            "orderCounts": [0] * (max_order + 1),
            "C50_dB": None, "C80_dB": None, "energy": 0., "peakTimeMs": None,
        }
    if surface.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = 1000 * (time.perf_counter() - started)
    orders = paths.reflection_orders
    metrics = acoustic_metrics(rir, config.sample_rate)
    return {
        "paths": len(paths),
        "diffusePaths": int(paths.diffuse_mask().sum()),
        "pathSearchMs": elapsed_ms,
        "orderCounts": [int((orders == k).sum()) for k in range(max_order + 1)],
        "C50_dB": metrics["C50_dB"] if math.isfinite(metrics["C50_dB"]) else None,
        "C80_dB": metrics["C80_dB"] if math.isfinite(metrics["C80_dB"]) else None,
        "energy": metrics["energy"],
        "peakTimeMs": 1000 * metrics["peak_time_s"],
    }


def _scene_tensors(entry, device):
    _, _, builder, origin, source, receiver = entry
    return (
        builder,
        torch.tensor(origin, device=device),
        torch.tensor(source, device=device),
        torch.tensor(receiver, device=device),
    )


def _sigma_axis(device, seed, rays, ray_batch, spacing):
    del spacing  # The sigma sweep uses a sparser grid so coverage effects show.
    spacing = SIGMA_SPACING
    config = SimulationConfig()
    series = []
    for entry in SCENES:
        scene_id, label = entry[0], entry[1]
        builder, origin, source, receiver = _scene_tensors(entry, device)
        directions = _target_directions(builder, origin, rays, device, .10)
        samples = []
        for sigma in SIGMAS:
            surface = builder(
                spacing=spacing, device=device, seed=seed, gaussian_sigma=sigma,
            )
            sample = {"sigmaM": sigma}
            sample.update(_ray_stats(surface, origin, directions, ray_batch, config))
            sample.update(_path_stats(surface, source, receiver, max_order=2))
            samples.append(sample)
            print(f"[sigma] {label} σ={sigma:.3f}: 透過 {sample['transmissionPercent']:.1f}%, "
                  f"{sample['paths']} paths")
        series.append({"id": scene_id, "label": label, "samples": samples})
    return {
        "id": "gaussian-sigma",
        "title": "Gaussian σ（広がり）",
        "description": (
            f"点間隔を{spacing:.2f} m（基準より疎な配置）に固定し、Gaussianの広がりσのみを変化させた。"
            "σが小さいと表面被覆に隙間が生じて透過率が上がり、反射点の支持判定も失敗して有効パスが減る。"
            "σが大きいと被覆は向上するが、1レイあたりの候補Gaussian数が増え計算量が増加する。"
            "パス探索は最大2次反射・打ち切りなしで実施した。"
        ),
        "xKey": "sigmaM", "xLabel": "Gaussian σ (m)", "xLog": False,
        "charts": [
            {"metric": "transmissionPercent", "label": "透過率 (%)", "zero": True},
            {"metric": "paths", "label": "有効パス数（≤2次）", "zero": True},
            {"metric": "candidatesPerRay", "label": "候補Gaussian数/レイ", "zero": True},
        ],
        "columns": [
            {"key": "sigmaM", "label": "σ (m)", "fmt": "f3"},
            {"key": "gaussians", "label": "Gaussian数", "fmt": "int"},
            {"key": "transmissionPercent", "label": "透過率", "fmt": "pct"},
            {"key": "candidatesPerRay", "label": "候補/レイ", "fmt": "f1"},
            {"key": "softHitMs", "label": "Soft Hit (ms)", "fmt": "f1"},
            {"key": "paths", "label": "パス数", "fmt": "int"},
            {"key": "pathSearchMs", "label": "探索+RIR (ms)", "fmt": "f1"},
            {"key": "C50_dB", "label": "C50 (dB)", "fmt": "f1"},
        ],
        "series": series,
    }


def _cluster_axis(device, seed, spacing):
    samples = []
    for azimuth, elevation in SPHERE_CLUSTERS:
        surface = sphere_gaussians(
            spacing=spacing, device=device, seed=seed,
            azimuth_clusters=azimuth, elevation_clusters=elevation,
        )
        clusters = int(torch.unique(surface.cluster).numel())
        sphere_entry = next(entry for entry in SCENES if entry[0] == "sphere")
        source = torch.tensor(sphere_entry[4], device=device)
        receiver = torch.tensor(sphere_entry[5], device=device)
        sample = {
            "clusters": clusters,
            "azimuthClusters": azimuth,
            "elevationClusters": elevation,
            "gaussians": len(surface.centers),
        }
        sample.update(_path_stats(surface, source, receiver, max_order=2))
        samples.append(sample)
        print(f"[cluster] 球面 {azimuth}×{elevation}={clusters}: "
              f"{sample['paths']} paths, {sample['pathSearchMs']:.0f} ms")
    return {
        "id": "sphere-clusters",
        "title": "クラスタ数（球面の平面近似分割）",
        "description": (
            "球面を方位角×仰角ビンでクラスタ分割し、image-source用の平面近似の細かさを変化させた。"
            "クラスタ数が増えるほど曲面の近似が細かくなり有効な鏡面経路が増えるが、"
            "経路列挙の組み合わせが増えるため探索時間も増加する。"
            "最大2次反射・打ち切りなし。"
        ),
        "xKey": "clusters", "xLabel": "クラスタ数", "xLog": True,
        "charts": [
            {"metric": "paths", "label": "有効パス数（≤2次）", "zero": True},
            {"metric": "pathSearchMs", "label": "探索+RIR時間 (ms)", "zero": True},
            {"metric": "C50_dB", "label": "C50 (dB)", "zero": False},
        ],
        "columns": [
            {"key": "clusters", "label": "クラスタ数", "fmt": "int"},
            {"key": "azimuthClusters", "label": "方位分割", "fmt": "int"},
            {"key": "elevationClusters", "label": "仰角分割", "fmt": "int"},
            {"key": "gaussians", "label": "Gaussian数", "fmt": "int"},
            {"key": "paths", "label": "パス数", "fmt": "int"},
            {"key": "pathSearchMs", "label": "探索+RIR (ms)", "fmt": "f1"},
            {"key": "C50_dB", "label": "C50 (dB)", "fmt": "f1"},
            {"key": "C80_dB", "label": "C80 (dB)", "fmt": "f1"},
            {"key": "peakTimeMs", "label": "ピーク時刻 (ms)", "fmt": "f1"},
        ],
        "series": [{"id": "sphere", "label": "3) 球面", "samples": samples}],
    }


def _spz_cluster_axis(spz_path, device, spz_max_points):
    samples = []
    for bins in SPZ_CLUSTER_BINS:
        started = time.perf_counter()
        cloud = load_spz(spz_path, device=device)
        surface = cloud.to_surface(
            bands=len(BANDS), min_opacity=.02, max_points=spz_max_points,
            cluster_bins=bins,
        )
        load_ms = 1000 * (time.perf_counter() - started)
        bounds_min, bounds_max = surface.centers.amin(0), surface.centers.amax(0)
        extent = bounds_max - bounds_min
        source = bounds_min + .30 * extent
        receiver = bounds_min + .70 * extent
        clusters = int(torch.unique(surface.cluster).numel())
        sample = {
            "clusterBins": bins,
            "clusters": clusters,
            "gaussians": len(surface.centers),
            "sceneLoadMs": load_ms,
        }
        sample.update(_path_stats(surface, source, receiver, max_order=2))
        samples.append(sample)
        print(f"[spz] bins={bins} ({clusters} clusters): {sample['paths']} paths, "
              f"{sample['pathSearchMs']:.0f} ms")
    return {
        "id": "spz-cluster-bins",
        "title": "クラスタ数（sample.spz のクラスタ分割ビン）",
        "description": (
            "実測3DGSシーン sample.spz のクラスタ分割ビン数（法線6方向×法線軸位置ビン）を変化させた。"
            "ノイズを含む実測シーンではクラスタ平面の適合が粗く、ビン数を増やしても"
            "有効な鏡面経路はほとんど増えない一方、経路列挙のコストは増加する。"
            "最大2次反射・打ち切りなし。"
        ),
        "xKey": "clusters", "xLabel": "クラスタ数", "xLog": False,
        "charts": [
            {"metric": "paths", "label": "有効パス数（≤2次）", "zero": True},
            {"metric": "pathSearchMs", "label": "探索+RIR時間 (ms)", "zero": True},
        ],
        "columns": [
            {"key": "clusterBins", "label": "ビン数", "fmt": "int"},
            {"key": "clusters", "label": "クラスタ数", "fmt": "int"},
            {"key": "gaussians", "label": "Gaussian数", "fmt": "int"},
            {"key": "sceneLoadMs", "label": "読込 (ms)", "fmt": "f0"},
            {"key": "paths", "label": "パス数", "fmt": "int"},
            {"key": "pathSearchMs", "label": "探索+RIR (ms)", "fmt": "f1"},
            {"key": "C50_dB", "label": "C50 (dB)", "fmt": "f1"},
            {"key": "peakTimeMs", "label": "ピーク時刻 (ms)", "fmt": "f1"},
        ],
        "series": [{"id": "sample-spz", "label": "4) sample.spz", "samples": samples}],
    }


def _support_axis(device, seed, rays, ray_batch, spacing):
    series = []
    for entry in SCENES:
        scene_id, label = entry[0], entry[1]
        builder, origin, source, receiver = _scene_tensors(entry, device)
        directions = _target_directions(builder, origin, rays, device, .10)
        surface = builder(spacing=spacing, device=device, seed=seed)
        samples = []
        for support in SUPPORT_SIGMAS:
            config = SimulationConfig(rir_seconds=.5, support_sigma=support)
            sample = {"supportSigma": support}
            sample.update(_ray_stats(surface, origin, directions, ray_batch, config))
            sample.update(_path_stats(surface, source, receiver, 2, config=config))
            samples.append(sample)
            print(f"[support] {label} s={support:.1f}: 透過 "
                  f"{sample['transmissionPercent']:.1f}%, {sample['paths']} paths")
        series.append({"id": scene_id, "label": label, "samples": samples})
    return {
        "id": "support-sigma",
        "title": "支持範囲 support σ",
        "description": (
            "Soft Hitで各Gaussianの寄与を打ち切るMahalanobis距離（σ単位）を変化させた。"
            "小さいとGaussian間の隙間で透過が増え、経路の支持判定（scan-faithful境界）も厳しくなる。"
            "大きいと候補数が増えて計算コストが上がる。パス探索は最大2次・打ち切りなし。"
        ),
        "xKey": "supportSigma", "xLabel": "support σ", "xLog": False,
        "charts": [
            {"metric": "transmissionPercent", "label": "透過率 (%)", "zero": True},
            {"metric": "paths", "label": "有効パス数（≤2次）", "zero": True},
            {"metric": "candidatesPerRay", "label": "候補Gaussian数/レイ", "zero": True},
        ],
        "columns": [
            {"key": "supportSigma", "label": "support σ", "fmt": "f1"},
            {"key": "transmissionPercent", "label": "透過率", "fmt": "pct"},
            {"key": "candidatesPerRay", "label": "候補/レイ", "fmt": "f1"},
            {"key": "softHitMs", "label": "Soft Hit (ms)", "fmt": "f1"},
            {"key": "paths", "label": "パス数", "fmt": "int"},
            {"key": "pathSearchMs", "label": "探索+RIR (ms)", "fmt": "f1"},
            {"key": "C50_dB", "label": "C50 (dB)", "fmt": "f1"},
        ],
        "series": series,
    }


def _normal_axis(device, seed, rays, ray_batch, spacing):
    series = []
    for entry in SCENES:
        scene_id, label = entry[0], entry[1]
        builder, origin, _, _ = _scene_tensors(entry, device)
        directions = _target_directions(builder, origin, rays, device, .10)
        surface = builder(spacing=spacing, device=device, seed=seed)
        samples = []
        for degrees in NORMAL_SIGMAS:
            config = SimulationConfig(normal_sigma_degrees=degrees)
            sample = {"normalSigmaDeg": degrees}
            sample.update(_ray_stats(surface, origin, directions, ray_batch, config))
            samples.append(sample)
            print(f"[normal] {label} σn={degrees:.0f}°: hit "
                  f"{sample['hitRatePercent']:.1f}%, "
                  f"conf {sample['meanHitConfidence'] or 0:.3f}")
        series.append({"id": scene_id, "label": label, "samples": samples})
    return {
        "id": "normal-sigma",
        "title": "法線ゲート σ",
        "description": (
            "Soft Hit統合時に、シードGaussianと法線方向が異なる候補を抑制する角度ゲート幅を変化させた。"
            "広くすると法線の異なる面（コーナー部など）のGaussianまで統合され、"
            "仮想面の法線・信頼度が変化する。平面主体のシーンでは影響が小さく、"
            "曲面（球面）で信頼度への影響が現れる。"
        ),
        "xKey": "normalSigmaDeg", "xLabel": "法線ゲート σ (deg)", "xLog": False,
        "charts": [
            {"metric": "hitRatePercent", "label": "Hit率 (%)", "zero": True},
            {"metric": "meanHitConfidence", "label": "平均Hit信頼度", "zero": True},
        ],
        "columns": [
            {"key": "normalSigmaDeg", "label": "σn (deg)", "fmt": "f0"},
            {"key": "hitRatePercent", "label": "Hit率", "fmt": "pct"},
            {"key": "meanHitConfidence", "label": "平均信頼度", "fmt": "f3"},
            {"key": "candidatesPerRay", "label": "候補/レイ", "fmt": "f1"},
            {"key": "softHitMs", "label": "Soft Hit (ms)", "fmt": "f1"},
        ],
        "series": series,
    }


def _order_axis(device, seed, spacing):
    series = []
    for entry in SCENES:
        scene_id, label = entry[0], entry[1]
        builder, _, source, receiver = _scene_tensors(entry, device)
        surface = builder(spacing=spacing, device=device, seed=seed)
        samples = []
        for order in MAX_ORDERS:
            sample = {"maxOrder": order}
            sample.update(_path_stats(surface, source, receiver, max_order=order))
            sample["energyDb"] = (
                10 * math.log10(sample["energy"]) if sample["energy"] > 0 else None
            )
            samples.append(sample)
            print(f"[order] {label} 次数≤{order}: {sample['paths']} paths, "
                  f"{sample['pathSearchMs']:.0f} ms")
        series.append({"id": scene_id, "label": label, "samples": samples})
    return {
        "id": "max-order",
        "title": "最大反射次数",
        "description": (
            "image-source探索の最大鏡面反射次数を0（直接音のみ）から3まで変化させた（打ち切りなし）。"
            "次数を上げるほど経路数とRIRエネルギーが増えるが、クラスタ数の多いシーンでは"
            "列挙組み合わせが指数的に増え探索時間が急増する。"
        ),
        "xKey": "maxOrder", "xLabel": "最大反射次数", "xLog": False,
        "charts": [
            {"metric": "paths", "label": "有効パス数", "zero": True},
            {"metric": "pathSearchMs", "label": "探索+RIR時間 (ms)", "zero": True},
            {"metric": "energyDb", "label": "RIRエネルギー (dB)", "zero": False},
        ],
        "columns": [
            {"key": "maxOrder", "label": "最大次数", "fmt": "int"},
            {"key": "paths", "label": "パス数", "fmt": "int"},
            {"key": "pathSearchMs", "label": "探索+RIR (ms)", "fmt": "f1"},
            {"key": "energyDb", "label": "エネルギー (dB)", "fmt": "f1"},
            {"key": "C50_dB", "label": "C50 (dB)", "fmt": "f1"},
            {"key": "C80_dB", "label": "C80 (dB)", "fmt": "f1"},
        ],
        "series": series,
    }


def _diffuse_axis(device, seed, spacing):
    series = []
    for entry in SCENES:
        scene_id, label = entry[0], entry[1]
        builder, _, source, receiver = _scene_tensors(entry, device)
        surface = builder(spacing=spacing, device=device, seed=seed)
        samples = []
        for rays in DIFFUSE_RAYS:
            config = SimulationConfig(
                rir_seconds=.5, diffuse_enabled=rays > 0,
                diffuse_rays=max(rays, 1), diffuse_max_bounces=4,
            )
            sample = {"diffuseRays": rays}
            sample.update(_path_stats(
                surface, source, receiver, max_order=2, config=config,
            ))
            sample["energyDb"] = (
                10 * math.log10(sample["energy"]) if sample["energy"] > 0 else None
            )
            samples.append(sample)
            print(f"[diffuse] {label} rays={rays}: {sample['paths']} paths "
                  f"(拡散 {sample['diffusePaths']}), {sample['pathSearchMs']:.0f} ms")
        series.append({"id": scene_id, "label": label, "samples": samples})
    return {
        "id": "diffuse-rays",
        "title": "拡散反射レイ数",
        "description": (
            "確率的散乱レイによる拡散反射のレイ数を0（無効）から4096まで変化させた"
            "（鏡面は最大2次のimage-source、拡散は最大4バウンス、Lambert接続、"
            "拡散経路の符号ランダム化あり）。レイ数を増やすほど拡散経路数が増えて"
            "後期エネルギーの分散が減るが、Soft Hitのバッチ追跡と受音点遮蔽判定の"
            "計算時間が増加する。C50/C80は拡散テイルの追加により鏡面のみの値から低下する。"
        ),
        "xKey": "diffuseRays", "xLabel": "拡散レイ数", "xLog": False,
        "charts": [
            {"metric": "diffusePaths", "label": "拡散経路数", "zero": True},
            {"metric": "pathSearchMs", "label": "探索+RIR時間 (ms)", "zero": True},
            {"metric": "energyDb", "label": "RIRエネルギー (dB)", "zero": False},
        ],
        "columns": [
            {"key": "diffuseRays", "label": "拡散レイ数", "fmt": "int"},
            {"key": "paths", "label": "総パス数", "fmt": "int"},
            {"key": "diffusePaths", "label": "拡散パス数", "fmt": "int"},
            {"key": "pathSearchMs", "label": "探索+RIR (ms)", "fmt": "f1"},
            {"key": "energyDb", "label": "エネルギー (dB)", "fmt": "f1"},
            {"key": "C50_dB", "label": "C50 (dB)", "fmt": "f1"},
            {"key": "C80_dB", "label": "C80 (dB)", "fmt": "f1"},
        ],
        "series": series,
    }


def _pillar_radius_axis(device, seed):
    """Thin-pillar forest radius sweep (10 variants) as an ablation axis."""
    source = torch.tensor((1.2, 1.5, 1.4), device=device)
    receiver = torch.tensor((5.4, 5.2, 1.2), device=device)
    samples = []
    for radius in THIN_PILLAR_RADII:
        surface = thin_pillar_room_gaussians(
            spacing=.30, device=device, seed=seed, radius=radius,
        )
        sample = {"radiusM": radius, "gaussians": int(surface.centers.shape[0])}
        sample.update(_path_stats(surface, source, receiver, max_order=3))
        sample["energyDb"] = (
            10 * math.log10(sample["energy"]) if sample["energy"] > 0 else None
        )
        samples.append(sample)
        print(f"[radius] 細柱の森 r={radius:.2f}: {sample['paths']} paths, "
              f"{sample['pathSearchMs']:.0f} ms")
    return {
        "id": "pillar-radius",
        "title": "細柱の森の柱半径（L字室・10バリアント）",
        "description": (
            "L字室の29本千鳥配置の柱半径のみを r=0.15 から 0.06 m まで 0.01 m 刻みで"
            "変化させた（スプラットの間隔とσは半径に自動追従: Δx≤r/2, σ≤r/3.5。"
            "音源(1.2, 1.5, 1.4)・受音点(5.4, 5.2, 1.2)、最大3次反射）。"
            "半径が細くなるほど柱のスプラット数が増える一方で柱の断面は小さくなり、"
            "有効経路数・エネルギー・探索時間の変化を示す。"
        ),
        "xKey": "radiusM", "xLabel": "柱半径 r (m)", "xLog": False,
        "collapsed": True,
        "charts": [
            {"metric": "paths", "label": "有効パス数", "zero": True},
            {"metric": "pathSearchMs", "label": "探索+RIR時間 (ms)", "zero": True},
            {"metric": "energyDb", "label": "RIRエネルギー (dB)", "zero": False},
        ],
        "columns": [
            {"key": "radiusM", "label": "半径 (m)", "fmt": "f2"},
            {"key": "gaussians", "label": "Gaussian数", "fmt": "int"},
            {"key": "paths", "label": "パス数", "fmt": "int"},
            {"key": "pathSearchMs", "label": "探索+RIR (ms)", "fmt": "f1"},
            {"key": "energyDb", "label": "エネルギー (dB)", "fmt": "f1"},
            {"key": "C50_dB", "label": "C50 (dB)", "fmt": "f1"},
            {"key": "C80_dB", "label": "C80 (dB)", "fmt": "f1"},
        ],
        "series": [{
            "id": "thin-pillar", "label": "2d) 細柱の森（L字室）",
            "samples": samples,
        }],
    }


def run_ablation_benchmark(
    device: str = "cpu",
    rays: int = 1024,
    ray_batch: int = 64,
    seed: int = 7,
    spacing: float = .30,
    spz_path: str | None = "data/sample.spz",
    spz_max_points: int = 30_000,
) -> dict:
    if rays <= 0 or ray_batch <= 0:
        raise ValueError("rays and ray_batch must be positive")
    torch.manual_seed(seed)
    axes = [
        _sigma_axis(device, seed, rays, ray_batch, spacing),
        _cluster_axis(device, seed, spacing),
    ]
    if spz_path and Path(spz_path).exists():
        axes.append(_spz_cluster_axis(spz_path, device, spz_max_points))
    axes.append(_pillar_radius_axis(device, seed))
    axes.extend([
        _support_axis(device, seed, rays, ray_batch, spacing),
        _normal_axis(device, seed, rays, ray_batch, spacing),
        _order_axis(device, seed, spacing),
        _diffuse_axis(device, seed, spacing),
    ])
    return {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "config": {
            "device": device, "rays": rays, "rayBatch": ray_batch,
            "seed": seed, "spacingM": spacing,
            "defaultSigmaM": spacing * .58,
            "torchVersion": torch.__version__,
            "bandsHz": list(BANDS),
        },
        "axes": axes,
    }





def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rays", type=int, default=1024)
    parser.add_argument("--ray-batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--spacing", type=float, default=.30)
    parser.add_argument("--spz", default="data/sample.spz")
    parser.add_argument("--spz-max-points", type=int, default=30_000)
    parser.add_argument("--output-json", default="results/ablation-benchmark-results.json")
    parser.add_argument("--output-html", default="viewer/ablation-report.html")
    args = parser.parse_args()
    bundle = run_ablation_benchmark(
        args.device, args.rays, args.ray_batch, args.seed, args.spacing,
        args.spz, args.spz_max_points,
    )
    json_path, html_path = write_report(bundle, args.output_json, args.output_html)
    print(f"Results -> {json_path}; report -> {html_path}")


if __name__ == "__main__":
    main()
