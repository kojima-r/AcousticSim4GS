"""Ablation study over Gaussian footprint, cluster count, and Soft Hit gates."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from .acoustics import acoustic_metrics
from .data import GaussianSurface, SimulationConfig
from .density_benchmark import _target_directions
from .geometry import GaussianIndex, soft_hit
from .scenes import (
    baffle_room_gaussians, combined_shoebox_gaussians, cylinder_room_gaussians,
    shoebox_gaussians,
    sphere_gaussians,
)
from .simulator import AcousticSimulator
from .spz import load_spz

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


REPORT_TEMPLATE = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>3DGS音響シミュレーション アブレーションレポート</title>
<style>
:root{color-scheme:dark;--bg:#07110f;--panel:#0d1b18;--line:#26453d;--text:#e7f4ef;--muted:#9cb7ae;--cyan:#5de2c2;--amber:#ffbe5c;--pink:#ff7795}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#15352c 0,transparent 35%),var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:48px 24px 72px}a{color:var(--cyan)}
h1{font-size:clamp(28px,5vw,52px);line-height:1.05;margin:10px 0 16px;letter-spacing:-.04em}
h2{font-size:clamp(20px,3vw,30px);margin:56px 0 8px;letter-spacing:-.02em}
.eyebrow{color:var(--cyan);font-weight:700;letter-spacing:.16em;text-transform:uppercase}
.lead,.axis-desc{max-width:860px;color:var(--muted);font-size:16px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;margin:20px 0 14px}
.chart-wrap,.table-wrap{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:18px;padding:18px}
.chart-wrap h3{margin:0 0 8px;font-size:14px;color:var(--muted);font-weight:600}
svg{width:100%;height:auto;display:block}
.axis-line{stroke:#547068;stroke-width:1}.gridline{stroke:#1e3832;stroke-width:1}
.tick{fill:#8ca89f;font-size:11px}
.series{fill:none;stroke-width:2.5;stroke-linejoin:round}.point{stroke:#07110f;stroke-width:1.5}
.legend{display:flex;gap:18px;flex-wrap:wrap;margin:14px 0 6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.table-wrap{overflow:auto;margin-top:6px}
table{border-collapse:collapse;width:100%;min-width:680px}
th,td{text-align:right;padding:8px 11px;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-size:11px;text-transform:uppercase}
.note{margin-top:34px;color:var(--muted)}
@media(max-width:700px){main{padding:30px 14px}}

.report-nav{margin:2px 0 0;font-size:13px;color:var(--muted)}.report-nav a{color:var(--cyan)}.report-nav b{color:var(--text);font-weight:600}
</style></head><body><main>
<div class="eyebrow">AcousticSim4GS / ablation study</div>
<h1>Gaussian広がり・クラスタ数<br>アブレーションレポート</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <a href="density-report.html">密度・透過率</a> / <b>アブレーション</b> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング</a> / <a href="receiver-report.html">受音伝達関数</a> / <a href="music-report.html">MUSIC定位</a> / <a href="mesh-comparison.html">メッシュ再構成</a> / <a href="hmc-report.html">HMC推定</a></p>
<p class="lead">Surface-Aligned Gaussian Soft Hit方式の主要パラメータを1つずつ変化させ、表面被覆（透過率）、音響経路探索、RIR指標、計算時間への影響を測定した。基準設定: 点間隔 <span id="spacing"></span> m、Gaussian σ <span id="sigma"></span> m、support σ 3.0、法線ゲート 25°、最大3次反射。</p>
<div id="axes"></div>
<p class="note"><b>測定条件:</b> device=<span id="device"></span>、レイ数 <span id="rays"></span>、seed <span id="seed"></span>、帯域 125–4000 Hz。透過率は形状表面へ向けたレイのSoft Hit未検出率。パス探索はscan-faithful境界（有限Gaussian支持＋全区間遮蔽検証）で実施。
<a href="density-report.html">密度レポート</a> / <a href="acoustix-comparison.html">AcoustiX比較レポート</a> / <a href="./">4シーン3Dビューワ</a></p>
</main><script>
const data=__DATA__;
const colors=['#5de2c2','#ffbe5c','#ff7795','#8ab4ff','#c792ea'];
const fmt=(v,f)=>{if(v==null||Number.isNaN(v))return '—';
 if(f==='int')return Math.round(v).toLocaleString();
 if(f==='pct')return v.toFixed(2)+'%';
 const d={f0:0,f1:1,f2:2,f3:3}[f];return v.toFixed(d==null?2:d)};
const ns='http://www.w3.org/2000/svg';
function drawChart(svg,axis,chart){
 const W=460,H=300,m={l:56,r:14,t:12,b:44},pw=W-m.l-m.r,ph=H-m.t-m.b;
 svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
 const pts=axis.series.flatMap(s=>s.samples.filter(x=>x[chart.metric]!=null));
 if(!pts.length)return;
 const xs=pts.map(p=>p[axis.xKey]),ys=pts.map(p=>p[chart.metric]);
 const xv=axis.xLog?v=>Math.log10(v):v=>v;
 let x0=Math.min(...xs.map(xv)),x1=Math.max(...xs.map(xv));
 if(x0===x1){x0-=.5;x1+=.5}
 let y0=chart.zero?0:Math.min(...ys),y1=Math.max(...ys);
 if(y0===y1){y0-=1;y1+=1}
 const pad=(y1-y0)*.08;y1+=pad;if(!chart.zero)y0-=pad;
 const sx=v=>m.l+(xv(v)-x0)/(x1-x0)*pw,sy=v=>m.t+(y1-v)/(y1-y0)*ph;
 const add=(tag,attrs,text)=>{const e=document.createElementNS(ns,tag);
  for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);
  if(text!=null)e.textContent=text;svg.append(e);return e};
 for(let i=0;i<=4;i++){const y=y0+(y1-y0)*i/4;
  add('line',{x1:m.l,y1:sy(y),x2:W-m.r,y2:sy(y),class:'gridline'});
  add('text',{x:m.l-8,y:sy(y)+4,'text-anchor':'end',class:'tick'},
   Math.abs(y)>=100?Math.round(y).toLocaleString():(+y.toFixed(2)).toString())}
 const xticks=[...new Set(xs)].sort((a,b)=>a-b);
 for(const v of xticks){const x=sx(v);
  add('line',{x1:x,y1:H-m.b,x2:x,y2:H-m.b+4,class:'axis-line'});
  add('text',{x,y:H-m.b+18,'text-anchor':'middle',class:'tick'},(+v.toFixed(3)).toString())}
 add('line',{x1:m.l,y1:H-m.b,x2:W-m.r,y2:H-m.b,class:'axis-line'});
 add('line',{x1:m.l,y1:m.t,x2:m.l,y2:H-m.b,class:'axis-line'});
 add('text',{x:m.l+pw/2,y:H-8,'text-anchor':'middle',class:'tick'},axis.xLabel);
 axis.series.forEach((s,i)=>{
  const ordered=[...s.samples].filter(x=>x[chart.metric]!=null)
   .sort((a,b)=>a[axis.xKey]-b[axis.xKey]);
  if(!ordered.length)return;
  add('polyline',{points:ordered.map(x=>`${sx(x[axis.xKey])},${sy(x[chart.metric])}`).join(' '),
   class:'series',stroke:colors[i%colors.length]});
  ordered.forEach(x=>add('circle',{cx:sx(x[axis.xKey]),cy:sy(x[chart.metric]),r:4,
   fill:colors[i%colors.length],class:'point'}))})}
const root=document.querySelector('#axes');
for(const axis of data.axes){
 const section=document.createElement('section');
 const legend=axis.series.map((s,i)=>
  `<span><i style="background:${colors[i%colors.length]}"></i>${s.label}</span>`).join('');
 section.innerHTML=`<h2>${axis.title}</h2><p class="axis-desc">${axis.description}</p>
  <div class="legend">${legend}</div><div class="charts"></div>
  <div class="table-wrap"><table><thead><tr><th>シーン</th>${
   axis.columns.map(c=>`<th>${c.label}</th>`).join('')}</tr></thead><tbody>${
   axis.series.flatMap(s=>s.samples.map(x=>`<tr><td>${s.label}</td>${
    axis.columns.map(c=>`<td>${fmt(x[c.key],c.fmt)}</td>`).join('')}</tr>`)).join('')
  }</tbody></table></div>`;
 root.append(section);
 const holder=section.querySelector('.charts');
 for(const chart of axis.charts){
  const wrap=document.createElement('div');wrap.className='chart-wrap';
  wrap.innerHTML=`<h3>${chart.label}</h3>`;
  const svg=document.createElementNS(ns,'svg');wrap.append(svg);holder.append(wrap);
  drawChart(svg,axis,chart)}}
document.querySelector('#spacing').textContent=data.config.spacingM.toFixed(2);
document.querySelector('#sigma').textContent=data.config.defaultSigmaM.toFixed(3);
document.querySelector('#device').textContent=data.config.device;
document.querySelector('#rays').textContent=data.config.rays.toLocaleString();
document.querySelector('#seed').textContent=data.config.seed;
</script></body></html>'''


def write_report(bundle: dict, json_output, html_output):
    json_path, html_path = Path(json_output), Path(html_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    embedded = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    html_path.write_text(REPORT_TEMPLATE.replace("__DATA__", embedded), encoding="utf-8")
    return json_path, html_path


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
