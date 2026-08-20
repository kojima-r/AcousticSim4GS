"""Mesh-reconstruction acoustic comparison: 3DGS Soft Hit vs AcoustiX on
meshes reconstructed from the Gaussian splats.

Image-based reconstruction pipelines (GeoSVR, GS2Mesh, SVRaster) need the
posed source captures; from trained splats alone the shared applicable core
is iso-surfacing a fused splat field (``acousticsim.meshing``: TSDF-style
signed distance fusion + marching tetrahedra). This module

1. ``--export-meshes``: reconstructs meshes for the three procedural rooms
   and ``sample.spz``, measures the re-meshing geometric error against the
   analytic surfaces, and writes PLYs plus a manifest for
   ``tools/acoustix_mesh_rooms.py`` (run in the ``acoustix`` conda env);
2. default mode: combines the manifest, the AcoustiX runs on the
   reconstructed meshes, the AcoustiX runs on the analytic meshes
   (``acoustix-room-results.json``) and freshly computed 3DGS Soft Hit IRs
   into ``viewer/mesh-comparison.html`` — including the acoustic deviation
   caused by re-meshing (AcoustiX analytic vs reconstructed mesh).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from .acoustix_comparison import (
    _engine_payload, _envelope, _match_toa, _schroeder_db, _spectrum_db,
)
from .data import SimulationConfig
from .meshing import (
    baffle_room_sdf, box_sdf, cylinder_room_sdf, decimate_mesh, l_room_sdf,
    thin_pillar_room_sdf,
    mesh_stats, mesh_surface_error, read_ply, reconstruct_mesh, sphere_sdf,
    write_ply,
)
from .scenes import (
    THIN_PILLAR_RADII, baffle_room_gaussians, combined_shoebox_gaussians,
    cylinder_room_gaussians, shoebox_gaussians, sphere_gaussians,
    thin_pillar_room_gaussians,
)
from .simulator import AcousticSimulator
from .spz import load_spz

BANDS = (125., 250., 500., 1000., 2000., 4000.)

def _thin_pillar_scene(index: int, radius: float) -> dict:
    """One radius variant of the thin-pillar forest (shared 29 positions)."""
    return {
        "id": f"thin-pillar-r{round(radius * 100):02d}",
        "label": f"2d-{index}) 細柱の森（{index}）r={radius:.2f}",
        "description": (
            f"L字室に円柱29本（半径{radius:.2f} m、直径{2 * radius / .05:.1f}voxel、"
            "千鳥配置、共通レイアウト）。スプラットは半径に自動追従"
            "（間隔r/2・σ=r/3.5）する。"
        ),
        "pillarRadiusM": radius,
        "builder": (
            lambda radius=radius, **kw: thin_pillar_room_gaussians(radius=radius, **kw)
        ),
        "sdf": (lambda radius=radius: thin_pillar_room_sdf(radius=radius)),
        "source": (1.2, 1.5, 1.4), "receiver": (5.4, 5.2, 1.2),
    }


# Uniform radius sweep 0.15 -> 0.06 m; the shared layout is validated for
# the largest radius so every variant keeps the direct path unoccluded.
_THIN_PILLAR_SCENES = tuple(
    _thin_pillar_scene(index, radius)
    for index, radius in enumerate(THIN_PILLAR_RADII, 1)
)


# Source/receiver matching tools/acoustix_rooms.py ROOMS.
PROCEDURAL_SCENES = (
    {
        "id": "rectangle", "label": "1) 長方形",
        "description": "6 × 5 × 3 m の単一直方体室",
        "builder": shoebox_gaussians, "sdf": lambda: box_sdf((6., 5., 3.)),
        "source": (1.2, 1.5, 1.4), "receiver": (4.7, 3.6, 1.2),
    },
    {
        "id": "combined-rectangles", "label": "2) 長方形の組み合わせ",
        "description": "2つの直方体を3 m幅の開口で接続したL字室",
        "builder": combined_shoebox_gaussians, "sdf": l_room_sdf,
        "source": (1.2, 1.5, 1.4), "receiver": (4.8, 5.8, 1.2),
    },
    {
        "id": "cylinder-room", "label": "2b) 円柱付きL字室",
        "description": "L字室に床から天井までの円柱17本（半径0.20 m、千鳥配置）を立てた室",
        "builder": cylinder_room_gaussians, "sdf": cylinder_room_sdf,
        "source": (1.2, 1.5, 1.4), "receiver": (5.4, 5.2, 1.2),
    },
    *_THIN_PILLAR_SCENES,
    {
        "id": "baffle-room", "label": "2c) 薄板スクリーン付き長方形室",
        "description": (
            "長方形室に厚さ0.06 mの薄板スラット4枚のスクリーン（中央ギャップ0.4 m）。"
            "板厚が再構成ボクセル（0.05 m）を下回り、両面のTSDFが干渉して"
            "再メッシュ化が最も劣化する設計。スプラットは両面を厳密に表現する。"
        ),
        "builder": baffle_room_gaussians, "sdf": baffle_room_sdf,
        "source": (1.2, 1.6, 1.3), "receiver": (4.8, 3.4, 1.6),
    },
    {
        "id": "sphere", "label": "3) 球面",
        "description": "半径2 mの球面室",
        "builder": sphere_gaussians, "sdf": sphere_sdf,
        "source": (2.2, 3., 3.), "receiver": (3.8, 3.3, 3.1),
    },
)


def _spz_surface(spz_path, device, spz_max_points, spz_cluster_bins):
    cloud = load_spz(spz_path, device=device)
    return cloud.to_surface(
        bands=6, min_opacity=.02, max_points=spz_max_points,
        cluster_bins=spz_cluster_bins,
    )


def _robust_crop(surface, quantile: float = .01):
    """Drop outlier splats via per-axis quantile bounds (large scans)."""
    low = surface.centers.quantile(quantile, dim=0)
    high = surface.centers.quantile(1 - quantile, dim=0)
    keep = ((surface.centers >= low) & (surface.centers <= high)).all(-1)
    from .data import GaussianSurface
    cropped = GaussianSurface(
        surface.centers[keep], surface.basis[keep], surface.variances[keep],
        surface.normals[keep], surface.confidence[keep],
        surface.material[keep], surface.cluster[keep],
        surface.roughness[keep], surface.dynamic[keep],
    )
    return cropped, low, high


def export_meshes(
    mesh_dir: str | Path,
    spz_path: str | Path | None = "data/sample.spz",
    device: str = "cpu",
    seed: int = 7,
    spacing: float = .30,
    voxel: float = .05,
    spz_max_points: int = 30_000,
    spz_cluster_bins: int = 2,
    scene_ids: list[str] | None = None,
) -> dict:
    mesh_dir = Path(mesh_dir)
    mesh_dir.mkdir(parents=True, exist_ok=True)
    scenes = []
    selected = [
        spec for spec in PROCEDURAL_SCENES
        if scene_ids is None or spec["id"] in scene_ids
    ]
    for spec in selected:
        surface = spec["builder"](spacing=spacing, device=device, seed=seed)
        vertices, faces = reconstruct_mesh(surface, voxel=voxel)
        ply = write_ply(mesh_dir / f"{spec['id']}.ply", vertices, faces)
        entry = {
            "id": spec["id"], "label": spec["label"],
            "description": spec["description"],
            "ply": str(ply.resolve()),
            "source": list(spec["source"]), "receiver": list(spec["receiver"]),
            "voxelM": voxel,
            "pillarRadiusM": spec.get("pillarRadiusM"),
            "gaussians": int(surface.centers.shape[0]),
            "meshStats": mesh_stats(vertices, faces),
            "geometryError": mesh_surface_error(vertices, spec["sdf"]()),
        }
        scenes.append(entry)
        print(f"{spec['id']}: {entry['meshStats']['faces']} faces, "
              f"誤差 rms {entry['geometryError']['rmsM'] * 1000:.1f} mm")

    if spz_path and Path(spz_path).exists():
        surface = _spz_surface(spz_path, device, spz_max_points, spz_cluster_bins)
        cropped, low, high = _robust_crop(surface)
        extent = (high - low)
        spz_voxel = float(max(.05, min(.25, float(extent.max()) / 160)))
        vertices, faces = reconstruct_mesh(cropped, voxel=spz_voxel)
        ply = write_ply(mesh_dir / "sample-spz.ply", vertices, faces)
        # Diagonal placement with a clear line of sight under the
        # scan-faithful occlusion checks of the 3DGS simulator.
        source = (low + torch.tensor([.35, .5, .35]) * extent).tolist()
        receiver = (low + torch.tensor([.55, .5, .55]) * extent).tolist()
        scenes.append({
            "id": "sample-spz", "label": "4) sample.spz",
            "description": "実測3DGS SPZシーン（1–99%分位境界で外れ値を除去）",
            "ply": str(ply.resolve()),
            "source": source, "receiver": receiver,
            "voxelM": spz_voxel,
            "gaussians": int(cropped.centers.shape[0]),
            "meshStats": mesh_stats(vertices, faces),
            "geometryError": None,
        })
        print(f"sample-spz: voxel {spz_voxel:.3f} m, "
              f"{scenes[-1]['meshStats']['faces']} faces")

    manifest = {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "config": {
            "device": device, "seed": seed, "spacingM": spacing,
            "voxelM": voxel, "spzMaxPoints": spz_max_points,
            "spzClusterBins": spz_cluster_bins,
            "method": (
                "splat-fused signed distance field + marching tetrahedra "
                "(SVRaster/GS2Mesh系のスプラット限定抽出工程)"
            ),
            "torchVersion": torch.__version__,
        },
        "scenes": scenes,
    }
    path = mesh_dir / "manifest.json"
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Manifest -> {path}")
    return manifest


def _scene_surface(scene_id, device, seed, spacing,
                   spz_path, spz_max_points, spz_cluster_bins):
    if scene_id == "sample-spz":
        return _spz_surface(spz_path, device, spz_max_points, spz_cluster_bins)
    spec = next(s for s in PROCEDURAL_SCENES if s["id"] == scene_id)
    return spec["builder"](spacing=spacing, device=device, seed=seed)


def _round_rows(tensor, digits=3):
    return [[round(float(v), digits) for v in row] for row in tensor.cpu().tolist()]


def _display_payload(entry, surface, max_points=20_000, max_faces=30_000):
    """Side-by-side viewer data: 3DGS points and the decimated real mesh."""
    vertices, faces = read_ply(entry["ply"])
    cell = 2 * entry["voxelM"]
    display_v, display_f = vertices, faces
    while display_f.shape[0] > max_faces:
        display_v, display_f = decimate_mesh(vertices, faces, cell)
        cell *= 1.4
    low = display_v.amin(0) - .2
    high = display_v.amax(0) + .2
    centers = surface.centers.cpu()
    keep = ((centers >= low) & (centers <= high)).all(-1)
    centers, cluster = centers[keep], surface.cluster.cpu()[keep]
    if centers.shape[0] > max_points:
        picks = torch.linspace(0, centers.shape[0] - 1, max_points).long()
        centers, cluster = centers[picks], cluster[picks]
    return {
        "bounds": {
            "min": [round(float(v), 3) for v in display_v.amin(0).tolist()],
            "max": [round(float(v), 3) for v in display_v.amax(0).tolist()],
        },
        "points": {
            "centers": _round_rows(centers),
            "cluster": [int(v) for v in cluster.tolist()],
            "shown": int(centers.shape[0]),
            "total": int(surface.centers.shape[0]),
        },
        "mesh": {
            "vertices": _round_rows(display_v),
            "faces": [[int(a), int(b), int(c)] for a, b, c in display_f.tolist()],
            "shownFaces": int(display_f.shape[0]),
            "totalFaces": int(faces.shape[0]),
        },
    }


def _gs_series(surface, manifest_entry, device, max_order):
    """3DGS Soft Hit IR with the AcoustiX-matched synthesis settings."""
    config = SimulationConfig(
        rir_seconds=.5, excitation_kernel="acoustix-sinc",
        fractional_delay="acoustix",
    )
    bands = torch.tensor(BANDS, device=device)
    simulator = AcousticSimulator(surface, bands, config)
    source = torch.tensor(manifest_entry["source"], device=device, dtype=torch.float32)
    receiver = torch.tensor(manifest_entry["receiver"], device=device, dtype=torch.float32)
    rir, paths = simulator.mono_rir(source, receiver, max_order=max_order)
    toa = sorted((1000 * paths.arrival_times).cpu().tolist())
    return rir.flatten().cpu(), toa


def build_report(
    manifest_path: str | Path,
    acoustix_mesh_json: str | Path,
    acoustix_rooms_json: str | Path | None = "results/acoustix-room-results.json",
    spz_path: str | Path = "data/sample.spz",
    device: str = "cpu",
    seed: int = 7,
    spacing: float = .30,
    max_order: int = 3,
    spz_max_points: int = 30_000,
    spz_cluster_bins: int = 2,
) -> dict:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    mesh_runs = json.loads(Path(acoustix_mesh_json).read_text(encoding="utf-8"))
    mesh_by_id = {scene["id"]: scene for scene in mesh_runs["scenes"]}
    analytic_by_id = {}
    if acoustix_rooms_json and Path(acoustix_rooms_json).exists():
        rooms = json.loads(Path(acoustix_rooms_json).read_text(encoding="utf-8"))
        analytic_by_id = {room["id"]: room["matched"] for room in rooms["rooms"]}
    sample_rate = mesh_runs["config"]["sampleRate"]

    scenes = []
    for entry in manifest["scenes"]:
        scene_id = entry["id"]
        if scene_id not in mesh_by_id:
            continue
        surface = _scene_surface(
            scene_id, device, seed, spacing,
            spz_path, spz_max_points, spz_cluster_bins,
        )
        if scene_id.startswith("thin-pillar"):
            # 10-variant sweep: halve the embedded viewer budget per scene
            # to keep the report size manageable.
            display = _display_payload(entry, surface, max_points=10_000, max_faces=14_000)
        else:
            display = _display_payload(entry, surface)
        gs_ir, gs_toa = _gs_series(surface, entry, device, max_order)
        run = mesh_by_id[scene_id]
        mesh_ir = torch.tensor(run["ir"], dtype=torch.float32)
        mesh_toa = sorted(run["arrivalTimesMs"])
        engines = {
            "gs": {"paths": len(gs_toa), **_engine_payload(gs_ir, gs_toa, sample_rate)},
            "axMesh": {"paths": run["paths"], **_engine_payload(mesh_ir, mesh_toa, sample_rate)},
        }
        waves = {"gs": _envelope(gs_ir, sample_rate), "axMesh": _envelope(mesh_ir, sample_rate)}
        edcs = {"gs": _schroeder_db(gs_ir, sample_rate), "axMesh": _schroeder_db(mesh_ir, sample_rate)}
        spectra = {"gs": _spectrum_db(gs_ir, sample_rate), "axMesh": _spectrum_db(mesh_ir, sample_rate)}
        toa = {"gs": [round(v, 3) for v in gs_toa], "axMesh": [round(v, 3) for v in mesh_toa]}
        matches = {"gsVsMesh": _match_toa(gs_toa, mesh_toa)}
        remesh = None
        if scene_id in analytic_by_id:
            analytic = analytic_by_id[scene_id]
            analytic_ir = torch.tensor(analytic["ir"], dtype=torch.float32)
            analytic_toa = sorted(analytic["arrivalTimesMs"])
            engines["axAnalytic"] = {
                "paths": analytic["paths"],
                **_engine_payload(analytic_ir, analytic_toa, sample_rate),
            }
            waves["axAnalytic"] = _envelope(analytic_ir, sample_rate)
            edcs["axAnalytic"] = _schroeder_db(analytic_ir, sample_rate)
            spectra["axAnalytic"] = _spectrum_db(analytic_ir, sample_rate)
            toa["axAnalytic"] = [round(v, 3) for v in analytic_toa]
            matches["meshVsAnalytic"] = _match_toa(mesh_toa, analytic_toa)
            matches["gsVsAnalytic"] = _match_toa(gs_toa, analytic_toa)

            # Deviation of an engine from the analytic-mesh reference: the
            # re-meshed AcoustiX isolates the damage caused purely by mesh
            # reconstruction, the mesh-free 3DGS Soft Hit is the contrast.
            def deviation(engine_key, match_key):
                def delta(key):
                    a = engines[engine_key].get(key)
                    b = engines["axAnalytic"].get(key)
                    return round(a - b, 3) if a is not None and b is not None else None
                return {
                    "directToaDeltaMs": delta("directToaMs"),
                    "C50DeltaDb": delta("C50_dB"),
                    "C80DeltaDb": delta("C80_dB"),
                    "RT60DeltaS": delta("RT60_s"),
                    "pathCountDelta": engines[engine_key]["paths"] - engines["axAnalytic"]["paths"],
                    "bandDeltaDb": [
                        round(m - a, 2) for m, a in zip(
                            engines[engine_key]["bandsDb"], engines["axAnalytic"]["bandsDb"],
                        )
                    ],
                    "toaMeanAbsDeltaMs": matches[match_key]["meanAbsDeltaMs"],
                    "toaMatched": matches[match_key]["matched"],
                }
            remesh = deviation("axMesh", "meshVsAnalytic")
            gs_deviation = deviation("gs", "gsVsAnalytic")
        else:
            gs_deviation = None
        scenes.append({
            "id": scene_id, "label": entry["label"],
            "description": entry["description"],
            "voxelM": entry["voxelM"],
            "pillarRadiusM": entry.get("pillarRadiusM"),
            "meshStats": entry["meshStats"],
            "geometryError": entry["geometryError"],
            "engines": engines, "wave": waves, "edc": edcs,
            "spectrum": spectra, "toa": toa, "matches": matches,
            "remeshDeviation": remesh,
            "gsDeviation": gs_deviation,
            "display": display,
        })
        label = entry["label"]
        print(f"{label}: 3DGS {engines['gs']['paths']} / AXメッシュ {engines['axMesh']['paths']}"
              + (f" / AX解析 {engines['axAnalytic']['paths']}" if "axAnalytic" in engines else ""))

    return {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "bandsHz": list(BANDS),
        "meshConfig": manifest["config"],
        "acoustixConfig": mesh_runs["config"],
        "gsConfig": {
            "device": device, "seed": seed, "spacingM": spacing,
            "maxOrder": max_order,
            "excitationKernel": "acoustix-sinc", "fractionalDelay": "acoustix",
        },
        "scenes": scenes,
    }


REPORT_TEMPLATE = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>メッシュ再構成とAcoustiX音響比較</title>
<style>
:root{color-scheme:dark;--bg:#07110f;--panel:#0d1b18;--line:#26453d;--text:#e7f4ef;--muted:#9cb7ae;--cyan:#5de2c2;--amber:#ffbe5c;--pink:#ff7795}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#15352c 0,transparent 35%),var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:40px 24px 64px}a{color:var(--cyan)}
h1{font-size:clamp(26px,4.5vw,44px);line-height:1.05;margin:8px 0 12px;letter-spacing:-.04em}
h2{font-size:clamp(18px,2.6vw,26px);margin:48px 0 6px;letter-spacing:-.02em}
.eyebrow{color:var(--cyan);font-weight:700;letter-spacing:.16em;text-transform:uppercase;font-size:12px}
.lead,.desc{max-width:900px;color:var(--muted);font-size:15px}
.desc{font-size:13px;margin:0 0 10px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:10px 0}
.card{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
.card b{display:block;font-size:20px}.card span{color:var(--muted);font-size:12px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;margin:10px 0 12px}
.chart-wrap,.table-wrap{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:14px;padding:14px}
.chart-wrap h3{margin:0 0 6px;font-size:12px;color:var(--muted);font-weight:600}
svg{width:100%;height:auto;display:block}
.axis-line{stroke:#547068;stroke-width:1}.gridline{stroke:#1e3832;stroke-width:1}
.tick{fill:#8ca89f;font-size:10px}
table{width:100%;border-collapse:collapse;font:12px ui-monospace,monospace}
th,td{padding:4px 8px;text-align:right;border-bottom:1px solid #1c332d;color:var(--muted);white-space:nowrap}
th{color:var(--text);font-weight:600}td:first-child,th:first-child{text-align:left}
.table-wrap{overflow-x:auto}
.legend{display:flex;gap:12px;flex-wrap:wrap;margin:4px 0 6px;font-size:11px;color:var(--muted)}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}
.note{color:var(--muted);font-size:13px;max-width:900px;margin-top:20px}
.viewers{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0 2px}
@media(max-width:820px){.viewers{grid-template-columns:1fr}}
.viewer-pane{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:14px;padding:10px 12px 12px}
.viewer-pane h3{margin:0 0 8px;font-size:12px;color:var(--muted);font-weight:600}
canvas.viewer{width:100%;height:340px;display:block;background:#0a0e0d;border-radius:10px;cursor:grab;touch-action:none}
.viewer-hint{color:#6f8b81;font-size:11px;margin:6px 0 8px}
.report-nav{margin:2px 0 0;font-size:13px;color:var(--muted)}.report-nav a{color:var(--cyan)}.report-nav b{color:var(--text);font-weight:600}
details.variants{margin:26px 0 0;border:1px solid var(--line);border-radius:14px;padding:0 16px 4px;background:color-mix(in srgb,var(--panel) 55%,transparent)}
details.variants>summary{cursor:pointer;list-style:none;padding:13px 0;color:var(--cyan);font-weight:600;font-size:14px}
details.variants>summary::before{content:"▸ ";transition:.15s}
details.variants[open]>summary::before{content:"▾ "}
details.variants>summary:hover{color:var(--text)}
details.variants section{margin:8px 0 30px}
details.variants section>h3{font-size:clamp(16px,2.2vw,22px);margin:20px 0 6px;letter-spacing:-.02em}
</style></head><body><main>
<p class="eyebrow">Surface-Aligned Gaussian Soft Hit</p>
<h1>メッシュ再構成とAcoustiX音響比較</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <a href="density-report.html">密度・透過率</a> / <a href="ablation-report.html">アブレーション</a> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング</a> / <a href="receiver-report.html">受音伝達関数</a> / <a href="music-report.html">MUSIC定位</a> / <b>メッシュ再構成</b> / <a href="hmc-report.html">HMC推定</a></p>
<p class="lead" id="lead"></p>
<div id="sections"></div>
<p class="note" id="footNote"></p>
</main>
<script>
"use strict";
const data=__DATA__;
const KEYS=["gs","axMesh","axAnalytic"];
const L={gs:"3DGS Soft Hit（メッシュ不要）",axMesh:"AcoustiX（再構成メッシュ）",axAnalytic:"AcoustiX（解析メッシュ）"};
const C={gs:"#5de2c2",axMesh:"#ffbe5c",axAnalytic:"#ff7795"};
document.getElementById("lead").textContent=
 `3D Gaussian splattingデータからメッシュを再構成（${data.meshConfig.method}、ボクセル${data.meshConfig.voxelM} m）し、AcoustiX（一致条件: 最大${data.acoustixConfig.maxDepth}次反射・散乱/ノイズ無効）でレイトレーシングしたIRを、メッシュ化を経ない3DGS Soft HitのIR（最大${data.gsConfig.maxOrder}次・同一合成カーネル）および解析メッシュ上のAcoustiXと比較する。幾何既知の室では再メッシュ化の幾何誤差と、解析メッシュ基準の音響偏差2種 — Δ再メッシュ化（AcoustiX再構成−解析: メッシュ再構成誤差の影響）と Δ3DGS Soft Hit（3DGS−解析: メッシュ化を経ない場合の残差） — を並記する。両者の差が再メッシュ化のコストを表す。`;
document.getElementById("footNote").innerHTML=
 `再構成手法の検討: GeoSVR・GS2Mesh・SVRasterはいずれも姿勢付き多視点画像からの学習・深度推定を要するパイプラインであり、学習済みスプラットのみが入力の本環境では画像依存工程は適用できない。3手法に共通するスプラット/ボクセル場からの抽出工程に相当する「スプラット接平面の符号付き距離場融合＋マーチング四面体」を実装した（GS2MeshのTSDF融合・SVRasterのボクセル等値面抽出に対応）。平面はサブボクセル精度で再構成される一方、コーナーの丸まりと曲面の接平面融合バイアス（〜σ²/2R）が残り、これがメッシュ経由AcoustiXの経路構造のずれとして現れる。3DGS Soft Hitはメッシュ化を経ないため再メッシュ化誤差の影響を受けない。 <a href="acoustix-comparison.html">AcoustiX比較レポート</a>（解析メッシュ・拡散あり高精細の詳細比較）も参照。`;
function svgEl(t,a,x){const e=document.createElementNS("http://www.w3.org/2000/svg",t);for(const k in a)e.setAttribute(k,a[k]);if(x!=null)e.textContent=x;return e}
function frame(svg,W,H,pad,x0,x1,y0,y1,xlab,xlog,xfmt,yfmt){
 svg.setAttribute("viewBox",`0 0 ${W} ${H}`);
 xfmt=xfmt||(v=>v.toFixed(0));yfmt=yfmt||(v=>v.toFixed(0));
 const sx=v=>{const t=xlog?(Math.log10(v)-Math.log10(x0))/(Math.log10(x1)-Math.log10(x0)):(v-x0)/(x1-x0);return pad.l+t*(W-pad.l-pad.r)};
 const sy=v=>H-pad.b-(v-y0)/(y1-y0)*(H-pad.t-pad.b);
 svg.append(svgEl("line",{x1:pad.l,y1:H-pad.b,x2:W-pad.r,y2:H-pad.b,class:"axis-line"}));
 svg.append(svgEl("line",{x1:pad.l,y1:pad.t,x2:pad.l,y2:H-pad.b,class:"axis-line"}));
 if(xlog){for(const v of[100,1000,10000])if(v>=x0&&v<=x1){svg.append(svgEl("line",{x1:sx(v),y1:pad.t,x2:sx(v),y2:H-pad.b,class:"gridline"}));svg.append(svgEl("text",{x:sx(v),y:H-pad.b+13,class:"tick","text-anchor":"middle"},v>=1000?(v/1000)+"k":v))}}
 else for(let i=0;i<=4;i++){const v=x0+(x1-x0)*i/4;svg.append(svgEl("text",{x:sx(v),y:H-pad.b+13,class:"tick","text-anchor":"middle"},xfmt(v)))}
 for(let i=0;i<=4;i++){const v=y0+(y1-y0)*i/4;svg.append(svgEl("text",{x:pad.l-5,y:sy(v)+3,class:"tick","text-anchor":"end"},yfmt(v)))}
 svg.append(svgEl("text",{x:(pad.l+W-pad.r)/2,y:H-3,class:"tick","text-anchor":"middle"},xlab));
 return{sx,sy,add:(t,a,x)=>{const e=svgEl(t,a,x);svg.append(e);return e}};
}
function poly(f,xs,ys,color,width){let d="";for(let i=0;i<xs.length;i++)d+=(i?"L":"M")+f.sx(xs[i]).toFixed(1)+" "+f.sy(ys[i]).toFixed(1);f.add("path",{d,fill:"none",stroke:color,"stroke-width":width||1.5,"stroke-linejoin":"round"})}
function waveChart(el,scene){
 const svg=svgEl("svg",{});el.append(svg);
 const series=KEYS.filter(k=>scene.wave[k]);
 const t1=Math.max(...series.map(k=>scene.wave[k][scene.wave[k].length-1].t));
 const f=frame(svg,520,240,{l:40,r:8,t:8,b:30},0,t1,-1.05,1.05,"時間 (ms) — 正規化包絡");
 for(const k of series){
  const w=scene.wave[k];
  let d="";w.forEach((p,i)=>d+=(i?"L":"M")+f.sx(p.t).toFixed(1)+" "+f.sy(p.hi).toFixed(1));
  for(let i=w.length-1;i>=0;i--)d+="L"+f.sx(w[i].t).toFixed(1)+" "+f.sy(w[i].lo).toFixed(1);
  f.add("path",{d:d+"Z",fill:C[k],opacity:.35,stroke:"none"});
 }
}
function edcChart(el,scene){
 const svg=svgEl("svg",{});el.append(svg);
 const series=KEYS.filter(k=>scene.edc[k]);
 const t1=Math.max(...series.map(k=>scene.edc[k][scene.edc[k].length-1].t));
 const f=frame(svg,520,240,{l:40,r:8,t:8,b:30},0,t1,-80,2,"時間 (ms) — Schroeder減衰 (dB)");
 for(const k of series)poly(f,scene.edc[k].map(p=>p.t),scene.edc[k].map(p=>Math.max(p.db,-80)),C[k]);
}
function specChart(el,scene){
 const svg=svgEl("svg",{});el.append(svg);
 const f=frame(svg,520,240,{l:40,r:8,t:8,b:30},50,20000,-60,3,"周波数 (Hz) — 1/6oct平滑 (dB)",true);
 for(const k of KEYS.filter(k=>scene.spectrum[k]))
  poly(f,scene.spectrum[k].map(p=>p.f),scene.spectrum[k].map(p=>Math.max(p.db,-60)),C[k]);
}
const fmt=(v,d=2)=>v==null?"—":(+v).toFixed(d);
const root=document.getElementById("sections");
// 細柱の森 半径スイープ: 横軸 r で劣化の遷移をプロット（2d統合セクション内に描画）
function renderSweep(container){
 const sweep=data.scenes.filter(s=>s.pillarRadiusM!=null&&s.remeshDeviation&&s.gsDeviation);
 if(sweep.length<3)return;
 sweep.sort((a,b)=>a.pillarRadiusM-b.pillarRadiusM);
 const R=sweep.map(s=>s.pillarRadiusM);
 const x0=Math.min(...R)-.005,x1=Math.max(...R)+.005;
 const wrap=document.createElement("div");
 wrap.innerHTML=`<div class="legend"><span><i style="background:${C.gs}"></i>${L.gs}</span><span><i style="background:${C.axMesh}"></i>${L.axMesh}</span><span><i style="background:${C.axAnalytic}"></i>${L.axAnalytic}</span></div>
 <div class="charts"></div>
 <div class="table-wrap"><table><thead>
 <tr><th>r (m)</th><th>直径/voxel</th><th>再構成rms (mm)</th><th>経路 解析</th><th>経路 再構成</th><th>経路 3DGS</th><th>3DGS×解析 一致/Δms</th><th>再構成×解析 一致/Δms</th><th>Δ再メッシュC50</th><th>Δ3DGS C50</th></tr>
 </thead><tbody>${sweep.map(s=>{
  const e=s.engines,m=s.matches,rd=s.remeshDeviation,gd=s.gsDeviation;
  const f=(v,d=2)=>v==null?"—":(+v).toFixed(d);
  return`<tr><td>${s.pillarRadiusM.toFixed(2)}</td><td>${(2*s.pillarRadiusM/data.meshConfig.voxelM).toFixed(1)}</td><td>${(s.geometryError.rmsM*1000).toFixed(0)}</td><td>${e.axAnalytic.paths}</td><td>${e.axMesh.paths}</td><td>${e.gs.paths}</td><td>${m.gsVsAnalytic.matched}/${e.gs.paths} / ${f(m.gsVsAnalytic.meanAbsDeltaMs,3)}</td><td>${m.meshVsAnalytic.matched}/${e.axMesh.paths} / ${f(m.meshVsAnalytic.meanAbsDeltaMs,3)}</td><td>${f(rd.C50DeltaDb)}</td><td>${f(gd.C50DeltaDb)}</td></tr>`
 }).join("")}</tbody></table></div>`;
 container.append(wrap);
 const holder=wrap.querySelector(".charts");
 const guides=f=>{
  const rBand=.075; // 直径=TSDF帯域(3voxel)となる半径
  if(rBand>x0&&rBand<x1){f.add("line",{x1:f.sx(rBand),y1:f.sy(f.y0),x2:f.sx(rBand),y2:f.sy(f.y1),class:"gridline","stroke-dasharray":"4 3"});}
 };
 const sweepChart=(title,series,ylabel,opts)=>{
  opts=opts||{};
  const flat=series.flatMap(([vals])=>vals.filter(v=>v!=null));
  let ymin=opts.ymin!=null?opts.ymin:Math.min(0,...flat);
  let ymax=opts.ymax!=null?opts.ymax:Math.max(...flat);
  const margin=(ymax-ymin)*.12||1;
  if(opts.ymax==null)ymax+=margin;
  if(opts.ymin==null&&ymin<0)ymin-=margin;
  const cw=document.createElement("div");cw.className="chart-wrap";
  cw.innerHTML=`<h3>${title}</h3>`;holder.append(cw);
  const svg=svgEl("svg",{});cw.append(svg);
  const f=frame(svg,520,250,{l:46,r:10,t:8,b:32},x0,x1,ymin,ymax,`柱半径 r (m) — ${ylabel}`,false,v=>v.toFixed(2),opts.yfmt);
  f.y0=ymin;f.y1=ymax;guides(f);
  if(ymin<0)f.add("line",{x1:f.sx(x0),y1:f.sy(0),x2:f.sx(x1),y2:f.sy(0),class:"axis-line","stroke-dasharray":"2 3"});
  for(const[vals,color]of series){
   const xs=[],ys=[];
   vals.forEach((v,i)=>{if(v!=null){xs.push(R[i]);ys.push(Math.max(ymin,Math.min(v,ymax)))}});
   if(xs.length>1)poly(f,xs,ys,color,1.8);
   xs.forEach((x,i)=>f.add("circle",{cx:f.sx(x),cy:f.sy(ys[i]),r:3.5,fill:color}));
  }
  if(opts.extra)opts.extra(f);
 };
 const rms=sweep.map(s=>s.geometryError.rmsM*1000);
 sweepChart("再構成の幾何誤差 RMS",[[rms,C.axMesh]],"rms (mm)",{ymin:0,extra:f=>{
   f.add("line",{x1:f.sx(x0),y1:f.sy(50),x2:f.sx(x1),y2:f.sy(50),class:"gridline","stroke-dasharray":"2 3"});
   f.add("text",{x:f.sx(x0)+4,y:f.sy(50)-4,class:"tick"},"voxel 50 mm");
  }});
 sweepChart("有効経路数（≤3次）",
  [[sweep.map(s=>s.engines.axAnalytic.paths),C.axAnalytic],
   [sweep.map(s=>s.engines.gs.paths),C.gs],
   [sweep.map(s=>s.engines.axMesh.paths),C.axMesh]],"経路数",{ymin:0});
 sweepChart("解析メッシュ基準のTOAずれ（平均絶対値）",
  [[sweep.map(s=>s.remeshDeviation.toaMeanAbsDeltaMs??0),C.axMesh],
   [sweep.map(s=>s.gsDeviation.toaMeanAbsDeltaMs??0),C.gs]],"|ΔTOA| (ms)",
  {ymin:0,yfmt:v=>v.toFixed(2)});
 sweepChart("解析経路の再現率（TOA一致数/解析経路数）",
  [[sweep.map(s=>100*s.matches.meshVsAnalytic.matched/Math.max(1,s.engines.axAnalytic.paths)),C.axMesh],
   [sweep.map(s=>100*s.matches.gsVsAnalytic.matched/Math.max(1,s.engines.axAnalytic.paths)),C.gs]],
  "再現率 (%)",{ymin:0,ymax:110});
 sweepChart("ΔC50（解析メッシュ基準）",
  [[sweep.map(s=>s.remeshDeviation.C50DeltaDb),C.axMesh],
   [sweep.map(s=>s.gsDeviation.C50DeltaDb),C.gs]],"ΔC50 (dB)",{yfmt:v=>v.toFixed(1)});
 sweepChart("ΔC80（解析メッシュ基準）",
  [[sweep.map(s=>s.remeshDeviation.C80DeltaDb),C.axMesh],
   [sweep.map(s=>s.gsDeviation.C80DeltaDb),C.gs]],"ΔC80 (dB)",{yfmt:v=>v.toFixed(1)});
 sweepChart("ΔRT60（解析メッシュ基準）",
  [[sweep.map(s=>s.remeshDeviation.RT60DeltaS),C.axMesh],
   [sweep.map(s=>s.gsDeviation.RT60DeltaS),C.gs]],"ΔRT60 (s)",{yfmt:v=>v.toFixed(2)});
}
function renderScene(scene,container,tag){
 tag=tag||"h2";
 const sec=document.createElement("section");
 const e=scene.engines,g=scene.geometryError,st=scene.meshStats;
 const cards=[
  ["再構成メッシュ",`${st.faces.toLocaleString()} 面`],
  ["ボクセル",`${(scene.voxelM*1000).toFixed(0)} mm`],
  g?["幾何誤差 RMS",`${(g.rmsM*1000).toFixed(1)} mm`]:null,
  g?["幾何誤差 P95 / 最大",`${(g.p95M*1000).toFixed(0)} / ${(g.maxM*1000).toFixed(0)} mm`]:null,
  scene.remeshDeviation?["再メッシュ化 TOAずれ(平均)",`${fmt(scene.remeshDeviation.toaMeanAbsDeltaMs,3)} ms`]:null,
  scene.gsDeviation?["3DGS Soft Hit TOAずれ(平均)",`${fmt(scene.gsDeviation.toaMeanAbsDeltaMs,3)} ms`]:null,
 ].filter(Boolean);
 const legend=KEYS.filter(k=>scene.engines[k]).map(k=>`<span><i style="background:${C[k]}"></i>${L[k]}</span>`).join("");
 const rows=[
  ["経路数",...KEYS.map(k=>e[k]?e[k].paths:null),scene.remeshDeviation?.pathCountDelta,scene.gsDeviation?.pathCountDelta],
  ["直接音TOA (ms)",...KEYS.map(k=>e[k]?e[k].directToaMs:null),scene.remeshDeviation?.directToaDeltaMs,scene.gsDeviation?.directToaDeltaMs],
  ["C50 (dB)",...KEYS.map(k=>e[k]?e[k].C50_dB:null),scene.remeshDeviation?.C50DeltaDb,scene.gsDeviation?.C50DeltaDb],
  ["C80 (dB)",...KEYS.map(k=>e[k]?e[k].C80_dB:null),scene.remeshDeviation?.C80DeltaDb,scene.gsDeviation?.C80DeltaDb],
  ["RT60 (s)",...KEYS.map(k=>e[k]?e[k].RT60_s:null),scene.remeshDeviation?.RT60DeltaS,scene.gsDeviation?.RT60DeltaS],
  ["TOAずれ 平均 (ms)",null,null,null,scene.remeshDeviation?.toaMeanAbsDeltaMs,scene.gsDeviation?.toaMeanAbsDeltaMs],
 ];
 const bandHead=data.bandsHz.map(hz=>hz>=1000?(hz/1000)+"k":hz).join("/");
 sec.innerHTML=`<${tag}>${scene.label}</${tag}><p class="desc">${scene.description} — TOA対応: 3DGS×再構成メッシュ ${scene.matches.gsVsMesh.matched}経路一致（±${scene.matches.gsVsMesh.toleranceMs} ms）${scene.matches.meshVsAnalytic?`、再構成×解析メッシュ ${scene.matches.meshVsAnalytic.matched}一致`:""}${scene.matches.gsVsAnalytic?`、3DGS×解析メッシュ ${scene.matches.gsVsAnalytic.matched}一致`:""}${scene.remeshDeviation?`。帯域エネルギーずれ [${bandHead} Hz]: Δ再メッシュ = [${scene.remeshDeviation.bandDeltaDb.join(", ")}] dB${scene.gsDeviation?` / Δ3DGS = [${scene.gsDeviation.bandDeltaDb.join(", ")}] dB`:""}`:""}</p>
 <div class="cards">${cards.map(([k,v])=>`<div class="card"><b>${v}</b><span>${k}</span></div>`).join("")}</div>
 ${scene.display?`<div class="viewers">
  <div class="viewer-pane"><h3>3DGS スプラット点群（クラスタ色、${scene.display.points.shown.toLocaleString()} / ${scene.display.points.total.toLocaleString()} 点）</h3><canvas class="viewer"></canvas></div>
  <div class="viewer-pane"><h3>再構成メッシュ（表示用間引き ${scene.display.mesh.shownFaces.toLocaleString()} / ${scene.display.mesh.totalFaces.toLocaleString()} 面）</h3><canvas class="viewer"></canvas></div>
 </div>
 <p class="viewer-hint">ドラッグ: 回転 · Shift+ドラッグ: 移動 · ホイール: ズーム（左右のビューは連動） · Near clip: <input type="range" class="near-clip" min="0" max="95" value="0" style="vertical-align:middle;width:140px"> <output class="near-clip-value">0%</output></p>`:""}
 <div class="legend">${legend}</div><div class="charts"></div>
 <div class="table-wrap"><table><thead><tr><th>指標</th><th>${L.gs}</th><th>${L.axMesh}</th><th>${L.axAnalytic}</th><th>Δ再メッシュ化（再構成−解析）</th><th>Δ3DGS Soft Hit（3DGS−解析）</th></tr></thead><tbody>${
  rows.map(([label,a,b,c,d,g])=>{const dv=v=>v==null?"—":Number.isInteger(v)?v:fmt(v,3);return`<tr><td>${label}</td><td>${a==null?"—":typeof a==="number"?fmt(a):a}</td><td>${b==null?"—":fmt(b)}</td><td>${c==null?"—":fmt(c)}</td><td>${dv(d)}</td><td>${dv(g)}</td></tr>`}).join("")
 }</tbody></table></div>`;
 container.append(sec);
 const holder=sec.querySelector(".charts");
 for(const[title,fn]of[["Impulse Response（正規化包絡）",waveChart],["Schroederエネルギー減衰",edcChart],["スペクトル（1/6oct平滑・ピーク基準）",specChart]]){
  const cw=document.createElement("div");cw.className="chart-wrap";
  cw.innerHTML=`<h3>${title}</h3>`;holder.append(cw);fn(cw,scene);
 }
 setupViewers(sec,scene);
}
// シーン描画: 細柱の森バリアントは「2d)」の位置に1つの統合セクションとして
// まとめ、半径スイープの図表を常時表示、各バリアントの詳細はトグルで開閉。
let thinRendered=false;
for(const scene of data.scenes){
 if(scene.pillarRadiusM!=null){
  if(thinRendered)continue;
  thinRendered=true;
  const variants=data.scenes.filter(s=>s.pillarRadiusM!=null);
  const sec=document.createElement("section");
  sec.innerHTML=`<h2>2d) 細柱の森（L字室、半径スイープ ${variants.length}バリアント）</h2>
  <p class="desc">L字室に細円柱29本（千鳥配置、共通レイアウト）を立て、柱半径 r のみを ${Math.max(...variants.map(s=>s.pillarRadiusM)).toFixed(2)}→${Math.min(...variants.map(s=>s.pillarRadiusM)).toFixed(2)} m の 0.01 m 刻みで変化させた。横軸 r の各図は再構成（TSDF融合＋マーチング四面体）の劣化遷移を示す: 破線は直径がTSDF帯域（3voxel=0.15 m）と一致する r=0.075。柱が細いほど再構成は肥大・破綻して経路を失い、スプラット表現（3DGS、間隔r/2・σ=r/3.5で半径に自動追従）は解析メッシュ解に収束する。</p>`;
  root.append(sec);
  renderSweep(sec);
  const det=document.createElement("details");
  det.className="variants";
  det.innerHTML=`<summary>各バリアント（${variants.length}件）の詳細 — 3Dビュワー・IR・減衰・スペクトル・指標表</summary>`;
  sec.append(det);
  for(const s of variants)renderScene(s,det,"h3");
  continue;
 }
 renderScene(scene,root,"h2");
}
function setupViewers(sec,scene){
 const disp=scene.display;if(!disp)return;
 const canvases=[...sec.querySelectorAll("canvas.viewer")];if(canvases.length<2)return;
 const state={yaw:-.72,pitch:.5,zoom:1,panX:0,panY:0,drag:false,shifted:false,lastX:0,lastY:0,nearClip:0};
 const center=disp.bounds.min.map((v,i)=>(v+disp.bounds.max[i])/2);
 const span=Math.max(...disp.bounds.max.map((v,i)=>v-disp.bounds.min[i]));
 const ctxs=canvases.map(c=>c.getContext("2d",{alpha:false}));
 const V=disp.mesh.vertices,F=disp.mesh.faces,P=disp.points.centers;
 const normals=F.map(f=>{const a=V[f[0]],b=V[f[1]],c=V[f[2]];
  const u=[b[0]-a[0],b[1]-a[1],b[2]-a[2]],w=[c[0]-a[0],c[1]-a[1],c[2]-a[2]];
  const n=[u[1]*w[2]-u[2]*w[1],u[2]*w[0]-u[0]*w[2],u[0]*w[1]-u[1]*w[0]];
  const l=Math.hypot(n[0],n[1],n[2])||1;return[n[0]/l,n[1]/l,n[2]/l]});
 const rank=new Map();disp.points.cluster.forEach(c=>{if(!rank.has(c))rank.set(c,rank.size)});
 const pointColor=new Map([...rank].map(([id,i])=>[id,`hsl(${(i*137.508)%360},68%,60%)`]));
 function fit(c){const d=Math.min(devicePixelRatio||1,2),r=c.getBoundingClientRect();
  c.width=Math.max(1,r.width*d);c.height=Math.max(1,r.height*d);c.getContext("2d").setTransform(d,0,0,d,0,0)}
 function rotation(){return{cy:Math.cos(state.yaw),sy:Math.sin(state.yaw),cp:Math.cos(state.pitch),sp:Math.sin(state.pitch)}}
 function proj(p,r,rect){
  const x=p[0]-center[0],y=p[1]-center[1],z=p[2]-center[2];
  const rx=r.cy*x-r.sy*y,ry0=r.sy*x+r.cy*y,ry=r.cp*ry0-r.sp*z,rz=r.sp*ry0+r.cp*z;
  const s=Math.min(rect.width,rect.height)*.62/span*state.zoom,q=1/(1+rz/(span*3.2));
  return[rect.width/2+state.panX+rx*s*q,rect.height/2+state.panY+ry*s*q,rz];
 }
 const clipDepth=()=>state.nearClip>0?span*(2*state.nearClip-1):-Infinity;
 function drawPoints(){
  const ctx=ctxs[0],rect=canvases[0].getBoundingClientRect(),r=rotation();
  ctx.fillStyle="#0a0e0d";ctx.fillRect(0,0,rect.width,rect.height);
  const clip=clipDepth();
  const order=[];for(let i=0;i<P.length;i++){const p=proj(P[i],r,rect);if(p[2]<clip)continue;order.push([p[2],i,p])}
  order.sort((a,b)=>b[0]-a[0]);
  const s=Math.max(1.2,Math.min(4,2.2*state.zoom));
  for(const[,i,p]of order){ctx.fillStyle=pointColor.get(disp.points.cluster[i]);ctx.fillRect(p[0]-s/2,p[1]-s/2,s,s)}
 }
 function drawMesh(){
  const ctx=ctxs[1],rect=canvases[1].getBoundingClientRect(),r=rotation();
  ctx.fillStyle="#0a0e0d";ctx.fillRect(0,0,rect.width,rect.height);
  const clip=clipDepth();
  const pv=new Array(V.length);
  for(let i=0;i<V.length;i++)pv[i]=proj(V[i],r,rect);
  const order=[];
  for(let i=0;i<F.length;i++){const f=F[i];const d=(pv[f[0]][2]+pv[f[1]][2]+pv[f[2]][2])/3;if(d<clip)continue;order.push([d,i])}
  order.sort((a,b)=>b[0]-a[0]);
  for(const[,i]of order){
   const f=F[i],n=normals[i];
   const nz=Math.abs(r.sp*(r.sy*n[0]+r.cy*n[1])+r.cp*n[2]);
   ctx.fillStyle=`hsl(38,52%,${(30+42*nz).toFixed(0)}%)`;
   const a=pv[f[0]],b=pv[f[1]],c=pv[f[2]];
   ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineTo(c[0],c[1]);ctx.closePath();ctx.fill();
  }
 }
 const draw=()=>{drawPoints();drawMesh()};
 for(const c of canvases){
  c.addEventListener("pointerdown",e=>{state.drag=true;state.shifted=e.shiftKey;state.lastX=e.clientX;state.lastY=e.clientY;c.setPointerCapture(e.pointerId)});
  c.addEventListener("pointermove",e=>{
   if(!state.drag)return;
   const dx=e.clientX-state.lastX,dy=e.clientY-state.lastY;state.lastX=e.clientX;state.lastY=e.clientY;
   if(state.shifted){state.panX+=dx;state.panY+=dy}
   else{state.yaw+=dx*.006;state.pitch=Math.max(-1.35,Math.min(1.35,state.pitch+dy*.006))}
   draw();
  });
  c.addEventListener("pointerup",()=>state.drag=false);
  c.addEventListener("wheel",e=>{e.preventDefault();state.zoom=Math.max(.3,Math.min(5,state.zoom*Math.exp(-e.deltaY*.001)));draw()},{passive:false});
 }
 const clipInput=sec.querySelector("input.near-clip");
 if(clipInput){
  const clipValue=sec.querySelector("output.near-clip-value");
  clipInput.addEventListener("input",()=>{
   state.nearClip=Number(clipInput.value)/100;
   if(clipValue)clipValue.value=clipInput.value+"%";
   draw();
  });
 }
 canvases.forEach(fit);draw();
 window.addEventListener("resize",()=>{canvases.forEach(fit);draw()});
 // 閉じた<details>内ではcanvasサイズが0になるため、開いたときに再フィット。
 const details=sec.closest("details");
 if(details)details.addEventListener("toggle",()=>{
  if(details.open){canvases.forEach(fit);draw();}
 });
}
</script></body></html>
'''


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
    parser.add_argument("--export-meshes", action="store_true",
                        help="メッシュとマニフェストを書き出して終了")
    parser.add_argument("--mesh-dir", default="results/mesh-scenes")
    parser.add_argument("--manifest", default=None,
                        help="report時のマニフェスト（既定 <mesh-dir>/manifest.json）")
    parser.add_argument("--acoustix-mesh-json", default="results/acoustix-mesh-results.json")
    parser.add_argument("--acoustix-json", default="results/acoustix-room-results.json")
    parser.add_argument("--spz", default="data/sample.spz")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--spacing", type=float, default=.30)
    parser.add_argument("--voxel", type=float, default=.05)
    parser.add_argument("--max-order", type=int, default=3)
    parser.add_argument("--spz-max-points", type=int, default=30_000)
    parser.add_argument("--spz-cluster-bins", type=int, default=2)
    parser.add_argument("--output-json", default="results/mesh-comparison-results.json")
    parser.add_argument("--output-html", default="viewer/mesh-comparison.html")
    args = parser.parse_args()

    if args.export_meshes:
        export_meshes(
            args.mesh_dir, args.spz, args.device, args.seed, args.spacing,
            args.voxel, args.spz_max_points, args.spz_cluster_bins,
        )
        return
    manifest = args.manifest or str(Path(args.mesh_dir) / "manifest.json")
    bundle = build_report(
        manifest, args.acoustix_mesh_json, args.acoustix_json, args.spz,
        args.device, args.seed, args.spacing, args.max_order,
        args.spz_max_points, args.spz_cluster_bins,
    )
    json_path, html_path = write_report(bundle, args.output_json, args.output_html)
    print(f"Results -> {json_path}; report -> {html_path}")


if __name__ == "__main__":
    main()
