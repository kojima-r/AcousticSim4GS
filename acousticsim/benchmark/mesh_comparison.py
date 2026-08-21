"""Mesh-reconstruction acoustic comparison: 3DGS Soft Hit vs AcoustiX on
meshes reconstructed from the Gaussian splats.

Image-based reconstruction pipelines (GeoSVR, GS2Mesh, SVRaster) need the
posed source captures; from trained splats alone the shared applicable core
is iso-surfacing a fused splat field (``acousticsim.core.meshing``: TSDF-style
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

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

from .acoustix_comparison import _match_toa
from ..core.data import SimulationConfig
from ..core.meshing import (
    baffle_room_sdf, box_sdf, cylinder_room_sdf, decimate_mesh, l_room_sdf,
    thin_pillar_room_sdf,
    mesh_stats, mesh_surface_error, read_ply, reconstruct_mesh, sphere_sdf,
    write_ply,
)
from ..core.scenes import (
    THIN_PILLAR_RADII, baffle_room_gaussians, combined_shoebox_gaussians,
    cylinder_room_gaussians, shoebox_gaussians, sphere_gaussians,
    thin_pillar_room_gaussians,
)
from ..core.simulator import AcousticSimulator
from ..core.spz import load_spz
from ..util.ir_series import (
    _engine_payload, _envelope, _schroeder_db, _spectrum_db,
)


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
    from ..core.data import GaussianSurface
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
