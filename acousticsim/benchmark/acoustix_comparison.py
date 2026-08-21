"""Compare 3DGS Soft Hit impulse responses against AcoustiX (Sionna RT).

Reads the AcoustiX result JSON produced by ``tools/acoustix_rooms.py``
(schema v4: per room a ``matched`` run with aligned conditions and a
``standard`` run with the stock AcoustiX configuration, plus a receiver
distance sweep measured at several bearings per distance with per-order
arrival times), recomputes the 3DGS path-based impulse responses for the
same three rooms in two settings — the aligned baseline (max_order 3) and
a high-fidelity setting whose reflection order is chosen per room so the
path count is comparable to the AcoustiX standard run — and returns the JSON
bundle (rendered to HTML by ``acousticsim.report.acoustix_comparison``) with waveforms, Schroeder decay,
RT60/C50/C80, octave-band energies, smoothed spectra, TOA correspondence,
and per-reflection-order distance vs time-of-flight plots (orders 0-3,
matching the aligned simulation settings).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import torch

from ..core.data import SimulationConfig
from ..core.rooms import HIFI_SETTINGS, ROOM_BUILDERS
from ..core.simulator import AcousticSimulator
from ..util.ir_series import (
    BANDS, DISPLAY_MS, _engine_payload, _envelope, _finite, _metric_summary,
    _schroeder_db, _spectrum_db,
)

TOA_MATCH_TOLERANCE_MS = 1.

def _match_toa(gs_ms: list[float], ax_ms: list[float]) -> dict:
    matches = []
    for value in gs_ms:
        if not ax_ms:
            break
        nearest = min(ax_ms, key=lambda other: abs(other - value))
        if abs(nearest - value) <= TOA_MATCH_TOLERANCE_MS:
            matches.append({"gs": round(value, 3), "ax": round(nearest, 3)})
    deltas = [abs(m["gs"] - m["ax"]) for m in matches]
    return {
        "toleranceMs": TOA_MATCH_TOLERANCE_MS,
        "matched": len(matches),
        "meanAbsDeltaMs": round(sum(deltas) / len(deltas), 4) if deltas else None,
        "maxAbsDeltaMs": round(max(deltas), 4) if deltas else None,
        "pairs": matches,
    }


def _gs_tof(sweep: dict, simulator: AcousticSimulator) -> dict:
    """Earliest 3DGS arrival per reflection order 0..sweep['maxOrder'].

    Uses the same max_order as the aligned simulation settings; the result
    is indexed [order][bearing][distance].
    """
    source = torch.tensor(sweep["source"], device=simulator.surface.device)
    max_order = sweep["maxOrder"]
    orders_ms = [
        [[None] * len(sweep["distancesM"]) for _ in sweep["directions"]]
        for _ in range(max_order + 1)
    ]
    for d_index, direction in enumerate(sweep["directions"]):
        unit = torch.tensor(direction["unit"], device=simulator.surface.device)
        for r_index, distance in enumerate(sweep["distancesM"]):
            receiver = source + distance * unit
            paths = simulator.paths(source, receiver, max_order=max_order)
            times = 1000 * paths.arrival_times
            for order in range(max_order + 1):
                selected = times[paths.reflection_orders == order]
                if selected.numel():
                    orders_ms[order][d_index][r_index] = round(
                        float(selected.min()), 4,
                    )
    return {"ordersMs": orders_ms}


def run_comparison(
    acoustix_json: str | Path,
    device: str = "cpu",
    spacing: float = .30,
    max_order: int = 3,
    seed: int = 7,
    rir_output: str | Path | None = None,
    hifi_settings: dict[str, dict] | None = None,
    hifi_diffuse: bool = False,
    diffuse_rays: int = 2048,
    diffuse_max_bounces: int = 4,
    excitation_kernel: str = "none",
    reflection_model: str = "energy",
    fractional_delay: str | None = None,
) -> dict:
    acoustix = json.loads(Path(acoustix_json).read_text(encoding="utf-8"))
    if acoustix.get("schemaVersion", 1) < 4:
        raise ValueError(
            f"acoustix json is schema v{acoustix.get('schemaVersion', 1)}; "
            "re-run tools/acoustix_rooms.py (v4 adds per-order TOF arrivals)"
        )
    hifi_settings = HIFI_SETTINGS if hifi_settings is None else hifi_settings
    config = SimulationConfig(
        rir_seconds=acoustix["config"]["irSeconds"],
        excitation_kernel=excitation_kernel,
        reflection_model=reflection_model,
        **({"fractional_delay": fractional_delay} if fractional_delay else {}),
    )
    sample_rate = acoustix["config"]["sampleRate"]
    if sample_rate != config.sample_rate:
        raise ValueError("AcoustiX sample rate must match SimulationConfig")
    torch.manual_seed(seed)
    bands = torch.tensor(BANDS, device=device)
    rooms = []
    rirs = {}
    tof = None
    for ax_room in acoustix["rooms"]:
        room_id = ax_room["id"]
        builder = ROOM_BUILDERS.get(room_id)
        if builder is None or room_id not in hifi_settings:
            # Rooms measured only for other reports (e.g. the mesh
            # reconstruction comparison's baffle room) are skipped here.
            print(f"{ax_room['label']}: IR比較の対象外のためスキップ")
            continue
        surface = builder(spacing=spacing, device=device, seed=seed)
        simulator = AcousticSimulator(surface, bands, config)
        source = torch.tensor(ax_room["source"], device=device)
        receiver = torch.tensor(ax_room["receiver"], device=device)
        started = time.perf_counter()
        gs_rir, gs_paths = simulator.mono_rir(source, receiver, max_order=max_order)
        gs_ms = 1000 * (time.perf_counter() - started)
        gs_rir = gs_rir.cpu()
        rirs[room_id] = gs_rir
        gs_toa = sorted((1000 * gs_paths.arrival_times).cpu().tolist())

        hifi_setting = hifi_settings[room_id]
        hifi_order = hifi_setting["max_order"]
        builder_kwargs = hifi_setting.get("builder") or {}
        hifi_config = replace(
            config, diffuse_enabled=hifi_diffuse, diffuse_rays=diffuse_rays,
            diffuse_max_bounces=diffuse_max_bounces,
        ) if hifi_diffuse else config
        if builder_kwargs:
            hifi_surface = builder(
                spacing=spacing, device=device, seed=seed, **builder_kwargs,
            )
        else:
            hifi_surface = surface
        if builder_kwargs or hifi_diffuse:
            hifi_simulator = AcousticSimulator(hifi_surface, bands, hifi_config)
        else:
            hifi_simulator = simulator
        started = time.perf_counter()
        hifi_rir, hifi_paths = hifi_simulator.mono_rir(
            source, receiver, max_order=hifi_order,
        )
        hifi_ms = 1000 * (time.perf_counter() - started)
        hifi_rir = hifi_rir.cpu()
        rirs[f"{room_id}-hifi"] = hifi_rir
        # TOA correspondence stays on the deterministic specular subset; the
        # RIR/EDC/spectrum series include the stochastic diffuse paths.
        hifi_specular = ~hifi_paths.diffuse_mask()
        hifi_toa = sorted(
            (1000 * hifi_paths.arrival_times[hifi_specular]).cpu().tolist()
        )

        engines = {}
        waves, edcs, spectra = {}, {}, {}
        engines["gs"] = {
            "paths": len(gs_paths),
            "computeMs": round(gs_ms, 1),
            **_engine_payload(gs_rir, gs_toa, sample_rate),
        }
        waves["gs"] = _envelope(gs_rir, sample_rate)
        edcs["gs"] = _schroeder_db(gs_rir, sample_rate)
        spectra["gs"] = _spectrum_db(gs_rir, sample_rate)
        engines["gshi"] = {
            "paths": len(hifi_paths),
            "specularPaths": int(hifi_specular.sum()),
            "diffusePaths": int(hifi_paths.diffuse_mask().sum()),
            "maxOrder": hifi_order,
            "clusters": int(torch.unique(hifi_surface.cluster).numel()),
            "computeMs": round(hifi_ms, 1),
            **_engine_payload(hifi_rir, hifi_toa, sample_rate),
        }
        waves["gshi"] = _envelope(hifi_rir, sample_rate)
        edcs["gshi"] = _schroeder_db(hifi_rir, sample_rate)
        spectra["gshi"] = _spectrum_db(hifi_rir, sample_rate)
        mode_toa = {}
        for key, mode in (("ax", "matched"), ("std", "standard")):
            payload = ax_room[mode]
            mode_rir = torch.tensor(payload["ir"], dtype=torch.float32)
            mode_toa[key] = sorted(payload["arrivalTimesMs"])
            engines[key] = {
                "paths": payload["paths"],
                **_engine_payload(mode_rir, mode_toa[key], sample_rate),
            }
            waves[key] = _envelope(mode_rir, sample_rate)
            edcs[key] = _schroeder_db(mode_rir, sample_rate)
            spectra[key] = _spectrum_db(mode_rir, sample_rate)

        direct_delta = (
            abs(gs_toa[0] - mode_toa["ax"][0])
            if gs_toa and mode_toa["ax"] else None
        )
        room = {
            "id": room_id,
            "label": ax_room["label"],
            "description": ax_room["description"],
            "source": ax_room["source"],
            "receiver": ax_room["receiver"],
            "gaussians": int(surface.centers.shape[0]),
            "clusters": int(torch.unique(surface.cluster).numel()),
            "engines": engines,
            "directToaDeltaMs": round(direct_delta, 4) if direct_delta is not None else None,
            "toaMatch": _match_toa(gs_toa, mode_toa["ax"]),
            "toaMatchHifi": _match_toa(hifi_toa, mode_toa["std"]),
            "toa": {
                "gs": [round(v, 3) for v in gs_toa],
                "ax": [round(v, 3) for v in mode_toa["ax"]],
                "gshi": [round(v, 3) for v in hifi_toa],
                "std": [round(v, 3) for v in mode_toa["std"]],
            },
            "wave": waves,
            "edc": edcs,
            "spectrum": spectra,
        }
        rooms.append(room)
        print(
            f"{room['label']}: 3DGS {engines['gs']['paths']} paths / "
            f"高精細(≤{hifi_order}次) {engines['gshi']['paths']}"
            f"（鏡面 {engines['gshi']['specularPaths']} + "
            f"拡散 {engines['gshi']['diffusePaths']}） / "
            f"AcoustiX一致 {engines['ax']['paths']} / 標準 {engines['std']['paths']}, "
            f"直接音TOA差 {room['directToaDeltaMs']} ms, "
            f"TOA一致 {room['toaMatch']['matched']} / "
            f"高精細×標準 {room['toaMatchHifi']['matched']}"
        )
        if acoustix.get("tofSweep", {}).get("roomId") == room_id:
            sweep = acoustix["tofSweep"]
            gs_sweep = _gs_tof(sweep, simulator)
            tof = {
                "roomId": room_id,
                "roomLabel": sweep["roomLabel"],
                "distancesM": sweep["distancesM"],
                "directionLabels": [
                    direction["label"] for direction in sweep["directions"]
                ],
                "maxOrder": sweep["maxOrder"],
                "idealOrdersMs": sweep["idealOrdersMs"],
                "gs": gs_sweep,
                "ax": {"ordersMs": sweep["ordersMs"]},
            }
    if rir_output is not None:
        torch.save(rirs, rir_output)
    return {
        "schemaVersion": 4,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "bandsHz": list(BANDS),
        "displayMs": DISPLAY_MS,
        "gsConfig": {
            "device": device, "spacingM": spacing, "maxOrder": max_order,
            "hifi": hifi_settings,
            "hifiDiffuse": {
                "enabled": hifi_diffuse,
                "rays": diffuse_rays if hifi_diffuse else 0,
                "maxBounces": diffuse_max_bounces if hifi_diffuse else 0,
            },
            "seed": seed, "sampleRate": sample_rate,
            "rirSeconds": acoustix["config"]["irSeconds"],
            "boundaryMode": SimulationConfig().boundary_mode,
            "fractionalDelay": config.fractional_delay,
            "sincTaps": config.sinc_taps if config.fractional_delay == "windowed-sinc" else None,
            "excitationKernel": config.excitation_kernel,
            "reflectionModel": config.reflection_model,
            "torchVersion": torch.__version__,
        },
        "acoustixConfig": {**acoustix["config"], "engine": acoustix["engine"]},
        "rooms": rooms,
        "tof": tof,
    }


