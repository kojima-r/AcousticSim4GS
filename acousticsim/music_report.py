"""MUSIC source-localization evaluation on simulated array recordings.

Simulates multi-channel recordings in every procedural room (rectangular,
L-shaped, pillar-forest cylinder room, sphere) with stochastic diffuse
scattering enabled, for impulse and white-noise source signals, then
localizes the source with broadband (SEVD) MUSIC using the same receiver
transfer function as steering vectors and reports the localization error
over a ring of source azimuths per scene.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

from .acoustics import receiver_rir
from .data import SimulationConfig
from .receivers import make_receiver
from .scenes import (
    baffle_room_gaussians, combined_shoebox_gaussians, cylinder_room_gaussians,
    shoebox_gaussians, sphere_gaussians,
)
from .simulator import AcousticSimulator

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


def _stft(signal: torch.Tensor, nfft: int, hop: int) -> torch.Tensor:
    """[C, T] -> [C, frames, bins] complex spectrogram with a Hann window."""
    window = torch.hann_window(nfft, periodic=True, dtype=signal.dtype)
    frames = signal.unfold(-1, nfft, hop)            # [C, frames, nfft]
    return torch.fft.rfft(frames * window, dim=-1)


def music_spectrum(
    recording: torch.Tensor, steering: torch.Tensor, band: torch.Tensor,
    nfft: int, hop: int, n_sources: int = 1,
) -> torch.Tensor:
    """Broadband SEVD-MUSIC spatial spectrum in dB (peak-normalized).

    ``recording`` is [C, T]; ``steering`` is [directions, C, bins] complex on
    the STFT bin grid; ``band`` holds the bin indices summed over. Per bin the
    spatial correlation is eigendecomposed and the MUSIC pseudo-spectrum
    ``(aᴴa)/(aᴴ Eₙ Eₙᴴ a)`` is accumulated over the band.
    """
    spectrogram = _stft(recording, nfft, hop)
    channels = recording.shape[0]
    power = torch.zeros(steering.shape[0], dtype=torch.float64)
    for index in band.tolist():
        snapshot = spectrogram[:, :, index]          # [C, frames]
        correlation = snapshot @ snapshot.conj().T / snapshot.shape[1]
        _, vectors = torch.linalg.eigh(correlation.to(torch.complex128))
        noise_space = vectors[:, :channels - n_sources]
        a = steering[:, :, index].to(torch.complex128)
        numerator = a.abs().square().sum(-1)
        projection = (a.conj() @ noise_space).abs().square().sum(-1)
        power += (numerator / projection.clamp_min(1e-18)).real
    db = 10 * torch.log10(power / power.max())
    return db.to(torch.float32)


def _wrap_degrees(delta: float) -> float:
    return (delta + 180.) % 360. - 180.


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


REPORT_TEMPLATE = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MUSIC音源定位誤差の評価</title>
<style>
:root{color-scheme:dark;--bg:#07110f;--panel:#0d1b18;--line:#26453d;--text:#e7f4ef;--muted:#9cb7ae;--cyan:#5de2c2}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#15352c 0,transparent 35%),var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:40px 24px 64px}a{color:var(--cyan)}
h1{font-size:clamp(26px,4.5vw,44px);line-height:1.05;margin:8px 0 12px;letter-spacing:-.04em}
h2{font-size:clamp(18px,2.6vw,26px);margin:48px 0 6px;letter-spacing:-.02em}
.eyebrow{color:var(--cyan);font-weight:700;letter-spacing:.16em;text-transform:uppercase;font-size:12px}
.lead,.desc{max-width:880px;color:var(--muted);font-size:15px}
.desc{font-size:13px;margin:0 0 12px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;margin:10px 0 12px}
.chart-wrap,.table-wrap{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:14px;padding:14px}
.chart-wrap h3{margin:0 0 6px;font-size:12px;color:var(--muted);font-weight:600}
svg{width:100%;height:auto;display:block}
.axis-line{stroke:#547068;stroke-width:1}.gridline{stroke:#1e3832;stroke-width:1}
.tick{fill:#8ca89f;font-size:10px}
table{width:100%;border-collapse:collapse;font:12px ui-monospace,monospace}
th,td{padding:4px 8px;text-align:right;border-bottom:1px solid #1c332d;color:var(--muted)}
th{color:var(--text);font-weight:600}td:first-child,th:first-child{text-align:left}
.legend{display:flex;gap:12px;flex-wrap:wrap;margin:4px 0 6px;font-size:11px;color:var(--muted)}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}
.note{color:var(--muted);font-size:13px;max-width:880px;margin-top:20px}
.report-nav{margin:2px 0 0;font-size:13px;color:var(--muted)}.report-nav a{color:var(--cyan)}.report-nav b{color:var(--text);font-weight:600}
</style></head><body><main>
<p class="eyebrow">Surface-Aligned Gaussian Soft Hit</p>
<h1>MUSIC音源定位誤差の評価</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <a href="density-report.html">密度・透過率</a> / <a href="ablation-report.html">アブレーション</a> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング</a> / <a href="receiver-report.html">受音伝達関数</a> / <b>MUSIC定位</b> / <a href="mesh-comparison.html">メッシュ再構成</a> / <a href="hmc-report.html">HMC推定</a></p>
<p class="lead" id="lead"></p>
<div id="sections"></div>
<p class="note" id="footNote"></p>
</main>
<script>
"use strict";
const data=__DATA__;
const COL={impulse:"#5de2c2",noise:"#ffbe5c"};
const cfg=data.config;
document.getElementById("lead").textContent=
 `全${data.scenes.length}シーン（長方形・L字・円柱付きL字・球面）で、受音点の周囲リング（シーン別半径）上の${cfg.sourceCount}方位に音源を置き（拡散反射あり: ${cfg.diffuse.rays}レイ×最大${cfg.diffuse.maxBounces}バウンス、鏡面≤${cfg.maxOrder}次）、インパルスとホワイトノイズ（${cfg.noiseSeconds}秒）の疑似収録から広帯域SEVD-MUSIC（${cfg.musicBandHz[0]}–${cfg.musicBandHz[1]} Hz、STFT ${cfg.stft.nfft}/${cfg.stft.hop}、音源数1）で方位を推定し、シーンごとに真値との誤差を評価した。方位格子 ${cfg.gridDegrees}°。音源方位には${cfg.sourceOffsetDegrees}°のオフセットを与え、tamago計測格子（5°）・探索格子のいずれにも一致しない条件とした。`;
document.getElementById("footNote").innerHTML=
 `収録は各アレイの受音伝達関数（<a href="receiver-report.html">受音伝達関数レポート</a>参照）でシミュレートし、MUSICのステアリングベクトルにも同じ伝達関数を用いた（整合条件）。拡散反射経路は符号ランダム化された確率的散乱レイで、残響として定位のバイアス・分散要因になる。センサ雑音は${cfg.sensorNoise}。tamago_rectfのステアリングは最近傍（5°量子化）と球面調和補間（滑らか）の2方式を比較。`;
function svgEl(t,a,x){const e=document.createElementNS("http://www.w3.org/2000/svg",t);for(const k in a)e.setAttribute(k,a[k]);if(x!=null)e.textContent=x;return e}
function frame(svg,W,H,pad,x0,x1,y0,y1,xlab){
 svg.setAttribute("viewBox",`0 0 ${W} ${H}`);
 const sx=v=>pad.l+(v-x0)/(x1-x0)*(W-pad.l-pad.r);
 const sy=v=>H-pad.b-(v-y0)/(y1-y0)*(H-pad.t-pad.b);
 svg.append(svgEl("line",{x1:pad.l,y1:H-pad.b,x2:W-pad.r,y2:H-pad.b,class:"axis-line"}));
 svg.append(svgEl("line",{x1:pad.l,y1:pad.t,x2:pad.l,y2:H-pad.b,class:"axis-line"}));
 for(let i=0;i<=4;i++){const v=x0+(x1-x0)*i/4;svg.append(svgEl("text",{x:sx(v),y:H-pad.b+13,class:"tick","text-anchor":"middle"},v.toFixed(0)))}
 for(let i=0;i<=4;i++){const v=y0+(y1-y0)*i/4;svg.append(svgEl("text",{x:pad.l-5,y:sy(v)+3,class:"tick","text-anchor":"end"},v.toFixed(0)))}
 svg.append(svgEl("text",{x:(pad.l+W-pad.r)/2,y:H-3,class:"tick","text-anchor":"middle"},xlab));
 return{sx,sy,add:(t,a,x)=>{const e=svgEl(t,a,x);svg.append(e);return e}};
}
function poly(f,xs,ys,color,width){let d="";for(let i=0;i<xs.length;i++)d+=(i?"L":"M")+f.sx(xs[i]).toFixed(1)+" "+f.sy(ys[i]).toFixed(1);f.add("path",{d,fill:"none",stroke:color,"stroke-width":width||1.4,"stroke-linejoin":"round"})}
function spectrumChart(el,arr){
 const svg=svgEl("svg",{});el.append(svg);
 const ex=arr.example,f=frame(svg,520,250,{l:44,r:8,t:8,b:30},0,360,-30,1,"方位 (deg) — MUSIC空間スペクトル (dB)");
 f.add("line",{x1:f.sx(ex.trueAzimuthDeg),y1:f.sy(-30),x2:f.sx(ex.trueAzimuthDeg),y2:f.sy(1),class:"gridline","stroke-dasharray":"4 3"});
 f.add("text",{x:f.sx(ex.trueAzimuthDeg)+4,y:f.sy(.6),class:"tick"},"真値 "+ex.trueAzimuthDeg.toFixed(0)+"°");
 poly(f,ex.gridDeg,ex.impulseDb.map(v=>Math.max(v,-30)),COL.impulse);
 poly(f,ex.gridDeg,ex.noiseDb.map(v=>Math.max(v,-30)),COL.noise);
}
function scatterChart(el,arr){
 const svg=svgEl("svg",{});el.append(svg);
 const f=frame(svg,520,250,{l:44,r:8,t:8,b:30},0,360,0,360,"真の方位 (deg) — 縦軸: 推定方位 (deg)");
 f.add("line",{x1:f.sx(0),y1:f.sy(0),x2:f.sx(360),y2:f.sy(360),class:"gridline","stroke-dasharray":"4 3"});
 for(const sig of["impulse","noise"])
  for(const row of arr.results[sig])
   f.add("circle",{cx:f.sx(row.trueAzimuthDeg),cy:f.sy(row.estimatedAzimuthDeg),r:4,fill:COL[sig],opacity:.85});
}
function errorChart(el,arr){
 const svg=svgEl("svg",{});el.append(svg);
 const all=[...arr.results.impulse,...arr.results.noise].map(r=>Math.abs(r.errorDeg));
 const ymax=Math.max(2,Math.ceil(Math.max(...all)*1.2));
 const f=frame(svg,520,250,{l:44,r:8,t:8,b:30},0,360,0,ymax,"真の方位 (deg) — 縦軸: 絶対誤差 (deg)");
 for(const sig of["impulse","noise"]){
  const rows=arr.results[sig];
  poly(f,rows.map(r=>r.trueAzimuthDeg),rows.map(r=>Math.abs(r.errorDeg)),COL[sig]);
  for(const row of rows)f.add("circle",{cx:f.sx(row.trueAzimuthDeg),cy:f.sy(Math.abs(row.errorDeg)),r:3.5,fill:COL[sig]});
 }
}
const root=document.getElementById("sections");
// シーン×アレイの横断サマリ表
{
 const sec=document.createElement("section");
 const rows=[];
 for(const scene of data.scenes)
  for(const arr of scene.arrays){
   const s=arr.summary;
   rows.push(`<tr><td>${scene.label}</td><td>${arr.label}</td>`+
    `<td>${s.impulse.meanAbsDeg.toFixed(2)}</td><td>${s.impulse.rmseDeg.toFixed(2)}</td><td>${s.impulse.maxAbsDeg.toFixed(2)}</td>`+
    `<td>${s.noise.meanAbsDeg.toFixed(2)}</td><td>${s.noise.rmseDeg.toFixed(2)}</td><td>${s.noise.maxAbsDeg.toFixed(2)}</td></tr>`);
  }
 sec.innerHTML=`<h2>シーン横断サマリ</h2>
 <div class="table-wrap"><table><thead>
 <tr><th rowspan="2">シーン</th><th rowspan="2">アレイ</th><th colspan="3">インパルス (deg)</th><th colspan="3">ホワイトノイズ (deg)</th></tr>
 <tr><th>平均</th><th>RMSE</th><th>最大</th><th>平均</th><th>RMSE</th><th>最大</th></tr>
 </thead><tbody>${rows.join("")}</tbody></table></div>`;
 root.append(sec);
}
for(const scene of data.scenes){
 const head=document.createElement("section");
 const meanPaths=Math.round(scene.pathStats.reduce((s,r)=>s+r.paths,0)/scene.pathStats.length);
 const meanDiffuse=Math.round(scene.pathStats.reduce((s,r)=>s+r.diffusePaths,0)/scene.pathStats.length);
 head.innerHTML=`<h2>${scene.label}</h2><p class="desc">${scene.description} — Gaussian ${scene.gaussians.toLocaleString()}点 / ${scene.clusters}クラスタ、受音点 (${scene.receiver.join(", ")})、音源リング半径 ${scene.sourceDistanceM} m、平均経路数 ${meanPaths}（うち拡散 ${meanDiffuse}）/方位。</p>`;
 root.append(head);
 for(const arr of scene.arrays){
  const sec=document.createElement("section");
  const s=arr.summary;
  sec.innerHTML=`<h3 style="margin:24px 0 4px;font-size:16px">${arr.label}</h3><p class="desc">${arr.description}</p>
  <div class="legend"><span><i style="background:${COL.impulse}"></i>インパルス</span><span><i style="background:${COL.noise}"></i>ホワイトノイズ</span></div>
  <div class="charts"></div>
  <div class="table-wrap"><table><thead><tr><th>音源信号</th><th>平均絶対誤差 (deg)</th><th>RMSE (deg)</th><th>最大絶対誤差 (deg)</th></tr></thead><tbody>
  <tr><td>インパルス</td><td>${s.impulse.meanAbsDeg.toFixed(2)}</td><td>${s.impulse.rmseDeg.toFixed(2)}</td><td>${s.impulse.maxAbsDeg.toFixed(2)}</td></tr>
  <tr><td>ホワイトノイズ</td><td>${s.noise.meanAbsDeg.toFixed(2)}</td><td>${s.noise.rmseDeg.toFixed(2)}</td><td>${s.noise.maxAbsDeg.toFixed(2)}</td></tr>
  </tbody></table></div>`;
  root.append(sec);
  const holder=sec.querySelector(".charts");
  for(const[title,fn]of[[`MUSIC空間スペクトル例（真値 ${arr.example.trueAzimuthDeg.toFixed(0)}°）`,spectrumChart],["推定方位 vs 真の方位",scatterChart],["方位別の絶対定位誤差",errorChart]]){
   const wrap=document.createElement("div");wrap.className="chart-wrap";
   wrap.innerHTML=`<h3>${title}</h3>`;holder.append(wrap);fn(wrap,arr);
  }
 }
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
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--spacing", type=float, default=.30)
    parser.add_argument("--max-order", type=int, default=3)
    parser.add_argument("--diffuse-rays", type=int, default=1024)
    parser.add_argument("--rir-seconds", type=float, default=.25)
    parser.add_argument("--source-count", type=int, default=12)
    parser.add_argument("--source-distance", type=float, default=None,
                        help="音源リング半径の上書き(既定: シーン別の値)")
    parser.add_argument("--source-offset-degrees", type=float, default=7.5)
    parser.add_argument("--noise-seconds", type=float, default=1.0)
    parser.add_argument("--grid-degrees", type=float, default=1.0)
    parser.add_argument("--tamago-zip", default=str(Path("tools") / "tamago_rectf.zip"))
    parser.add_argument("--scenes", nargs="+", default=None,
                        choices=[entry[0] for entry in SCENES],
                        help="評価するシーンID(既定: 全シーン)")
    parser.add_argument("--output-json", default="results/music-report-results.json")
    parser.add_argument("--output-html", default="viewer/music-report.html")
    args = parser.parse_args()
    bundle = build_report(
        args.device, args.seed, args.spacing, args.max_order,
        args.diffuse_rays, args.rir_seconds, args.source_count,
        args.source_distance, args.source_offset_degrees, args.noise_seconds,
        grid_degrees=args.grid_degrees, tamago_zip=args.tamago_zip,
        scene_ids=args.scenes,
    )
    json_path, html_path = write_report(bundle, args.output_json, args.output_html)
    print(f"Results -> {json_path}; report -> {html_path}")


if __name__ == "__main__":
    main()
