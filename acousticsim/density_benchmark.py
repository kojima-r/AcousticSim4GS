"""Measure ray transmission through procedural Gaussian scenes by density."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from .data import SimulationConfig
from .geometry import GaussianIndex, soft_hit
from .scenes import (
    combined_shoebox_gaussians,
    baffle_room_gaussians,
    cylinder_room_gaussians,
    shoebox_gaussians,
    sphere_gaussians,
)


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
    for scene_id, label, builder, source_values in SCENES:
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


REPORT_TEMPLATE = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>3DGS密度 × 反射面透過率レポート</title>
<style>
:root{color-scheme:dark;--bg:#07110f;--panel:#0d1b18;--line:#26453d;--text:#e7f4ef;--muted:#9cb7ae;--cyan:#5de2c2;--amber:#ffbe5c;--pink:#ff7795}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#15352c 0,transparent 35%),var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:48px 24px 72px}a{color:var(--cyan)}h1{font-size:clamp(28px,5vw,52px);line-height:1.05;margin:10px 0 16px;letter-spacing:-.04em}.eyebrow{color:var(--cyan);font-weight:700;letter-spacing:.16em;text-transform:uppercase}.lead{max-width:820px;color:var(--muted);font-size:17px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:28px 0}.card,.chart-wrap,.table-wrap{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:18px;padding:20px}.card b{display:block;font-size:25px}.card span{color:var(--muted)}.chart-wrap{padding:22px;margin-bottom:18px}svg{width:100%;height:auto;display:block}.axis{stroke:#547068;stroke-width:1}.gridline{stroke:#1e3832;stroke-width:1}.tick{fill:#8ca89f;font-size:12px}.series{fill:none;stroke-width:3;stroke-linejoin:round}.point{stroke:#07110f;stroke-width:2}.legend{display:flex;gap:22px;flex-wrap:wrap;margin:0 0 15px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;min-width:720px}th,td{text-align:right;padding:10px 12px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-size:12px;text-transform:uppercase}.note{margin-top:22px;color:var(--muted)}@media(max-width:700px){.grid{grid-template-columns:1fr}main{padding:30px 14px}}

.report-nav{margin:2px 0 0;font-size:13px;color:var(--muted)}.report-nav a{color:var(--cyan)}.report-nav b{color:var(--text);font-weight:600}
</style></head><body><main>
<div class="eyebrow">AcousticSim4GS / density study</div>
<h1>3DGS密度と<br>反射面透過率</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <b>密度・透過率</b> / <a href="ablation-report.html">アブレーション</a> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング</a> / <a href="receiver-report.html">受音伝達関数</a> / <a href="music-report.html">MUSIC定位</a> / <a href="mesh-comparison.html">メッシュ再構成</a> / <a href="hmc-report.html">HMC推定</a></p>
<p class="lead">Gaussianの広がりを固定し、点間隔だけを変えたとき、形状表面へ向けたレイがSoft Hitを得られず通過する割合を測定した。値が低いほど反射面の被覆が高い。</p>
<div class="grid" id="summary"></div>
<section class="chart-wrap"><div class="legend" id="legend"></div><svg id="chart" viewBox="0 0 1000 520" role="img" aria-label="Gaussian点数と透過率の折れ線グラフ"></svg></section>
<section class="table-wrap"><table><thead><tr><th>シーン</th><th>点間隔 (m)</th><th>Gaussian数</th><th>Hit</th><th>透過</th><th>透過率</th><th>計算時間 (ms)</th></tr></thead><tbody id="rows"></tbody></table></section>
<p class="note"><b>定義:</b> <span id="definition"></span>。各密度で同じ方向のレイを使用し、Gaussian σは <span id="sigma"></span> mに固定。3Dビューワの音響経路は別途、反射点支持と全区間遮蔽を検証する。<a href="./">4シーン3Dビューワへ戻る</a></p>
</main><script>
const data=__DATA__;
const colors=['#5de2c2','#ffbe5c','#ff7795'];
const all=data.scenes.flatMap(s=>s.samples), counts=all.map(x=>x.gaussians);
const xmin=Math.log10(Math.min(...counts)),xmax=Math.log10(Math.max(...counts));
const W=1000,H=520,m={l:75,r:28,t:30,b:70},pw=W-m.l-m.r,ph=H-m.t-m.b;
const sx=x=>m.l+(Math.log10(x)-xmin)/(xmax-xmin)*pw,sy=y=>m.t+(100-y)/100*ph;
const svg=document.querySelector('#chart'),ns='http://www.w3.org/2000/svg';
const add=(tag,attrs,text)=>{const e=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text)e.textContent=text;svg.append(e);return e};
for(let y=0;y<=100;y+=20){add('line',{x1:m.l,y1:sy(y),x2:W-m.r,y2:sy(y),class:'gridline'});add('text',{x:m.l-12,y:sy(y)+4,'text-anchor':'end',class:'tick'},`${y}%`)}
for(let i=0;i<5;i++){const v=10**(xmin+(xmax-xmin)*i/4);const x=sx(v);add('line',{x1:x,y1:m.t,x2:x,y2:H-m.b,class:'gridline'});add('text',{x,y:H-m.b+25,'text-anchor':'middle',class:'tick'},Math.round(v).toLocaleString())}
add('line',{x1:m.l,y1:H-m.b,x2:W-m.r,y2:H-m.b,class:'axis'});add('line',{x1:m.l,y1:m.t,x2:m.l,y2:H-m.b,class:'axis'});add('text',{x:m.l+pw/2,y:H-15,'text-anchor':'middle',class:'tick'},'Gaussian点数（対数軸）');add('text',{x:18,y:m.t+ph/2,transform:`rotate(-90 18 ${m.t+ph/2})`,'text-anchor':'middle',class:'tick'},'透過率');
data.scenes.forEach((scene,i)=>{const ordered=[...scene.samples].sort((a,b)=>a.gaussians-b.gaussians);const points=ordered.map(x=>`${sx(x.gaussians)},${sy(x.transmissionPercent)}`).join(' ');add('polyline',{points,class:'series',stroke:colors[i]});ordered.forEach(x=>add('circle',{cx:sx(x.gaussians),cy:sy(x.transmissionPercent),r:5,fill:colors[i],class:'point'}));document.querySelector('#legend').insertAdjacentHTML('beforeend',`<span><i style="background:${colors[i]}"></i>${scene.label}</span>`)});
document.querySelector('#summary').innerHTML=data.scenes.map((s,i)=>{const dense=s.samples.reduce((a,b)=>a.gaussians>b.gaussians?a:b),sparse=s.samples.reduce((a,b)=>a.gaussians<b.gaussians?a:b);return `<article class="card"><span>${s.label}</span><b style="color:${colors[i]}">${dense.transmissionPercent.toFixed(1)}% → ${sparse.transmissionPercent.toFixed(1)}%</b><span>${dense.gaussians.toLocaleString()}点 → ${sparse.gaussians.toLocaleString()}点</span></article>`}).join('');
document.querySelector('#rows').innerHTML=data.scenes.flatMap(s=>s.samples.map(x=>`<tr><td>${s.label}</td><td>${x.spacingM.toFixed(2)}</td><td>${x.gaussians.toLocaleString()}</td><td>${x.hits}</td><td>${x.transmitted}</td><td>${x.transmissionPercent.toFixed(2)}%</td><td>${x.elapsedMs.toFixed(1)}</td></tr>`)).join('');
document.querySelector('#definition').textContent=data.definition;
document.querySelector('#sigma').textContent=data.config.footprintSigmaM.toFixed(3);
</script></body></html>'''


def write_report(bundle, json_output, html_output):
    json_path, html_path = Path(json_output), Path(html_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    embedded = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    html_path.write_text(REPORT_TEMPLATE.replace("__DATA__", embedded), encoding="utf-8")
    return json_path, html_path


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
