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
from pathlib import Path

from ..benchmark.music_localization import SCENES, build_report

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
details.variants{margin:26px 0;border:1px solid var(--line);border-radius:14px;padding:6px 16px;background:color-mix(in srgb,var(--panel) 60%,transparent)}
details.variants>summary{cursor:pointer;color:var(--cyan);font-weight:600;font-size:15px;padding:8px 0}
details.variants[open]>summary{border-bottom:1px solid var(--line);margin-bottom:8px}
details.guide{margin:18px 0;border:1px solid var(--line);border-radius:14px;padding:6px 18px;background:color-mix(in srgb,var(--panel) 70%,transparent)}
details.guide>summary{cursor:pointer;color:var(--cyan);font-weight:700;font-size:15px;padding:8px 0}
details.guide[open]>summary{border-bottom:1px solid var(--line);margin-bottom:8px}
details.guide h3{margin:12px 0 4px;font-size:14px;color:var(--cyan)}
details.guide p,details.guide li{color:var(--muted);font-size:13.5px;line-height:1.7}
details.guide ul{margin:6px 0 12px;padding-left:20px}
details.guide b{color:var(--text)}
</style></head><body><main>
<p class="eyebrow">Surface-Aligned Gaussian Soft Hit</p>
<h1>MUSIC音源定位誤差の評価</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <a href="density-report.html">密度・透過率</a> / <a href="ablation-report.html">アブレーション</a> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング</a> / <a href="receiver-report.html">受音伝達関数</a> / <b>MUSIC定位</b> / <a href="mesh-comparison.html">メッシュ再構成</a> / <a href="hmc-report.html">HMC推定</a> / <a href="hmc-alg-report.html">HMC手法詳細</a></p>
<p class="lead" id="lead"></p>
<details class="guide" open><summary>実験設定と結果の見方</summary>
<h3>実験設定</h3><p>各シーンで受音点のまわりの<b>リング上12方位</b>（半径はシーン説明に記載、方位オフセット7.5°）に音源を置き、<b>インパルス</b>と<b>白色雑音1秒</b>（シード固定）の2信号でアレイ収録を合成（拡散反射あり、散乱レイ2048本）。定位は広帯域 SEVD-MUSIC（500–5500 Hz、STFT 512/256、音源数1、方位格子1°）で、ステアリングベクトルにも収録と同一の受音伝達関数を使用する（モデル整合条件）。</p>
<h3>結果の見方</h3><ul><li><b>MUSIC空間スペクトル（例）</b> — 横軸: 方位deg（0–360）、縦軸: 正規化パワーdB（0=最大）。曲線のピーク位置＝推定方位、<b>縦破線＝真の方位</b>。鋭い単峰でピークが破線に重なるのが理想。</li><li><b>推定方位 vs 真の方位</b> — 横軸: 真の方位、縦軸: 推定方位（deg）。<b>対角破線上＝誤差ゼロ</b>。対角から外れた点がその方位の失敗。色は信号（インパルス/雑音）。</li><li><b>方位別の絶対誤差</b> — 横軸: 真の方位、縦軸: |誤差| deg。柱やスクリーンに遮蔽される方位で山ができる（シーン説明の遮蔽条件と対応）。</li><li><b>表・シーン横断サマリ</b> — 12方位の平均絶対誤差 / RMSE / 最大（deg）、信号別。アレイ3種（円形幾何 / tamago最近傍 / tamago球面調和補間）の比較。</li></ul>
</details>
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
let thinRoot=null;
function sceneTarget(scene){
 if(!(scene.id||'').startsWith('thin-pillar'))return root;
 if(!thinRoot){
  const det=document.createElement('details');det.className='variants';
  det.innerHTML='<summary>2d) 細柱の森（半径スイープ 10バリアント）のシーン別詳細を表示/非表示</summary>';
  root.append(det);thinRoot=det;
 }
 return thinRoot;
}
for(const scene of data.scenes){
 const target=sceneTarget(scene);
 const head=document.createElement("section");
 const meanPaths=Math.round(scene.pathStats.reduce((s,r)=>s+r.paths,0)/scene.pathStats.length);
 const meanDiffuse=Math.round(scene.pathStats.reduce((s,r)=>s+r.diffusePaths,0)/scene.pathStats.length);
 head.innerHTML=`<h2>${scene.label}</h2><p class="desc">${scene.description} — Gaussian ${scene.gaussians.toLocaleString()}点 / ${scene.clusters}クラスタ、受音点 (${scene.receiver.join(", ")})、音源リング半径 ${scene.sourceDistanceM} m、平均経路数 ${meanPaths}（うち拡散 ${meanDiffuse}）/方位。</p>`;
 target.append(head);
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
  target.append(sec);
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
