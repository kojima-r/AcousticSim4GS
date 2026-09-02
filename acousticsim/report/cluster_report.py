"""Per-scene 3DGS clustering visualization: cluster-colored point clouds."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from ..core.data import GaussianSurface
from ..core.scenes import (
    baffle_room_gaussians, combined_shoebox_gaussians, cylinder_room_gaussians,
    shoebox_gaussians,
    sphere_gaussians,
    THIN_PILLAR_RADII, thin_pillar_room_gaussians,
)
from ..core.spz import load_spz


def _round_list(tensor: torch.Tensor, digits: int = 3):
    return [
        [round(float(value), digits) for value in row]
        for row in tensor.detach().cpu().tolist()
    ]


def scene_payload(
    scene_id: str, label: str, description: str, surface: GaussianSurface,
    display_max_points: int = 30_000,
) -> dict:
    count = surface.centers.shape[0]
    if count > display_max_points:
        indices = torch.linspace(
            0, count - 1, display_max_points, device=surface.device,
        ).long()
    else:
        indices = torch.arange(count, device=surface.device)
    unique, counts = torch.unique(surface.cluster, return_counts=True)
    return {
        "id": scene_id,
        "label": label,
        "description": description,
        "gaussians": count,
        "displayed": int(indices.numel()),
        "clusterCount": int(unique.numel()),
        "bounds": {
            "min": [round(float(v), 3) for v in surface.centers.amin(0).tolist()],
            "max": [round(float(v), 3) for v in surface.centers.amax(0).tolist()],
        },
        "centers": _round_list(surface.centers[indices]),
        "cluster": [int(v) for v in surface.cluster[indices].tolist()],
        "clusters": [
            {"id": int(cid), "count": int(n)}
            for cid, n in zip(unique.tolist(), counts.tolist())
        ],
    }


def build_report(
    spz_path: str | Path | None = "data/sample.spz",
    device: str = "cpu",
    seed: int = 7,
    spacing: float = .30,
    spz_max_points: int = 30_000,
    spz_cluster_bins: int = 2,
    display_max_points: int = 30_000,
    thin_pillar_radii: tuple = THIN_PILLAR_RADII,
) -> dict:
    scenes = [
        scene_payload(
            "rectangle", "1) 長方形",
            "6 × 5 × 3 m の単一直方体室。クラスタ＝6つの平面（壁4・床・天井）。",
            shoebox_gaussians(spacing=spacing, device=device, seed=seed),
            display_max_points,
        ),
        scene_payload(
            "combined-rectangles", "2) 長方形の組み合わせ",
            "2つの直方体を3 m幅の開口で接続したL字室。クラスタ＝各直方体の平面（開口部は除去）。",
            combined_shoebox_gaussians(spacing=spacing, device=device, seed=seed),
            display_max_points,
        ),
        scene_payload(
            "cylinder-room", "2b) 円柱付きL字室",
            "L字室に床から天井までの円柱17本（半径0.20 m、千鳥配置）を立てた室。クラスタ＝壁面8＋円柱ごとの角度6セクタ×17本（曲面の平面近似単位）。",
            cylinder_room_gaussians(spacing=spacing, device=device, seed=seed),
            display_max_points,
        ),
        scene_payload(
            "baffle-room", "2c) 薄板スクリーン付き長方形室",
            "長方形室に厚さ0.06 mの薄板スラット4枚のスクリーン（中央ギャップ0.4 m）。クラスタ＝壁面6＋スラット両面2×4枚（薄板の各面が独立平面）。",
            baffle_room_gaussians(spacing=spacing, device=device, seed=seed),
            display_max_points,
        ),
        *[
            scene_payload(
                f"thin-pillar-r{round(radius * 100):02d}",
                f"2d-{index + 1}) 細柱の森 r={radius:.2f}",
                "L字室に半径のみ変えた29本の細柱（千鳥配置）。クラスタ＝壁面8＋"
                "角度6セクタ×29本=182（スプラット間隔・σは半径に自動追従）。",
                thin_pillar_room_gaussians(
                    spacing=spacing, device=device, seed=seed, radius=radius,
                ),
                display_max_points,
            )
            for index, radius in enumerate(thin_pillar_radii)
        ],
        scene_payload(
            "sphere", "3) 球面（基準 8×3=24分割）",
            "半径2 mの球面。クラスタ＝方位8×仰角3の平面近似パッチ。音響シミュレーションの基準設定。",
            sphere_gaussians(spacing=spacing, device=device, seed=seed),
            display_max_points,
        ),
        scene_payload(
            "sphere-hifi", "3b) 球面（高精細 16×6=96分割）",
            "同じ球面をAcoustiX比較の高精細設定（方位16×仰角6=96クラスタ）で細分化し、平面近似を曲面に近づけたもの。",
            sphere_gaussians(
                spacing=spacing, device=device, seed=seed,
                azimuth_clusters=16, elevation_clusters=6,
            ),
            display_max_points,
        ),
    ]
    if spz_path and Path(spz_path).exists():
        cloud = load_spz(spz_path, device=device)
        surface = cloud.to_surface(
            bands=6, min_opacity=.02, max_points=spz_max_points,
            cluster_bins=spz_cluster_bins,
        )
        scenes.append(scene_payload(
            "sample-spz", "4) sample.spz",
            f"実測3DGS SPZシーン。クラスタ＝法線6方向×法線軸位置{spz_cluster_bins}分割"
            "（反射面の平面近似単位）。",
            surface, display_max_points,
        ))
    return {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "config": {
            "device": device, "seed": seed, "spacingM": spacing,
            "spzMaxPoints": spz_max_points, "spzClusterBins": spz_cluster_bins,
            "displayMaxPoints": display_max_points,
            "torchVersion": torch.__version__,
        },
        "scenes": scenes,
    }


REPORT_TEMPLATE = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>3DGS クラスタリング可視化</title>
<style>
:root{color-scheme:dark;--bg:#07110f;--panel:#0d1b18;--line:#26453d;--text:#e7f4ef;--muted:#9cb7ae;--cyan:#5de2c2}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#15352c 0,transparent 35%),var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:40px 24px 64px}a{color:var(--cyan)}
h1{font-size:clamp(26px,4.5vw,44px);line-height:1.05;margin:8px 0 12px;letter-spacing:-.04em}
.eyebrow{color:var(--cyan);font-weight:700;letter-spacing:.16em;text-transform:uppercase;font-size:12px}
.lead{max-width:860px;color:var(--muted);font-size:15px}
.tabs{display:flex;gap:8px;flex-wrap:wrap;margin:22px 0 14px}
details.variants{margin:10px 0 14px;border:1px solid var(--line);border-radius:12px;padding:4px 14px}
details.variants>summary{cursor:pointer;color:var(--cyan);font-weight:600;font-size:13px;padding:6px 0}
.tabs button{background:var(--panel);border:1px solid var(--line);color:var(--muted);padding:8px 14px;border-radius:10px;cursor:pointer;font:600 13px system-ui}
.tabs button.active{color:#0a1410;background:var(--cyan);border-color:var(--cyan)}
.stage{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:14px}
@media(max-width:900px){.stage{grid-template-columns:1fr}}
.view,.side{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:16px}
.view{position:relative;min-height:520px}
canvas{width:100%;height:560px;display:block;border-radius:16px;cursor:grab}
.hint{position:absolute;left:14px;bottom:10px;color:#6f8b81;font-size:11px}
.scene-desc{color:var(--muted);font-size:13px;margin:0 0 10px}
.side{padding:14px;max-height:560px;display:flex;flex-direction:column}
.side h3{margin:0 0 4px;font-size:13px;color:var(--muted);font-weight:600}
.stats{font:600 12px ui-monospace,monospace;color:var(--cyan);margin-bottom:8px}
.legend{overflow-y:auto;display:flex;flex-direction:column;gap:3px}
.chip{display:flex;align-items:center;gap:8px;padding:4px 8px;border-radius:8px;border:1px solid transparent;cursor:pointer;font-size:12px;color:var(--text)}
.chip:hover{border-color:var(--line)}
.chip.hidden-cluster{opacity:.32}
.chip i{width:12px;height:12px;border-radius:3px;flex:none}
.chip b{margin-left:auto;font:500 11px ui-monospace,monospace;color:var(--muted)}
.controls{display:flex;gap:8px;margin-top:10px}
.controls button{flex:1;background:var(--panel);border:1px solid var(--line);color:var(--text);padding:6px;border-radius:8px;cursor:pointer;font-size:12px}
.note{color:var(--muted);font-size:13px;max-width:860px;margin-top:18px}

.report-nav{margin:2px 0 0;font-size:13px;color:var(--muted)}.report-nav a{color:var(--cyan)}.report-nav b{color:var(--text);font-weight:600}
details.guide{margin:18px 0;border:1px solid var(--line);border-radius:14px;padding:6px 18px;background:color-mix(in srgb,var(--panel) 70%,transparent)}
details.guide>summary{cursor:pointer;color:var(--cyan);font-weight:700;font-size:15px;padding:8px 0}
details.guide[open]>summary{border-bottom:1px solid var(--line);margin-bottom:8px}
details.guide h3{margin:12px 0 4px;font-size:14px;color:var(--cyan)}
details.guide p,details.guide li{color:var(--muted);font-size:13.5px;line-height:1.7}
details.guide ul{margin:6px 0 12px;padding-left:20px}
details.guide b{color:var(--text)}
</style></head><body><main>
<p class="eyebrow">Surface-Aligned Gaussian Soft Hit</p>
<h1>3DGS クラスタリング可視化</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <a href="density-report.html">密度・透過率</a> / <a href="ablation-report.html">アブレーション</a> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <b>クラスタリング</b> / <a href="receiver-report.html">受音伝達関数</a> / <a href="music-report.html">MUSIC定位</a> / <a href="mesh-comparison.html">メッシュ再構成</a> / <a href="hmc-report.html">HMC推定</a> / <a href="hmc-alg-report.html">HMC手法詳細</a></p>
<p class="lead">各シーンのGaussian点群を音響クラスタ（image-source列挙とSoft Hit統合の平面近似単位）ごとに色分けして表示する。凡例のクラスタをクリックすると表示/非表示を切り替えられる。</p>
<details class="guide" open><summary>実験設定と結果の見方</summary>
<h3>実験設定</h3><p>各シーンを点間隔 0.30 m で生成し（sample.spz は不透明度上位30,000点、法線6方向×位置2ビン）、スプラット点群を<b>クラスタ（鏡像法の反射平面の単位）</b>ごとに色分けして表示する。表示は最大30,000点に間引き。</p>
<h3>結果の見方</h3><ul><li><b>3D表示</b> — 点の色＝クラスタid。<b>ドラッグ＝回転、ホイール＝ズーム、Near clip スライダ＝手前のスプラットを切って内部を見る</b>。</li><li><b>凡例チップ</b> — クリックでそのクラスタの表示/非表示。「すべて表示」「視点リセット」ボタンあり。</li><li><b>見るべき点</b> — 面単位で色が綺麗に分かれていれば鏡像法の平面近似が意図どおり（例: 長方形室=6色、細柱の森=壁8＋柱ごとに6セクタ=182クラスタ、球面=分割数ぶんのパッチ）。1つの物理面に複数色が混ざる場合はクラスタリング不足。</li></ul>
</details>
<div class="tabs" id="tabs"></div>
<details class="variants" id="thinTabsBox" style="display:none"><summary>2d) 細柱の森（半径スイープ 10バリアント）のタブを表示/非表示</summary><div class="tabs" id="thinTabs"></div></details>
<p class="scene-desc" id="sceneDesc"></p>
<div class="stage">
  <div class="view">
    <canvas id="viewport"></canvas>
    <div class="hint">ドラッグ: 回転 · Shift+ドラッグ: 移動 · ホイール: ズーム</div>
  </div>
  <div class="side">
    <h3>クラスタ（クリックで表示切替）</h3>
    <div class="stats" id="stats"></div>
    <label style="display:flex;align-items:center;gap:8px;font-size:12px;color:var(--muted);margin:0 0 8px">Near clip
      <input id="nearClip" type="range" min="0" max="95" value="0" style="flex:1">
      <output id="nearClipValue" style="font:600 11px ui-monospace,monospace;color:var(--cyan)">0%</output>
    </label>
    <div class="legend" id="legend"></div>
    <div class="controls">
      <button id="showAll">すべて表示</button>
      <button id="resetView">視点リセット</button>
    </div>
  </div>
</div>
<p class="note">クラスタは <code>AcousticSimulator._cluster_planes()</code> が鏡面反射の image-source 列挙に用いる平面単位であり、列挙コストはクラスタ数×(クラスタ数−1)^(次数−1)で増える。球面の基準24分割と高精細96分割の比較は平面近似の細かさとコストのトレードオフを示す（<a href="acoustix-comparison.html">AcoustiX比較レポート</a>）。sample.spzのクラスタは法線方向と法線軸位置のビニングによる（<a href="ablation-report.html">アブレーションレポート</a>の分割ビン軸を参照）。<a href="./">4シーン3Dビューワ</a> / <a href="density-report.html">密度レポート</a></p>
</main>
<script>
"use strict";
const data=__DATA__;
const canvas=document.getElementById("viewport"),ctx=canvas.getContext("2d",{alpha:false});
const state={scene:0,yaw:-.72,pitch:.5,zoom:1,panX:0,panY:0,drag:false,shifted:false,lastX:0,lastY:0,nearClip:0,hidden:new Set()};
let scene=null,center=[0,0,0],span=1,colors=[];
function clusterColor(rank,total){
  const hue=(rank*137.508)%360,light=total>48?(rank%2?66:50):58;
  return `hsl(${hue.toFixed(1)},68%,${light}%)`;
}
function activate(index){
  state.scene=index;scene=data.scenes[index];state.hidden.clear();
  center=scene.bounds.min.map((v,i)=>(v+scene.bounds.max[i])/2);
  span=Math.max(...scene.bounds.max.map((v,i)=>v-scene.bounds.min[i]));
  const ranks=new Map(scene.clusters.map((c,i)=>[c.id,i]));
  colors=ranks;
  document.querySelectorAll(".tabs button").forEach((b,i)=>b.classList.toggle("active",i===index));
  document.getElementById("sceneDesc").textContent=scene.description;
  document.getElementById("stats").textContent=
    `${scene.gaussians.toLocaleString()} Gaussians · ${scene.clusterCount} clusters · 表示 ${scene.displayed.toLocaleString()}点`;
  const legend=document.getElementById("legend");
  legend.innerHTML=scene.clusters.map((c,i)=>
    `<div class="chip" data-cluster="${c.id}"><i style="background:${clusterColor(i,scene.clusterCount)}"></i>cluster ${c.id}<b>${c.count.toLocaleString()}</b></div>`).join("");
  Object.assign(state,{yaw:-.72,pitch:.5,zoom:1,panX:0,panY:0});
}
function project(p){
  const x=p[0]-center[0],y=p[1]-center[1],z=p[2]-center[2];
  const cy=Math.cos(state.yaw),sy=Math.sin(state.yaw),cp=Math.cos(state.pitch),sp=Math.sin(state.pitch);
  const rx=cy*x-sy*y,ry0=sy*x+cy*y,ry=cp*ry0-sp*z,rz=sp*ry0+cp*z;
  const r=canvas.getBoundingClientRect(),s=Math.min(r.width,r.height)*.62/span*state.zoom,q=1/(1+rz/(span*3.2));
  return[r.width/2+state.panX+rx*s*q,r.height/2+state.panY+ry*s*q,rz,q];
}
function boundsBox(){
  const a=scene.bounds.min,b=scene.bounds.max;
  const v=[[a[0],a[1],a[2]],[b[0],a[1],a[2]],[b[0],b[1],a[2]],[a[0],b[1],a[2]],[a[0],a[1],b[2]],[b[0],a[1],b[2]],[b[0],b[1],b[2]],[a[0],b[1],b[2]]];
  ctx.strokeStyle="#26413a";ctx.lineWidth=1;
  for(const e of [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]){
    const p=project(v[e[0]]),q=project(v[e[1]]);
    ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke();
  }
}
function render(){
  const rect=canvas.getBoundingClientRect();
  ctx.fillStyle="#0a0e0d";ctx.fillRect(0,0,rect.width,rect.height);
  if(scene){
    boundsBox();
    const clip=state.nearClip>0?span*(2*state.nearClip-1):-Infinity;
    const order=[];
    for(let i=0;i<scene.centers.length;i++){
      if(state.hidden.has(scene.cluster[i]))continue;
      const p=project(scene.centers[i]);
      if(p[2]<clip)continue;
      order.push([p[2],i,p]);
    }
    order.sort((u,v)=>u[0]-v[0]);
    const ranks=colors,total=scene.clusterCount;
    for(const[,i,p]of order){
      ctx.fillStyle=clusterColor(ranks.get(scene.cluster[i]),total);
      const r=Math.max(1.2,Math.min(4.5,2.4*p[3]*state.zoom));
      ctx.fillRect(p[0]-r/2,p[1]-r/2,r,r);
    }
  }
  requestAnimationFrame(render);
}
function fit(){
  const d=Math.min(devicePixelRatio||1,2),r=canvas.getBoundingClientRect();
  canvas.width=Math.max(1,r.width*d);canvas.height=Math.max(1,r.height*d);ctx.setTransform(d,0,0,d,0,0);
}
const tabHtml=(s,i)=>`<button data-scene="${i}">${s.label}</button>`;
document.getElementById("tabs").innerHTML=data.scenes.map((s,i)=>(s.id||"").startsWith("thin-pillar")?"":tabHtml(s,i)).join("");
const thinHtml=data.scenes.map((s,i)=>(s.id||"").startsWith("thin-pillar")?tabHtml(s,i):"").join("");
if(thinHtml){document.getElementById("thinTabsBox").style.display="";document.getElementById("thinTabs").innerHTML=thinHtml;}
for(const box of["tabs","thinTabs"])document.getElementById(box).addEventListener("click",e=>{const b=e.target.closest("button");if(b)activate(+b.dataset.scene)});
document.getElementById("legend").addEventListener("click",e=>{
  const chip=e.target.closest(".chip");if(!chip)return;
  const id=+chip.dataset.cluster;
  if(state.hidden.has(id))state.hidden.delete(id);else state.hidden.add(id);
  chip.classList.toggle("hidden-cluster",state.hidden.has(id));
});
document.getElementById("showAll").onclick=()=>{state.hidden.clear();document.querySelectorAll(".chip").forEach(c=>c.classList.remove("hidden-cluster"))};
document.getElementById("resetView").onclick=()=>Object.assign(state,{yaw:-.72,pitch:.5,zoom:1,panX:0,panY:0});
const nearClipInput=document.getElementById("nearClip");
nearClipInput.addEventListener("input",()=>{state.nearClip=Number(nearClipInput.value)/100;document.getElementById("nearClipValue").value=nearClipInput.value+"%"});
canvas.addEventListener("pointerdown",e=>{state.drag=true;state.shifted=e.shiftKey;state.lastX=e.clientX;state.lastY=e.clientY;canvas.setPointerCapture(e.pointerId)});
canvas.addEventListener("pointermove",e=>{
  if(!state.drag)return;
  const dx=e.clientX-state.lastX,dy=e.clientY-state.lastY;state.lastX=e.clientX;state.lastY=e.clientY;
  if(state.shifted){state.panX+=dx;state.panY+=dy}
  else{state.yaw+=dx*.006;state.pitch=Math.max(-1.35,Math.min(1.35,state.pitch+dy*.006))}
});
canvas.addEventListener("pointerup",()=>state.drag=false);
canvas.addEventListener("wheel",e=>{e.preventDefault();state.zoom=Math.max(.3,Math.min(5,state.zoom*Math.exp(-e.deltaY*.001)))},{passive:false});
window.addEventListener("resize",fit);
fit();activate(0);requestAnimationFrame(render);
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
    parser.add_argument("--spz", default="data/sample.spz")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--spacing", type=float, default=.30)
    parser.add_argument("--spz-max-points", type=int, default=30_000)
    parser.add_argument("--spz-cluster-bins", type=int, default=2)
    parser.add_argument("--display-max-points", type=int, default=30_000)
    parser.add_argument("--output-json", default="results/cluster-report-results.json")
    parser.add_argument("--output-html", default="viewer/cluster-report.html")
    args = parser.parse_args()
    bundle = build_report(
        args.spz, args.device, args.seed, args.spacing,
        args.spz_max_points, args.spz_cluster_bins, args.display_max_points,
    )
    for scene in bundle["scenes"]:
        print(
            f"{scene['label']}: {scene['gaussians']} Gaussians, "
            f"{scene['clusterCount']} clusters, 表示 {scene['displayed']}点"
        )
    json_path, html_path = write_report(bundle, args.output_json, args.output_html)
    print(f"Results -> {json_path}; report -> {html_path}")


if __name__ == "__main__":
    main()
