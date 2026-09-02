"""Bayesian simulation-parameter estimation via HMC on the differentiable
3DGS Soft Hit forward model, with AcoustiX impulse responses as observations.

The AcoustiX ``matched`` runs (analytic meshes, deterministic settings) act
as measured IRs ``y``. The 3DGS path geometry (lengths, reflection orders,
arrival times, soft-hit cover terms) is computed once and frozen; the
per-path band gains are then re-parameterized analytically as

    g_pb(theta) = s * base_pb * rho_b^{k_p} * exp(-alpha * L_p)

where ``base_pb = 1/(4 pi L_p)`` is the ideal specular amplitude on the
frozen 3DGS geometry (the scan-faithful cover factor is excluded to match
AcoustiX's amplitude model), ``rho_b`` the per-band amplitude
reflectivity, ``alpha`` the air absorption and ``s`` a global scale that
absorbs the engines' source-gain conventions. RIR synthesis stays on the
AcoustiX-matched kernels (acoustix-sinc excitation, acoustix fractional
delay), so the whole map ``theta -> RIR`` is differentiable and a
Hamiltonian Monte Carlo sampler (plain torch: leapfrog + dual-averaging
step size + diagonal mass adaptation) explores the posterior

    y ~ Normal(RIR(theta), sigma^2 I)

jointly over rho (6 bands), alpha, s and the noise scale sigma.

Every scene is estimated in two variants: specular-only image sources
(variant A) and additionally the stochastic scattering-ray diffuse paths
(variant B, ``diffuse_enabled=True``). Diffuse paths keep their traced
stochastic factor ``b_pb`` (Lambertian rain, ray solid angle, split
fractions, frozen +-1 signs) with the generation-time reflectivity and air
absorption divided out, so the same ``rho_b^{k_p} exp(-alpha L_p)``
parameterization applies: under a fixed specular:diffuse energy-split
ratio, every reflected-energy factor scales with ``rho_b^2``, hence the
diffuse path amplitude scales with ``rho_b^{k_p}`` exactly.

Because the synthesis pipeline is linear in the per-path band gains and
the geometry is frozen, the whole paths-by-frequency pass is precomputed
into order/band/Chebyshev-node spectra; ``exp(-alpha L_p)`` is the only
non-separable factor and is Chebyshev-interpolated over the frozen length
range, making each posterior-gradient evaluation independent of the path
count (thousands of diffuse paths run as fast as dozens of specular ones).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..benchmark.hmc_estimation import build_report
from ..core.rooms import THIN_PILLAR_ROOM_IDS

REPORT_TEMPLATE = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HMCシミュレーションパラメータ推定</title>
<style>
:root{color-scheme:dark;--bg:#07110f;--panel:#0d1b18;--line:#26453d;--text:#e7f4ef;--muted:#9cb7ae;--cyan:#5de2c2;--amber:#ffbe5c;--pink:#ff7795}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#15352c 0,transparent 35%),var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:40px 24px 64px}a{color:var(--cyan)}
h1{font-size:clamp(26px,4.5vw,44px);line-height:1.05;margin:8px 0 12px;letter-spacing:-.04em}
h2{font-size:clamp(18px,2.6vw,26px);margin:48px 0 6px;letter-spacing:-.02em}
.eyebrow{color:var(--cyan);font-weight:700;letter-spacing:.16em;text-transform:uppercase;font-size:12px}
.lead,.desc{max-width:900px;color:var(--muted);font-size:15px}
.desc{font-size:13px;margin:0 0 12px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:10px 0 12px}
.charts.wide{grid-template-columns:repeat(auto-fit,minmax(420px,1fr))}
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
.note{color:var(--muted);font-size:13px;max-width:900px;margin-top:20px}
.report-nav{margin:2px 0 0;font-size:13px;color:var(--muted)}.report-nav a{color:var(--cyan)}.report-nav b{color:var(--text);font-weight:600}
.method{background:color-mix(in srgb,var(--panel) 80%,transparent);border:1px solid var(--line);border-radius:16px;padding:8px 22px 18px;margin:26px 0 8px;max-width:980px}
.method h2{margin:14px 0 4px;font-size:20px}
.method h3{margin:18px 0 2px;font-size:14px;color:var(--cyan)}
.method p{color:var(--muted);font-size:13.5px;max-width:920px;margin:6px 0}
.method mjx-container{color:var(--text)}
.method mjx-container[display="true"]{margin:10px 0!important;overflow-x:auto;overflow-y:hidden}
.method figure{margin:14px 0;background:#0a1714;border:1px solid var(--line);border-radius:12px;padding:12px}
.method figure svg{width:100%;height:auto;display:block}
.method figcaption{margin-top:6px;font-size:12px;color:var(--muted)}
.method figcaption b{color:var(--text)}
.scene-h{font-size:clamp(16px,2.4vw,23px);margin:36px 0 4px;letter-spacing:-.02em;color:var(--text)}
.chsub{margin:22px 0 6px;font-size:16px;color:var(--text)}
.chsetup{background:color-mix(in srgb,var(--panel) 70%,transparent);border:1px solid var(--line);border-radius:12px;padding:12px 16px;max-width:1080px}
details.variants{margin:26px 0;border:1px solid var(--line);border-radius:14px;padding:6px 16px;background:color-mix(in srgb,var(--panel) 60%,transparent)}
details.variants>summary{cursor:pointer;color:var(--cyan);font-weight:600;font-size:15px;padding:8px 0}
details.variants[open]>summary{border-bottom:1px solid var(--line);margin-bottom:8px}
.symbols{margin-top:8px}
.symbols td,.symbols th{text-align:left;font-size:12.5px}
.symbols td:nth-child(3),.symbols th:nth-child(3){text-align:right;white-space:nowrap}
.symbols td.group{color:var(--cyan);font-weight:700;padding-top:12px;border-bottom-color:var(--line)}
details.guide{margin:18px 0;border:1px solid var(--line);border-radius:14px;padding:6px 18px;background:color-mix(in srgb,var(--panel) 70%,transparent)}
details.guide>summary{cursor:pointer;color:var(--cyan);font-weight:700;font-size:15px;padding:8px 0}
details.guide[open]>summary{border-bottom:1px solid var(--line);margin-bottom:8px}
details.guide h3{margin:12px 0 4px;font-size:14px;color:var(--cyan)}
details.guide p,details.guide li{color:var(--muted);font-size:13.5px;line-height:1.7}
details.guide ul{margin:6px 0 12px;padding-left:20px}
details.guide b{color:var(--text)}
</style></head><body><main>
<p class="eyebrow">Surface-Aligned Gaussian Soft Hit</p>
<h1>HMCシミュレーションパラメータ推定</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <a href="density-report.html">密度・透過率</a> / <a href="ablation-report.html">アブレーション</a> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング</a> / <a href="receiver-report.html">受音伝達関数</a> / <a href="music-report.html">MUSIC定位</a> / <a href="mesh-comparison.html">メッシュ再構成</a> / <b>HMC推定</b> / <a href="hmc-alg-report.html">HMC手法詳細</a></p>
<p class="lead">帯域別の材料（反射エネルギー率 R_b・拡散配分率 d_b）・空気吸収 α・スケール s・ノイズ σ を、3DGS Soft Hit の微分可能なRIR合成を順モデルとして HMC と勾配較正（MAP）で推定する<b>3つの実験</b>のレポート。<a href="#exp1"><b>実験1（合成自己検証・5室）</b></a>は観測を順モデル自身から生成した統制条件で、推定器が真値を回復することを確認する。その検証済みの推定器を<a href="#exp2"><b>実験2（AcoustiX観測・同じ5室）</b></a>で実エンジンの観測に適用し、クロスエンジンで材料を推定する。<a href="#exp3"><b>実験3（細柱の森・半径スイープ10室）</b></a>は同じ推定を複雑シーンへ拡張し、当てはまりと安定性の限界を調べる。推定手法・変種A/B・ハイパーパラメータは全実験共通で、各章冒頭に実験設定を記載。手法の数式・図・記号一覧は<a href="hmc-alg-report.html"><b>手法詳細ページ</b></a>を参照。</p>

<details class="guide"><summary>図表の見方（全実験共通）</summary>
<ul><li><b>変種比較表</b> — 行＝シーン。ρ̄ は6帯域のρ事後平均の平均（±は帯域平均SD）。残差A/B（IR全長の相対L2、小さいほど良）、ρ̄A/B（設定値に近いほど良）、Δρ̄、α、σ。</li><li><b>帯域別ρ図</b> — 横軸: 6帯域（125–4k Hz）、縦軸: ρの事後平均±SD（エラーバー）。シアン＝変種A、紫＝変種B、赤破線＝設定値。</li><li><b>IR包絡（シーン別）</b> — 横軸: 時間ms、縦軸: 正規化包絡。琥珀＝観測、青＝勾配較正の再構成、シアン＝事後平均の再構成。<b>重なるほど当てはまりが良い</b>。</li><li><b>パラメータ表</b> — 設定値 / 勾配較正(MAP) / HMC事後平均 / |設定値−較正| / |設定値−事後平均| / SD / 90%区間 / ESS / |較正−事後平均|/SD（≪1なら両推定が一致）。</li><li><b>ヒストグラム</b> — 横軸: パラメータ値、縦軸: 頻度。<b>白実線＝事後平均、赤破線＝設定値、青破線＝較正(MAP)</b>。分布の幅＝不確かさ。</li><li><b>トレース</b> — 横軸: 標本番号（間引き表示）、縦軸: 値。素早く上下していれば混合良好、ゆっくり漂う場合はESSが低い（変種Aの d_b・α は識別不能ゆえ低ESSが仕様 — <a href="hmc-alg-report.html">手法詳細ページ</a> §2b・図2）。</li></ul>
</details>
<div id="chapters"></div>
<p class="note" id="footNote"></p>
</main>
<script>
"use strict";
const data=__DATA__;
const cfg=data.config;
const COL={obs:"#ffbe5c",model:"#5de2c2",truth:"#ff7795",diffuse:"#c98bff",map:"#7fb8ff"};
document.getElementById("footNote").textContent=
 `事後分布の赤縦破線は設定値（真値）、青破線は勾配較正（MAP）。ESSはGeyer初期正値系列による有効サンプル数。残差はIR全長の相対L2。変種A（鏡面のみ）の拡散配分 d_b は識別不能で事前分布に支配される（手法詳細ページ §1・§2b 参照）。このため変種Aでは d_b（と尾根に沿って交換する α）のESSが1桁まで落ちるが、識別可能な ρ_b・s・σ のESSは十分であり、事後平均のρは較正（尾根上で停滞しやすい）より安定する。ρの帯域差はAcoustiXのFresnel反射（入射角・周波数依存）を角度非依存の帯域反射率で近似した実効値を表す。変種Bの拡散経路は凍結された確率的幾何係数上で材料係数を再パラメータ化したもの（手法詳細ページ §1・§4 参照）。`;
function svgEl(t,a,x){const e=document.createElementNS("http://www.w3.org/2000/svg",t);for(const k in a)e.setAttribute(k,a[k]);if(x!=null)e.textContent=x;return e}
function frame(svg,W,H,pad,x0,x1,y0,y1,xfmt){
 svg.setAttribute("viewBox",`0 0 ${W} ${H}`);
 const sx=v=>pad.l+(v-x0)/(x1-x0)*(W-pad.l-pad.r);
 const sy=v=>H-pad.b-(v-y0)/(y1-y0)*(H-pad.t-pad.b);
 svg.append(svgEl("line",{x1:pad.l,y1:H-pad.b,x2:W-pad.r,y2:H-pad.b,class:"axis-line"}));
 for(let i=0;i<=2;i++){const v=x0+(x1-x0)*i/2;svg.append(svgEl("text",{x:sx(v),y:H-pad.b+12,class:"tick","text-anchor":"middle"},(xfmt||(u=>u.toPrecision(3)))(v)))}
 return{sx,sy,add:(t,a,x)=>{const e=svgEl(t,a,x);svg.append(e);return e}};
}
function histChart(el,param){
 const svg=svgEl("svg",{});el.append(svg);
 const e=param.hist.edges,c=param.hist.counts,peak=Math.max(...c,1);
 const f=frame(svg,260,150,{l:6,r:6,t:8,b:20},e[0],e[e.length-1],0,peak*1.05);
 for(let i=0;i<c.length;i++){
  const x=f.sx(e[i]),w=f.sx(e[i+1])-x;
  svg.append(svgEl("rect",{x:x+.3,y:f.sy(c[i]),width:Math.max(.5,w-.6),height:f.sy(0)-f.sy(c[i]),fill:COL.model,opacity:.75}));
 }
 if(param.trueValue!=null&&param.trueValue>=e[0]&&param.trueValue<=e[e.length-1])
  f.add("line",{x1:f.sx(param.trueValue),y1:f.sy(0),x2:f.sx(param.trueValue),y2:f.sy(peak*1.02),stroke:COL.truth,"stroke-width":1.6,"stroke-dasharray":"4 3"});
 if(param.map!=null&&param.map>=e[0]&&param.map<=e[e.length-1])
  f.add("line",{x1:f.sx(param.map),y1:f.sy(0),x2:f.sx(param.map),y2:f.sy(peak*1.02),stroke:COL.map,"stroke-width":1.6,"stroke-dasharray":"2 3"});
 if(param.mean>=e[0]&&param.mean<=e[e.length-1])
  f.add("line",{x1:f.sx(param.mean),y1:f.sy(0),x2:f.sx(param.mean),y2:f.sy(peak*1.02),stroke:"#eafff7","stroke-width":1.4});
}
function traceChart(el,param){
 const svg=svgEl("svg",{});el.append(svg);
 const t=param.trace,lo=Math.min(...t),hi=Math.max(...t);
 const f=frame(svg,260,90,{l:6,r:6,t:6,b:14},0,t.length-1,lo,hi===lo?lo+1e-9:hi,v=>"");
 let d="";t.forEach((v,i)=>{d+=(i?"L":"M")+f.sx(i).toFixed(1)+" "+f.sy(v).toFixed(1)});
 f.add("path",{d,fill:"none",stroke:COL.model,"stroke-width":1});
 if(param.trueValue!=null)f.add("line",{x1:f.sx(0),y1:f.sy(param.trueValue),x2:f.sx(t.length-1),y2:f.sy(param.trueValue),stroke:COL.truth,"stroke-width":1,"stroke-dasharray":"4 3"});
 if(param.map!=null&&param.map>=lo&&param.map<=hi)f.add("line",{x1:f.sx(0),y1:f.sy(param.map),x2:f.sx(t.length-1),y2:f.sy(param.map),stroke:COL.map,"stroke-width":1,"stroke-dasharray":"2 3"});
}
function waveChart(el,scene){
 const svg=svgEl("svg",{});el.append(svg);
 const f=frame(svg,520,240,{l:10,r:8,t:8,b:20},0,Math.max(...scene.wave.observed.map(p=>p.t)),-1.05,1.05,v=>v.toFixed(0)+" ms");
 for(const[key,color]of[["observed",COL.obs],["calibrated",COL.map],["model",COL.model]]){
  const env=scene.wave[key];
  if(!env)continue;
  let d="";
  env.forEach((p,i)=>{d+=(i?"L":"M")+f.sx(p.t).toFixed(1)+" "+f.sy(p.hi).toFixed(1)});
  for(let i=env.length-1;i>=0;i--)d+="L"+f.sx(env[i].t).toFixed(1)+" "+f.sy(env[i].lo).toFixed(1);
  f.add("path",{d:d+"Z",fill:color,opacity:.4});
 }
}
function bandChart(el,pair){
 const svg=svgEl("svg",{});el.append(svg);
 const series=[["specular",COL.model],["diffuse",COL.diffuse]].filter(([k])=>pair[k]);
 const pts=series.flatMap(([k])=>pair[k].params.slice(0,6).flatMap(p=>[p.mean-p.std,p.mean+p.std,p.trueValue].filter(v=>v!=null)));
 const lo=Math.min(...pts),hi=Math.max(...pts),padY=(hi-lo||.02)*.15;
 const f=frame(svg,300,170,{l:34,r:8,t:10,b:22},-.5,5.5,lo-padY,hi+padY,v=>"");
 const bandNames=["125","250","500","1k","2k","4k"];
 bandNames.forEach((n,i)=>svg.append(svgEl("text",{x:f.sx(i),y:160,class:"tick","text-anchor":"middle"},n)));
 for(let g=0;g<=3;g++){const v=lo-padY+(hi-lo+2*padY)*g/3;
  f.add("line",{x1:f.sx(-.5),y1:f.sy(v),x2:f.sx(5.5),y2:f.sy(v),class:"gridline"});
  f.add("text",{x:30,y:f.sy(v)+3,class:"tick","text-anchor":"end"},v.toFixed(3));}
 const truth=(pair.specular||pair.diffuse).params.slice(0,6).map(p=>p.trueValue);
 if(truth.every(v=>v!=null)){
  let d="";truth.forEach((v,i)=>{d+=(i?"L":"M")+f.sx(i).toFixed(1)+" "+f.sy(v).toFixed(1)});
  f.add("path",{d,fill:"none",stroke:COL.truth,"stroke-width":1.4,"stroke-dasharray":"4 3"});
 }
 for(const[key,color]of series){
  const dx=key==="diffuse"?4:-4;
  const rho=pair[key].params.slice(0,6);
  let d="";rho.forEach((p,i)=>{d+=(i?"L":"M")+(f.sx(i)+dx).toFixed(1)+" "+f.sy(p.mean).toFixed(1)});
  f.add("path",{d,fill:"none",stroke:color,"stroke-width":1.4,opacity:.9});
  rho.forEach((p,i)=>{
   f.add("line",{x1:f.sx(i)+dx,y1:f.sy(p.mean-p.std),x2:f.sx(i)+dx,y2:f.sy(p.mean+p.std),stroke:color,"stroke-width":1.2});
   f.add("circle",{cx:f.sx(i)+dx,cy:f.sy(p.mean),r:2.4,fill:color});
  });
 }
}
const CHAPTERS=[
 {title:"実験1: 合成自己検証（5室 × 変種A/B）",
  test:s=>(s.baseId||"").startsWith("synthetic-"),
  setup:`<b>実験設定</b> — 観測 y は<b>3DGS順モデル自身の出力に雑音を加えた合成IR</b>: 帯域別の材料真値（実効ρ: 125 Hzの0.90 → 4 kHzの0.78、拡散配分 d=1/9）・α=1e-4・s=1 で順モデルを評価し、ピーク比1%のガウス雑音（＝σの設定値）を加える。シーンは5室（長方形・L字・円柱付きL字・薄板スクリーン・球面。点間隔0.30 m・最大3次反射）で、各室を変種A（鏡面のみ）と変種B（＋確率的散乱レイ${cfg.diffuse?cfg.diffuse.rays:2048}本の拡散）で推定する。観測と順モデルが同一の<b>統制条件</b>なので、推定器が正しければ全パラメータが設定値を回復するはず。<b>共通の推定設定</b>: HMC warmup ${cfg.hmc.warmup}＋本サンプル ${cfg.hmc.samples}・leapfrog≤${cfg.hmc.leapfrog}・目標受理0.8、勾配較正 Adam 1000ステップ（lr 0.05、HMC初期値兼ベースライン）、パラメータ15次元。`,
  collapsed:false},
 {title:"実験2: AcoustiX観測での材料推定（5室 × 変種A/B）",
  test:s=>!(s.baseId||"").startsWith("synthetic-")&&!(s.baseId||"").startsWith("thin-pillar"),
  setup:`<b>実験設定</b> — 観測 y は順モデルの外にある実エンジン <b>AcoustiX（解析メッシュ・一致条件: 最大3次・決定的・散乱/ノイズ無し）のIR</b>。実験1と同じ5室（長方形・L字・円柱付きL字・薄板スクリーン・球面）を変種A/Bで推定する。材料の設定値は実効反射率 ρ=√0.72≈0.849（R=0.72、d=0）・α=1e-4 だが、両エンジンの残る系統差（励振カーネル・Fresnel反射の入射角依存）は s と σ が吸収するため、ρ_b は<b>実効値</b>として読む。変種Bは観測に存在しない拡散尾部をモデル側だけが持つ設定で、事後が d_b→0 を正しく識別できるかの診断を兼ねる。推定設定は<a href="#exp1">実験1</a>と共通。`,
  collapsed:false},
 {title:"実験3: 細柱の森・半径スイープ（10室 × 変種A/B）",
  test:s=>(s.baseId||"").startsWith("thin-pillar"),
  setup:`<b>実験設定</b> — 観測は<a href="#exp2">実験2</a>と同じAcoustiX一致条件のIR。シーンはL字室に29本の細柱（千鳥配置）を立てた<b>細柱の森</b>で、柱半径のみ r=0.15→0.06 m（0.01 m刻み、10室）を変え、各室を変種A/Bで推定する（計20ラン）。壁8＋柱29×6セクタ＝182クラスタの複雑シーンでは両エンジンの経路構造差が大きくなるため、残差・受理率・推定の安定性が半径とともにどう変わるかを見る。推定設定は<a href="#exp1">実験1</a>と共通。シーン数が多いため帯域別ρ図とシーン別詳細はトグル内。`,
  collapsed:true},
];
// サブ実験番号: 章内の初出順に 実験N-M を割り当て、ラベルの旧採番を置換
const expOf=s=>(s.baseId||"").startsWith("synthetic-")?0:((s.baseId||"").startsWith("thin-pillar")?2:1);
{
 const counters=[0,0,0],subNum=new Map();
 for(const s of data.scenes){
  if(!subNum.has(s.baseId)){counters[expOf(s)]+=1;subNum.set(s.baseId,counters[expOf(s)]);}
  const n=subNum.get(s.baseId);
  s.expId=`exp${expOf(s)+1}-${n}`;
  s.label=s.label.replace(/^[^)]*\)\s*/,`実験${expOf(s)+1}-${n}) `);
 }
}
const groups=new Map();
for(const s of data.scenes){
 if(!groups.has(s.baseId))groups.set(s.baseId,{});
 groups.get(s.baseId)[s.variant||"specular"]=s;
}
const rhoBar=s=>{const r=s.params.slice(0,6);return{mean:r.reduce((a,p)=>a+p.mean,0)/6,std:r.reduce((a,p)=>a+p.std,0)/6}};
const get=(s,n)=>s.params.find(p=>p.name===n);
const rowHtml=p=>{
 const a=rhoBar(p.specular),b=rhoBar(p.diffuse);
 const name=p.specular.label.replace(/〔.*$/,"");
 return`<tr><td><a href="#${p.specular.expId}a">${name}</a></td>
  <td>${p.specular.paths}</td><td>${p.diffuse.specularPaths}+${p.diffuse.diffusePaths}</td>
  <td>${p.specular.residualAtPosteriorMean}</td><td>${p.diffuse.residualAtPosteriorMean}</td>
  <td>${a.mean.toPrecision(4)}±${a.std.toPrecision(2)}</td><td>${b.mean.toPrecision(4)}±${b.std.toPrecision(2)}</td>
  <td>${(b.mean-a.mean>=0?"+":"")+(b.mean-a.mean).toFixed(4)}</td>
  <td>${get(p.specular,"alpha").mean.toPrecision(3)}</td><td>${get(p.diffuse,"alpha").mean.toPrecision(3)}</td>
  <td>${get(p.specular,"sigma").mean.toPrecision(3)}</td><td>${get(p.diffuse,"sigma").mean.toPrecision(3)}</td></tr>`;
};
const headHtml=`<tr><th>シーン</th><th>経路数 A</th><th>経路数 B（鏡面+拡散）</th><th>残差 A</th><th>残差 B</th><th>ρ̄ A</th><th>ρ̄ B</th><th>Δρ̄ (B−A)</th><th>α A</th><th>α B</th><th>σ A</th><th>σ B</th></tr>`;
const addCharts=(container,list)=>{
 for(const p of list){
  const wrap=document.createElement("div");wrap.className="chart-wrap";
  wrap.innerHTML=`<h3>${p.specular.label.replace(/〔.*$/,"")} — 帯域別 ρ 事後平均±SD</h3>`;
  container.append(wrap);
  bandChart(wrap,p);
 }
};
function buildScene(scene){
 const sec=document.createElement("section");
 const fmtSig=(v,d=4)=>v==null?"—":Number(v).toPrecision(d);
 sec.id=`${scene.expId}${scene.variant==="diffuse"?"b":"a"}`;
 sec.innerHTML=`<h3 class="scene-h">${scene.label}</h3>
 <p class="desc">${scene.description} — 観測: ${scene.observation}、3DGS経路 ${scene.diffusePaths?`${scene.paths}本（鏡面${scene.specularPaths}+拡散${scene.diffusePaths}）`:`${scene.paths}本`}（幾何固定）。HMC受理率 ${scene.acceptance}、ステップ ${scene.stepSize}。相対残差: 設定値 ${scene.residualAtConfigured} → 勾配較正(MAP) ${scene.residualAtCalibration??"—"} → 事後平均 ${scene.residualAtPosteriorMean}。</p>
 <div class="legend"><span><i style="background:${COL.obs}"></i>観測</span><span><i style="background:${COL.model}"></i>HMC事後平均の再構成 / 事後分布</span><span><i style="background:${COL.map}"></i>勾配較正（MAP）の再構成 / 点推定</span><span><i style="background:${COL.truth}"></i>設定値（真値）</span></div>
 <div class="charts wide"><div class="chart-wrap"><h3>IR包絡: 観測 vs 勾配較正（MAP） vs 事後平均再構成（正規化）</h3></div></div>
 <div class="table-wrap"><table><thead><tr><th>パラメータ</th><th>設定値</th><th>勾配較正(MAP)</th><th>HMC事後平均</th><th>|設定値−較正|</th><th>|設定値−事後平均|</th><th>SD</th><th>90%区間</th><th>ESS</th><th>|較正−事後平均|/SD</th></tr></thead><tbody>${
  scene.params.map(p=>`<tr><td>${p.label}</td><td>${p.trueValue==null?"—":fmtSig(p.trueValue)}</td><td style="color:${COL.map}">${p.map==null?"—":fmtSig(p.map)}</td><td>${fmtSig(p.mean)}</td><td>${p.trueValue==null||p.map==null?"—":fmtSig(Math.abs(p.trueValue-p.map),3)}</td><td>${p.trueValue==null?"—":fmtSig(Math.abs(p.trueValue-p.mean),3)}</td><td>${fmtSig(p.std,3)}</td><td>[${fmtSig(p.q05)}, ${fmtSig(p.q95)}]</td><td>${p.ess}</td><td>${p.map==null?"—":(Math.abs(p.map-p.mean)/Math.max(p.std,1e-12)).toFixed(2)}</td></tr>`).join("")
 }</tbody></table></div>
 <h4 style="margin:18px 0 4px;font-size:14px;color:var(--muted);font-weight:600">事後分布（ヒストグラム）と トレース ｜ 縦線 — <span style="color:#eafff7">白実線: 事後平均</span> / <span style="color:#ff7795">赤破線: 設定値</span> / <span style="color:#7fb8ff">青破線: 勾配較正(MAP)</span></h4>
 <div class="charts hists"></div>`;
 waveChart(sec.querySelector(".charts.wide .chart-wrap"),scene);
 const holder=sec.querySelector(".charts.hists");
 for(const p of scene.params){
  const wrap=document.createElement("div");wrap.className="chart-wrap";
  wrap.innerHTML=`<h3>${p.label} — <span style="color:#eafff7">平均 ${Number(p.mean).toPrecision(4)}</span>${p.trueValue==null?"":` / <span style="color:${COL.truth}">設定値 ${Number(p.trueValue).toPrecision(4)}</span>`}${p.map==null?"":` / <span style="color:${COL.map}">較正 ${Number(p.map).toPrecision(4)}</span>`}</h3>`;
  holder.append(wrap);
  histChart(wrap,p);
  traceChart(wrap,p);
 }
 return sec;
}
const chaptersRoot=document.getElementById("chapters");
CHAPTERS.forEach((ch,ci)=>{
 const scenes=data.scenes.filter(ch.test);
 if(!scenes.length)return;
 const chap=document.createElement("section");
 chap.id=`exp${ci+1}`;
 chap.innerHTML=`<h2>${ch.title}</h2><p class="desc chsetup">${ch.setup}</p>`;
 chaptersRoot.append(chap);
 const ids=[...new Set(scenes.map(s=>s.baseId))];
 const pairs=ids.map(id=>groups.get(id)).filter(p=>p&&p.specular&&p.diffuse);
 if(pairs.length){
  const cmp=document.createElement("div");
  cmp.innerHTML=`<h3 class="chsub">変種比較（A: 鏡面のみ vs B: ＋拡散反射）</h3>
  <div class="table-wrap"><table><thead>${headHtml}</thead><tbody>${pairs.map(rowHtml).join("")}</tbody></table></div>
  <div class="legend"><span><i style="background:${COL.model}"></i>A: 鏡面のみ</span><span><i style="background:${COL.diffuse}"></i>B: ＋拡散反射</span><span><i style="background:${COL.truth}"></i>設定値（真値）</span></div>`;
  chap.append(cmp);
  if(ch.collapsed){
   const det=document.createElement("details");det.className="variants";
   det.innerHTML=`<summary>帯域別 ρ 図（${pairs.length}室）を表示/非表示</summary><div class="charts"></div>`;
   chap.append(det);
   addCharts(det.querySelector(".charts"),pairs);
  }else{
   const host=document.createElement("div");host.className="charts";
   chap.append(host);
   addCharts(host,pairs);
  }
 }
 let sceneHost=chap;
 if(ch.collapsed){
  const det=document.createElement("details");det.className="variants";
  det.innerHTML=`<summary>シーン別詳細（${scenes.length}セクション）を表示/非表示</summary>`;
  chap.append(det);sceneHost=det;
 }else{
  const h=document.createElement("h3");h.className="chsub";h.textContent="シーン別詳細";
  chap.append(h);
 }
 for(const scene of scenes)sceneHost.append(buildScene(scene));
});
// アンカー遷移時に、閉じた<details>内のターゲットを自動展開してスクロール
function revealHash(){
 const id=decodeURIComponent(location.hash.slice(1));
 if(!id)return;
 const el=document.getElementById(id);
 if(!el)return;
 for(let n=el;n;n=n.parentElement)if(n.tagName==="DETAILS")n.open=true;
 el.scrollIntoView({block:"start"});
}
window.addEventListener("hashchange",revealHash);
revealHash();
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
    parser.add_argument("--acoustix-json", default="results/acoustix-room-results.json")
    parser.add_argument("--scenes", nargs="+",
                        default=[
                            "synthetic-rectangle", "synthetic-combined-rectangles",
                            "synthetic-cylinder-room", "synthetic-baffle-room",
                            "synthetic-sphere",
                            "rectangle", "combined-rectangles",
                            "cylinder-room", "baffle-room", "sphere",
                            *THIN_PILLAR_ROOM_IDS,
                        ])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--spacing", type=float, default=.30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-order", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--leapfrog", type=int, default=24)
    parser.add_argument("--variants", nargs="+", default=["specular", "diffuse"],
                        choices=("specular", "diffuse"),
                        help="推定する順モデル変種（A:鏡面のみ / B:＋拡散反射）")
    parser.add_argument("--diffuse-rays", type=int, default=2048)
    parser.add_argument("--diffuse-max-bounces", type=int, default=4)
    parser.add_argument("--output-json", default="results/hmc-report-results.json")
    parser.add_argument("--output-html", default="viewer/hmc-report.html")
    args = parser.parse_args()
    bundle = build_report(
        args.acoustix_json, tuple(args.scenes), args.device, args.spacing,
        args.seed, args.max_order, args.warmup, args.samples, args.leapfrog,
        tuple(args.variants), args.diffuse_rays, args.diffuse_max_bounces,
    )
    json_path, html_path = write_report(bundle, args.output_json, args.output_html)
    print(f"Results -> {json_path}; report -> {html_path}")


if __name__ == "__main__":
    main()
