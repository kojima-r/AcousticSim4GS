"""Compare 3DGS Soft Hit impulse responses against AcoustiX (Sionna RT).

Reads the AcoustiX result JSON produced by ``tools/acoustix_rooms.py``
(schema v4: per room a ``matched`` run with aligned conditions and a
``standard`` run with the stock AcoustiX configuration, plus a receiver
distance sweep measured at several bearings per distance with per-order
arrival times), recomputes the 3DGS path-based impulse responses for the
same three rooms in two settings — the aligned baseline (max_order 3) and
a high-fidelity setting whose reflection order is chosen per room so the
path count is comparable to the AcoustiX standard run — and writes a JSON
summary plus a standalone HTML report with waveforms, Schroeder decay,
RT60/C50/C80, octave-band energies, smoothed spectra, TOA correspondence,
and per-reflection-order distance vs time-of-flight plots (orders 0-3,
matching the aligned simulation settings).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..benchmark.acoustix_comparison import run_comparison
from ..core.simulator import MAX_REFLECTION_ORDER

REPORT_TEMPLATE = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>3DGS Soft Hit × AcoustiX 比較レポート</title>
<style>
:root{color-scheme:dark;--bg:#07110f;--panel:#0d1b18;--line:#26453d;--text:#e7f4ef;--muted:#9cb7ae;--cyan:#5de2c2;--amber:#ffbe5c;--pink:#ff7795}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#15352c 0,transparent 35%),var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:48px 24px 72px}a{color:var(--cyan)}
h1{font-size:clamp(28px,5vw,52px);line-height:1.05;margin:10px 0 16px;letter-spacing:-.04em}
h2{font-size:clamp(20px,3vw,30px);margin:56px 0 8px;letter-spacing:-.02em}
.eyebrow{color:var(--cyan);font-weight:700;letter-spacing:.16em;text-transform:uppercase}
.lead,.room-desc{max-width:860px;color:var(--muted);font-size:16px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px;margin:20px 0 14px}
#tof-charts{grid-template-columns:repeat(auto-fit,minmax(460px,1fr))}
.chart-wrap,.table-wrap{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:18px;padding:18px}
.chart-wrap h3{margin:0 0 8px;font-size:14px;color:var(--muted);font-weight:600}
svg{width:100%;height:auto;display:block}
.axis-line{stroke:#547068;stroke-width:1}.gridline{stroke:#1e3832;stroke-width:1}
.tick{fill:#8ca89f;font-size:11px}
.series{fill:none;stroke-width:1.6;stroke-linejoin:round}
.legend{display:flex;gap:18px;flex-wrap:wrap;margin:14px 0 6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.table-wrap{overflow:auto;margin-top:6px}
table{border-collapse:collapse;width:100%;min-width:640px}
th,td{text-align:right;padding:8px 11px;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-size:11px;text-transform:uppercase}
.note{margin-top:34px;color:var(--muted)}
@media(max-width:700px){main{padding:30px 14px}}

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
<div class="eyebrow">AcousticSim4GS × AcoustiX</div>
<h1>3DGS Soft Hit と<br>AcoustiXのIR比較</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <a href="density-report.html">密度・透過率</a> / <a href="ablation-report.html">アブレーション</a> / <b>AcoustiX比較</b> / <a href="cluster-report.html">クラスタリング</a> / <a href="receiver-report.html">受音伝達関数</a> / <a href="music-report.html">MUSIC定位</a> / <a href="mesh-comparison.html">メッシュ再構成</a> / <a href="hmc-report.html">HMC推定</a> / <a href="hmc-alg-report.html">HMC手法詳細</a></p>
<p class="lead">同一形状の3室（長方形・L字・球面）・同一音源/受音点・同等材料（振幅反射率 <span id="refl"></span>）で、3DGS Surface-Aligned Gaussian Soft Hit方式のImpulse Responseと、メッシュ幾何を用いる音響レイトレーシングシミュレータ <b>AcoustiX</b>（Sionna RTベース、NeurIPS'24 AVR）を比較した。各エンジン2条件の計4系列: 3DGSは<b>基準</b>（最大3次反射・鏡面のみ）と<b>高精細</b>（部屋別に反射次数を引き上げて画像法を列挙し、さらに確率的散乱レイによる拡散反射を加えた設定。各室の表「最大反射次数」参照）、AcoustiXは<b>一致条件</b>（3DGS基準と同じ最大3次反射・音速343 m/s・散乱/ノイズ無効）と<b>標準設定</b>（AcoustiX既定のmax_depth 10・50kレイ・散乱/ノイズ/反射符号ランダム化・音速343.8 m/s。IR長のみ0.5 sに延長）。波形・減衰・スペクトルは各系列のピークで正規化。</p>
<details class="guide" open><summary>実験設定と結果の見方</summary>
<h3>実験設定</h3><p>全室で音源・受音点・材料（振幅反射率0.849）・IR合成カーネル（励振テンプレート・端数遅延処理）を両エンジンで一致させ、各室4系列を比較する: <b>3DGS基準</b>（最大3次・鏡面のみ）↔ <b>AcoustiX一致条件</b>（同じ3次・決定的）が厳密比較、<b>3DGS高精細</b>（部屋別に次数引き上げ＋散乱レイ2048本の拡散）↔ <b>AcoustiX標準設定</b>（max_depth 10・散乱/ノイズあり）が実用比較。詳細条件はページ末尾の「条件」を参照。細柱の森10室は下部のトグル内。</p>
<h3>結果の見方</h3><ul><li><b>Impulse Response（包絡）</b> — 横軸: 時間ms（0–150）、縦軸: ±正規化振幅の包絡。色＝4系列。<b>立ち上がり位置＝到達時刻(TOA)、後半の密度＝残響</b>。系列が重なるほど一致。</li><li><b>Schroederエネルギー減衰</b> — 横軸: 時間ms、縦軸: 残エネルギーdB。<b>直線部分の傾き＝残響の速さ</b>（急なほど短い残響）。低いところで折れて平らになるのは経路打ち切り／ノイズ床。</li><li><b>スペクトル</b> — 横軸: 周波数Hz（対数）、縦軸: dB（1/6オクターブ平滑、ピーク基準）。系列間の形の差が合成モデルの差。</li><li><b>帯域エネルギー</b> — 横軸: 6帯域（125–4000 Hz）、縦軸: dB（最大帯域基準）。</li><li><b>TOA対応（散布図）</b> — 横軸: 3DGSの経路到達時刻ms、縦軸: AcoustiXの最近傍到達時刻ms。<b>対角線上＝一致</b>（許容差1 ms）。下端の白点＝対応が見つからなかった3DGS経路。</li><li><b>距離スイープ</b> — 横軸: 音源-受音点距離m、縦軸: 反射次数別の最早到達時刻ms。両エンジンの線が重なれば幾何が一致。</li><li><b>表</b> — 指標値と<b>Δ（3DGS−一致）／Δ（高精細−標準）</b>。Δが0に近いほど一致。RT60は励振テンプレートの裾を反映した値（注意書き参照）。</li></ul>
</details>
<div id="rooms"></div>
<h2 id="tof-title"></h2>
<p class="room-desc" id="tof-desc"></p>
<div class="legend" id="tof-legend"></div>
<div class="charts" id="tof-charts"></div>
<div class="table-wrap" id="tof-table"></div>
<p class="note"><b>条件:</b> 3DGSは点間隔 <span id="spacing"></span> mのGaussian配置＋scan-faithful境界（有限支持・遮蔽検証）、基準設定は最大3次反射・打ち切りなし。3DGS側のIRはAcoustiXと同一の広い低域sinc励振テンプレート（ir_kernel frequency=40・decay=0.25、リンギング400 Hz）と同一の端数遅延処理（厳密スペクトル位相＋実部化に伴う端数遅延係数）で合成しており、合成カーネルの差は除去済みである（設定は `gsConfig.excitationKernel` / `gsConfig.fractionalDelay` に記録）。高精細設定は画像法の最大次数を部屋別に引き上げ（各室の表参照。鏡面経路数がAcoustiX標準設定と同規模になるよう次数を選択）、さらに確率的散乱レイによる拡散反射（Lambert接続・拡散経路の符号ランダム化あり）を含める。ノイズは含まない。TOA対応と経路数の照合は決定的な鏡面経路のみで行い、拡散経路はIR・減衰・スペクトルにのみ寄与する。球面では併せてクラスタ分割を24面から96面に細分化して平面近似を曲面に近づけている（列挙コストがクラスタ数×(クラスタ数−1)^(次数−1)で増えるため、次数はその分低い）。TOA一致は許容差 <span id="tol"></span> ms（基準×AcoustiX一致条件、高精細×AcoustiX標準設定）。高精細×標準設定の比較には音速差（343 vs 343.8 m/s）・散乱・ノイズ・反射符号ランダム化が残るため、TOA差は音速差だけでも到達時間の約0.23%生じる点に注意。AcoustiX一致条件は num_samples <span id="nsamp"></span>。球面はAcoustiXでは真の曲面メッシュ、3DGSではクラスタ平面近似である点が主要な差異要因。<br><b>解釈上の注意:</b> 経路構造（TOA・経路数・減衰形状）の一致が比較の主眼である。本レポートは3DGS側もAcoustiXと同一の励振テンプレート・端数遅延処理で合成しているため、従来最大の差要因だった励振カーネル差（旧設定では4 kHz以上で平均+36 dBのスペクトル乖離）は除去済みである。反射係数モデルも実効的に同一である: AcoustiXのFresnel写像（17.9 GHz搬送波・ε_r=1）は本設定では入射角非依存の振幅0.849・反射毎の符号反転となり、さらにIR合成時に振幅の絶対値が取られるため、3DGSの固定振幅反射率と一致する（レイ場の符号反転は `--gs-reflection-model signed` で再現可能）。標準設定はさらに散乱・ノイズ・高次反射を含むため、RT60が測定可能になる一方でノイズフロアがEDCに現れる。RT60はSchroeder減衰のT30（不可ならT20）から推定した値であり、最大3次反射のIRには後期残響が含まれないため、3DGS基準のRT60は下限値になる（高精細は高次鏡面反射に加えて確率的散乱レイの拡散音場を含むため、より長い減衰を捉える）。RT60は両エンジンとも励振テンプレートの長い裾の減衰を反映した値になる（両者の残響時間の物理的な比較には後期反射モデルが必要）。<a href="ablation-report.html">アブレーションレポート</a> / <a href="density-report.html">密度レポート</a> / <a href="./">4シーン3Dビューワ</a></p>
</main><script>
const data=__DATA__;
const C={gs:'#5de2c2',gshi:'#7fa8ff',ax:'#ffbe5c',std:'#ff7795'};
const L={gs:'3DGS Soft Hit',gshi:'3DGS Soft Hit（高精細）',ax:'AcoustiX（一致条件）',std:'AcoustiX（標準設定）'};
const KEYS=['std','ax','gshi','gs'];
const ns='http://www.w3.org/2000/svg';
function svgIn(parent){const s=document.createElementNS(ns,'svg');parent.append(s);return s}
function frame(svg,W,H,m,x0,x1,y0,y1,xLabel,yFmt,xMap,xTicks,xTickFmt){
 svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
 const pw=W-m.l-m.r,ph=H-m.t-m.b;
 xMap=xMap||(v=>v);
 const sx=v=>m.l+(xMap(v)-xMap(x0))/(xMap(x1)-xMap(x0))*pw,
       sy=v=>m.t+(y1-v)/(y1-y0)*ph;
 const add=(tag,attrs,text)=>{const e=document.createElementNS(ns,tag);
  for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);
  if(text!=null)e.textContent=text;svg.append(e);return e};
 for(let i=0;i<=4;i++){const y=y0+(y1-y0)*i/4;
  add('line',{x1:m.l,y1:sy(y),x2:W-m.r,y2:sy(y),class:'gridline'});
  add('text',{x:m.l-8,y:sy(y)+4,'text-anchor':'end',class:'tick'},yFmt(y))}
 const ticks=xTicks||Array.from({length:6},(_,i)=>x0+(x1-x0)*i/5);
 const tickFmt=xTickFmt||(v=>(+v.toFixed(1)).toString());
 for(const x of ticks){
  add('line',{x1:sx(x),y1:H-m.b,x2:sx(x),y2:H-m.b+4,class:'axis-line'});
  add('text',{x:sx(x),y:H-m.b+18,'text-anchor':'middle',class:'tick'},tickFmt(x))}
 add('line',{x1:m.l,y1:H-m.b,x2:W-m.r,y2:H-m.b,class:'axis-line'});
 add('line',{x1:m.l,y1:m.t,x2:m.l,y2:H-m.b,class:'axis-line'});
 add('text',{x:m.l+pw/2,y:H-8,'text-anchor':'middle',class:'tick'},xLabel);
 return{sx,sy,add}}
function waveChart(el,room){
 const svg=svgIn(el),W=520,H=280;
 const f=frame(svg,W,H,{l:46,r:12,t:10,b:40},0,data.displayMs,-1.05,1.05,'時間 (ms)',y=>y.toFixed(1));
 for(const key of KEYS){
  const env=room.wave[key];if(!env)continue;
  const up=env.map(p=>`${f.sx(p.t)},${f.sy(p.hi)}`).join(' ');
  const dn=[...env].reverse().map(p=>`${f.sx(p.t)},${f.sy(p.lo)}`).join(' ');
  f.add('polygon',{points:up+' '+dn,fill:C[key],opacity:.45,stroke:C[key],'stroke-width':.6})}}
function edcChart(el,room){
 const svg=svgIn(el),W=520,H=280;
 const f=frame(svg,W,H,{l:52,r:12,t:10,b:40},0,data.displayMs,-80,2,'時間 (ms)',y=>y.toFixed(0)+'dB');
 for(const key of KEYS){
  const pts=(room.edc[key]||[]).filter(p=>p.db>=-80);
  f.add('polyline',{points:pts.map(p=>`${f.sx(p.t)},${f.sy(p.db)}`).join(' '),
   class:'series',stroke:C[key],'stroke-width':2.2})}}
function spectrumChart(el,room){
 const svg=svgIn(el),W=520,H=280;
 const all=KEYS.flatMap(k=>(room.spectrum[k]||[]).map(p=>p.db));
 const lo=Math.max(Math.min(...all),-70);
 const f=frame(svg,W,H,{l:52,r:12,t:10,b:40},50,20000,lo-3,2,'周波数 (Hz)',
  y=>y.toFixed(0)+'dB',v=>Math.log10(v),[63,125,250,500,1000,2000,4000,8000,16000],
  v=>v>=1000?(v/1000)+'k':''+v);
 for(const key of KEYS){
  const pts=(room.spectrum[key]||[]).filter(p=>p.db>=lo-3);
  f.add('polyline',{points:pts.map(p=>`${f.sx(p.f)},${f.sy(p.db)}`).join(' '),
   class:'series',stroke:C[key],'stroke-width':2.2})}}
function bandChart(el,room){
 const svg=svgIn(el),W=520,H=280;
 const lo=Math.min(...KEYS.flatMap(k=>room.engines[k].bandsDb),-30);
 const f=frame(svg,W,H,{l:52,r:12,t:10,b:40},-.5,data.bandsHz.length-.5,lo-2,2,'帯域 (Hz)',
  y=>y.toFixed(0)+'dB',null,[],()=>'');
 data.bandsHz.forEach((hz,i)=>{
  const x=f.sx(i);
  KEYS.forEach((key,k)=>{
   const v=Math.max(room.engines[key].bandsDb[i],lo-2);
   const w=8,off=(k-(KEYS.length-1)/2)*(w+1);
   f.add('rect',{x:x+off-w/2,y:f.sy(v),width:w,
    height:Math.max(0,f.sy(lo-2)-f.sy(v)),fill:C[key],opacity:.85})});
  f.add('text',{x,y:H-22,'text-anchor':'middle',class:'tick'},
   hz>=1000?(hz/1000)+'k':hz)})}
function toaChart(el,room,a,b,matchKey){
 const svg=svgIn(el),W=520,H=280;
 const match=room[matchKey];
 const all=[...room.toa[a],...room.toa[b],1];
 const max=Math.max(...all)*1.08;
 const f=frame(svg,W,H,{l:52,r:12,t:10,b:40},0,max,0,max,L[a]+' TOA (ms)',y=>y.toFixed(0));
 f.add('line',{x1:f.sx(0),y1:f.sy(0),x2:f.sx(max),y2:f.sy(max),class:'gridline','stroke-dasharray':'4 4'});
 for(const pair of match.pairs)
  f.add('circle',{cx:f.sx(pair.gs),cy:f.sy(pair.ax),r:3.5,fill:C[a],opacity:.85});
 const matched=new Set(match.pairs.map(p=>p.gs));
 for(const t of room.toa[a])if(!matched.has(t))
  f.add('circle',{cx:f.sx(t),cy:f.sy(max*.015),r:3,fill:'#fff',opacity:.55});
 f.add('text',{x:f.sx(max*.05),y:f.sy(max*.93),class:'tick'},'y='+L[b]+'最近傍TOA (ms) ／ 白点=不一致');}
const fmtv=v=>v==null?'—':(typeof v==='number'?(+v.toFixed(2)).toLocaleString():v);
const rt60v=e=>e.RT60_s==null?'—':`${e.RT60_s.toFixed(2)} (${e.RT60_basis})`;
const root=document.querySelector('#rooms');
let thinRoot=null;
function sectionTarget(room){
 if(!(room.id||'').startsWith('thin-pillar'))return root;
 if(!thinRoot){
  const det=document.createElement('details');det.className='variants';
  det.innerHTML='<summary>2d) 細柱の森（L字室・半径スイープ 10バリアント、r=0.15→0.06 m）— クリックで表示/非表示</summary>';
  root.append(det);thinRoot=det;
 }
 return thinRoot;
}
const legendHtml=KEYS.slice().reverse().map(k=>`<span><i style="background:${C[k]}"></i>${L[k]}</span>`).join('');
for(const room of data.rooms){
 const e=room.engines;
 const section=document.createElement('section');
 section.innerHTML=`<h2>${room.label}</h2><p class="room-desc">${room.description} — Gaussian ${room.gaussians.toLocaleString()}点 / ${room.clusters}クラスタ。音源 (${room.source.map(v=>v.toFixed(1)).join(', ')})、受音点 (${room.receiver.map(v=>v.toFixed(1)).join(', ')})。</p>
 <div class="legend">${legendHtml}</div>
 <div class="charts"></div>
 <div class="table-wrap"><table><thead><tr><th>指標</th><th>${L.gs}</th><th>${L.gshi}</th><th>${L.ax}</th><th>${L.std}</th><th>Δ（3DGS−一致）</th><th>Δ（高精細−標準）</th></tr></thead><tbody></tbody></table></div>`;
 sectionTarget(room).append(section);
 const holder=section.querySelector('.charts');
 for(const[title,fn]of[['Impulse Response（正規化包絡, 0–150 ms）',waveChart],
  ['Schroederエネルギー減衰',edcChart],
  ['スペクトル（1/6オクターブ平滑・ピーク基準）',spectrumChart],
  ['帯域エネルギー（最大帯域基準）',bandChart],
  ['TOA対応 基準×一致条件（±'+room.toaMatch.toleranceMs+' ms）',
   (el,r)=>toaChart(el,r,'gs','ax','toaMatch')],
  ['TOA対応 高精細×標準設定（±'+room.toaMatchHifi.toleranceMs+' ms）',
   (el,r)=>toaChart(el,r,'gshi','std','toaMatchHifi')]]){
  const wrap=document.createElement('div');wrap.className='chart-wrap';
  wrap.innerHTML=`<h3>${title}</h3>`;holder.append(wrap);fn(wrap,room)}
 const d=(a,b)=>a!=null&&b!=null?+(a-b).toFixed(2):null;
 const rows=[
  ['最大反射次数',data.gsConfig.maxOrder,e.gshi.maxOrder,data.acoustixConfig.matched.maxDepth,data.acoustixConfig.standard.maxDepth,null,null],
  ['クラスタ数（3DGS平面近似）',room.clusters,e.gshi.clusters,'メッシュ','メッシュ',null,null],
  ['経路数',e.gs.paths,e.gshi.diffusePaths?`${e.gshi.paths}（鏡面${e.gshi.specularPaths}+拡散${e.gshi.diffusePaths}）`:e.gshi.paths,e.ax.paths,e.std.paths,null,null],
  ['直接音TOA (ms)',e.gs.directToaMs,e.gshi.directToaMs,e.ax.directToaMs,e.std.directToaMs,room.directToaDeltaMs,d(e.gshi.directToaMs,e.std.directToaMs)],
  ['ピーク時刻 (ms)',e.gs.peakTimeMs,e.gshi.peakTimeMs,e.ax.peakTimeMs,e.std.peakTimeMs,d(e.gs.peakTimeMs,e.ax.peakTimeMs),d(e.gshi.peakTimeMs,e.std.peakTimeMs)],
  ['C50 (dB)',e.gs.C50_dB,e.gshi.C50_dB,e.ax.C50_dB,e.std.C50_dB,d(e.gs.C50_dB,e.ax.C50_dB),d(e.gshi.C50_dB,e.std.C50_dB)],
  ['C80 (dB)',e.gs.C80_dB,e.gshi.C80_dB,e.ax.C80_dB,e.std.C80_dB,d(e.gs.C80_dB,e.ax.C80_dB),d(e.gshi.C80_dB,e.std.C80_dB)],
  ['T20 (s)',e.gs.T20_s,e.gshi.T20_s,e.ax.T20_s,e.std.T20_s,null,null],
  ['RT60 (s)',rt60v(e.gs),rt60v(e.gshi),rt60v(e.ax),rt60v(e.std),null,null],
  ['TOA一致数（対AcoustiX同条件）',`${room.toaMatch.matched} / ${e.gs.paths}`,`${room.toaMatchHifi.matched} / ${e.gshi.paths}`,'','',null,null],
  ['TOA平均絶対差 (ms)',room.toaMatch.meanAbsDeltaMs,room.toaMatchHifi.meanAbsDeltaMs,'','',null,null],
  ['3DGS計算時間 (ms)',e.gs.computeMs,e.gshi.computeMs,'','',null,null]];
 section.querySelector('tbody').innerHTML=rows.map(([k,a,b,c,dd,ee,ff])=>
  `<tr><td>${k}</td><td>${fmtv(a)}</td><td>${fmtv(b)}</td><td>${fmtv(c)}</td><td>${fmtv(dd)}</td><td>${fmtv(ee)}</td><td>${fmtv(ff)}</td></tr>`).join('')}
if(data.tof){
 const tof=data.tof,nd=tof.directionLabels.length,DLET='ABCDEF';
 const ORDER_NAMES=['直接音','一次反射','二次反射','三次反射','四次反射','五次反射'];
 const ORDER_SHORT=['直','1次','2次','3次','4次','5次'];
 const dmax=Math.max(...tof.distancesM),dodge=dmax*.02;
 const dx=j=>(j-(nd-1)/2)*dodge;
 document.querySelector('#tof-title').textContent='距離 × Time of Flight（'+tof.roomLabel+'）';
 document.querySelector('#tof-desc').innerHTML='音源から'+nd+'方向（'+
  tof.directionLabels.map((l,j)=>'<b>'+DLET[j]+'</b>: '+l).join('、')+
  '）へ受音点を伸ばし、同一距離につき'+nd+'点で到達時間を計測した。反射次数0〜'+tof.maxOrder+
  '（一致条件のシミュレーション設定と同じ最大'+tof.maxOrder+'次）ごとに最早到達時間を別チャートで比較する。同一距離の'+nd+'方向は左から'+
  Array.from({length:nd},(_,j)=>DLET[j]).join('→')+'の順に横へ少しずらして描画。破線は理論値（直接音: 距離/343 m·s⁻¹、反射: 鏡像法格子による方向別の各次数最短経路）。直接音の到達時間は方向によらず距離のみで決まるため'+nd+'方向の点が一致し、反射は最初に当たる壁の組が方向ごとに異なるため分かれる。';
 document.querySelector('#tof-legend').innerHTML=
  `<span><i style="background:${C.gs}"></i>${L.gs}（●）</span>`+
  `<span><i style="background:none;border:2px solid ${C.ax};border-radius:2px;transform:rotate(45deg)"></i>${L.ax}（◇）</span>`+
  `<span><i style="background:none;border-radius:0;height:0;width:16px;margin-bottom:3px;border-top:2px dashed #8ca89f"></i>理論値</span>`;
 function tofChart(title,idealRows,gsRows,axRows,perDirIdeal,yFrom0){
  const wrap=document.createElement('div');wrap.className='chart-wrap';
  wrap.innerHTML=`<h3>${title}</h3>`;
  document.querySelector('#tof-charts').append(wrap);
  const svg=svgIn(wrap),W=560,H=360;
  const ys=[...idealRows.flat(),...gsRows.flat(),...axRows.flat()].filter(v=>v!=null);
  const y0=yFrom0?0:Math.min(...ys)*.88;
  const f=frame(svg,W,H,{l:56,r:26,t:14,b:44},0,dmax*1.08,y0,Math.max(...ys)*1.08,
   '音源からの距離 (m)',y=>y.toFixed(0)+'ms',null,tof.distancesM);
  idealRows.forEach((row,j)=>{
   const off=perDirIdeal?dx(j):0;
   const pts=tof.distancesM.map((d,i)=>[d+off,row[i]]).filter(p=>p[1]!=null);
   f.add('polyline',{points:pts.map(([d,v])=>`${f.sx(d)},${f.sy(v)}`).join(' '),
    class:'series',stroke:'#8ca89f','stroke-dasharray':'5 4','stroke-width':1.3});
   if(perDirIdeal&&pts.length){const[d,v]=pts[pts.length-1];
    f.add('text',{x:f.sx(d)+9,y:f.sy(v)+4,class:'tick'},DLET[j])}});
  const draw=(rows,color,ring)=>rows.forEach((row,j)=>row.forEach((v,i)=>{
   if(v==null)return;
   const x=f.sx(tof.distancesM[i]+dx(j)),y=f.sy(v);
   ring?f.add('rect',{x:-4.4,y:-4.4,width:8.8,height:8.8,fill:'none',stroke:color,
     'stroke-width':1.7,transform:`translate(${x} ${y}) rotate(45)`})
    :f.add('circle',{cx:x,cy:y,r:3.4,fill:color,opacity:.95})}));
  draw(axRows,C.ax,true);draw(gsRows,C.gs,false)}
 for(let k=0;k<=tof.maxOrder;k++)
  tofChart(ORDER_NAMES[k]+'の到達時間',
   k?tof.idealOrdersMs[k]:[tof.idealOrdersMs[0][0]],
   tof.gs.ordersMs[k],tof.ax.ordersMs[k],k>0,k===0);
 const dd=(a,b)=>a!=null&&b!=null?Math.abs(a-b).toFixed(3):'—';
 const orderIdx=Array.from({length:tof.maxOrder+1},(_,k)=>k);
 document.querySelector('#tof-table').innerHTML=`<table><thead><tr><th>距離 (m)</th><th>方向</th>${
  orderIdx.map(k=>`<th>理論${ORDER_SHORT[k]} (ms)</th><th>3DGS${ORDER_SHORT[k]}</th><th>AX${ORDER_SHORT[k]}</th><th>|Δ${ORDER_SHORT[k]}|</th>`).join('')
 }</tr></thead><tbody>${
  tof.distancesM.map((d,i)=>tof.directionLabels.map((_,j)=>
   `<tr><td>${j?'':d.toFixed(1)}</td><td>${DLET[j]}</td>${
    orderIdx.map(k=>{
     const g=tof.gs.ordersMs[k][j][i],a=tof.ax.ordersMs[k][j][i];
     return `<td>${fmtv(tof.idealOrdersMs[k][j][i])}</td><td>${fmtv(g)}</td><td>${fmtv(a)}</td><td>${dd(g,a)}</td>`
    }).join('')
   }</tr>`
  ).join('')).join('')
 }</tbody></table>`}
document.querySelector('#refl').textContent=data.acoustixConfig.amplitudeReflection.toFixed(3);
document.querySelector('#spacing').textContent=data.gsConfig.spacingM.toFixed(2);
document.querySelector('#nsamp').textContent=data.acoustixConfig.matched.numSamples.toLocaleString();
document.querySelector('#tol').textContent=data.rooms[0]?data.rooms[0].toaMatch.toleranceMs:1;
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
    parser.add_argument("--acoustix-json", required=True,
                        help="output of tools/acoustix_rooms.py")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--spacing", type=float, default=.30)
    parser.add_argument("--max-order", type=int,
                        choices=range(MAX_REFLECTION_ORDER + 1), default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rir-output", default=None,
                        help="optional torch.save path for the 3DGS room RIRs")
    parser.add_argument("--hifi-diffuse", action="store_true",
                        help="高精細系列に確率的散乱レイの拡散反射を含める")
    parser.add_argument("--diffuse-rays", type=int, default=2048)
    parser.add_argument("--diffuse-max-bounces", type=int, default=4)
    parser.add_argument("--gs-excitation-kernel", choices=("none", "acoustix-sinc"),
                        default="none",
                        help="3DGS側の励振カーネル(acoustix-sincでAcoustiXと同一テンプレート)")
    parser.add_argument("--gs-reflection-model", choices=("energy", "signed"),
                        default="energy",
                        help="鏡面反射振幅(signedで反射毎に符号反転=AcoustiXのレイ場と同等)")
    parser.add_argument("--gs-fractional-delay",
                        choices=("windowed-sinc", "ideal", "linear", "lagrange", "acoustix"),
                        default=None,
                        help="経路遅延方式の上書き(acoustixで実部化の端数遅延係数まで再現)")
    parser.add_argument("--output-json", default="results/acoustix-comparison-results.json")
    parser.add_argument("--output-html", default="viewer/acoustix-comparison.html")
    args = parser.parse_args()
    bundle = run_comparison(
        args.acoustix_json, args.device, args.spacing, args.max_order,
        args.seed, args.rir_output,
        hifi_diffuse=args.hifi_diffuse, diffuse_rays=args.diffuse_rays,
        diffuse_max_bounces=args.diffuse_max_bounces,
        excitation_kernel=args.gs_excitation_kernel,
        reflection_model=args.gs_reflection_model,
        fractional_delay=args.gs_fractional_delay,
    )
    json_path, html_path = write_report(bundle, args.output_json, args.output_html)
    print(f"Results -> {json_path}; report -> {html_path}")


if __name__ == "__main__":
    main()
