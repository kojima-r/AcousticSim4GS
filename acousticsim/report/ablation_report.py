"""アブレーションのHTMLレポート生成（テンプレート埋め込みのみ）。

計測・実験本体は ``acousticsim.benchmark.ablation_benchmark`` にあり、本モジュールは
その結果バンドルを自己完結HTMLへ埋め込む ``write_report`` を提供する。
"""

from __future__ import annotations

import json
from pathlib import Path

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
details.variants{margin:26px 0;border:1px solid var(--line);border-radius:14px;padding:6px 16px;background:color-mix(in srgb,var(--panel) 60%,transparent)}
details.variants>summary{cursor:pointer;color:var(--cyan);font-weight:600;font-size:15px;padding:8px 0}
details.variants[open]>summary{border-bottom:1px solid var(--line);margin-bottom:8px}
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
details.guide{margin:18px 0;border:1px solid var(--line);border-radius:14px;padding:6px 18px;background:color-mix(in srgb,var(--panel) 70%,transparent)}
details.guide>summary{cursor:pointer;color:var(--cyan);font-weight:700;font-size:15px;padding:8px 0}
details.guide[open]>summary{border-bottom:1px solid var(--line);margin-bottom:8px}
details.guide h3{margin:12px 0 4px;font-size:14px;color:var(--cyan)}
details.guide p,details.guide li{color:var(--muted);font-size:13.5px;line-height:1.7}
details.guide ul{margin:6px 0 12px;padding-left:20px}
details.guide b{color:var(--text)}
</style></head><body><main>
<div class="eyebrow">AcousticSim4GS / ablation study</div>
<h1>Gaussian広がり・クラスタ数<br>アブレーションレポート</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <a href="density-report.html">密度・透過率</a> / <b>アブレーション</b> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング</a> / <a href="receiver-report.html">受音伝達関数</a> / <a href="music-report.html">MUSIC定位</a> / <a href="mesh-comparison.html">メッシュ再構成</a> / <a href="hmc-report.html">HMC推定</a> / <a href="hmc-alg-report.html">HMC手法詳細</a></p>
<p class="lead">Surface-Aligned Gaussian Soft Hit方式の主要パラメータを1つずつ変化させ、表面被覆（透過率）、音響経路探索、RIR指標、計算時間への影響を測定した。基準設定: 点間隔 <span id="spacing"></span> m、Gaussian σ <span id="sigma"></span> m、support σ 3.0、法線ゲート 25°、最大3次反射。</p>
<details class="guide" open><summary>実験設定と結果の見方</summary>
<h3>実験設定</h3><p>基準設定（点間隔 0.30 m — σ軸のみ 0.60 m、σ=0.174 m、support σ=3、法線ゲート25°、最大3次反射、レイ1024本、シード固定）から、<b>各節のパラメータを1つだけ</b>変化させる。透過率系は密度レポートと同じレイ測定、経路系は音源→受音点の鏡像法列挙＋支持・遮蔽検証、RIR指標は合成RIRから算出。細柱の森の柱半径軸は下部のトグル内。</p>
<h3>結果の見方</h3><ul><li><b>各節の折れ線（3枚）</b> — 横軸: その節で変化させたパラメータ（表の第1列と同じ）、縦軸: 図タイトルの指標。色はシーン（凡例）。</li><li><b>縦軸の意味</b> — 透過率%（低いほど被覆が良い）／有効パス数（支持・遮蔽検証を通過した経路数）／探索+RIR時間 ms（計算コスト）／RIRエネルギー dB。</li><li><b>表</b> — 全サンプルの数値。C50/C80（明瞭度指標 dB）も併記。</li><li><b>読み方の例</b> — σ/点間隔比が約0.3を下回ると透過率が急増（被覆の隙間）。最大次数を上げるとパス数・エネルギーは増えるが、クラスタ数が多いシーンでは探索時間が指数的に増える。</li></ul>
</details>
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
 let target=root;
 if(axis.collapsed){
  const det=document.createElement('details');det.className='variants';
  det.innerHTML=`<summary>${axis.title} — クリックで表示/非表示</summary>`;
  root.append(det);target=det;
 }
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
 target.append(section);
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

