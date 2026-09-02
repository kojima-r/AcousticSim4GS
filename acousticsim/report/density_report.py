"""3DGS密度・反射面透過率のHTMLレポート生成（テンプレート埋め込みのみ）。

計測・実験本体は ``acousticsim.benchmark.density_benchmark`` にあり、本モジュールは
その結果バンドルを自己完結HTMLへ埋め込む ``write_report`` を提供する。
"""

from __future__ import annotations

import json
from pathlib import Path

REPORT_TEMPLATE = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>3DGS密度 × 反射面透過率レポート</title>
<style>
:root{color-scheme:dark;--bg:#07110f;--panel:#0d1b18;--line:#26453d;--text:#e7f4ef;--muted:#9cb7ae;--cyan:#5de2c2;--amber:#ffbe5c;--pink:#ff7795}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#15352c 0,transparent 35%),var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:48px 24px 72px}a{color:var(--cyan)}h1{font-size:clamp(28px,5vw,52px);line-height:1.05;margin:10px 0 16px;letter-spacing:-.04em}.eyebrow{color:var(--cyan);font-weight:700;letter-spacing:.16em;text-transform:uppercase}.lead{max-width:820px;color:var(--muted);font-size:17px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:28px 0}.card,.chart-wrap,.table-wrap{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:18px;padding:20px}.card b{display:block;font-size:25px}.card span{color:var(--muted)}.chart-wrap{padding:22px;margin-bottom:18px}svg{width:100%;height:auto;display:block}.axis{stroke:#547068;stroke-width:1}.gridline{stroke:#1e3832;stroke-width:1}.tick{fill:#8ca89f;font-size:12px}.series{fill:none;stroke-width:3;stroke-linejoin:round}.point{stroke:#07110f;stroke-width:2}.legend{display:flex;gap:22px;flex-wrap:wrap;margin:0 0 15px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;min-width:720px}th,td{text-align:right;padding:10px 12px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-size:12px;text-transform:uppercase}.note{margin-top:22px;color:var(--muted)}@media(max-width:700px){.grid{grid-template-columns:1fr}main{padding:30px 14px}}

details.variants{margin:26px 0;border:1px solid var(--line);border-radius:14px;padding:6px 16px;background:color-mix(in srgb,var(--panel) 60%,transparent)}
details.variants>summary{cursor:pointer;color:var(--cyan);font-weight:600;font-size:15px;padding:8px 0}
details.variants[open]>summary{border-bottom:1px solid var(--line);margin-bottom:8px}
.report-nav{margin:2px 0 0;font-size:13px;color:var(--muted)}.report-nav a{color:var(--cyan)}.report-nav b{color:var(--text);font-weight:600}
details.guide{margin:18px 0;border:1px solid var(--line);border-radius:14px;padding:6px 18px;background:color-mix(in srgb,var(--panel) 70%,transparent)}
details.guide>summary{cursor:pointer;color:var(--cyan);font-weight:700;font-size:15px;padding:8px 0}
details.guide[open]>summary{border-bottom:1px solid var(--line);margin-bottom:8px}
details.guide h3{margin:12px 0 4px;font-size:14px;color:var(--cyan)}
details.guide p,details.guide li{color:var(--muted);font-size:13.5px;line-height:1.7}
details.guide ul{margin:6px 0 12px;padding-left:20px}
details.guide b{color:var(--text)}
</style></head><body><main>
<div class="eyebrow">AcousticSim4GS / density study</div>
<h1>3DGS密度と<br>反射面透過率</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <b>密度・透過率</b> / <a href="ablation-report.html">アブレーション</a> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング</a> / <a href="receiver-report.html">受音伝達関数</a> / <a href="music-report.html">MUSIC定位</a> / <a href="mesh-comparison.html">メッシュ再構成</a> / <a href="hmc-report.html">HMC推定</a> / <a href="hmc-alg-report.html">HMC手法詳細</a></p>
<p class="lead">Gaussianの広がりを固定し、点間隔だけを変えたとき、形状表面へ向けたレイがSoft Hitを得られず通過する割合を測定した。値が低いほど反射面の被覆が高い。</p>
<details class="guide" open><summary>実験設定と結果の見方</summary>
<h3>実験設定</h3><p>各シーンで、音源位置から「基準間隔（<b>0.10 m</b>）の高密度表面に必ず当たる」方向のレイを<b>1024本</b>（バッチ64）選び、<b>点間隔だけ</b>を 0.30 / 0.45 / 0.60 / 0.90 / 1.20 m に変えた同一形状に同じ方向群を再利用して Soft Hit の成立数を数える。Gaussian の広がりは σ=0.174 m（0.30 m 間隔の既定値）に固定、乱数シード固定。<b>透過率＝Soft Hit 未検出レイ数 ÷ 総レイ数</b>。シーンは主要5種＋細柱の森10種（下部トグル）。</p>
<h3>結果の見方</h3><ul><li><b>サマリカード</b> — 各シーンの「最密→最疎」での透過率変化。左の値が高密度側。</li><li><b>折れ線グラフ</b> — 横軸: Gaussian点数（対数。右ほど高密度＝点間隔が小さい）、縦軸: 透過率%（0%が完全被覆）。色はシーン。高密度側では0%に張り付き、点数が減ると立ち上がる — <b>立ち上がりの位置がそのシーンに必要な密度</b>を示す。</li><li><b>表</b> — 1行＝シーン×点間隔。Hit/透過はレイ本数の内訳、計算時間はそのレイ集合のSoft Hit計算時間(ms)。</li><li><b>細柱の森トグル</b> — 同じ軸で半径10種（色は半径順のグラデーション）。半径が細いほど柱のスプラットが細かくなり総点数は増える。</li></ul>
</details>
<div class="grid" id="summary"></div>
<section class="chart-wrap"><div class="legend" id="legend"></div><svg id="chart" viewBox="0 0 1000 520" role="img" aria-label="Gaussian点数と透過率の折れ線グラフ"></svg></section>
<section class="table-wrap"><table><thead><tr><th>シーン</th><th>点間隔 (m)</th><th>Gaussian数</th><th>Hit</th><th>透過</th><th>透過率</th><th>計算時間 (ms)</th></tr></thead><tbody id="rows"></tbody></table></section>
<details class="variants" id="thinSection" style="display:none">
<summary>2d) 細柱の森（L字室・半径スイープ 10バリアント、r=0.15→0.06 m）— クリックで表示/非表示</summary>
<section class="chart-wrap"><div class="legend" id="thinLegend"></div><svg id="thinChart" viewBox="0 0 1000 520" role="img" aria-label="細柱の森の透過率"></svg></section>
<section class="table-wrap"><table><thead><tr><th>シーン</th><th>点間隔 (m)</th><th>Gaussian数</th><th>Hit</th><th>透過</th><th>透過率</th><th>計算時間 (ms)</th></tr></thead><tbody id="thinRows"></tbody></table></section>
</details>
<p class="note"><b>定義:</b> <span id="definition"></span>。各密度で同じ方向のレイを使用し、Gaussian σは <span id="sigma"></span> mに固定。3Dビューワの音響経路は別途、反射点支持と全区間遮蔽を検証する。<a href="./">4シーン3Dビューワへ戻る</a></p>
</main><script>
const data=__DATA__;
const mainScenes=data.scenes.filter(s=>!(s.id||'').startsWith('thin-pillar'));
const thinScenes=data.scenes.filter(s=>(s.id||'').startsWith('thin-pillar'));
const mainColors=['#5de2c2','#ffbe5c','#ff7795','#c98bff','#7fb8ff'];
const thinColors=thinScenes.map((_,i)=>`hsl(${170-i*14} 70% ${62-i*2}%)`);
const ns='http://www.w3.org/2000/svg';
function drawChart(svgSel,legendSel,scenes,colors){
 const svg=document.querySelector(svgSel);
 const counts=scenes.flatMap(s=>s.samples).map(x=>x.gaussians);
 const xmin=Math.log10(Math.min(...counts)),xmax=Math.log10(Math.max(...counts));
 const W=1000,H=520,m={l:75,r:28,t:30,b:70},pw=W-m.l-m.r,ph=H-m.t-m.b;
 const sx=x=>m.l+(Math.log10(x)-xmin)/(xmax-xmin)*pw,sy=y=>m.t+(100-y)/100*ph;
 const add=(tag,attrs,text)=>{const e=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text)e.textContent=text;svg.append(e);return e};
 for(let y=0;y<=100;y+=20){add('line',{x1:m.l,y1:sy(y),x2:W-m.r,y2:sy(y),class:'gridline'});add('text',{x:m.l-12,y:sy(y)+4,'text-anchor':'end',class:'tick'},`${y}%`)}
 for(let i=0;i<5;i++){const v=10**(xmin+(xmax-xmin)*i/4);const x=sx(v);add('line',{x1:x,y1:m.t,x2:x,y2:H-m.b,class:'gridline'});add('text',{x,y:H-m.b+25,'text-anchor':'middle',class:'tick'},Math.round(v).toLocaleString())}
 add('line',{x1:m.l,y1:H-m.b,x2:W-m.r,y2:H-m.b,class:'axis'});add('line',{x1:m.l,y1:m.t,x2:m.l,y2:H-m.b,class:'axis'});add('text',{x:m.l+pw/2,y:H-15,'text-anchor':'middle',class:'tick'},'Gaussian点数（対数軸）');add('text',{x:18,y:m.t+ph/2,transform:`rotate(-90 18 ${m.t+ph/2})`,'text-anchor':'middle',class:'tick'},'透過率');
 scenes.forEach((scene,i)=>{const ordered=[...scene.samples].sort((a,b)=>a.gaussians-b.gaussians);const points=ordered.map(x=>`${sx(x.gaussians)},${sy(x.transmissionPercent)}`).join(' ');add('polyline',{points,class:'series',stroke:colors[i]});ordered.forEach(x=>add('circle',{cx:sx(x.gaussians),cy:sy(x.transmissionPercent),r:5,fill:colors[i],class:'point'}));document.querySelector(legendSel).insertAdjacentHTML('beforeend',`<span><i style="background:${colors[i]}"></i>${scene.label}</span>`)});
}
function tableRows(scenes){return scenes.flatMap(s=>s.samples.map(x=>`<tr><td>${s.label}</td><td>${x.spacingM.toFixed(2)}</td><td>${x.gaussians.toLocaleString()}</td><td>${x.hits}</td><td>${x.transmitted}</td><td>${x.transmissionPercent.toFixed(2)}%</td><td>${x.elapsedMs.toFixed(1)}</td></tr>`)).join('')}
drawChart('#chart','#legend',mainScenes,mainColors);
document.querySelector('#summary').innerHTML=mainScenes.map((s,i)=>{const dense=s.samples.reduce((a,b)=>a.gaussians>b.gaussians?a:b),sparse=s.samples.reduce((a,b)=>a.gaussians<b.gaussians?a:b);return `<article class="card"><span>${s.label}</span><b style="color:${mainColors[i]}">${dense.transmissionPercent.toFixed(1)}% → ${sparse.transmissionPercent.toFixed(1)}%</b><span>${dense.gaussians.toLocaleString()}点 → ${sparse.gaussians.toLocaleString()}点</span></article>`}).join('');
document.querySelector('#rows').innerHTML=tableRows(mainScenes);
if(thinScenes.length){
 document.querySelector('#thinSection').style.display='';
 drawChart('#thinChart','#thinLegend',thinScenes,thinColors);
 document.querySelector('#thinRows').innerHTML=tableRows(thinScenes);
}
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

