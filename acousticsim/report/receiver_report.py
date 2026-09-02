"""Receiver transfer-function IR examples: mono / HRTF / arrays / tamago_rectf."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

from ..core.acoustics import receiver_rir
from ..core.data import SimulationConfig
from ..core.receivers import make_receiver
from ..core.scenes import shoebox_gaussians
from ..core.simulator import AcousticSimulator

BANDS = (125., 250., 500., 1000., 2000., 4000.)
SOURCE = (1.2, 1.5, 1.4)
RECEIVER = (4.7, 3.6, 1.2)


def _receiver_specs(tamago_zip: str | Path):
    return [
        (
            "mono", "1) 単一チャネル（一様）",
            "無指向性1チャネル。全方向・全周波数で利得1の基準受音。",
            lambda: make_receiver("mono"),
        ),
        (
            "hrtf", "2) 2ch HRTF（球面頭部モデル）",
            "半径8.75 cmの剛球頭部モデル。両耳（±y）のWoodworth ITDと"
            "Duda-Brown頭部遮蔽フィルタによるパラメトリックHRTF。ch0=左耳、ch1=右耳。",
            lambda: make_receiver("hrtf"),
        ),
        (
            "circular", "3) 8ch円形アレイ（幾何計算）",
            "半径3.65 cm（TAMAGO同径）の水平円形アレイ。伝達関数は平面波近似の"
            "幾何遅延 exp(-j2πf·τ)、τ=-(m·d)/c。ch0が+x方向。",
            lambda: make_receiver("circular", channels=8, radius=.0365),
        ),
        (
            "linear", "4) 8ch線形アレイ（幾何計算）",
            "y軸に沿った間隔5 cmの直線アレイ（開口35 cm、中心=受音点）。"
            "伝達関数は幾何遅延による。",
            lambda: make_receiver("linear", channels=8, spacing=.05),
        ),
        (
            "tamago_rectf", "5) 8ch tamago_rectf（HARK実測・最近傍）",
            "HARK形式の実測伝達関数（TAMAGO 8chアレイ、方位72×5°・8 kHz帯域）。"
            "tools/hark_tf のスクリプトで読み込み、到来方位に最近傍のTFを適用。"
            "測定窓の一括遅延と全体スケールは正規化済みで、8 kHz超はテーパで0となる。",
            lambda: make_receiver("tamago_rectf", tf_path=tamago_zip),
        ),
        (
            "tamago_rectf_sh", "6) 8ch tamago_rectf（球面調和補間）",
            "同じ実測伝達関数を、実球面調和関数（次数12・Tikhonov正則化付き最小二乗）で"
            "各チャネル・各周波数ビンの複素TFにフィットし、任意の到来方向で評価する補間版。"
            "計測方位が水平リング上のため正則化が本質的で、リング上の再構成誤差は"
            "5 kHz未満で4〜10%、位相回転の速い5〜8 kHzで約25%。最近傍（5°量子化）と"
            "異なり方位間が滑らかに補間される（仰角は最近傍と同様、計測リングへ射影）。",
            lambda: make_receiver(
                "tamago_rectf", tf_path=tamago_zip,
                interpolation="spherical-harmonics",
            ),
        ),
    ]


def _round(values, digits=5):
    return [round(float(v), digits) for v in values]


def _smoothed_spectrum_db(rir: torch.Tensor, sample_rate: int, points: int = 110):
    spectrum = torch.fft.rfft(rir, dim=-1).abs().square()
    bins = torch.linspace(0, sample_rate / 2, spectrum.shape[-1])
    centers = torch.logspace(math.log10(100), math.log10(20_000), points)
    factor = 2 ** (1 / 12)
    rows = []
    for channel in range(rir.shape[0]):
        level = []
        for fc in centers.tolist():
            mask = (bins >= fc / factor) & (bins <= fc * factor)
            energy = float(spectrum[channel, mask].mean()) if bool(mask.any()) else 0.
            level.append(10 * math.log10(max(energy, 1e-20)))
        rows.append(level)
    top = max(max(row) for row in rows)
    return _round(centers.tolist(), 1), [
        _round([v - top for v in row], 2) for row in rows
    ]


def build_report(
    device: str = "cpu",
    seed: int = 7,
    spacing: float = .30,
    max_order: int = 3,
    rir_seconds: float = .15,
    tamago_zip: str | Path = Path("tools") / "tamago_rectf.zip",
) -> dict:
    config = SimulationConfig(rir_seconds=rir_seconds)
    surface = shoebox_gaussians(spacing=spacing, device=device, seed=seed)
    bands = torch.tensor(BANDS, device=device)
    simulator = AcousticSimulator(surface, bands, config)
    source = torch.tensor(SOURCE, device=device)
    receiver_pos = torch.tensor(RECEIVER, device=device)
    paths = simulator.paths(source, receiver_pos, max_order=max_order)
    direct_ms = float(paths.arrival_times[paths.reflection_orders == 0].min() * 1000)
    fs = config.sample_rate

    receivers = []
    for rid, label, description, factory in _receiver_specs(tamago_zip):
        transfer = factory()
        rir = receiver_rir(paths, bands, transfer, config).cpu()
        scale = float(rir.abs().max())
        normalized = rir / max(scale, 1e-12)

        stack_start, stack_stop = 0, int(.05 * fs)
        zoom_start = max(0, int((direct_ms / 1000 - .001) * fs))
        zoom_stop = min(rir.shape[1], int((direct_ms / 1000 + .002) * fs))
        window = rir[:, zoom_start:zoom_stop]
        metrics = []
        for channel in range(transfer.channels):
            peak = int(window[channel].abs().argmax())
            peak_amp = float(window[channel, peak])
            rms = float(rir[channel].square().mean().sqrt())
            metrics.append({
                "channel": channel,
                "directPeakMs": round(1000 * (zoom_start + peak) / fs, 4),
                "directPeakAmp": round(peak_amp / max(scale, 1e-12), 4),
                "rmsDb": round(20 * math.log10(max(rms, 1e-12)), 2),
            })
        frequencies, spectra = _smoothed_spectrum_db(rir, fs)
        geometry = transfer.geometry()
        receivers.append({
            "id": rid,
            "label": label,
            "description": description,
            "channels": transfer.channels,
            "geometry": None if geometry is None else [
                _round(row, 4) for row in geometry.tolist()
            ],
            "stacked": {
                "startMs": 1000 * stack_start / fs,
                "stepMs": 1000 / fs,
                "values": [_round(normalized[c, stack_start:stack_stop].tolist(), 4)
                           for c in range(transfer.channels)],
            },
            "zoom": {
                "startMs": 1000 * zoom_start / fs,
                "stepMs": 1000 / fs,
                "values": [_round(normalized[c, zoom_start:zoom_stop].tolist(), 4)
                           for c in range(transfer.channels)],
            },
            "spectrum": {"freqs": frequencies, "db": spectra},
            "metrics": metrics,
        })
        print(f"{label}: {transfer.channels}ch, ピーク正規化スケール {scale:.4e}")

    return {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "config": {
            "device": device, "seed": seed, "spacingM": spacing,
            "maxOrder": max_order, "rirSeconds": rir_seconds,
            "sampleRate": fs, "bandsHz": list(BANDS),
            "fractionalDelay": config.fractional_delay,
            "diffuseEnabled": config.diffuse_enabled,
            "torchVersion": torch.__version__,
        },
        "scene": {
            "label": "長方形室 6 × 5 × 3 m",
            "source": list(SOURCE), "receiver": list(RECEIVER),
            "gaussians": int(surface.centers.shape[0]),
            "paths": len(paths), "directMs": round(direct_ms, 4),
        },
        "receivers": receivers,
    }


REPORT_TEMPLATE = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>受音伝達関数によるIR計測例</title>
<style>
:root{color-scheme:dark;--bg:#07110f;--panel:#0d1b18;--line:#26453d;--text:#e7f4ef;--muted:#9cb7ae;--cyan:#5de2c2}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#15352c 0,transparent 35%),var(--bg);color:var(--text);font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:40px 24px 64px}a{color:var(--cyan)}
h1{font-size:clamp(26px,4.5vw,44px);line-height:1.05;margin:8px 0 12px;letter-spacing:-.04em}
h2{font-size:clamp(18px,2.6vw,26px);margin:48px 0 6px;letter-spacing:-.02em}
.eyebrow{color:var(--cyan);font-weight:700;letter-spacing:.16em;text-transform:uppercase;font-size:12px}
.lead,.desc{max-width:880px;color:var(--muted);font-size:15px}
.desc{font-size:13px;margin:0 0 12px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:10px 0 12px}
.chart-wrap,.table-wrap{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:14px;padding:14px}
.chart-wrap h3{margin:0 0 6px;font-size:12px;color:var(--muted);font-weight:600}
svg{width:100%;height:auto;display:block}
.axis-line{stroke:#547068;stroke-width:1}.gridline{stroke:#1e3832;stroke-width:1}
.tick{fill:#8ca89f;font-size:10px}
table{width:100%;border-collapse:collapse;font:12px ui-monospace,monospace}
th,td{padding:4px 8px;text-align:right;border-bottom:1px solid #1c332d;color:var(--muted)}
th{color:var(--text);font-weight:600}td:first-child,th:first-child{text-align:left}
.legend{display:flex;gap:10px;flex-wrap:wrap;margin:4px 0 6px;font-size:11px;color:var(--muted)}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}
.note{color:var(--muted);font-size:13px;max-width:880px;margin-top:20px}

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
<h1>受音伝達関数によるIR計測例</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <a href="density-report.html">密度・透過率</a> / <a href="ablation-report.html">アブレーション</a> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング</a> / <b>受音伝達関数</b> / <a href="music-report.html">MUSIC定位</a> / <a href="mesh-comparison.html">メッシュ再構成</a> / <a href="hmc-report.html">HMC推定</a> / <a href="hmc-alg-report.html">HMC手法詳細</a></p>
<p class="lead" id="lead"></p>
<details class="guide" open><summary>実験設定と結果の見方</summary>
<h3>実験設定</h3><p>長方形室（6×5×3 m）の同一の音源→受音点・同一の経路集合（リード文に経路数・直接音到達時刻）から、受音伝達関数だけを差し替えて5方式のIRを合成する（mono / 2ch HRTF / 8ch円形アレイ / 8ch線形アレイ / 実測 tamago_rectf）。波形は方式ごとにピーク正規化。アレイの体前方は +x、左が +y。</p>
<h3>結果の見方</h3><ul><li><b>アレイ形状（上面図）</b> — 横軸x・縦軸y (m)。点＝素子位置。方位の基準（+x=正面）を確認する図。</li><li><b>各チャネルIR</b> — 横軸: 時間ms（0–50）、縦: チャネルごとに縦にずらした正規化波形。最初の立ち上がり＝直接音。<b>チャネル間の立ち上がりのズレ＝到達時間差</b>（アレイの向き・素子間隔を反映）。</li><li><b>直接音ズーム</b> — 横軸: 直接音付近の時間ms、縦: 正規化振幅(±1)。波形の左右ズレ＝チャネル間遅延（ITD相当）、高さの差＝レベル差（HRTFの頭部遮蔽など）。</li><li><b>チャネル別スペクトル</b> — 横軸: 周波数Hz（対数、100–20k）、縦: dB（1/6オクターブ平滑・ピーク基準）。tamago_rectf は計測帯域8 kHzまでなのでそれ以上は減衰。</li><li><b>表</b> — ch / 直接音ピーク到達(ms) / ピーク振幅（正規化） / RMSレベル(dB)。</li></ul>
</details>
<div id="sections"></div>
<p class="note" id="footNote"></p>
</main>
<script>
"use strict";
const data=__DATA__;
const C=i=>`hsl(${(i*137.508)%360},68%,60%)`;
document.getElementById("lead").textContent=
 `${data.scene.label}（Gaussian ${data.scene.gaussians.toLocaleString()}点、鏡面反射≤${data.config.maxOrder}次・${data.scene.paths}経路、拡散反射${data.config.diffuseEnabled?"あり":"なし"}）で、音源 (${data.scene.source.join(", ")}) → 受音点 (${data.scene.receiver.join(", ")}) のIRを5種類の受音伝達関数で合成した。直接音到達 ${data.scene.directMs.toFixed(2)} ms。波形は各受音方式のピークで正規化、fractional delayは${data.config.fractionalDelay}。`;
document.getElementById("footNote").innerHTML=
 `受音器の座標系は+x前方・+y左・+z上（受音点中心）。円形/線形アレイの伝達関数は平面波近似の幾何遅延、HRTFはWoodworth ITD＋Duda-Brown頭部遮蔽のパラメトリックモデル、tamago_rectfはHARK実測TF（8 kHz帯域、方位72×5°、<code>tools/hark_tf</code>で読込・一括遅延と全体スケールは正規化）による。Pythonでは <code>acousticsim.make_receiver(kind, ...)</code> と <code>AcousticSimulator.transfer_rir()</code> で同じ切り替えが可能。 <a href="./">4シーン3Dビューワ</a> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング可視化</a>`;
function svgEl(tag,attrs,text){const el=document.createElementNS("http://www.w3.org/2000/svg",tag);for(const k in attrs)el.setAttribute(k,attrs[k]);if(text!=null)el.textContent=text;return el}
function frame(svg,W,H,pad,x0,x1,y0,y1,xlab,fmt,xlog){
 svg.setAttribute("viewBox",`0 0 ${W} ${H}`);
 const sx=v=>{const t=xlog?(Math.log10(v)-Math.log10(x0))/(Math.log10(x1)-Math.log10(x0)):(v-x0)/(x1-x0);return pad.l+t*(W-pad.l-pad.r)};
 const sy=v=>H-pad.b-(v-y0)/(y1-y0)*(H-pad.t-pad.b);
 svg.append(svgEl("line",{x1:pad.l,y1:H-pad.b,x2:W-pad.r,y2:H-pad.b,class:"axis-line"}));
 svg.append(svgEl("line",{x1:pad.l,y1:pad.t,x2:pad.l,y2:H-pad.b,class:"axis-line"}));
 const ticks=xlog?[100,1000,10000]:5;
 if(xlog){for(const v of ticks){svg.append(svgEl("line",{x1:sx(v),y1:pad.t,x2:sx(v),y2:H-pad.b,class:"gridline"}));svg.append(svgEl("text",{x:sx(v),y:H-pad.b+14,class:"tick","text-anchor":"middle"},v>=1000?(v/1000)+"k":v))}}
 else{for(let i=0;i<=ticks;i++){const v=x0+(x1-x0)*i/ticks;svg.append(svgEl("text",{x:sx(v),y:H-pad.b+14,class:"tick","text-anchor":"middle"},fmt?fmt(v):v.toFixed(0)))}}
 svg.append(svgEl("text",{x:(pad.l+W-pad.r)/2,y:H-3,class:"tick","text-anchor":"middle"},xlab));
 return{sx,sy,add:(t,a,x)=>{const e=svgEl(t,a,x);svg.append(e);return e}};
}
function polyline(f,xs,ys,color,width){
 let d="";for(let i=0;i<xs.length;i++)d+=(i?"L":"M")+f.sx(xs[i]).toFixed(1)+" "+f.sy(ys[i]).toFixed(1);
 f.add("path",{d,fill:"none",stroke:color,"stroke-width":width||1.3,"stroke-linejoin":"round"});
}
function geomChart(el,r){
 const svg=svgEl("svg",{});el.append(svg);
 if(!r.geometry){svg.setAttribute("viewBox","0 0 320 220");svg.append(svgEl("text",{x:160,y:105,class:"tick","text-anchor":"middle"},"実測TF（幾何はTFに内蔵）"));svg.append(svgEl("text",{x:160,y:125,class:"tick","text-anchor":"middle"},"公称: 半径3.65 cmの8ch円形"));return}
 const xs=r.geometry.map(p=>p[0]),ys=r.geometry.map(p=>p[1]);
 const m=Math.max(.02,...xs.map(Math.abs),...ys.map(Math.abs))*1.45;
 const f=frame(svg,320,220,{l:42,r:10,t:10,b:30},-m,m,-m,m,"x (m) / 上=+y（左）",v=>v.toFixed(2));
 f.add("line",{x1:f.sx(0),y1:f.sy(-m),x2:f.sx(0),y2:f.sy(m),class:"gridline"});
 f.add("line",{x1:f.sx(-m),y1:f.sy(0),x2:f.sx(m),y2:f.sy(0),class:"gridline"});
 r.geometry.forEach((p,i)=>{
  f.add("circle",{cx:f.sx(p[0]),cy:f.sy(p[1]),r:5,fill:C(i),stroke:"#07110f"});
  f.add("text",{x:f.sx(p[0])+7,y:f.sy(p[1])-6,class:"tick"},"ch"+i);
 });
 f.add("text",{x:f.sx(m*.62),y:f.sy(m*.82),class:"tick"},"+x 前方→");
}
function stackChart(el,r){
 const svg=svgEl("svg",{});el.append(svg);
 const n=r.channels,vals=r.stacked.values,len=vals[0].length;
 const t1=r.stacked.startMs+r.stacked.stepMs*(len-1);
 const f=frame(svg,520,40+n*34,{l:46,r:8,t:8,b:30},r.stacked.startMs,t1,-.5,n-.5+.5,"時間 (ms)",v=>v.toFixed(0));
 for(let c=0;c<n;c++){
  const off=n-1-c;
  f.add("text",{x:6,y:f.sy(off)+3,class:"tick"},"ch"+c);
  const xs=[],ys=[];
  for(let i=0;i<len;i++){xs.push(r.stacked.startMs+i*r.stacked.stepMs);ys.push(off+vals[c][i]*.62)}
  polyline(f,xs,ys,C(c),1.1);
 }
}
function zoomChart(el,r){
 const svg=svgEl("svg",{});el.append(svg);
 const len=r.zoom.values[0].length,t1=r.zoom.startMs+r.zoom.stepMs*(len-1);
 const f=frame(svg,520,240,{l:46,r:8,t:8,b:30},r.zoom.startMs,t1,-1.05,1.05,"時間 (ms) — 直接音付近",v=>v.toFixed(1));
 f.add("line",{x1:f.sx(r.zoom.startMs),y1:f.sy(0),x2:f.sx(t1),y2:f.sy(0),class:"gridline"});
 for(let c=0;c<r.channels;c++){
  const xs=[],ys=[];
  for(let i=0;i<len;i++){xs.push(r.zoom.startMs+i*r.zoom.stepMs);ys.push(r.zoom.values[c][i])}
  polyline(f,xs,ys,C(c),1.2);
 }
}
function specChart(el,r){
 const svg=svgEl("svg",{});el.append(svg);
 const f=frame(svg,520,240,{l:46,r:8,t:8,b:30},100,20000,-60,3,"周波数 (Hz) — 1/6oct平滑・ピーク基準dB",null,true);
 for(const v of[-20,-40])f.add("line",{x1:f.sx(100),y1:f.sy(v),x2:f.sx(20000),y2:f.sy(v),class:"gridline"});
 for(let c=0;c<r.channels;c++)polyline(f,r.spectrum.freqs,r.spectrum.db[c].map(v=>Math.max(v,-60)),C(c),1.2);
}
const root=document.getElementById("sections");
for(const r of data.receivers){
 const sec=document.createElement("section");
 const legend=Array.from({length:r.channels},(_,i)=>`<span><i style="background:${C(i)}"></i>ch${i}</span>`).join("");
 sec.innerHTML=`<h2>${r.label}</h2><p class="desc">${r.description}</p><div class="legend">${legend}</div><div class="charts"></div>
 <div class="table-wrap"><table><thead><tr><th>ch</th><th>直接音ピーク (ms)</th><th>ピーク振幅（正規化）</th><th>RMSレベル (dB)</th></tr></thead><tbody>${
  r.metrics.map(m=>`<tr><td>ch${m.channel}</td><td>${m.directPeakMs.toFixed(3)}</td><td>${m.directPeakAmp.toFixed(3)}</td><td>${m.rmsDb.toFixed(1)}</td></tr>`).join("")
 }</tbody></table></div>`;
 root.append(sec);
 const holder=sec.querySelector(".charts");
 for(const[title,fn]of[["アレイ形状（上面図）",geomChart],["各チャネルIR（0–50 ms、ch別オフセット表示）",stackChart],["直接音ズーム（チャネル間遅延・レベル差）",zoomChart],["チャネル別スペクトル",specChart]]){
  const wrap=document.createElement("div");wrap.className="chart-wrap";
  wrap.innerHTML=`<h3>${title}</h3>`;holder.append(wrap);fn(wrap,r);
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
    parser.add_argument("--rir-seconds", type=float, default=.15)
    parser.add_argument("--tamago-zip", default=str(Path("tools") / "tamago_rectf.zip"))
    parser.add_argument("--output-json", default="results/receiver-report-results.json")
    parser.add_argument("--output-html", default="viewer/receiver-report.html")
    args = parser.parse_args()
    bundle = build_report(
        args.device, args.seed, args.spacing, args.max_order,
        args.rir_seconds, args.tamago_zip,
    )
    json_path, html_path = write_report(bundle, args.output_json, args.output_html)
    print(f"Results -> {json_path}; report -> {html_path}")


if __name__ == "__main__":
    main()
