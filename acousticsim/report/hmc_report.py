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
<!-- 数式レンダリングのみ MathJax (CDN) を使用: 本レポートに限りユーザー指定の例外 -->
<script>window.MathJax={tex:{inlineMath:[["\\(","\\)"]],displayMath:[["$$","$$"]]},chtml:{displayAlign:"left",displayIndent:"1em"}};</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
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
details.variants{margin:26px 0;border:1px solid var(--line);border-radius:14px;padding:6px 16px;background:color-mix(in srgb,var(--panel) 60%,transparent)}
details.variants>summary{cursor:pointer;color:var(--cyan);font-weight:600;font-size:15px;padding:8px 0}
details.variants[open]>summary{border-bottom:1px solid var(--line);margin-bottom:8px}
.symbols{margin-top:8px}
.symbols td,.symbols th{text-align:left;font-size:12.5px}
.symbols td:nth-child(3),.symbols th:nth-child(3){text-align:right;white-space:nowrap}
.symbols td.group{color:var(--cyan);font-weight:700;padding-top:12px;border-bottom-color:var(--line)}
</style></head><body><main>
<p class="eyebrow">Surface-Aligned Gaussian Soft Hit</p>
<h1>HMCシミュレーションパラメータ推定</h1>
<p class="report-nav">レポート: <a href="./">3Dビューワ</a> / <a href="alg-report.html">アルゴリズム</a> / <a href="density-report.html">密度・透過率</a> / <a href="ablation-report.html">アブレーション</a> / <a href="acoustix-comparison.html">AcoustiX比較</a> / <a href="cluster-report.html">クラスタリング</a> / <a href="receiver-report.html">受音伝達関数</a> / <a href="music-report.html">MUSIC定位</a> / <a href="mesh-comparison.html">メッシュ再構成</a> / <b>HMC推定</b></p>
<p class="lead" id="lead"></p>

<section class="method">
<h2>手法の詳細</h2>

<h3>1. 微分可能な順モデル</h3>
<p>3DGS Soft Hit（レイとスプラット（表面整列 Gaussian）の群との交差を1つの仮想ヒットに統合する本実装の中核演算。詳細は<a href="alg-report.html">アルゴリズム解説</a>）の<b>鏡像法</b>（image source 法: クラスタ代表平面で音源の鏡像を連鎖生成して鏡面経路を列挙する。同解説 §5）で経路集合 \(\{(L_p,\;k_p,\;\tau_p)\}_{p=1}^{P}\)（経路長・反射次数・到達時刻）を一度だけ計算して凍結する。推定対象は帯域ごとの<b>材料</b> — 反射エネルギー率 \(R_b\)（吸収されず面から戻るエネルギーの割合）と拡散配分率 \(d_b\)（そのうち拡散に回る割合。材料行は \([1-R_b,\ R_b(1-d_b),\ R_b d_b,\ 0]\)）— と空気吸収 \(\alpha\)・スケール \(s\) で、\(\theta=(\boldsymbol R,\boldsymbol d,\alpha,s)\)。鏡面経路の帯域別振幅ゲインは理想鏡面モデル</p>
$$
g_{p,b}(\theta) \;=\; s\,\frac{\big(R_b(1-d_b)\big)^{k_p/2}\, e^{-\alpha L_p}}{4\pi L_p}
\;=\; s\,\frac{\rho_b^{\,k_p}\, e^{-\alpha L_p}}{4\pi L_p},
\qquad
\rho_b \equiv \sqrt{R_b(1-d_b)}
$$
<p>で与える（\(\rho_b\) は鏡面の実効振幅反射率で、\(R_b, d_b\) からの導出量としてレポートに併記する）。</p>
<p>3DGS固有の scan-faithful モード（有限 Gaussian 支持と遮蔽を全区間で検証する既定設定）のカバー項 \((1-e^{-S_p})\)（\(S_p\): 経路 \(p\) の反射点を覆うスプラット支持（各 Gaussian の有限な広がり）の総和）は AcoustiX の振幅モデルに存在しないため除外する。RIR はAcoustiX一致カーネルで周波数領域合成する:</p>
$$
\hat{y}(t;\theta) \;=\; \mathcal{F}^{-1}\!\Big[\, E(f)\, \sum_{p=1}^{P} \tilde g_p(f;\theta)\, D_p(f) \,\Big](t)
$$
<p>ここで \(\tilde g_p(f;\theta)\) は帯域ゲイン \(g_{p,b}\) の周波数線形補間、\(D_p(f)\) は acoustix fractional delay の遅延応答（観測合成と同じく最先着の直接音のみ整数サンプルへ切り上げ、他は小数部 \(\phi_p\) に対し \(|\cos \pi\phi_p|\) の減衰を伴う）、\(E(f)\) は acoustix-sinc 励振テンプレートのスペクトルである。\(\theta \mapsto \hat y\) はすべてテンソル演算のため、勾配は autograd（torch の自動微分）で厳密に評価できる。</p>
<p><b>拡散反射の変種（B: ＋拡散反射）:</b> 各シーンは鏡面のみ（変種A、経路集合 \(\mathcal P_{\mathrm{spec}}\)）と、確率的散乱レイ（音源から一様方向に発射し面で反射を続けるレイ。アルゴリズム解説 §6）による拡散経路を加えた変種B（\(\mathcal P = \mathcal P_{\mathrm{spec}} \cup \mathcal P_{\mathrm{diff}}\)）の2通りで推定する。拡散経路 \(p \in \mathcal P_{\mathrm{diff}}\)（最終バウンスで Lambert 接続（拡散面の余弦則に従って受音点へ寄与を送る決定的な接続）、反射回数 \(k_p\)）は、中間バウンスごとにエネルギー \(R_b\)、最終接続で \(R_b d_b\) を運ぶため、振幅は \(R_b^{k_p/2}\sqrt{d_b}\) に比例する。シミュレータが生成時材料 \((\mathring R,\mathring d)=(0.81,\ 1/9)\)・\(\mathring\alpha=10^{-4}\) でトレースした帯域ゲイン \(\hat g_{p,b}\) から確率的幾何係数を凍結して再パラメータ化する:</p>
$$
g_{p,b}(\theta) \;=\; s\, \eta_{p,b}\, R_b^{\,k_p/2}\sqrt{d_b}\; e^{-\alpha L_p},
\qquad
\eta_{p,b} \;=\; \hat g_{p,b}\;\mathring R^{-k_p/2}\,\mathring d^{-1/2}\, e^{\mathring\alpha L_p}
$$
<p>\(\eta_{p,b}\) には Lambert 接続の \(\cos\theta_r/(\pi r_{\mathrm{recv}}^2)\)（\(\theta_r\): 最終バウンス面の法線と受音方向のなす角、\(r_{\mathrm{recv}}\): 最終バウンス点から受音点までの距離）、レイ立体角 \(1/(4\pi N_{\mathrm{ray}})\)、鏡面:拡散の分岐率、凍結された符号 \(\varsigma_p\in\{\pm1\}\)（シード固定の符号ランダム化）が含まれ、材料 \((R_b, d_b)\) 依存性は凍結幾何の上で厳密に \(R_b^{k_p/2}\sqrt{d_b}\) となる。変種Bの合成自己検証では観測も拡散経路込みの順モデルから生成する。AcoustiX観測（散乱オフ、真値 \(d_b=0\)）に対する変種Bは、観測に存在しない拡散尾部をモデルが持つ設定であり、事後分布が \(d_b\to0\)・\(\alpha\)・\(\sigma\) のどこへ過剰分を吸収させるかを変種Aとの比較で見る。なお変種A（鏡面のみ）では尤度が \(R_b(1-d_b)\) の組み合わせにしか依存しないため、\(d_b\) 単独は識別されず事前分布に支配される（導出量 \(\rho_b\) が識別可能量）。</p>
<figure>
<svg viewBox="0 0 900 280" role="img" aria-label="材料パラメータと経路係数">
<defs>
<marker id="mAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#ffbe5c"/></marker>
<marker id="mArP" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#c98bff"/></marker>
</defs>
<g font-family="system-ui" font-size="12">
<line x1="306" y1="24" x2="306" y2="256" stroke="#26453d"/>
<line x1="596" y1="24" x2="596" y2="256" stroke="#26453d"/>
<text x="24" y="36" fill="#e7f4ef">(a) 帯域 b の材料: エネルギー分割</text>
<rect x="28" y="64" width="49" height="40" fill="#547068"/>
<rect x="77" y="64" width="187" height="40" fill="#5de2c2" fill-opacity=".75"/>
<rect x="264" y="64" width="24" height="40" fill="#c98bff" fill-opacity=".85"/>
<text x="30" y="122" fill="#9cb7ae">吸収 1−R_b</text>
<text x="120" y="122" fill="#5de2c2">鏡面 R_b(1−d_b)</text>
<text x="238" y="140" fill="#c98bff">拡散 R_b·d_b</text>
<text x="28" y="182" fill="#e7f4ef">導出量: ρ_b = √(R_b(1−d_b))</text>
<text x="28" y="204" fill="#9cb7ae">R_b: 反射エネルギー率</text>
<text x="28" y="222" fill="#9cb7ae">d_b: 反射のうち拡散の割合</text>
<text x="28" y="248" fill="#9cb7ae">（図は生成時材料 R=0.81, d=1/9）</text>
<text x="326" y="36" fill="#e7f4ef">(b) 鏡面経路（k=2）</text>
<circle cx="340" cy="230" r="5" fill="#ffbe5c"/><text x="330" y="252" fill="#ffbe5c">音源</text>
<circle cx="576" cy="110" r="5" fill="#5de2c2"/><text x="548" y="98" fill="#5de2c2">受音点</text>
<path d="M340 230 L420 92" stroke="#ffbe5c" stroke-width="2" fill="none" marker-end="url(#mAr)"/>
<path d="M420 92 L500 224" stroke="#ffbe5c" stroke-width="2" fill="none" marker-end="url(#mAr)"/>
<path d="M500 224 L576 110" stroke="#ffbe5c" stroke-width="2" fill="none" marker-end="url(#mAr)"/>
<line x1="386" y1="86" x2="454" y2="86" stroke="#5de2c2" opacity=".6"/>
<line x1="466" y1="230" x2="534" y2="230" stroke="#5de2c2" opacity=".6"/>
<text x="352" y="74" fill="#5de2c2">×√(R(1−d))</text>
<text x="484" y="252" fill="#5de2c2">×√(R(1−d))</text>
<text x="326" y="146" fill="#9cb7ae">振幅係数 = (R(1−d))^(k/2)</text>
<text x="326" y="164" fill="#9cb7ae">　　　　 = ρ_b^k</text>
<text x="616" y="36" fill="#e7f4ef">(c) 拡散経路（k=2）</text>
<circle cx="630" cy="230" r="5" fill="#ffbe5c"/><text x="620" y="252" fill="#ffbe5c">音源</text>
<circle cx="866" cy="110" r="5" fill="#5de2c2"/><text x="838" y="98" fill="#5de2c2">受音点</text>
<path d="M630 230 L710 92" stroke="#c98bff" stroke-width="2" fill="none" marker-end="url(#mArP)"/>
<path d="M710 92 L790 224" stroke="#c98bff" stroke-width="2" fill="none" marker-end="url(#mArP)"/>
<path d="M790 224 L866 110" stroke="#c98bff" stroke-width="1.6" stroke-dasharray="5 4" fill="none" marker-end="url(#mArP)"/>
<line x1="676" y1="86" x2="744" y2="86" stroke="#5de2c2" opacity=".6"/>
<line x1="756" y1="230" x2="824" y2="230" stroke="#c98bff" opacity=".6"/>
<text x="654" y="74" fill="#5de2c2">×√R（継続）</text>
<text x="760" y="252" fill="#c98bff">×√(R·d)（Lambert接続）</text>
<text x="616" y="146" fill="#9cb7ae">振幅係数 = √R·√(Rd)</text>
<text x="616" y="164" fill="#9cb7ae">　　　　 = R^(k/2)·√d</text>
</g>
</svg>
<figcaption><b>図1: 材料パラメータ \((R_b, d_b)\) と経路係数。</b>(a) 帯域ごとの材料はエネルギーを吸収・鏡面・拡散に分割する。(b) 鏡面経路は反射のたびに振幅 \(\sqrt{R_b(1-d_b)}=\rho_b\) を掛ける。(c) 拡散経路は中間バウンスで \(\sqrt{R_b}\)（鏡面＋拡散の継続）、最終の Lambert 接続で \(\sqrt{R_b d_b}\) を掛けるため、振幅は \(R_b^{k/2}\sqrt{d_b}\) になる（§1 の式に対応）。</figcaption>
</figure>


<h3>2. 確率モデル・パラメータ変換・事前分布</h3>
$$
y \;\big|\; \theta,\sigma \;\sim\; \mathcal{N}\!\big(\hat y(\theta),\, \sigma^2 I_N\big),
\qquad
\log \mathrm{p}(y\mid\theta,\sigma) \;=\; -\,N\log\sigma \;-\; \frac{\lVert y-\hat y(\theta)\rVert_2^2}{2\sigma^2} \;+\; \text{const}
$$
<p>制約付きパラメータは非制約変数 \(z\in\mathbb{R}^{2B+3}=\mathbb{R}^{15}\) へ変換してサンプリングする（\(B=6\): 帯域数）:</p>
$$
R_b = \operatorname{logistic}(z_b),\qquad
d_b = \operatorname{logistic}(z_{B+b})\;(b=1..B),\qquad
\alpha = \alpha_{\mathrm{ref}}\, e^{z_{13}},\qquad
s = s_0\, e^{z_{14}},\qquad
\sigma = \sigma_0\, e^{z_{15}}
$$
<p>事前は \(z_b, z_{B+b} \sim \mathcal N(0, 1.5^2)\)、\(z_{13} \sim \mathcal N(0, 1.5^2)\)（\(\alpha_{\mathrm{ref}}=3\times10^{-4}\)、真値 \(10^{-4}\) から意図的にずらした事前中央値）、\(z_{14} \sim \mathcal N(0,1^2)\)、\(z_{15} \sim \mathcal N(0,1.5^2)\)。基準スケール \(s_0\) は生成時材料 \((\mathring R,\mathring d)\) での最小二乗フィット \(s_0 = \langle y, \hat y_0\rangle / \lVert \hat y_0\rVert^2\)、\(\sigma_0\) はその残差の標準偏差で初期化する。</p>

<h3>2b. 勾配較正（MAP）との比較</h3>
<p>同一の対数事後 \(\log\pi(z)\) を Adam（一次の確率的勾配最適化器）で最大化する<b>勾配較正</b> \(z^{\mathrm{MAP}} = \arg\max_z \log\pi(z)\)（<code>core/calibration_grad.py</code> の <code>calibrate_grad</code>、1000ステップ・学習率0.05。HMC側は <code>core/calibration_hmc.py</code> の <code>calibrate_hmc</code> で、両者は同一の <code>EstimationProblem</code>（順モデル・観測・基準スケール）を受け取り同形の結果を返す対のインターフェース）を、HMCと同じインターフェース（同じ \(\log\pi\)・同じ初期値 \(z=0\)）で実行する。これは MAP（maximum a posteriori: 事後最頻値の点推定）であり不確かさを持たない。レポートでは各パラメータについて較正値（青破線）を事後分布に重ね、表に \(|z^{\mathrm{MAP}}\text{の値}-\text{事後平均}|/\mathrm{SD}\) を示す — 事後が近ガウスなら両者はほぼ一致し（比 ≪1）、非対称・多峰・識別不能（変種Aの \(d_b\) など）では乖離する。HMCの初期値にもこの \(z^{\mathrm{MAP}}\) を用いる。</p>
<figure>
<svg viewBox="0 0 900 310" role="img" aria-label="識別可能性: 尾根とMAP対事後">
<g font-family="system-ui" font-size="12">
<line x1="452" y1="24" x2="452" y2="286" stroke="#26453d"/>
<text x="30" y="36" fill="#e7f4ef">(a) 変種A（鏡面のみ）: 尾根に沿って識別不能</text>
<line x1="70" y1="250" x2="430" y2="250" stroke="#547068"/>
<line x1="70" y1="58" x2="70" y2="254" stroke="#547068"/>
<text x="412" y="268" fill="#9cb7ae">R_b</text>
<text x="34" y="66" fill="#9cb7ae">d_b</text>
<text x="62" y="268" fill="#9cb7ae">0.55</text>
<path d="M202.2 250.0 L217.8 238.6 L233.3 227.8 L248.9 217.5 L264.4 207.8 L280.0 198.5 L295.6 189.7 L311.1 181.3 L326.7 173.2 L342.2 165.6 L357.8 158.2 L373.3 151.2 L388.9 144.4 L404.4 138.0 L420.0 131.8" fill="none" stroke="#5de2c2" stroke-width="16" opacity="0.14"/>
<path d="M202.2 250.0 L217.8 238.6 L233.3 227.8 L248.9 217.5 L264.4 207.8 L280.0 198.5 L295.6 189.7 L311.1 181.3 L326.7 173.2 L342.2 165.6 L357.8 158.2 L373.3 151.2 L388.9 144.4 L404.4 138.0 L420.0 131.8" fill="none" stroke="#5de2c2" stroke-width="1.2" opacity="0.7" stroke-dasharray="4 3"/>
<circle cx="218" cy="239" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="233" cy="228" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="249" cy="218" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="264" cy="208" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="280" cy="199" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="296" cy="190" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="311" cy="181" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="327" cy="173" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="342" cy="166" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="358" cy="158" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="373" cy="151" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="389" cy="144" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="404" cy="138" r="2.6" fill="#5de2c2" opacity=".8"/>
<circle cx="327" cy="173" r="5" fill="#7fb8ff"/>
<text x="337" y="165" fill="#7fb8ff">較正(MAP): 尾根上の1点で停滞</text>
<circle cx="202" cy="250" r="5" fill="none" stroke="#ff7795" stroke-width="2"/>
<text x="142" y="288" fill="#ff7795">設定値 (R=0.72, d=0)</text>
<text x="240" y="110" fill="#5de2c2">事後: 尾根 R(1−d)=ρ² に沿って広がる</text>
<text x="240" y="130" fill="#9cb7ae">（ρ_b=√(R(1−d)) だけが決まる）</text>
<text x="478" y="36" fill="#e7f4ef">(b) 変種B（＋拡散）/ 合成: d_b が拘束され識別可能</text>
<line x1="520" y1="250" x2="870" y2="250" stroke="#547068"/>
<line x1="520" y1="58" x2="520" y2="254" stroke="#547068"/>
<text x="852" y="268" fill="#9cb7ae">R_b</text>
<text x="484" y="66" fill="#9cb7ae">d_b</text>
<ellipse cx="722" cy="203" rx="34" ry="16" fill="#5de2c2" fill-opacity=".14" stroke="#5de2c2" stroke-opacity=".6" stroke-dasharray="4 3"/>
<circle cx="732" cy="203" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="735" cy="208" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="721" cy="211" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="713" cy="209" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="701" cy="202" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="713" cy="196" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="725" cy="194" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="742" cy="201" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="739" cy="205" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="727" cy="211" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="718" cy="207" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="703" cy="205" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="709" cy="199" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="720" cy="193" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="734" cy="198" r="2.6" fill="#5de2c2" opacity=".8"/><circle cx="739" cy="202" r="2.6" fill="#5de2c2" opacity=".8"/>
<circle cx="722" cy="203" r="5" fill="#7fb8ff"/>
<circle cx="722" cy="203" r="8" fill="none" stroke="#ff7795" stroke-width="1.6"/>
<text x="742" y="184" fill="#9cb7ae">設定値・較正・事後平均がほぼ一致</text>
<text x="560" y="110" fill="#9cb7ae">拡散尾部の振幅 R^(k/2)√d が d を直接拘束し、</text>
<text x="560" y="130" fill="#9cb7ae">事後はコンパクトな山になる</text>
</g>
</svg>
<figcaption><b>図2: 勾配較正（MAP）と事後分布の関係。</b>(a) 変種Aでは尤度が \(\rho_b^2=R_b(1-d_b)\) の組み合わせにしか依存しないため、\((R_b,d_b)\) 平面の尤度は曲線状の尾根になる。事後（シアン点）は尾根に沿って広がって \(d_b\) のESSが落ち、勾配較正（青）は尾根上の1点で停滞する — 識別可能な \(\rho_b\) は両者とも回復する。(b) 変種B・合成シーンでは拡散経路の振幅が \(d_b\) を拘束し、事後は設定値（赤）を含むコンパクトな分布になり、MAPと事後平均が一致する（表の比 \(|\text{較正}-\text{事後平均}|/\mathrm{SD}\) が小さい）。</figcaption>
</figure>


<h3>3. Hamiltonian Monte Carlo</h3>
<p>対象は \(\pi(z) \propto \mathrm{p}(y\mid z)\,\mathrm{p}(z)\)（\(\mathrm{p}(\cdot)\): 確率密度。立体で表記し、斜体の経路添字 \(p\) と区別する）。補助運動量 \(r \sim \mathcal N(0, M)\)（\(M\) は対角質量行列）を導入し、ハミルトニアン</p>
$$
H(z, r) \;=\; -\log \pi(z) \;+\; \tfrac{1}{2}\, r^{\top} M^{-1} r
$$
<p>を leapfrog 積分（ステップ幅 \(\varepsilon\)、ステップ数 \(N_{\mathrm{lf}}'\)、積分ステップ添字 \(i\)）で近似的に保存しながら軌道を生成する:</p>
$$
r_{i+\frac12} = r_i + \tfrac{\varepsilon}{2}\nabla_z \log\pi(z_i),\qquad
z_{i+1} = z_i + \varepsilon\, M^{-1} r_{i+\frac12},\qquad
r_{i+1} = r_{i+\frac12} + \tfrac{\varepsilon}{2}\nabla_z \log\pi(z_{i+1})
$$
<p>終端 \((z',r')\) で Metropolis 補正 \(a = \min\{1,\ \exp(H(z,r) - H(z',r'))\}\) により受理判定する。勾配 \(\nabla_z \log\pi\) は上記の順モデル全体（帯域補間・遅延応答・励振・逆FFT）を通じて自動微分で計算される。実装上の頑健化は次の3点:</p>
<p><b>(i) ステップ幅の適応（dual averaging（デュアル平均化）、目標受理率 \(\delta=0.8\)）:</b> warmup（チェーン（HMC が生成する標本列）の適応に使う予備反復。標本には含めない）の反復 \(u=1,2,\dots\) ごとに</p>
$$
\bar H_u = \Big(1 - \tfrac{1}{u + u_0}\Big)\bar H_{u-1} + \tfrac{\delta - a_u}{u + u_0},\qquad
\log\varepsilon_u = \mu - \tfrac{\sqrt{u}}{\gamma}\,\bar H_u,\qquad
\log\bar\varepsilon_u = u^{-\kappa}\log\varepsilon_u + (1 - u^{-\kappa})\log\bar\varepsilon_{u-1}
$$
<p>（\(a_u\): 反復 \(u\) の受理確率、\(\mu=\log(10\,\varepsilon_0)\)、\(\varepsilon_0=0.05\): 初期ステップ幅、\(\bar H_0=0\)、\(\gamma=0.05,\ u_0=10,\ \kappa=0.75\)）を更新し、warmup終了後は \(\bar\varepsilon\) に固定する。</p>
<p><b>(ii) 対角質量行列の適応:</b> warmup標本の後半窓から \(M = \operatorname{diag}\big(1/\widehat{\operatorname{Var}}(z)\big)\)（\(\widehat{\operatorname{Var}}\): 標本分散）を warmup の50%・85%時点で2回推定する。</p>
<p><b>(iii) 軌道長ジッタとMAP初期化:</b> 反復ごとに \(N_{\mathrm{lf}}' \sim \mathrm{Uniform}\{\lceil N_{\mathrm{lf}}/2\rceil,\dots,N_{\mathrm{lf}}\}\)（一様分布。\(N_{\mathrm{lf}}\): 設定上限、既定24）として leapfrog の共鳴（U-turn: 軌道が同じ場所へ往復して特定の次元が動かなくなる現象）を回避し、初期値 \(z^{(0)}\) には §2b の勾配較正 \(z^{\mathrm{MAP}}\) を用いて、warmup が病的領域（例: \(\alpha\) 過大で全反射が消え尤度が平坦化）へ迷い込むのを防ぐ。</p>
<figure>
<svg viewBox="0 0 900 300" role="img" aria-label="leapfrog軌道の模式図">
<defs>
<marker id="lfDot" viewBox="0 0 6 6" refX="3" refY="3" markerWidth="4" markerHeight="4"><circle cx="3" cy="3" r="2.4" fill="#ffbe5c"/></marker>
<marker id="lfAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#9cb7ae"/></marker>
</defs>
<g font-family="system-ui" font-size="12">
<ellipse cx="260" cy="155" rx="200" ry="88" fill="none" stroke="#26453d" stroke-width="1.2" transform="rotate(-20 260 155)"/><ellipse cx="260" cy="155" rx="140" ry="60" fill="none" stroke="#26453d" stroke-width="1.2" transform="rotate(-20 260 155)"/><ellipse cx="260" cy="155" rx="80" ry="33" fill="none" stroke="#26453d" stroke-width="1.2" transform="rotate(-20 260 155)"/>
<path d="M152.4 161.2 L113.9 202.1 L160.5 215.5 L195.5 236.0 L268.1 209.3 L341.6 188.9 L367.6 148.8 L406.1 107.9 L359.5 94.5" fill="none" stroke="#ffbe5c" stroke-width="2" marker-mid="url(#lfDot)"/>
<circle cx="152" cy="161" r="5" fill="#5de2c2"/>
<text x="116" y="185" fill="#5de2c2">現在の z</text>
<line x1="152" y1="161" x2="186" y2="121" stroke="#9cb7ae" stroke-width="1.6" marker-end="url(#lfAr)"/>
<text x="192" y="115" fill="#9cb7ae">運動量 r 〜 N(0, M)</text>
<circle cx="360" cy="94" r="5" fill="none" stroke="#5de2c2" stroke-width="2"/>
<text x="370" y="84" fill="#5de2c2">提案 z′（Metropolis 受理 a=min(1, e^(H−H′))）</text>

<text x="120" y="286" fill="#9cb7ae">log π(z) の等高線上を leapfrog（ステップ幅 ε × N′_lf 歩、点は各ステップ）でほぼエネルギー保存のまま移動</text>
<text x="560" y="60" fill="#e7f4ef">適応（warmup中）:</text>
<text x="560" y="84" fill="#9cb7ae">・ε: dual averaging（目標受理率 δ=0.8）</text>
<text x="560" y="106" fill="#9cb7ae">・M: 対角質量（50%・85%時点で再推定）</text>
<text x="560" y="128" fill="#9cb7ae">・N′_lf 〜 Uniform{⌈N_lf/2⌉..N_lf}（共鳴回避）</text>
<text x="560" y="150" fill="#9cb7ae">・初期値 z⁽⁰⁾ = z^MAP（勾配較正）</text>
</g>
</svg>
<figcaption><b>図3: HMC の1反復。</b>運動量 \(r\) を引き直し、ハミルトニアン \(H(z,r)\) をほぼ保存する leapfrog 積分（§3 の更新式）で対数事後の等高線に沿って遠くまで移動し、終端で Metropolis 補正により受理判定する。ステップ幅・質量行列・軌道長は warmup 中に適応される。</figcaption>
</figure>


<h3>4. 数値実装: 凍結スペクトル分解</h3>
<p>合成パイプライン（帯域補間・遅延応答・符号・励振）は帯域ゲイン \(g_{p,b}\) に線形で、経路幾何は凍結されているため、経路数×周波数ビンの総和を事前計算へ移す。\(\theta\) 依存で経路ごとに分離できないのは \(e^{-\alpha L_p}\) のみなので、凍結経路長の範囲 \([L_{\min}, L_{\max}]\) 上のチェビシェフ節点 \(x_1,\dots,x_J\)（\(J=20\)）による多項式補間 \(e^{-\alpha L} \approx \sum_j e^{-\alpha x_j}\, \ell_j(L)\)（\(L\): 経路長の変数、\(\ell_j\): 重心形式のカーディナル関数）で分離する。反射次数 \(k\)・帯域 \(b\)・節点 \(j\) ごとに凍結スペクトル</p>
$$
U^{\tau}_{k,b,j}(f) \;=\; \sum_{p\in\mathcal P_{\tau}:\,k_p=k} \varsigma_p\, B_{p,b}\, \ell_j(L_p)\, D_p(f),
\qquad \tau\in\{\mathrm{spec},\ \mathrm{diff}\}
$$
<p>ここで \(B_{p,b}\) は経路の基底振幅（鏡面経路では \(1/(4\pi L_p)\)、拡散経路では \(\eta_{p,b}\)。鏡面経路の符号は \(\varsigma_p=1\)）。鏡面と拡散で材料係数が異なるため、凍結スペクトルは経路種別 \(\tau\) ごとに分けて集約する。</p>
<p>を一度だけ集約すれば、以後の各評価は経路数に依存しない縮約</p>
$$
\hat y(t;\theta) \;=\; \mathcal F^{-1}\!\Big[\, E(f)\; s \sum_b W_b(f) \sum_k \sum_{j=1}^{J} e^{-\alpha x_j}
\Big( c^{\mathrm{spec}}_{k,b}\, U^{\mathrm{spec}}_{k,b,j}(f) + c^{\mathrm{diff}}_{k,b}\, U^{\mathrm{diff}}_{k,b,j}(f) \Big) \Big](t),
\qquad
c^{\mathrm{spec}}_{k,b} = \big(R_b(1-d_b)\big)^{k/2},\quad
c^{\mathrm{diff}}_{k,b} = R_b^{\,k/2}\sqrt{d_b}
$$
<p>（\(W_b(f)\): 帯域線形補間の重み）で済む。\(e^{-\alpha L}\) は整関数なのでチェビシェフ補間は超幾何収束し、\(J=20\) では想定される \(\alpha\) の全域で相対誤差が解の許容誤差より桁違いに小さい（テストで直接合成との一致を検証）。これにより数千本の拡散経路を含む変種Bでも、勾配1回の評価が鏡面のみと同程度のコストになり、HMCの数万回の勾配評価が現実的になる。</p>
<figure>
<svg viewBox="0 0 900 260" role="img" aria-label="凍結スペクトル分解のブロック図">
<defs>
<marker id="fsAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#547068"/></marker>
</defs>
<g font-family="system-ui" font-size="12">
<rect x="24" y="88" width="150" height="84" rx="10" fill="#12241f" stroke="#26453d"/>
<text x="99" y="118" fill="#e7f4ef" text-anchor="middle">凍結された経路</text>
<text x="99" y="138" fill="#9cb7ae" text-anchor="middle" font-size="11">ς·B·ℓ_j(L)·D_p(f)</text>
<text x="99" y="156" fill="#9cb7ae" text-anchor="middle" font-size="11">（数千本 × 周波数）</text>
<line x1="174" y1="130" x2="240" y2="130" stroke="#547068" stroke-width="1.4" marker-end="url(#fsAr)"/>
<text x="178" y="118" fill="#9cb7ae" font-size="11">一度だけ集約</text>
<rect x="250" y="60" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.1" stroke="#5de2c2" stroke-opacity=".45"/><rect x="256" y="66" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.15000000000000002" stroke="#5de2c2" stroke-opacity=".45"/><rect x="262" y="72" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.2" stroke="#5de2c2" stroke-opacity=".45"/><rect x="268" y="78" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.25" stroke="#5de2c2" stroke-opacity=".45"/><rect x="274" y="84" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.30000000000000004" stroke="#5de2c2" stroke-opacity=".45"/><rect x="286" y="60" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.1" stroke="#5de2c2" stroke-opacity=".45"/><rect x="292" y="66" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.15000000000000002" stroke="#5de2c2" stroke-opacity=".45"/><rect x="298" y="72" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.2" stroke="#5de2c2" stroke-opacity=".45"/><rect x="304" y="78" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.25" stroke="#5de2c2" stroke-opacity=".45"/><rect x="310" y="84" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.30000000000000004" stroke="#5de2c2" stroke-opacity=".45"/><rect x="322" y="60" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.1" stroke="#5de2c2" stroke-opacity=".45"/><rect x="328" y="66" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.15000000000000002" stroke="#5de2c2" stroke-opacity=".45"/><rect x="334" y="72" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.2" stroke="#5de2c2" stroke-opacity=".45"/><rect x="340" y="78" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.25" stroke="#5de2c2" stroke-opacity=".45"/><rect x="346" y="84" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.30000000000000004" stroke="#5de2c2" stroke-opacity=".45"/><rect x="358" y="60" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.1" stroke="#5de2c2" stroke-opacity=".45"/><rect x="364" y="66" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.15000000000000002" stroke="#5de2c2" stroke-opacity=".45"/><rect x="370" y="72" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.2" stroke="#5de2c2" stroke-opacity=".45"/><rect x="376" y="78" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.25" stroke="#5de2c2" stroke-opacity=".45"/><rect x="382" y="84" width="30" height="52" rx="3" fill="#5de2c2" fill-opacity="0.30000000000000004" stroke="#5de2c2" stroke-opacity=".45"/><rect x="250" y="150" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.1" stroke="#c98bff" stroke-opacity=".45"/><rect x="256" y="156" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.15000000000000002" stroke="#c98bff" stroke-opacity=".45"/><rect x="262" y="162" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.2" stroke="#c98bff" stroke-opacity=".45"/><rect x="268" y="168" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.25" stroke="#c98bff" stroke-opacity=".45"/><rect x="274" y="174" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.30000000000000004" stroke="#c98bff" stroke-opacity=".45"/><rect x="286" y="150" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.1" stroke="#c98bff" stroke-opacity=".45"/><rect x="292" y="156" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.15000000000000002" stroke="#c98bff" stroke-opacity=".45"/><rect x="298" y="162" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.2" stroke="#c98bff" stroke-opacity=".45"/><rect x="304" y="168" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.25" stroke="#c98bff" stroke-opacity=".45"/><rect x="310" y="174" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.30000000000000004" stroke="#c98bff" stroke-opacity=".45"/><rect x="322" y="150" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.1" stroke="#c98bff" stroke-opacity=".45"/><rect x="328" y="156" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.15000000000000002" stroke="#c98bff" stroke-opacity=".45"/><rect x="334" y="162" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.2" stroke="#c98bff" stroke-opacity=".45"/><rect x="340" y="168" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.25" stroke="#c98bff" stroke-opacity=".45"/><rect x="346" y="174" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.30000000000000004" stroke="#c98bff" stroke-opacity=".45"/><rect x="358" y="150" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.1" stroke="#c98bff" stroke-opacity=".45"/><rect x="364" y="156" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.15000000000000002" stroke="#c98bff" stroke-opacity=".45"/><rect x="370" y="162" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.2" stroke="#c98bff" stroke-opacity=".45"/><rect x="376" y="168" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.25" stroke="#c98bff" stroke-opacity=".45"/><rect x="382" y="174" width="30" height="52" rx="3" fill="#c98bff" fill-opacity="0.30000000000000004" stroke="#c98bff" stroke-opacity=".45"/>
<text x="250" y="52" fill="#5de2c2" font-size="11">U^spec_(k,b,j)(f)　k: 次数 →</text>
<text x="250" y="238" fill="#c98bff" font-size="11">U^diff_(k,b,j)(f)（j: チェビシェフ節点は奥行き）</text>
<line x1="420" y1="130" x2="482" y2="130" stroke="#547068" stroke-width="1.4" marker-end="url(#fsAr)"/>
<text x="424" y="112" fill="#e7f4ef" font-size="11">× 係数（毎評価）</text>
<text x="424" y="152" fill="#9cb7ae" font-size="11">c^τ_(k,b)(R,d)·e^(−αx_j)</text>
<rect x="486" y="96" width="120" height="68" rx="10" fill="#12241f" stroke="#26453d"/>
<text x="546" y="124" fill="#e7f4ef" text-anchor="middle">Σ → ×W_b(f)</text>
<text x="546" y="146" fill="#9cb7ae" text-anchor="middle" font-size="11">帯域補間・合算</text>
<line x1="606" y1="130" x2="650" y2="130" stroke="#547068" stroke-width="1.4" marker-end="url(#fsAr)"/>
<rect x="654" y="96" width="96" height="68" rx="10" fill="#12241f" stroke="#26453d"/>
<text x="702" y="124" fill="#e7f4ef" text-anchor="middle">×E(f)</text>
<text x="702" y="146" fill="#9cb7ae" text-anchor="middle" font-size="11">励振→逆FFT</text>
<line x1="750" y1="130" x2="792" y2="130" stroke="#547068" stroke-width="1.4" marker-end="url(#fsAr)"/>
<text x="796" y="118" fill="#e7f4ef">ŷ(t;θ)</text>
<path d="M796 150 l6 -18 l6 26 l6 -14 l6 10 l6 -6 l6 4 l6 -3 l6 2 l6 -1 l6 1 l6 -1" stroke="#ffbe5c" stroke-width="1.6" fill="none"/>
<text x="24" y="212" fill="#9cb7ae">経路数×周波数の総和は事前計算に移り、勾配1回の評価は係数の縮約（経路数非依存、〜30 ms）だけになる</text>
</g>
</svg>
<figcaption><b>図4: 凍結スペクトル分解（§4 の式に対応）。</b>数千本の経路×周波数の総和を、経路種別 \(\tau\)・反射次数 \(k\)・帯域 \(b\)・チェビシェフ節点 \(j\) ごとの凍結スペクトル \(U^{\tau}_{k,b,j}(f)\) に一度だけ集約する。以後の各評価は材料係数 \(c^{\tau}_{k,b}(R_b,d_b)\) とチェビシェフ係数 \(e^{-\alpha x_j}\) を掛けて足すだけで、HMCと勾配較正の数万回の勾配評価が現実的になる。</figcaption>
</figure>


<h3>5. 診断</h3>
<p>有効サンプル数 ESS（effective sample size）は Geyer の初期正値系列による自己相関和で推定する:</p>
$$
\mathrm{ESS} \;=\; \frac{n}{1 + 2\sum_{q\ge1} \hat\rho_q}
\qquad(n:\ \text{本サンプル数、}\hat\rho_q:\ \text{ラグ}\,q\,\text{の標本自己相関。連続ペア和が正の区間まで加算})
$$
<p>併せて受理率・トレース（標本値の推移図）・事後平均での相対残差 \(\lVert y-\hat y\rVert_2/\lVert y\rVert_2\) を各シーンに掲載する。合成自己検証シーン（0-1〜0-5）は観測を順モデル自身＋1%雑音で生成した統制条件であり、順モデルが正しいときに全パラメータが90%信用区間内で真値を回復することを確認する。AcoustiX観測シーン（1, 2）では残る合成系統差を \(\sigma\) と \(s\) が吸収し、\(\rho_b\) は実効値として推定される。</p>

<h3>6. 記号の定義一覧</h3>
<p>本節までに現れる全記号の定義。記号は全体で一意である。唯一の例外は \(\pi\) で、引数なしは円周率（例: \(4\pi L_p\)）、引数付き \(\pi(z)\) は目標分布を表し、表記で区別できる。確率密度 \(\mathrm{p}(\cdot)\)（立体）と経路添字 \(p\)（斜体）も書体で区別する。</p>
<div class="table-wrap symbols"><table>
<thead><tr><th>記号</th><th>定義</th><th>初出</th></tr></thead>
<tbody>
<tr><td colspan="3" class="group">順モデル</td></tr>
<tr><td>\(p\)</td><td>経路の添字（下付きでのみ使用）</td><td>§1</td></tr>
<tr><td>\(P\)</td><td>凍結された経路の総数</td><td>§1</td></tr>
<tr><td>\(\mathcal P,\ \mathcal P_{\mathrm{spec}},\ \mathcal P_{\mathrm{diff}}\)</td><td>全経路集合と、その鏡面（鏡像法）・拡散（散乱レイ）部分集合（変種B）</td><td>§1</td></tr>
<tr><td>\(L_p\)</td><td>経路 \(p\) の全長 [m]（全区間の合計）</td><td>§1</td></tr>
<tr><td>\(k_p\)</td><td>経路 \(p\) の反射（バウンス）回数。直接音は \(k_p=0\)</td><td>§1</td></tr>
<tr><td>\(\tau_p\)</td><td>経路 \(p\) の到達時刻 [s]（\(=L_p/c\)、音速 \(c=343\) m/s。最先着の直接音のみ整数サンプルへ切り上げ）</td><td>§1</td></tr>
<tr><td>\(\theta=(\boldsymbol R,\boldsymbol d,\alpha,s)\)</td><td>推定対象の物理パラメータの組（材料＋空気吸収＋スケール）</td><td>§1</td></tr>
<tr><td>\(R_b\)</td><td>帯域 \(b\) の反射エネルギー率（材料。吸収されず面から戻る割合）</td><td>§1</td></tr>
<tr><td>\(d_b\)</td><td>帯域 \(b\) の拡散配分率（反射エネルギーのうち拡散に回る割合）</td><td>§1</td></tr>
<tr><td>\(b\)</td><td>周波数帯域の添字（\(b=1..6\): 125, 250, 500, 1000, 2000, 4000 Hz）</td><td>§1</td></tr>
<tr><td>\(\rho_b\)</td><td>鏡面の実効振幅反射率 \(\sqrt{R_b(1-d_b)}\)（導出量として併記）</td><td>§1</td></tr>
<tr><td>\(\alpha\)</td><td>空気吸収係数 [1/m]（振幅減衰 \(e^{-\alpha L}\)）</td><td>§1</td></tr>
<tr><td>\(s\)</td><td>グローバルスケール（両エンジンの音源ゲイン規約差を吸収）</td><td>§1</td></tr>
<tr><td>\(g_{p,b}(\theta)\)</td><td>経路 \(p\)・帯域 \(b\) の振幅ゲイン</td><td>§1</td></tr>
<tr><td>\(e\)</td><td>自然対数の底</td><td>§1</td></tr>
<tr><td>\(S_p\)</td><td>経路 \(p\) の反射点を覆うスプラット支持（Soft Hit の重み）の総和（カバー項 \(1-e^{-S_p}\)。本モデルでは除外）</td><td>§1</td></tr>
<tr><td>\(\hat y(t;\theta)\)</td><td>順モデルが合成するRIR（\(t\): 時間 [s]）</td><td>§1</td></tr>
<tr><td>\(\mathcal F^{-1}\)</td><td>逆フーリエ変換（実装は逆FFT）</td><td>§1</td></tr>
<tr><td>\(f\)</td><td>周波数 [Hz]</td><td>§1</td></tr>
<tr><td>\(E(f)\)</td><td>acoustix-sinc 励振テンプレートのスペクトル</td><td>§1</td></tr>
<tr><td>\(\tilde g_p(f;\theta)\)</td><td>帯域ゲイン \(g_{p,b}\) の周波数線形補間</td><td>§1</td></tr>
<tr><td>\(D_p(f)\)</td><td>経路 \(p\) の遅延応答（acoustix fractional delay）</td><td>§1</td></tr>
<tr><td>\(\phi_p\)</td><td>経路 \(p\) の遅延のサンプル小数部（減衰係数 \(|\cos\pi\phi_p|\)）</td><td>§1</td></tr>
<tr><td>\(\hat g_{p,b}\)</td><td>シミュレータが生成時にトレースした拡散経路の帯域ゲイン</td><td>§1</td></tr>
<tr><td>\(\mathring R,\ \mathring d,\ \mathring\alpha\)</td><td>生成時の材料と空気吸収（\(0.81,\ 1/9,\ 10^{-4}\): 既定材料 [0.18, 0.72, 0.09, 0.01] の縮約）</td><td>§1</td></tr>
<tr><td>\(\eta_{p,b}\)</td><td>拡散経路の凍結確率的幾何係数（\(\hat g_{p,b}\,\mathring R^{-k_p/2}\mathring d^{-1/2} e^{\mathring\alpha L_p}\)）</td><td>§1</td></tr>
<tr><td>\(\theta_r\)</td><td>最終バウンス面の法線と受音方向のなす角（Lambert 接続）</td><td>§1</td></tr>
<tr><td>\(r_{\mathrm{recv}}\)</td><td>最終バウンス点から受音点までの距離 [m]</td><td>§1</td></tr>
<tr><td>\(N_{\mathrm{ray}}\)</td><td>散乱レイの本数（既定2048）</td><td>§1</td></tr>
<tr><td>\(\varsigma_p\)</td><td>経路 \(p\) の凍結符号 \(\in\{\pm1\}\)（拡散経路のシード固定符号ランダム化）</td><td>§1</td></tr>
<tr><td>\(R_b,\ R_{\mathrm{diff},b}\)</td><td>帯域 \(b\) の総反射エネルギーと、その拡散成分</td><td>§1</td></tr>
<tr><td>\(d_b\)</td><td>拡散配分率 \(R_{\mathrm{diff},b}/R_b\)（固定と仮定）</td><td>§1</td></tr>
<tr><td colspan="3" class="group">確率モデル・事前分布</td></tr>
<tr><td>\(y\)</td><td>観測インパルス応答（AcoustiX matched、または合成自己検証の順モデル出力＋雑音）</td><td>§2</td></tr>
<tr><td>\(N\)</td><td>観測IRのサンプル数（\(I_N\): \(N\times N\) 単位行列）</td><td>§2</td></tr>
<tr><td>\(\mathcal N(\cdot,\cdot)\)</td><td>正規分布</td><td>§2</td></tr>
<tr><td>\(\mathrm{p}(\cdot)\)</td><td>確率密度関数（立体表記。斜体の経路添字 \(p\) とは別記号）</td><td>§2</td></tr>
<tr><td>\(\sigma\)</td><td>観測ノイズの標準偏差（推定対象）</td><td>§2</td></tr>
<tr><td>\(z\in\mathbb R^{15}\)</td><td>非制約サンプリング変数（\(z_1..z_6\to R_b\)、\(z_7..z_{12}\to d_b\)、\(z_{13}\to\alpha\)、\(z_{14}\to s\)、\(z_{15}\to\sigma\)）</td><td>§2</td></tr>
<tr><td>\(z^{\mathrm{MAP}}\)</td><td>勾配較正の推定値（同一の対数事後を Adam で最大化した MAP 点。§2b）</td><td>§2b</td></tr>
<tr><td>\(\operatorname{logistic}\)</td><td>\(x\mapsto 1/(1+e^{-x})\)</td><td>§2</td></tr>
<tr><td>\(\alpha_{\mathrm{ref}}\)</td><td>\(\alpha\) の対数正規（lognormal）事前の中央値 \(3\times10^{-4}\)（真値からずらした値）</td><td>§2</td></tr>
<tr><td>\(s_0\)</td><td>基準スケール: 設定値パラメータでの最小二乗フィット \(\langle y,\hat y_0\rangle/\lVert\hat y_0\rVert^2\)</td><td>§2</td></tr>
<tr><td>\(\hat y_0\)</td><td>設定値パラメータ \((\mathring\rho,\mathring\alpha,s{=}1)\) でのモデルRIR</td><td>§2</td></tr>
<tr><td>\(\sigma_0\)</td><td>基準ノイズ: 上記フィット残差の標準偏差</td><td>§2</td></tr>
<tr><td>\(\langle\cdot,\cdot\rangle,\ \lVert\cdot\rVert_2\)</td><td>ユークリッド内積とL2ノルム</td><td>§2</td></tr>
<tr><td colspan="3" class="group">Hamiltonian Monte Carlo</td></tr>
<tr><td>\(\pi\)</td><td>円周率（引数なしのとき）</td><td>§1</td></tr>
<tr><td>\(\pi(z)\)</td><td>目標分布（非正規化事後密度。引数付きのとき）</td><td>§3</td></tr>
<tr><td>\(r\)</td><td>補助運動量ベクトル \(\in\mathbb R^{15}\)</td><td>§3</td></tr>
<tr><td>\(M\)</td><td>対角質量行列（\(r\sim\mathcal N(0,M)\)）</td><td>§3</td></tr>
<tr><td>\(H(z,r)\)</td><td>ハミルトニアン</td><td>§3</td></tr>
<tr><td>\(\varepsilon\)</td><td>leapfrog ステップ幅（\(\varepsilon_0=0.05\): 初期値、\(\varepsilon_u\): 反復 \(u\) の値、\(\bar\varepsilon_u\): その対数平均）</td><td>§3</td></tr>
<tr><td>\(i\)</td><td>leapfrog 積分ステップの添字</td><td>§3</td></tr>
<tr><td>\(N_{\mathrm{lf}},\ N_{\mathrm{lf}}'\)</td><td>leapfrog ステップ数の設定上限（既定24）と、反復ごとにジッタされた実ステップ数</td><td>§3</td></tr>
<tr><td>\((z',r')\)</td><td>leapfrog 軌道の終端状態</td><td>§3</td></tr>
<tr><td>\(a,\ a_u\)</td><td>Metropolis 受理確率（\(a_u\): warmup 反復 \(u\) での値）</td><td>§3</td></tr>
<tr><td>\(u,\ u_0\)</td><td>warmup 反復番号と dual averaging の安定化オフセット（\(u_0=10\)）</td><td>§3</td></tr>
<tr><td>\(\bar H_u\)</td><td>受理率誤差 \(\delta-a_u\) の移動平均（\(\bar H_0=0\)）</td><td>§3</td></tr>
<tr><td>\(\mu\)</td><td>dual averaging の吸引点 \(\log(10\,\varepsilon_0)\)</td><td>§3</td></tr>
<tr><td>\(\gamma,\ \kappa\)</td><td>dual averaging の減衰係数（\(0.05\)）と平均化指数（\(0.75\)）</td><td>§3</td></tr>
<tr><td>\(\delta\)</td><td>目標受理率 \(0.8\)</td><td>§3</td></tr>
<tr><td>\(\widehat{\operatorname{Var}}(z)\)</td><td>warmup 標本後半窓の成分別標本分散</td><td>§3</td></tr>
<tr><td>\(z^{(0)}\)</td><td>チェーン初期値（＝勾配較正 \(z^{\mathrm{MAP}}\)）</td><td>§3</td></tr>
<tr><td colspan="3" class="group">数値実装</td></tr>
<tr><td>\(L\)</td><td>経路長を走る変数 [m]（補間対象 \(e^{-\alpha L}\) の引数）</td><td>§4</td></tr>
<tr><td>\([L_{\min},L_{\max}]\)</td><td>凍結経路長の範囲</td><td>§4</td></tr>
<tr><td>\(j,\ J\)</td><td>チェビシェフ節点の添字と個数（\(J=20\)）</td><td>§4</td></tr>
<tr><td>\(x_j\)</td><td>\([L_{\min},L_{\max}]\) 上のチェビシェフ節点</td><td>§4</td></tr>
<tr><td>\(\ell_j(L)\)</td><td>重心形式のカーディナル関数（節点 \(x_j\) で1、他の節点で0）</td><td>§4</td></tr>
<tr><td>\(k\)</td><td>反射次数を走る総和添字（\(k=0,\dots,\max_p k_p\)）</td><td>§4</td></tr>
<tr><td>\(B_{p,b}\)</td><td>経路 \(p\)・帯域 \(b\) の基底振幅（鏡面: \(1/(4\pi L_p)\)、拡散: \(\eta_{p,b}\)）</td><td>§4</td></tr>
<tr><td>\(U^{\tau}_{k,b,j}(f)\)</td><td>経路種別 \(\tau\in\{\mathrm{spec},\mathrm{diff}\}\)・次数 \(k\)・帯域 \(b\)・節点 \(j\) の凍結スペクトル</td><td>§4</td></tr>
<tr><td>\(c^{\mathrm{spec}}_{k,b},\ c^{\mathrm{diff}}_{k,b}\)</td><td>材料係数 \((R_b(1-d_b))^{k/2}\)・\(R_b^{k/2}\sqrt{d_b}\)</td><td>§4</td></tr>
<tr><td>\(W_b(f)\)</td><td>帯域線形補間の重み（\(\tilde g_p(f)=\sum_b W_b(f)\,g_{p,b}\)）</td><td>§4</td></tr>
<tr><td colspan="3" class="group">診断</td></tr>
<tr><td>\(\mathrm{ESS}\)</td><td>有効サンプル数（Geyer 初期正値系列）</td><td>§5</td></tr>
<tr><td>\(n\)</td><td>本サンプル数（既定600）</td><td>§5</td></tr>
<tr><td>\(q,\ \hat\rho_q\)</td><td>自己相関のラグと、ラグ \(q\) の標本自己相関</td><td>§5</td></tr>
</tbody></table></div>
</section>

<div id="comparison"></div>
<div id="sections"></div>
<p class="note" id="footNote"></p>
</main>
<script>
"use strict";
const data=__DATA__;
const cfg=data.config;
const COL={obs:"#ffbe5c",model:"#5de2c2",truth:"#ff7795",diffuse:"#c98bff",map:"#7fb8ff"};
document.getElementById("lead").textContent=
 `AcoustiX（解析メッシュ・一致条件）のインパルス応答を観測 y とし、3DGS Soft Hit（表面整列 Gaussian 上のレイ交差統合演算。アルゴリズム解説ページ参照）の微分可能なRIR（ルームインパルス応答）合成 y=RIR(θ)+ε を順モデルとして、θ=（${cfg.parameters}）の事後分布を Hamiltonian Monte Carlo（leapfrog積分 ${cfg.hmc.leapfrog}歩、適応用の予備反復 warmup ${cfg.hmc.warmup}＋本サンプル ${cfg.hmc.samples}、ステップ幅のデュアル平均化・対角質量適応）で推定した。経路幾何（長さ・反射次数・到達時刻・Soft Hitカバー項）は3DGSで一度だけ計算して固定し、勾配は torch autograd がRIR合成（${cfg.kernels}）を通して伝播する。設定値は 実効反射率 ρ=√0.72≈0.849（R=0.72, d=0）・α=1e-4 で、両エンジンの残る系統差（励振カーネル・Fresnel反射の入射角依存）は σ とスケール s が吸収する。さらに同一の対数事後を勾配法（Adam）で最大化する勾配較正（MAP点推定、core/calibration_grad.py の calibrate_grad、1000ステップ。HMCは calibration_hmc.py の calibrate_hmc で同一インターフェース）を各シーンで実行し、点推定と事後分布を比較する（表の較正列・分布上の青破線・IR包絡の青系列）。各シーンは〔A: 鏡面のみ〕（鏡像法の鏡面経路のみ）と〔B: ＋拡散反射〕（確率的散乱レイ ${cfg.diffuse?cfg.diffuse.rays:0}本・最大${cfg.diffuse?cfg.diffuse.maxBounces:0}バウンスの拡散経路を順モデルに追加、diffuse_enabled=True）の2変種で推定し比較する。`;
document.getElementById("footNote").textContent=
 `事後分布の赤縦破線は設定値（真値）、青破線は勾配較正（MAP）。ESSはGeyer初期正値系列による有効サンプル数。残差はIR全長の相対L2。変種A（鏡面のみ）の拡散配分 d_b は識別不能で事前分布に支配される（手法 §1・§2b 参照）。このため変種Aでは d_b（と尾根に沿って交換する α）のESSが1桁まで落ちるが、識別可能な ρ_b・s・σ のESSは十分であり、事後平均のρは較正（尾根上で停滞しやすい）より安定する。ρの帯域差はAcoustiXのFresnel反射（入射角・周波数依存）を角度非依存の帯域反射率で近似した実効値を表す。変種Bの拡散経路は凍結された確率的幾何係数上で ρ_b^k・e^(−αL) を再パラメータ化したもの（手法の詳細 §1・§4 参照）。`;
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
(function renderComparison(){
 const groups=new Map();
 for(const s of data.scenes){
  if(!groups.has(s.baseId))groups.set(s.baseId,{});
  groups.get(s.baseId)[s.variant||"specular"]=s;
 }
 const pairs=[...groups.values()].filter(p=>p.specular&&p.diffuse);
 if(!pairs.length)return;
 const mainPairs=pairs.filter(p=>!(p.specular.baseId||'').startsWith('thin-pillar'));
 const thinPairs=pairs.filter(p=>(p.specular.baseId||'').startsWith('thin-pillar'));
 const holder=document.getElementById("comparison");
 const rhoBar=s=>{const r=s.params.slice(0,6);return{mean:r.reduce((a,p)=>a+p.mean,0)/6,std:r.reduce((a,p)=>a+p.std,0)/6}};
 const get=(s,n)=>s.params.find(p=>p.name===n);
 const rowHtml=p=>{
  const a=rhoBar(p.specular),b=rhoBar(p.diffuse);
  const name=p.specular.label.replace(/〔.*$/,"");
  return`<tr><td>${name}</td>
   <td>${p.specular.paths}</td><td>${p.diffuse.specularPaths}+${p.diffuse.diffusePaths}</td>
   <td>${p.specular.residualAtPosteriorMean}</td><td>${p.diffuse.residualAtPosteriorMean}</td>
   <td>${a.mean.toPrecision(4)}±${a.std.toPrecision(2)}</td><td>${b.mean.toPrecision(4)}±${b.std.toPrecision(2)}</td>
   <td>${(b.mean-a.mean>=0?"+":"")+(b.mean-a.mean).toFixed(4)}</td>
   <td>${get(p.specular,"alpha").mean.toPrecision(3)}</td><td>${get(p.diffuse,"alpha").mean.toPrecision(3)}</td>
   <td>${get(p.specular,"sigma").mean.toPrecision(3)}</td><td>${get(p.diffuse,"sigma").mean.toPrecision(3)}</td></tr>`;
 };
 const rows=mainPairs.map(rowHtml).join("");
 const headHtml=`<tr><th>シーン</th><th>経路数 A</th><th>経路数 B（鏡面+拡散）</th><th>残差 A</th><th>残差 B</th><th>ρ̄ A</th><th>ρ̄ B</th><th>Δρ̄ (B−A)</th><th>α A</th><th>α B</th><th>σ A</th><th>σ B</th></tr>`;
 holder.innerHTML=`<h2>変種比較: 〔A: 鏡面のみ〕 vs 〔B: ＋拡散反射〕</h2>
 <p class="desc">同一観測（合成シーンは各変種の順モデル自身から生成）に対する2変種の事後推定の要約。ρ̄ は6帯域の事後平均の平均（±は帯域平均SD）。合成シーンでは両変種とも真値回復が期待され、AcoustiX観測シーン（散乱オフ）では変種Bの拡散尾部の過剰分が ρ・s・σ の実効値へ吸収される様子が現れる。</p>
 <div class="table-wrap"><table><thead>${headHtml}</thead><tbody>${rows}</tbody></table></div>
 <div class="legend"><span><i style="background:${COL.model}"></i>A: 鏡面のみ</span><span><i style="background:${COL.diffuse}"></i>B: ＋拡散反射</span><span><i style="background:${COL.truth}"></i>設定値（真値）</span></div>
 <div class="charts" id="bandCharts"></div>
 <div id="thinComparison"></div>`;
 const addCharts=(container,list)=>{
  for(const p of list){
   const wrap=document.createElement("div");wrap.className="chart-wrap";
   wrap.innerHTML=`<h3>${p.specular.label.replace(/〔.*$/,"")} — 帯域別 ρ 事後平均±SD</h3>`;
   container.append(wrap);
   bandChart(wrap,p);
  }
 };
 addCharts(holder.querySelector("#bandCharts"),mainPairs);
 if(thinPairs.length){
  const det=document.createElement("details");det.className="variants";
  det.innerHTML=`<summary>2d) 細柱の森（半径スイープ 10バリアント）の変種比較を表示/非表示</summary>
  <div class="table-wrap"><table><thead>${headHtml}</thead><tbody>${thinPairs.map(rowHtml).join("")}</tbody></table></div>
  <div class="charts"></div>`;
  holder.querySelector("#thinComparison").append(det);
  addCharts(det.querySelector(".charts"),thinPairs);
 }
})();
const root=document.getElementById("sections");
let thinRoot=null;
function sceneTarget(scene){
 if(!(scene.baseId||'').startsWith('thin-pillar'))return root;
 if(!thinRoot){
  const det=document.createElement('details');det.className='variants';
  det.innerHTML='<summary>2d) 細柱の森（半径スイープ 10バリアント × 変種A/B）のシーン別詳細を表示/非表示</summary>';
  root.append(det);thinRoot=det;
 }
 return thinRoot;
}
for(const scene of data.scenes){
 const sec=document.createElement("section");
 const fmtSig=(v,d=4)=>v==null?"—":Number(v).toPrecision(d);
 sec.innerHTML=`<h2>${scene.label}</h2>
 <p class="desc">${scene.description} — 観測: ${scene.observation}、3DGS経路 ${scene.diffusePaths?`${scene.paths}本（鏡面${scene.specularPaths}+拡散${scene.diffusePaths}）`:`${scene.paths}本`}（幾何固定）。HMC受理率 ${scene.acceptance}、ステップ ${scene.stepSize}。相対残差: 設定値 ${scene.residualAtConfigured} → 勾配較正(MAP) ${scene.residualAtCalibration??"—"} → 事後平均 ${scene.residualAtPosteriorMean}。</p>
 <div class="legend"><span><i style="background:${COL.obs}"></i>観測</span><span><i style="background:${COL.model}"></i>HMC事後平均の再構成 / 事後分布</span><span><i style="background:${COL.map}"></i>勾配較正（MAP）の再構成 / 点推定</span><span><i style="background:${COL.truth}"></i>設定値（真値）</span></div>
 <div class="charts wide"><div class="chart-wrap"><h3>IR包絡: 観測 vs 勾配較正（MAP） vs 事後平均再構成（正規化）</h3></div></div>
 <div class="table-wrap"><table><thead><tr><th>パラメータ</th><th>設定値</th><th>勾配較正(MAP)</th><th>HMC事後平均</th><th>|設定値−較正|</th><th>|設定値−事後平均|</th><th>SD</th><th>90%区間</th><th>ESS</th><th>|較正−事後平均|/SD</th></tr></thead><tbody>${
  scene.params.map(p=>`<tr><td>${p.label}</td><td>${p.trueValue==null?"—":fmtSig(p.trueValue)}</td><td style="color:${COL.map}">${p.map==null?"—":fmtSig(p.map)}</td><td>${fmtSig(p.mean)}</td><td>${p.trueValue==null||p.map==null?"—":fmtSig(Math.abs(p.trueValue-p.map),3)}</td><td>${p.trueValue==null?"—":fmtSig(Math.abs(p.trueValue-p.mean),3)}</td><td>${fmtSig(p.std,3)}</td><td>[${fmtSig(p.q05)}, ${fmtSig(p.q95)}]</td><td>${p.ess}</td><td>${p.map==null?"—":(Math.abs(p.map-p.mean)/Math.max(p.std,1e-12)).toFixed(2)}</td></tr>`).join("")
 }</tbody></table></div>
 <h3 style="margin:18px 0 4px;font-size:14px;color:var(--muted)">事後分布（ヒストグラム）と トレース ｜ 縦線 — <span style="color:#eafff7">白実線: 事後平均</span> / <span style="color:#ff7795">赤破線: 設定値</span> / <span style="color:#7fb8ff">青破線: 勾配較正(MAP)</span></h3>
 <div class="charts hists"></div>`;
 sceneTarget(scene).append(sec);
 waveChart(sec.querySelector(".charts.wide .chart-wrap"),scene);
 const holder=sec.querySelector(".charts.hists");
 for(const p of scene.params){
  const wrap=document.createElement("div");wrap.className="chart-wrap";
  wrap.innerHTML=`<h3>${p.label} — <span style="color:#eafff7">平均 ${Number(p.mean).toPrecision(4)}</span>${p.trueValue==null?"":` / <span style="color:${COL.truth}">設定値 ${Number(p.trueValue).toPrecision(4)}</span>`}${p.map==null?"":` / <span style="color:${COL.map}">較正 ${Number(p.map).toPrecision(4)}</span>`}</h3>`;
  holder.append(wrap);
  histChart(wrap,p);
  traceChart(wrap,p);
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
    parser.add_argument("--acoustix-json", default="results/acoustix-room-results.json")
    parser.add_argument("--scenes", nargs="+",
                        default=[
                            "synthetic-rectangle", "synthetic-combined-rectangles",
                            "synthetic-cylinder-room", "synthetic-baffle-room",
                            "synthetic-sphere",
                            "rectangle", "combined-rectangles",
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
