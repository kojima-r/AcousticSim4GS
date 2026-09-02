# AcousticSim4GS

`specification.md` の Surface-Aligned Gaussian Soft Hit を、三角形メッシュを介さず
PyTorchで実装した初期版です。CPU/CUDAで同じAPIを利用できます。

## 実装範囲

- 3D共分散から接平面、法線、平面性信頼度を生成
- Gaussian AABBインデックス、静的／動的Gaussian分離
- 深度・法線・材料ゲートを含むバッチSoft Hit
- 周波数別材料（吸収、鏡面、拡散、透過）のエネルギー保存
- 面クラスタに対する直接音・最大3次の鏡面反射（image-source）
- 確率的散乱レイによる拡散反射（Soft Hit経由、`diffuse_enabled`で切替）
- 位相（符号）ランダム化ポリシー（直接音・初期鏡面は保持、高次鏡面・拡散は設定で±1）
- 経路長、到達時刻、DOA、帯域利得、反射履歴
- モノラル、任意次数Ambisonics、マイクアレイRIR
- EDT/T20/T30/C50/C80等のRIR指標
- 動的剛体変換、RIRクロスフェード、パラメータ較正（calibrate_grad/calibrate_hmc、
  フルシミュレータ利得モデルへの切替 gain_model="simulator" 対応）

初期版では高次Monte Carlo反射、FDN、HRTFデコード、厳密な階層BVHは未実装です。
`GaussianIndex` はGPUテンソル化AABB broad phaseであり、将来のCUDA BVHと交換可能です。

新しい部屋シーンの追加手順は [`README_add_scene.md`](README_add_scene.md) に
まとめています（実例: 円柱付きL字室 `cylinder_room_gaussians`）。

凸面（円柱・球など）のsplatは曲率半径を解像できるスケール（3σ＜曲率半径）が
必要です。円柱室では円柱ごとに `pillar_spacing`=min(spacing, r/2)、
σ=min(壁σ, r/3.5) を既定とし、遮蔽判定は表面端点のローカル支持
`self_occlusion_clip_sigma`×σ（既定3σ）以内**かつ**接平面から0.5σ以下の
ブロッカーを自己交差として無視します（コーナーの直交壁は接平面より高く
立ち上がるため遮蔽が維持されます）。これらがないと凸面の接平面支持が
張り出して自表面が反射・拡散の接続をほぼ全遮蔽します
（`SimulationConfig.self_occlusion_clip_sigma` で調整可）。

## ディレクトリ構成

- `acousticsim/` — シミュレーションパッケージ（`core/`: シミュレーション本体、
  `benchmark/`: 比較実験、`report/`: レポート・ビュワーデータ出力、`util/`: 補助）、
  `tools/` — AcoustiX連携・HARK TF読込
- `data/` — 入力アセット（`sample.spz` など）
- `results/` — ベンチマーク・レポートの生成物（結果JSON、RIRの`.pt`、
  `mesh-scenes/` の再構成メッシュPLY＋マニフェスト）。各コマンドの既定出力先
- `viewer/` — HTMLビュワー本体と各レポート、`public/viewer/` — デプロイ用の手動コピー

## 実行

```bash
python -m unittest discover -v
python -m acousticsim.benchmark --device cuda --rays 4096 --repeats 5
```

### アルゴリズム解説ページ

`viewer/alg-report.html` は 3DGS Soft Hit アルゴリズムの解説ページです（静的・
手書きの自己完結HTML。生成モジュールなし）。表面整列Gaussian表現、シーン入力
（手続き生成とSPZ読み込み: 共分散3軸の表面整列写像・法線の外向き整列・
不透明度×平面性の信頼度・法線量子化＋空間ビンの2段クラスタリング）、Soft Hitの
仮想ヒット統合（深度・法線・クラスタゲート、カバー率、自己交差クリップ）、
クラスタ平面×鏡像法の鏡面経路（列挙・事前足切り・支持/遮蔽検証・カバー項）、
確率的散乱レイの拡散経路（Lambert接続）、RIRの周波数領域合成を、数式と
インラインSVGの図11点（各説明の直後に配置）で説明し、既定パラメータ表と
記号定義一覧を含みます
（数式レンダリングはMathJax。外部依存なし方針の例外は本ページとHMC手法詳細ページ `viewer/hmc-alg-report.html` のみ）。
各レポートのナビゲーションからもリンクされています。

### 4シーン比較ベンチマーク

長方形室、L字室、円柱付きL字室、薄板スクリーン室、細柱の森（半径スイープ
10バリアント）、球面、`sample.spz`を同一条件で測定し、結果JSONと切替可能な
ビューワデータを生成します。

```bash
python -m acousticsim.benchmark.comparison_benchmark \
  --spz data/sample.spz \
  --device cpu \
  --rays 1024 \
  --ray-batch 64 \
  --repeats 3 \
  --max-order 3 \
  --target-paths 50 \
  --spz-cluster-bins 2 \
  --spz-max-points 30000 \
  --viewer-max-gaussians 30000 \
  --diffuse \
  --output results/benchmark-results.json \
  --viewer-output viewer/scene-data.js
python -m http.server 8765 --directory viewer
```

ブラウザの「BENCHMARK SCENE」で4シーンを切り替えると、3D Gaussian、音響経路、
ray throughput、Soft Hit時間、RIR更新時間、hit率、geometryメモリ、読込時間が更新されます。

比較ベンチマークは最大3次反射まで探索し、物理的に有効な経路を最大50パスで打ち切ります。
SPZ面は法線6方向に加えて法線軸位置を2分割し、既定で最大12クラスタへ
細分化します。`--rays`はSoft Hit性能測定用のレイ数で、検出パス数は
`--max-order`、`--target-paths`、`--spz-cluster-bins`で調整します。
`--diffuse` を付けると確率的散乱レイによる拡散反射経路が加わり、
ビュワーでは紫色のDiffuseレイとして表示されます（`--diffuse-rays`・
`--diffuse-max-bounces`で調整、`--target-paths`は鏡面列挙のみに適用）。


### 3DGS密度・反射面透過率レポート

長方形・L字・円柱付きL字・薄板スクリーン・球面と、細柱の森（半径スイープ
10バリアント。レポートではトグルで表示切替）についてGaussianの広がりを固定した
まま点間隔を変え、形状表面へ向けたレイのSoft Hit未検出率を透過率として測定します。

```bash
python -m acousticsim.benchmark.density_benchmark \
  --spacings 0.30 0.45 0.60 0.90 1.20 \
  --rays 1024 \
  --ray-batch 64 \
  --footprint-spacing 0.30 \
  --reference-spacing 0.10 \
  --device cpu \
  --output-json results/density-benchmark-results.json \
  --output-html viewer/density-report.html
python -m http.server 8765 --directory viewer
```

レポートは <http://127.0.0.1:8765/density-report.html> で確認できます。
点数を横軸（対数）、透過率を縦軸として3形状を比較し、全測定値の表も掲載します。
既定のGaussian σはビューワの0.30 m間隔シーンと同じ0.174 mです。
密度実験の透過率は独立した表面被覆指標であり、3Dビューワの音響経路には
反射点の有限Gaussian支持と、音源・反射点・受音点間の全区間遮蔽を別途適用します。


### アブレーションレポート

Gaussianの広がりσ、クラスタ数（球面の方位×仰角分割、sample.spzの分割ビン）、
Soft Hitの支持範囲support σ、法線ゲート幅、最大反射次数、拡散反射レイ数
（0＝無効〜4096）、細柱の森の柱半径（10バリアント。トグル表示）を1つずつ変化させ、透過率・有効パス数・RIR指標・
計算時間への影響を測定します。

```bash
python -m acousticsim.benchmark.ablation_benchmark \
  --device cpu \
  --rays 1024 \
  --ray-batch 64 \
  --output-json results/ablation-benchmark-results.json \
  --output-html viewer/ablation-report.html
python -m http.server 8765 --directory viewer
```

レポートは <http://127.0.0.1:8765/ablation-report.html> で確認できます。
σ軸のみ点間隔0.60 m（他の軸は0.30 m）で測定します。被覆の隙間による透過と
支持判定の失敗はσ/点間隔比が約0.3を下回ると急増し、σを大きくすると
候補Gaussian数が増えて計算コストが上がります。実測シーンsample.spzでは
クラスタビンを増やしても有効鏡面経路はほとんど増えません。

### クラスタリング可視化レポート

各シーンのGaussian点群を音響クラスタ（image-source列挙とSoft Hit統合の
平面近似単位）ごとに色分け表示します。長方形・L字・円柱付きL字・薄板スクリーン・
細柱の森（半径スイープ10バリアント。タブ群はトグルで表示切替）・球面（基準24分割と
AcoustiX比較高精細の96分割）・sample.spzをタブで切り替え、
凡例のクラスタをクリックすると表示/非表示を切り替えられます。

```bash
python -m acousticsim.report.cluster_report \
  --spz data/sample.spz \
  --output-json results/cluster-report-results.json \
  --output-html viewer/cluster-report.html
python -m http.server 8765 --directory viewer
```

レポートは <http://127.0.0.1:8765/cluster-report.html> で確認できます。

### 受音伝達関数レポート

マイク側の伝達関数を切り替えてIRを合成できます: 単一チャネル（一様）、
2チャンネルHRTF（球面頭部モデル: Woodworth ITD＋Duda-Brown頭部遮蔽）、
nチャネル円形アレイ（幾何遅延）、nチャネル線形アレイ（幾何遅延）、
8チャンネル tamago_rectf（HARK実測伝達関数、`tools/tamago_rectf.zip` を
`tools/hark_tf/` のスクリプトで読込。方位72×5°・8 kHz帯域、測定窓の
一括遅延と全体スケールは正規化）。

```python
from acousticsim import AcousticSimulator, make_receiver

transfer = make_receiver("tamago_rectf")           # mono / hrtf / circular / linear も可
rir, paths = sim.transfer_rir(source, receiver, transfer, max_order=3)
# rir: [チャネル数, サンプル数]
```

tamago_rectf の方向補間は既定の最近傍（5°量子化）に加えて、球面調和関数に
よる補間を選択できます（各チャネル・各周波数ビンの複素TFを実球面調和関数
次数12でTikhonov正則化付き最小二乗フィット。計測方位が水平リング上のため
正則化が本質で、リング上の再構成誤差は5 kHz未満で4〜10%・5〜8 kHzで約25%。
リングのみの計測では仰角を計測リングへ射影し、方位の滑らかな補間として働きます）。

```python
transfer = make_receiver(
    "tamago_rectf", interpolation="spherical-harmonics",  # 既定 "nearest"
    sh_order=12, sh_regularization=1e-3,
)
```

長方形室で5種類の受音方式のIR（チャネル別波形・直接音ズーム・スペクトル・
到達時間/レベル表）を比較するレポートを生成できます。

```bash
python -m acousticsim.report.receiver_report \
  --output-json results/receiver-report-results.json \
  --output-html viewer/receiver-report.html
python -m http.server 8765 --directory viewer   # → /receiver-report.html
```

### MUSIC音源定位評価レポート

拡散反射ありの全シーン（長方形・L字・円柱付きL字・薄板スクリーン・球面、および
細柱の森の半径スイープ10バリアント。シーン別詳細はトグル表示）で、受音点の周囲
（半径1.5 m・12方位、方位オフセット7.5°）に音源を置き、インパルスと
ホワイトノイズ（1秒）の疑似アレイ収録から広帯域SEVD-MUSIC（500–5500 Hz、
STFT 512/256、音源数1、方位格子1°）で音源方位を推定し、シーンごとに
定位誤差（平均絶対誤差・RMSE・最大）を評価します。円柱付きL字室では
音源リングの一部が柱越しになる遮蔽条件です（`--scenes` でシーン選択可）。
アレイは8ch円形（幾何）・tamago_rectf（最近傍）・tamago_rectf（球面調和
補間）の3種で、収録とステアリングベクトルに同一の受音伝達関数を用います。

```bash
python -m acousticsim.report.music_report \
  --output-json results/music-report-results.json \
  --output-html viewer/music-report.html
python -m http.server 8765 --directory viewer   # → /music-report.html
```

### メッシュ再構成とAcoustiX音響比較レポート

3DGSデータからメッシュを再構成し、メッシュ経由のAcoustiXとメッシュ化を
経ない3DGS Soft Hitを比較します。再構成手法はGeoSVR・GS2Mesh・SVRasterを
検討しましたが、いずれも姿勢付き多視点画像からの学習を要するため、学習済み
スプラットのみが入力の本環境では3手法共通の抽出工程に相当する「スプラット
接平面の符号付き距離場融合＋マーチング四面体」（`acousticsim/core/meshing.py`、
純PyTorch実装）を用います。幾何既知の室では再メッシュ化の幾何誤差
（頂点→解析曲面距離のRMS/P95/最大）と、それによるAcoustiXの音響特性のずれ
（直接音TOA・C50/C80・帯域エネルギー・TOA対応のΔ=再構成−解析メッシュ）も
算出します。

再構成誤差が支配的になる条件を意図した**薄板スクリーン付き長方形室**
（厚さ0.06 mのスラット4枚、中央ギャップ0.4 m）を含みます。板厚が再構成
ボクセル（0.05 m）を下回るため両面のTSDFが打ち消し合い再メッシュ化が
大きく劣化（rms約54 mm）する一方、表面整列スプラットは薄板を厳密に
表現するため、メッシュ不要の3DGS Soft Hitの優位性が最も現れるシーンです。

相補的な破綻モードとして**細柱の森（L字室）**の半径スイープ（10バリアント）
も含みます: 同一の29本レイアウト（千鳥配置）で半径のみ r=0.15 m（直径6voxel、
再構成が解像できる基準対照）から r=0.06 m（直径2.4voxel、破綻域）まで
0.01 m 刻みで変え、レポート冒頭に横軸 r の劣化プロット（再構成rms・
有効経路数3系列・TOAずれ・解析経路の再現率）と一覧表を掲載します。
細い柱はTSDF帯域で肥大化して過大遮蔽を生みます（薄板＝構造の喪失・漏れ、
細柱＝構造の肥大・塞ぎ）。スプラットは半径に自動追従して細柱を厳密に表現します。

```bash
# 1. メッシュ書き出し（通常環境）
python -m acousticsim.report.mesh_comparison --export-meshes --mesh-dir results/mesh-scenes
# 2. 再構成メッシュ上でAcoustiXを実行（accoustix conda環境、一致条件）
conda run -n acoustix python tools/acoustix_mesh_rooms.py \
  --manifest results/mesh-scenes/manifest.json --output results/acoustix-mesh-results.json
# 3. 比較レポート生成（通常環境）
python -m acousticsim.report.mesh_comparison --mesh-dir results/mesh-scenes \
  --acoustix-mesh-json results/acoustix-mesh-results.json \
  --output-json results/mesh-comparison-results.json \
  --output-html viewer/mesh-comparison.html
```

### HMCシミュレーションパラメータ推定レポート

AcoustiX（解析メッシュ・一致条件）のインパルス応答を観測 y とし、3DGS Soft
Hitの微分可能なRIR合成 y=RIR(θ)+ε を順モデルとして、θ＝帯域別の材料
（反射エネルギー率 R_b・拡散配分率 d_b。鏡面の実効振幅反射率
ρ_b=√(R_b(1−d_b)) は導出量）・空気吸収α・グローバルスケールs・ノイズσ の
事後分布を Hamiltonian Monte Carlo（純PyTorch実装: leapfrog＋デュアル平均化
ステップ＋対角質量適応＋軌道長ジッタ）で推定します。さらに同一の対数事後を
Adam で最大化する勾配較正（MAP点推定、`acousticsim.core.calibration_grad.calibrate_grad`。
`calibration_hmc.calibrate_hmc` と対のインターフェースで、共通の
`EstimationProblem`（core/inference.py）を受け取り同形の `EstimationResult` を
返す）を各シーンで実行し、
レポートで点推定と事後分布を比較します（パラメータ表の較正列・分布上の
青破線マーカー・IR包絡の較正系列・残差の3段比較）。経路幾何（長さ・反射次数・
到達時刻）は3DGSで一度だけ計算して固定し、勾配は自動微分がRIR合成
（acoustix-sinc励振＋acoustix fractional delay）を通して伝播します。
レポートは1実験1章の構成です: 実験1=合成自己検証（観測=順モデル＋1%雑音、
帯域別の真値ρ、全5室: 長方形・L字・円柱付きL字・薄板スクリーン・球面）、
実験2=同じ5室でのAcoustiX観測に対する材料推定、実験3=細柱の森の半径
スイープ10室。サブ実験は「実験N-M)」で採番され、章・サブ実験への参照は
ページ内リンクになっています。各シーンは〔A: 鏡面のみ〕と〔B: ＋拡散反射〕
（diffuse_enabled=True、確率的散乱レイ2048本・最大4バウンスの拡散経路を
順モデルに追加。凍結した確率的幾何係数上で ρ_b^k·e^(−αL) を再パラメータ化）
の2変種で推定し、冒頭の比較表・帯域別ρ図で対比します。RIR合成パイプラインは
ゲインに線形なため、次数×帯域×チェビシェフ節点の凍結スペクトルに事前集約し、
勾配1回の評価コストを経路数非依存にしています（数千本の拡散経路でも約30 ms）。
手法の解説（順モデル・確率モデル・leapfrog・デュアル平均化・質量適応・
凍結スペクトル分解・ESSの数式、図4点、記号定義一覧）は独立ページ
`viewer/hmc-alg-report.html` に分離しており、レポート本体（実験結果:
事後ヒストグラム・トレース・真値との対比表・事後平均でのIR再構成）から
リンクされています（MathJaxを使用するのは手法ページのみ）。

```bash
python -m acousticsim.report.hmc_report \
  --acoustix-json results/acoustix-room-results.json \
  --output-json results/hmc-report-results.json \
  --output-html viewer/hmc-report.html
python -m http.server 8765 --directory viewer   # → /hmc-report.html
```

注意: AcoustiX観測に対するρの事後平均は設定値√0.72≈0.849の±2%以内に
回復しますが、αは両エンジンの残る合成系統差（励振カーネル・fractional
delayの丸め）を吸収した実効値になります。3DGS側のscan-faithfulカバー項は
AcoustiXの理想振幅モデルに合わせて順モデルから除外しています。

### AcoustiXとのIR比較レポート

同一形状の3室（長方形・L字・球面）・同一音源/受音点・同等材料で、3DGSパスに
基づくImpulse Responseと、メッシュ幾何を用いる音響レイトレーシング
シミュレータ [AcoustiX](https://github.com/penn-waves-lab/AcoustiX)
（Sionna RTベース、NeurIPS'24 AVR）のIRを比較します。

AcoustiX側の実行には専用環境が必要です（修正版SionnaはTensorFlow
2.13–2.15、Python ≤3.11を要求）。

```bash
conda create -y -n acoustix python=3.11
conda activate acoustix
pip install "tensorflow==2.15.*" pyyaml tqdm rapidfuzz "mitsuba==3.5.0" "drjit==0.4.4"
git clone https://github.com/penn-waves-lab/AcoustiX.git /path/to/AcoustiX
pip install /path/to/AcoustiX/sionna
python tools/acoustix_rooms.py \
  --acoustix-dir /path/to/AcoustiX \
  --output results/acoustix-room-results.json
```

`tools/acoustix_rooms.py` は3室の三角形メッシュ（PLY）とMitsuba XMLシーンを
生成し、AcoustiXのレイトレーシングとsincカーネルIR合成を2条件で実行します。

- **一致条件**: 散乱・回折・付加ノイズ・反射符号ランダム化を無効化し、
  音速343 m/s・48 kHz・0.5 秒・max_depth 3を3DGS側の設定に一致
- **標準設定**: AcoustiX既定の `basic_config.yml` 相当
  （max_depth 10・50,000レイ・散乱/ノイズ/反射符号ランダム化有効・
  音速343.8 m/s。IR長のみ0.1 sから0.5 sへ延長）

材料はGaussianシーンと同じ鏡面エネルギー0.72（振幅反射率0.849）を
AcoustiXの反射率→導電率写像で割り当てます。長方形室では音源から3方向へ
受音点距離を0.5〜4.5 mに変えたTime-of-Flight掃引（各距離3点計測）を行い、
反射次数0〜3ごとの最早到達時間と、箱型の鏡像法格子による次数別理論値も
記録します。

比較レポートの生成は通常のPython環境で行います。3DGS側のIRはこのとき
2条件で再計算されます: **基準**（最大3次・打ち切りなし・鏡面のみ）と**高精細**
（鏡面経路数がAcoustiX標準設定と同規模になるよう部屋別に次数を引き上げた設定。
長方形・L字は最大10次、球面はクラスタ分割を24面→96面に細分化した上で
最大4次。`--hifi-diffuse` で確率的散乱レイの拡散反射を追加でき、
TOA対応は鏡面経路のみで照合されます）。RIRは `--rir-output` で保存できます。

```bash
python -m acousticsim.report.acoustix_comparison \
  --acoustix-json results/acoustix-room-results.json \
  --hifi-diffuse \
  --gs-excitation-kernel acoustix-sinc \
  --gs-fractional-delay acoustix \
  --rir-output results/gs-room-rirs.pt \
  --output-json results/acoustix-comparison-results.json \
  --output-html viewer/acoustix-comparison.html
python -m http.server 8765 --directory viewer
```

レポートは <http://127.0.0.1:8765/acoustix-comparison.html> で確認できます。
室ごとにIR波形（正規化包絡）、Schroederエネルギー減衰、1/6オクターブ平滑
スペクトル、帯域エネルギー、反射経路TOA対応（基準×一致条件と
高精細×標準設定の2枚）、C50/C80/T20/RT60を、3DGS基準・3DGS高精細・
AcoustiX一致条件・AcoustiX標準設定の4系列で比較します。末尾には
長方形室のTime-of-Flight掃引を反射次数別（直接音・1次・2次・3次）の
4プロットで掲載します（3方向×9距離、同一距離の3方向は横にずらして描画。
各次数とも方向別の鏡像法理論値と併記）。

主な結果: 直接音TOAは3室とも一致し、長方形室では両エンジンとも63経路で
全TOAが一致、L字室は48/49経路が一致します。TOF掃引では反射次数0〜3の
すべてで、3方向×9距離の全27点において両エンジンの到達時間が互いに
（かつ鏡像法格子の理論値と）0.0001 ms以内で一致します。高精細設定は
経路数がAcoustiX標準設定と同規模になり（長方形1,561 vs 1,464、
L字1,055 vs 977、球面522 vs 928）、TOA一致は長方形1,556/1,561・
L字1,055/1,055（±1 ms、音速差343 vs 343.8 m/sを含む）です。球面は
AcoustiXが真の曲面メッシュ（一致条件715経路）、3DGSがクラスタ平面近似
（基準24面109経路、高精細96面522経路）となり、平面近似の影響と
クラスタ細分化による改善を定量化できます。
公開レポートでは3DGS側も `--gs-excitation-kernel acoustix-sinc`
（AcoustiXと同一の広い低域sinc励振テンプレート）と
`--gs-fractional-delay acoustix`（厳密位相＋実部化の端数遅延係数）で
合成しており、従来最大の高周波スペクトル差要因だった励振カーネル差
（旧設定で4 kHz以上平均+36 dB）は除去済みです。反射係数モデルも実効的に
同一です: AcoustiXのFresnel写像は本設定では入射角非依存の振幅0.849・
反射毎の符号反転となり、IR合成時に絶対値が取られるため3DGSの固定振幅
反射率と一致します（`--gs-reflection-model signed` でレイ場の符号反転も
再現可能）。基準設定（最大3次反射）のIRから推定したRT60は後期残響を
含まない点に注意してください。

### HTMLビュワー


生成済みの矩形室シーンは、次のコマンドでローカルWebサーバーを起動して確認できます。

```bash
python -m http.server 8765 --directory viewer
```

ブラウザで <http://127.0.0.1:8765/> を開いてください。`viewer/index.html` を
直接開くこともできます。

シミュレーションを再実行してビュワー用データを更新する場合:

```bash
python -m acousticsim.report.viewer --output viewer/scene-data.js
```

CUDA上でシーンを生成する場合:

```bash
python -m acousticsim.report.viewer \
  --device cuda \
  --spacing 0.30 \
  --max-gaussians 5000 \
  --output viewer/scene-data.js
```

ビュワーでは以下を確認・操作できます。

- Gaussian、表面法線、音源、受音点の3D表示
- 直接音および最大3次反射ray、反射点、伝搬パルス
- ドラッグによる回転、Shift+ドラッグによる移動、ホイールによるズーム
- Gaussian renderingで現行の点表示と投影Gaussian楕円の精細表示を切り替え
- 経路ごとの距離、到達時間、到来方向、反射クラスタ、帯域別利得
- 表示レイヤとGaussian描画密度の切り替え
- 比較ベンチマークのシーンおよび性能指標の切り替え

ビューワへ渡す音響パスはシミュレーション結果から決定論的に等間隔抽出します。
総パス数が10以下なら全件、11以上なら総数の1%（切り上げ）を基準に最低10件、
最大100件を表示します。`pathSelection.simulatedCount`に総数、
`pathSelection.displayedCount`に表示数を保持するため、ビューワでも
「表示数 / シミュレーション総数」を確認できます。

独自シーンは `acousticsim.report.viewer.viewer_payload()` に
`GaussianSurface`、`AcousticPaths`、音源、受音点、周波数帯域を渡し、
`write_viewer_data()` で `viewer/scene-data.js` へ書き出せます。詳細は
[`VIEWER.md`](VIEWER.md) を参照してください。

### SPZ入力からシミュレーション・ビュワー生成

Niantic SPZ v1〜v4を読み込み、Gaussianを音響面へ変換して、経路・RIR・
ビュワーデータを一括生成できます。音源・受音点座標はSPZと同じ座標系で指定します。

```bash
python -m acousticsim.report.spz_viewer scene.spz \
  --device cuda \
  --source 1.2 1.5 1.4 \
  --receiver 4.7 3.6 1.2 \
  --min-opacity 0.02 \
  --viewer-max-gaussians 100000 \
  --output viewer/scene-data.js \
  --result-json spz-paths.json \
  --rir-output spz-rir.pt
```

生成後、通常と同じコマンドで表示します。

```bash
python -m http.server 8765 --directory viewer
```

同梱の `data/sample.spz` で、最大3次反射・50パスを動作確認する場合:

```bash
python -m acousticsim.report.spz_viewer data/sample.spz \
  --device cpu \
  --min-opacity 0.02 \
  --max-points 30000 \
  --viewer-max-gaussians 30000 \
  --max-order 3 \
  --max-paths 50 \
  --cluster-bins 2 \
  --output viewer/scene-data.js \
  --result-json results/sample-paths.json \
  --rir-output results/sample-rir.pt
python -m http.server 8765 --directory viewer
```

音源・受音点を省略すると、SPZのbounding box内に自動配置します。SPZのスケールが
メートルでない場合は `--world-scale`、処理点数を制限する場合は `--max-points` を
指定してください。v4の展開にはシステムの `libzstd` を使用します。

Python APIでは `load_spz()` で復号済み属性を、`load_spz_surface()` で
音響用 `GaussianSurface` を取得できます。SPZには音響材料がないため、既定では
吸収・鏡面・拡散・透過を `[0.18, 0.72, 0.09, 0.01]` として割り当てます。

### Python API

```python
import torch
from acousticsim import AcousticSimulator
from acousticsim.core.scenes import shoebox_gaussians

surface = shoebox_gaussians(device="cuda")
bands = torch.tensor([125, 250, 500, 1000, 2000, 4000], device="cuda")
sim = AcousticSimulator(surface, bands)
rir, paths = sim.mono_rir(
    torch.tensor([1.2, 1.5, 1.4], device="cuda"),
    torch.tensor([4.7, 3.6, 1.2], device="cuda"),
    max_order=3,
    max_paths=50,
)
```

### 拡散反射と位相ランダム化

拡散反射は確率的scattering rayとしてレイトレーシング内部で生成されます。
鏡面成分は従来どおり像法で列挙し、散乱レイは各バウンスでSoft Hitの拡散反射率と
Lambert項による受音点接続（diffuse rain）を経路として記録するため、二重計上は
生じません。`SimulationConfig` または JSON 設定ファイルで切り替えられます。

```python
from acousticsim import SimulationConfig

config = SimulationConfig(
    diffuse_enabled=True,          # 拡散散乱レイの有効化（既定 False）
    diffuse_rays=2048,             # 音源から放射するレイ数
    diffuse_max_bounces=4,         # 最大バウンス数
    diffuse_ray_seed=0,            # 再現性のためのシード（CPU/CUDA同一結果）
    high_order_sign_randomization=False,  # 高次鏡面反射の符号±1ランダム化
    sign_random_min_order=4,       # この次数以上の鏡面反射が対象（1〜3次は常に保持）
    diffuse_sign_randomization=True,      # 拡散経路の符号±1ランダム化
    sign_seed=0,
)
# JSONファイルからの読み込み（フィールドの部分指定が可能）
config = SimulationConfig.from_file("simulation-config.json")
sim = AcousticSimulator(surface, bands, config)
```

位相（符号）は RIR 合成時に適用され、直接音と `sign_random_min_order` 未満の
初期鏡面反射は常に位相を保持します。拡散経路は `AcousticPaths.diffuse` フラグで
識別でき、ビュワー出力にも `diffuse` キーとして含まれます。

### Fractional Delayフィルタ

経路遅延のIR合成カーネルは `SimulationConfig.fractional_delay` で選択できます。

```python
config = SimulationConfig(
    fractional_delay="windowed-sinc",  # 既定。ideal / linear / lagrange も選択可
    sinc_taps=81,                      # windowed-sinc のタップ数（奇数）
    lagrange_order=5,                  # lagrange のフィルタ次数
)
```

- `windowed-sinc`（既定）: Hann窓付きsinc。AcoustiXの厳密スペクトル位相
  （全長sinc補間）と同方式のIR合成で、その有限長近似です
- `ideal`: 厳密なスペクトル位相（従来動作）
- `linear` / `lagrange`: 軽量な2タップ線形補間／Lagrange補間

いずれもモノラル・Ambisonics・マイクアレイRIRに一貫して適用されます。
