# 新しい部屋（シーン）の追加方法

このドキュメントは、手続き的な部屋シーンを追加して全レポートに組み込む手順を
まとめたものです。実例として「円柱付きL字室」（`cylinder_room_gaussians`:
L字室に床から天井までの円柱3本を立てた室）を追加したときの変更をそのまま
参照できます。

## 1. シーンビルダーの実装（`acousticsim/core/scenes.py`）

`GaussianSurface` を返すビルダー関数を追加します。既存ビルダーと同じ
シグネチャ（`spacing, bands, device, dtype, gap_probability, seed,
gaussian_sigma`）を持たせると、全レポートの走査系（密度スイープ・
アブレーション）にそのまま載ります。

守るべき規約:

- **表面サンプリング**: 表面を `spacing` 間隔でサンプルし、各点に
  接平面基底 `basis [N,3,2]`、2D分散 `variances`（既定 σ=`spacing*.58`）、
  **空気側を向く単位法線**を与える（部屋の壁は内向き、柱・障害物は外向き）
- **クラスタ**: image-source 列挙の平面近似単位。平面はそのまま1クラスタ、
  曲面は角度セクタに分割する（円柱は `angular_clusters=6`、球面は方位×仰角）。
  列挙コストはクラスタ数×(クラスタ数−1)^(次数−1) で増えるため、
  クラスタ総数と最大次数のバランスに注意
- **材料**: エネルギー分割 `[吸収, 鏡面, 拡散, 透過]`（既定 `[.18,.72,.09,.01]`）
- **乱数**: `torch.Generator(device).manual_seed(seed)` 経由のみ（CPU/CUDA再現性）
- **音源・受音点の配置**: 直接音の線分が障害物表面から
  **3σ支持幅（≈`3*spacing*.58`）以上**離れるように選ぶ。scan-faithful の
  ソフト遮蔽判定は支持域を掠めるだけで直接音を落とす
  （円柱室では受音点を専用の `(5.4, 5.2, 1.2)` にしてこれを確保）

## 2. レポート・ベンチマークへの登録

シーン一覧は各モジュールに定数として持たれています。同じ id / ラベル /
音源 / 受音点で以下へ追加します:

| ファイル | 登録先 | 備考 |
|---|---|---|
| `acousticsim/benchmark/comparison_benchmark.py` | `run_comparison_benchmark()` の `scenarios` | ビュワー(scene-data.js)のシーン切替に反映 |
| `acousticsim/benchmark/density_benchmark.py` | `SCENES`（id, ラベル, ビルダー, 透過測定原点） | 原点は表面から離れた室内点 |
| `acousticsim/benchmark/ablation_benchmark.py` | `SCENES`（+音源/受音点） | 全アブレーション軸に載る |
| `acousticsim/report/cluster_report.py` | `build_report()` の `scenes` | クラスタ色分け表示 |
| `acousticsim/report/mesh_comparison.py` | `PROCEDURAL_SCENES`（+解析SDF） | 下記4参照 |
| `acousticsim/report/acoustix_comparison.py` | `ROOM_BUILDERS` と `HIFI_SETTINGS` | 高精細の最大次数はクラスタ数から決める（26クラスタ→5次） |
| `tools/acoustix_rooms.py` | `ROOMS` と `MESH_BUILDERS`（解析メッシュ生成） | 下記3参照 |

対応するテストのシーン一覧・件数のアサーション
（`tests/test_comparison.py`, `test_density_benchmark.py`,
`test_cluster_report.py`, `test_mesh_comparison.py`）も更新します。

## 3. AcoustiX 側の解析メッシュ（`tools/acoustix_rooms.py`）

このスクリプトは torch の無い `acoustix` conda 環境で動くため、
`acousticsim` パッケージを import できません。ジオメトリ定数
（円柱室では `CYLINDERS`）は **`acousticsim/core/scenes.py` 側の定数と
手動で同期**させ、numpy で三角形メッシュを生成する
`MESH_BUILDERS` エントリを追加します（円柱は側面チューブメッシュ、
床・天井は部屋側の面で閉じる）。

## 4. メッシュ再構成レポート用の解析SDF（`acousticsim/core/meshing.py`）

再メッシュ化の幾何誤差測定には、頂点→真の表面距離を返す解析SDF
（`|signed|`）が必要です。空気領域の符号付き関数を組み合わせて作ります
（例: 円柱室は `min(L字室の内側符号距離, min_i(円柱軸距離 − 半径))` の絶対値、
`cylinder_room_sdf` 参照）。

## 5. シーン専用テスト

`tests/test_cylinder_room.py` を参考に、最低限:

- クラスタ数がレイアウトから導かれる期待値と一致する
- 障害物の法線が空気側を向く
- 既定の音源・受音点で直接音＋反射経路が得られる（遮蔽設計の検証）
- 解析SDFが表面上で0になる
- `reconstruct_mesh` の誤差RMSがボクセルサイズ未満

## 6. 全レポートの再生成

サーバー負荷を確認（`uptime`、目安 load<10）してから README の各コマンドを
**逐次**実行します（時間系メトリクスの相互汚染防止）。AcoustiX系は
解析メッシュ（`tools/acoustix_rooms.py`）→ 比較
（`acousticsim.report.acoustix_comparison`）、メッシュ再構成系は書き出し→
`tools/acoustix_mesh_rooms.py` → レポート生成の順。最後に `viewer/` の
変更ファイルを `public/viewer/` へコピーします。

なお受音伝達関数レポートとMUSIC定位レポートは長方形室固定の実験
（シーン一覧を持たない）ため、部屋の追加では変更されません。
