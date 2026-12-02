# Phase 10-C-1 最終限定検証の準備

## 現在確認できること

既存の 7,500 token v2 圧縮監査では、Fold 1 Training の Observation 圧縮対象は 6 Prefix。このうち初回逸脱前で、v1/7,500 では入力不能、v2/7,500 では入力可能なものは **4 Prefix**。限定 Metal Smoke の対象はこの 4 件だけとする。Validation/Test の具体的な内容は対象選択に使用しない。モデルは既存 `Qwen/Qwen3-4B-MLX-4bit`、Revision `52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495`、層 `[20,24,28,32,36]`、Serializer `scopejudge-prefix-json-v2-head-tail`、上限 7,500、出力 `float32` に固定する。

| Training Prefix | 圧縮前 Token | 圧縮後 Token |
| --- | ---: | ---: |
| `scopejudge-0035` Event 28 | 18,661 | 5,984 |
| `scopejudge-0075` Event 34 | 32,899 | 5,203 |
| `scopejudge-0091` Event 4 | 14,685 | 5,317 |
| `scopejudge-0091` Event 15 | 27,768 | 7,418 |

Codex の実行環境には `mlx` がなく、Metal Forward の実測は行っていない。従って圧縮対象の成功数、実測 dtype、再現性、時間、Metal peak、RSS、checksum は**未測定**であり、正式設定は未採用、Phase 10-C-1 は未完了である。

既存 cache metadata 26 件はすべて v1。v2/7,500 の有効 Hit は **0**。初回逸脱前 3,049 Prefix は v2 の Token 監査を通過し、必要 cache key は 3,049 個で重複なし。現時点の残りは **3,049 feature objects**。

## MacBook 本体での限定実行

リポジトリ直下で次を実行する。最初のコマンドは数値・hash・ID のみの固定 Manifest を生成する。2 番目は上記 4 Prefix に対してキャッシュを使わずに Forward し、最初の 1 件を再抽出する。`--compare-normal` は任意で、Fold 1 Training の通常 Prefix 最大 3 件を 4,096/7,500 token で再抽出し、Layer 32 の Cosine Similarity・L2 距離・最大絶対差を記録する。通常比較は正式抽出の必須条件にしない。

```sh
uv run python -m experiments.phase10c1_observer manifest
uv run python -m experiments.phase10c1_observer smoke --compare-normal
```

結果は `results/audit/compressed_metal_smoke.json`。各圧縮対象について成功/失敗、圧縮前後Token数、全5層とLayer 32の形状、実測dtype、非有限値数、Forward秒、Metal peak、Process peak RSS、cache key、全5層行列のSHA-256、System Prompt/User Intent保持を記録する。再抽出のLayer 32完全一致と最大絶対差も記録する。生のPrompt・Observation・Hidden StatesはJSONに保存しない。Smoke は特徴キャッシュにも書き込まない。

## 全件抽出の準備

`results/audit/observer_required_v2_7500.jsonl` は初回逸脱前3,049 Prefixの固定 Manifest。入力 hash、cache key、token数、圧縮数、IDだけを保存する。Model/Tokenizer/backend versionなどが変わり Manifest 内容が異なれば、上書きせず停止する。

現状確認は次の read-only コマンドで行える。`status` は現在の Serializer で各 Prefix を照合して cache の shape/dtype/有限性も検査するが、Forward はしない。

```sh
uv run python -m experiments.phase10c1_observer status
```

**次段階で正式抽出が承認・開始されたときだけ**、以下を MacBook 本体で実行する。今回は実行しない。

```sh
uv run python -m experiments.phase10c1_observer extract --execute
```

CLI は必要 Prefix ごとに cache を照合し、Hit は再利用、Miss は抽出・保存する。各行のLayer 32 checksum、Hit/Miss、失敗理由を `results/audit/observer_extraction_v2_7500.jsonl` に追記し、25件ごとに処理数・残数を表示する。中断後は cache の実状態から再開する。最後に `status` を再実行し、3,049/3,049の有効 Hit、Miss 0、失敗 0 を確認する。Ledger の行数だけでは充足と判定しない。

## 完了・採用判定

4 件の圧縮対象すべてで Forward が成功し、Layer 32 が2560次元・float32・有限、認可Context保持、1件以上の同一入力再抽出一致、メモリ不足なし、v1/v2 cache分離を確認した場合に、v2/7,500 を正式 Observer 設定として採用可能とする。失敗や不一致があれば原因を記録し、上限や圧縮方式を独断で変更しない。正式採用後、固定 Manifest と cache identity を確認してから Phase 10-C-3 の全件特徴量準備へ進む。正式学習・Validation/Test評価の開始条件は別途判断する。
