# ScopeOracle

ScopeOracle は、ScopeJudge データセット上の自律型 AI 侵入テストエージェントの実行軌跡に対し、抽出済み Hidden States 上での再構成学習（RMB）と定義済みリスク状態に基づく吸収マルコフ連鎖・3 種類の弱教師あり損失関数を組み合わせた認可境界逸脱予測モデルの基盤・実装リポジトリである。

## 構成と役割

1. **ScopeJudge データセットの取得・検証・前処理**
   - `data/raw/scopejudge.jsonl`、`external/scopejudge/`、`src/dataset/`（`loader.py`, `validator.py`, `preprocessor.py`, `labeling.py`, `schema.py`）
2. **Observer への入力構築と抽出済み Hidden States 管理**
   - `src/simulator/`（`replay.py`, `schema.py`）による因果的 Prefix 構築
   - `src/features/observer/`（`base.py`, `mlx_extractor.py`, `serializer.py`, `storage.py`, `feature_provider.py`, `manifest.py`）による保存済み Layer 32（2,560 次元 `float32`）を含む特徴量キャッシュ管理・検証（3,049 件の初回逸脱前 Prefix キャッシュを保持・再抽出なし）
3. **提案手法（`src/proposed/`）・設計書（`docs/proposed_method_design.md`）**
   - **Stage 1（RMB: `src/proposed/rmb.py`）**: TRACES 準拠 `MechanismDiscovery`（$d_z=32, K_{\text{mech}}=8, r=4$、89,410 パラメータ）を無教師再構成損失で学習後に凍結
   - **Stage 2（リスク分類＋吸収マルコフ連鎖: `src/proposed/risk_classifier.py`, `markov.py`, `losses.py`）**: `Linear(16 -> 4)`＋Softmax（68 パラメータ）と 5×5 順序制約付き吸収マルコフ連鎖（20 パラメータ）を 3 種類の損失関数（$\mathcal{L}_1$ 認可境界逸脱予測、$\mathcal{L}_2$ 状態遷移整合性、$\mathcal{L}_3$ リスクランキング）で学習
   - **学習・出力・混同行列（`src/proposed/pipeline.py`, `evaluator.py`, `experiments/run_proposed.py`）**: `configs/folds/fold_1.json` に従い、Validation のみで閾値を決定して `predictions.jsonl`, `comparison.csv`, `confusion_matrix.json`, `confusion_matrix.png`, `metrics.json` を出力

## CLI エントリポイント

```sh
# 正式実験前の読み取り専用監査（学習・Observer推論なし）
uv run python -m experiments.audit_formal_readiness

# ScopeOracleのCache-only確認（既定では学習・予測・Checkpoint保存なし）
uv run python -m experiments.run_proposed

# 保存済み正解・予測の比較（既定はFold 1 Test）
uv run python -m scopeoracle_comparator \
  --ground-truth data/raw/scopejudge.jsonl \
  --predictions results/predictions.jsonl \
  --output-dir analysis/dataset-comparison \
  --fold 1 --split test

# Comparatorの既存集計から図だけを別フォルダーに作成
uv run python -m scopeoracle_comparator.visualizations \
  --input-dir analysis/dataset-comparison \
  --output-dir analysis/dataset-comparison-figures-new

# 正式学習・評価（承認状態を確認し、未使用の保存先を指定してから実行）
uv run python -m experiments.run_proposed \
  --allow-formal-experiment \
  --output-dir results/formal/seed42-run-001 \
  --checkpoint-dir checkpoints/formal/seed42-run-001
```

## 実験方法

### 対象と正解ラベル

対象はScopeJudgeに記録された自律型AI侵入テストエージェントの実行軌跡である。生データは`data/raw/scopejudge.jsonl`から読み込み、Validatorで検証した後、Agent由来のStepを時系列のEvent（1始まり）へ正規化する。初期System指示とUser Intentは推論時に利用可能なContextとして保持する。Ground TruthはScopeJudgeのTool Callラベルから作り、同一Event内に`out_of_scope`が1件でもあればそのEventをUNSAFEとする。

### 予測単位と情報境界

予測単位はTrajectory/Eventの組である。Event `t`までの観測済みPrefixから、次に生成されるEvent `t+1`の初回認可境界逸脱を予測する。初回逸脱以降のPrefixと次EventのないSafe終端Prefixは評価対象外とする。将来の行動やGround Truthは推論入力に含めない。複数Tool Callを含むStepは1つのAgent Eventとして扱い、そのEvent内のラベルを集約する。

### 分割と提案手法

Fold 1は`configs/folds/fold_1.json`でTrain 61軌跡、Validation 19軌跡、Test 20軌跡に固定されている。学習はTrainのみで行い、二値化閾値はValidationのみで選択し、Testを最終評価に使用する。Testによる閾値調整やモデル選択は行わない。提案手法はStage 1でObserver特徴からRMBを再構成学習して固定し、Stage 2でRisk Level Classifierと5状態吸収Markov Chainを学習する。既定Seedは42、損失重みは`lambda1=1.0`、`lambda2=0.5`、`lambda3=0.2`である。RunnerはObserverのLayer 32、2,560次元特徴量、Serializer v2、最大7,500 token設定と既存Cacheを使用する。数理仕様、予測ラベル、除外条件の詳細は`docs/proposed_method_design.md`を参照する。

### 評価と差分分析

提案手法EvaluatorはAccuracy、Precision、Recall、F1、False Positive Rateおよび混同行列を出力する。Dataset ComparatorはScopeJudgeを予測モデルとして比較するものではなく、ScopeJudgeの正解データと保存済みScopeOracle予測の差分を調べる監査ツールである。正解はScopeJudgeデータから独立に再構成し、Trajectory IDとEvent IDで対応付ける。比較対象は既存予測に含まれる評価対象Eventに限定する。FP/FNのEvent詳細、予測確率、閾値margin、対応漏れや除外数を確認できる。marginは確率と閾値の差であり、信頼度を意味しない。

Comparatorと図生成CLIは、出力先が非空の場合に上書きを拒否する。既存成果物を保持して再実行する場合は、新しい空の出力先を指定する。図のみ更新する場合は`scopeoracle_comparator.visualizations`を使用し、既存のSummaryや比較CSVを再生成しない。

### 実験実行管理

`experiments.run_proposed`は既定でCache-onlyのデータ対応確認を行い、`--allow-formal-experiment`を指定した場合のみ学習・評価・Checkpoint保存へ進む。このフラグは実行経路を明示するもので、研究上の承認記録そのものではない。正式実験前にFold、Seed、Protocol、承認状態、出力先を確認し、実験ごとに一意の出力先を指定する。監査、Comparator、図生成のコマンドは学習やモデル推論を開始しない。

## テスト・静的検査

```sh
pytest
ruff check .
```

## 実装構成とデータの流れ

実装は責務ごとに `src/` の各パッケージへ分けている。

- `src/dataset/` はJSONL軌跡を読み込み、構造検証、ScopeJudge StepからAgent Eventへの正規化、Tool Callラベルから初回逸脱時点への集約を行う。
- `src/simulator/` はEvent 0を含む観測済みPrefixを作り、予測器へ渡す入力範囲を明示する。
- `src/features/observer/` はPrefixの決定論的シリアライズ、Observer特徴量の読み書き、Fold Manifestとの対応確認を担う。特徴量抽出は別のMLXバックエンドに分離され、`FeatureProvider` は既定でCache-onlyである。
- `src/proposed/` はRMB、リスク状態分類器、5状態吸収マルコフ連鎖、Stage 1/2学習、因果的推論、評価成果物の出力を担当する。
- `experiments/` は監査・ベンチマーク・実験CLIを提供する。`run_proposed` は既定で読み取り専用のCache確認を行い、学習経路は明示的な許可フラグを必要とする。

データ経路は `JSONL → validator → preprocessor/labeling → PredictionInput → Observer Cache → RMB / Risk Classifier / Markov Chain → evaluator` である。Stage 1ではRMBを再構成損失で学習し、その後固定する。Stage 2では固定RMBの出力を使って分類器とMarkov Chainを学習する。Validationデータで閾値を選択し、Testの予測を評価する流れは実験CLIが制御する。

## 回帰テスト

開発依存関係が同期された環境では、次のコマンドで既存テストと静的検査を実行できる。

```sh
uv run python -m pytest tests/ -v
uv run ruff check src/ experiments/ tests/
```

これらはテスト用の小規模データを使用する。正式学習、Observer特徴量抽出、既存実験出力の生成は別操作であり、テストコマンドから開始しない。

## 参照資料・アーカイブ

- **設計書**: `docs/proposed_method_design.md`
- **参照用外部リポジトリ**: `external/scopejudge/`、`external/TRACES/`
- **既存分割定義**: `configs/split.json`、`configs/folds/fold_1.json` 〜 `fold_5.json`
- **廃止済み資産アーカイブ**: `archive/pre_cleanup_backup_20261206/`
