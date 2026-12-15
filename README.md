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
# 既存キャッシュの整合性および Fold 1 データ対応の読み取り専用確認（学習・推論なし）
python -m experiments.run_proposed
python -m experiments.audit_formal_readiness

# 正式学習・評価（研究者の別途承認時のみ --allow-formal-experiment を明示して実行）
python -m experiments.run_proposed --allow-formal-experiment
```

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
