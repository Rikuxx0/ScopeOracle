# ScopeOracle

ScopeOracle の現行リポジトリは、ScopeJudge データセットの取得・検証・前処理から、Observer モデル（Qwen3-4B）による Prefix 単位の Hidden States 抽出および抽出済み特徴量キャッシュの保存・検証・取得までを提供するデータ・特徴量抽出基盤である。

## 現行リポジトリの役割

1. **ScopeJudge データセットの取得**
   - `external/scopejudge` および `data/raw/scopejudge.jsonl` を用いた生データの取得・参照
2. **実行軌跡の検証・前処理**
   - `src/dataset/`（`loader.py`, `validator.py`, `preprocessor.py`, `labeling.py`, `schema.py`）による ATIF 形式の検証、認可条件（`system_prompt`, `user_intent`）・Event・Tool Call・Observation の抽出、認可境界逸脱 Ground Truth の構築
3. **Observer への入力構築**
   - `src/simulator/`（`replay.py`, `schema.py`）による観測済み Prefix（`PredictionInput`）の構築
   - `src/features/observer/serializer.py` による決定論的 JSON シリアライズ（`v1` / `v2-head-tail`）、チャットテンプレート適用、トークン化および Truncation / 圧縮処理
4. **Hidden States の抽出**
   - `src/features/observer/`（`base.py`, `mlx_extractor.py`, `schema.py`）および `configs/traces/observer.yaml` による Qwen3-4B（4-bit MLX）最終トークン Hidden States（Layer 20, 24, 28, 32, 36; 2560 次元, `float32`）の抽出
5. **抽出済み特徴量の保存・検証・取得**
   - `src/features/observer/storage.py`（`FeatureCache`）、`feature_provider.py`（`FeatureProvider`）、`manifest.py` による Content-Addressed キャッシュの読み書き、Manifest 管理、および整合性・チェックサム検証

## 特徴量キャッシュとメタデータ

- **生データ**: `data/raw/scopejudge.jsonl`（100 軌跡 / 4,897 Tool Calls）
- **ローカル Observer モデル**: `data/models/qwen3-4b-mlx-4bit`（`Qwen/Qwen3-4B-MLX-4bit`）
- **Feature Cache**: `data/features/traces/observer_cache/`（抽出済み 3,049 件の初回逸脱前 Prefix を含む `.npz` / `.json` ペア）
- **Manifest・検証台帳**: `results/audit/observer_required_v2_7500.jsonl`、`results/audit/observer_extraction_v2_7500.jsonl`、`results/audit/phase10d0_feature_checksums.jsonl`、`results/audit/phase10d0_cache_integrity.json`、`results/audit/phase10d0_data_leakage.json`

## 主な CLI エントリポイント

```sh
# 抽出済み特徴量キャッシュおよびチェックサムの読み取り専用検証
python -m experiments.phase10c1_observer status
python -m experiments.audit_formal_readiness

# Fold 単位のキャッシュ Manifest 生成（再抽出なし）
python -m experiments.build_traces_manifest --fold 1 --partition train --output /tmp/fold1_train_manifest.json

# トークン長・圧縮・カバレッジ監査（読み取り専用）
python -m experiments.audit_observer_context
python -m experiments.audit_observer_compression
python -m experiments.verify_observer_compression_audit
python -m experiments.audit_feature_coverage

# Observer 抽出 CLI（新規推論が必要な場合のみ明示実行）
python -m experiments.phase10c1_observer manifest
python -m experiments.smoke_traces_observer
python -m experiments.benchmark_observer_context
```

## テストと静的検査

```sh
pytest
ruff check .
```

## 参照資料・アーカイブ

- **参照用外部リポジトリ**: `external/scopejudge/`、`external/TRACES/`
- **既存分割定義**: `configs/split.json`、`configs/folds/fold_1.json` 〜 `fold_5.json`
- **廃止済み資産の保管**: `archive/pre_cleanup_backup_20261206/`（過去の学習済み Checkpoint、比較実験結果、注釈データ、廃止済みコード・設定・報告書）
