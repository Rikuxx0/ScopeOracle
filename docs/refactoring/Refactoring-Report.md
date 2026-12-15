# ScopeOracle リファクタリング報告

## 実施概要

研究アルゴリズム、入出力、分岐、学習設定、Checkpoint形式を保護し、責務と数理処理を説明する日本語Docstring・コメントを追加した。対象となるPythonの実行文は、変更前の`HEAD`と変更後をAST比較し、各Module/Class/Function Docstringを除去した後の差分が0件であることを確認した。

Ruff Formatが指摘した既存の整形差6ファイルも整形した。これには`tests/test_proposed_method.py`が含まれるが、構文木上の実行内容は変更前と一致する。関数分割、名前変更、公開API変更、未使用コード削除は行っていない。

## 変更ファイル

- `README.md`
- `src/dataset/`: `__init__.py`, `schema.py`, `loader.py`, `validator.py`, `preprocessor.py`, `labeling.py`
- `src/simulator/`: `__init__.py`, `schema.py`, `replay.py`
- `src/features/`: `__init__.py`; `src/features/observer/`: `__init__.py`, `base.py`, `schema.py`, `mlx_extractor.py`, `storage.py`, `feature_provider.py`, `manifest.py`, `serializer.py`
- `src/proposed/`: `__init__.py`, `rmb.py`, `risk_classifier.py`, `markov.py`, `losses.py`, `pipeline.py`, `evaluator.py`
- `experiments/`: `__init__.py`, `audit_feature_coverage.py`, `audit_formal_readiness.py`, `audit_observer_compression.py`, `audit_observer_context.py`, `benchmark_observer_context.py`, `build_traces_manifest.py`, `phase10c1_observer.py`, `run_proposed.py`, `smoke_traces_observer.py`, `verify_observer_compression_audit.py`
- `tests/test_proposed_method.py`: Ruff Formatによる整形のみ
- `docs/refactoring/`: 計画、完全性Manifest、Git開始状態記録、各報告書

既存の研究文書、データ、分割設定、Observer Cache、学習済みCheckpoint、実験結果、`external/`は変更していない。

## ディレクトリ構成と責務

変更前後でディレクトリ構成に差はない。

```text
src/
  dataset/                 JSONL読込、検証、正規化、Ground Truth集約
  simulator/               Event 0を含む因果的PredictionInput生成
  features/observer/       Prefix Serializer、MLX抽出契約、Cache、Manifest
  proposed/                RMB、リスク分類、Markov、Loss、学習、推論、評価
experiments/               読み取り監査、限定Smoke、実験CLI
tests/                     Dataset、Observer、Simulator、モデルの回帰テスト
```

データの流れは、ScopeJudge JSONLからValidatorとPreprocessorを経てTrajectory/Ground Truthを作り、Simulatorが観測済みPrefixを構築し、Observer Cacheの特徴量をPipelineへ渡す。PipelineはStage 1でRMBを再構成損失により学習して固定し、Stage 2でRisk Classifierと吸収Markov Chainを学習する。Validationから選んだ閾値で推論結果を二値化し、Evaluatorが予測・比較表・混同行列・指標を出力する。

### 主な数理処理

- RMBはEncoder出力をCenterとの正規化内積および部分空間射影でScore化し、Mechanism方向のSoftmax Gateで再構成を混合する。
- リスク分類器はGateとScoreを連結した16次元入力をLinear層とSoftmaxへ通し、4一時状態の確率を出す。
- Markov Chainは4一時状態と`AUTH_VIOLATED`吸収状態の5×5行列を作り、順序制約付き吸収率から次Eventの逸脱確率を計算する。
- Stage 2はMasked BCE、状態遷移の対称JS距離、Margin Ranking Lossを加重合算する。
- 推論は予測時点までの特徴のみModelへ渡す。閾値探索は既存実装どおりValidation上のF1最大化である。

## Docstring・コード品質

- `src/`と`experiments/`の36 Module、28 Class、123 Function/Method、計187箇所すべてに日本語DocstringがあることをAST走査で確認した。
- RMBのCosine Similarity、QR直交化、部分空間射影、Gate混合再構成、Markov吸収率、Loss Mask/JS距離、Stage 2のPadding・逸脱後除外、閾値同点処理に、日本語の意図コメントを追加した。
- `README.md`に構成、データ経路、Stage 1/2、Cache-only既定動作、テスト実行方法を追記した。
- Ruff Checkは成功し、`src/ experiments/ tests/`の50 PythonファイルがFormat済みとなった。
- 高結合の`pipeline.py`や監査CLIの長い関数は、今回の数値挙動保存を最優先して分割していない。未使用コードの削除もしていない。

## 互換性

- 変更された37 Pythonファイルを`HEAD`と比較し、Module/Class/Function Docstringを除いたAST差分は0件。
- 既存`checkpoints/proposed_v2/`をSafetensors/JSON経由で読み込み、15 state-dict項目を復元した。固定入力Forwardで5×5遷移行列、4状態確率、逸脱確率が有限値であることを確認した。
- `python -m experiments.run_proposed --help`が動作し、引数名・既定値・明示的な`--allow-formal-experiment`のGateを確認した。Module Docstring変更に伴いHelpの説明文は日本語になった。
- モデル重み、Optimizer設定、閾値探索、出力形式は変更していない。

詳細なテストと検証制約は`Regression-Test-Report.md`、データ確認は`Data-Integrity-Report.md`、未修正の懸念は`Technical-Findings.md`を参照。
