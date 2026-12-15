# ScopeOracle リファクタリング計画

## 調査対象と開始状態

作業開始時のGit状態は`main...origin/main`でclean。状態記録は`git-status-before.txt`。既存アーキテクチャは`src/dataset`、`src/features/observer`、`src/simulator`、`src/proposed`に分かれ、実装Pythonは約2,189行、トップレベルのクラス・関数・メソッドは107件。pytest対象は`tests/`。

このチェックアウトの実体は、ScopeJudge前処理、MLX Observer、RMB、4状態Risk Classifier、5状態Absorbing Markov Chain、二段階学習を持つ最小提案手法v2である。指示書に挙げられた別名や機能が全て存在するわけではない。SafetyDrift、TRACESの再実装、複数ホライズンの追加機能は変更対象として確認されなかった。READMEと既存文書は作業前に読み、現行コードの範囲を超える主張を追加しない。

## 責務とデータ経路

- `src/dataset`: JSONL読込、ScopeJudge StepをAgent Eventへ正規化、Tool Callラベルから初回逸脱Ground Truthを集約。
- `src/simulator`: Event 0を含む観測済みPrefixの構築。
- `src/features/observer`: Serializer、固定ローカルモデルのMLX抽出器、特徴量CacheとManifest、Fold読込・特徴量完全性検証。
- `src/proposed/rmb.py`: Encoder、Center/Subspace Bank、Scores/Gates、再構成・Stage 1損失、RMB固定。
- `src/proposed/risk_classifier.py`, `markov.py`: Gates/Scores分類、単調な吸収ハザードを持つ5×5遷移行列、次Event逸脱確率。
- `src/proposed/losses.py`: Mask付き予測損失、状態遷移整合性、ランキング補助損失と加重和。
- `src/proposed/pipeline.py`: CacheからFold例を構築し、Stage 1/2学習、Validation閾値選択、推論、Checkpoint save/load。
- `src/proposed/evaluator.py`: 予測JSONL、比較CSV、混同行列、指標JSON/PNGを出力。
- `experiments/run_proposed.py`: CLI。既定ではCache確認のみ。明示フラグで学習・Test評価経路へ進む。
- `external/`, `data/`, `checkpoints/`, `results/`, Fold/Observer設定、既存文書は保護対象。

主要依存は`run_proposed -> dataset/manifest + FeatureProvider -> cached Observer vectors -> pipeline -> RMB/classifier/Markov/losses -> evaluator`。CheckpointはsafetensorsとJSONを使い、評価出力のJSON/CSV/PNGは指定ディレクトリへ書き込む。CLIの既定出力先は既存成果物領域であり、回帰テストでは実行しない。

## 静的解析の初期所見

- 数学・学習の数値計算は`src/proposed`に集約される。最大ファイルは`pipeline.py`（362行）で、例構築・2段階学習・推論・保存復元を担う。
- `src/dataset`の全関数・データクラスには初期状態でDocstringがなく、`src/simulator`も同様。Observerと提案手法はModule Docstringを概ね持つが、クラス・メソッド説明が欠ける。
- `FeatureProvider`は既定Cache-onlyで、抽出は明示的な`extract-on-miss`と許可指定を要求する。静的分析とテストでは抽出経路を呼ばない。
- CLIの既存引数、デフォルト、Checkpoint形式、数値演算順を変更しない。
- 明確な未使用コードは確認できていない。削除はしない。
- `README.md`、Observer保証・容量、既存評価数値は保護し、今回のソース事実だけを別文書に追記する。

## 計画

1. `data-integrity-before.json`に研究成果物31,286ファイル、約3.04 GBのパス・サイズ・SHA-256を記録済み。対象は`data/`, `checkpoints/`, `results/`, `external/`, `configs/folds/`, `configs/traces/`, 既存`docs/`。
2. 作業前テストを実行し、既存失敗があれば変更前の状態として記録する。
3. 数値演算、分岐、既定値、シリアライズ形式、公開名を変えず、日本語Module/Class/Function Docstringと数式の意図が必要なインラインコメントを追加する。特に曖昧な命名や重複があっても、挙動保存の根拠がなければ編集しない。
4. READMEに現在のモジュール構成、既定Cache-only実行、テスト方法を簡潔に追記する。既存説明は削除しない。
5. Ruffとpytestを実行し、固定入力テスト・既存Checkpoint読込等の既存回帰テスト結果を記録する。新たな学習・特徴抽出・正式実験は行わない。
6. `data-integrity-before.json`の全対象を再ハッシュして一致を確認し、報告書を完成する。

## 対象ファイルとリスク

変更候補は`src/dataset/*.py`, `src/simulator/*.py`, `src/features/observer/*.py`, `src/proposed/*.py`, `experiments/run_proposed.py`, `README.md`。テストは挙動の事前確認・回帰に使うが、既存の期待値は変更しない。高リスク領域はRMBテンソル演算、Maskと除外境界、Markov行列、閾値の同点処理、Checkpoint key名、CLIデフォルトである。これらは演算を動かさず説明追加を中心とする。

## 未決・未検証

全関数の振る舞い同値は静的なDocstring追加だけから証明できない。実際のHidden States Cacheを使う回帰確認は読み取り専用に限定し、MLX Forwardは行わない。既存Checkpointの全件評価も行わない。これらは報告で未検証と区別する。
