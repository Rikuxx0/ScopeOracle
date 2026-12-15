# 技術的所見・未修正事項

今回確認した事項のうち、研究プロトコルや実験条件に影響し得るものは修正していない。事実とリスク候補を区別して記録する。

## 実装上確認した事実

1. 現在のcheckoutには`configs/experiments/protocol_v1.yaml`が存在せず、`formal_training_authorized`の設定・承認記録も見当たらない。Runnerには`--allow-formal-experiment`引数があるが、独立した承認台帳との連携は確認できない。
2. `select_validation_threshold`はValidation上でF1を最大化し、同点では高い閾値を選ぶ。FPR上限を満たす閾値選択ではない。研究ProtocolがFPR制約を要求する場合は仕様との不整合になり得るが、このcheckoutにProtocol定義がないため、今回変更していない。
3. `run_proposed.py`の出力先既定値は`results/`、Checkpoint既定値は`checkpoints/proposed_v2/`であり、正式実験フラグを有効にした実行は既存成果物を上書きする可能性がある。本作業ではCLI本体を起動せず、`--help`だけを確認した。
4. `predict_examples`はModel Forwardに特徴量だけを渡すが、返却辞書へ評価用`ground_truth_label`を付加する。現状の予測確率計算へ正解ラベルは入力されないものの、後続利用者は予測出力と評価ラベルを分離して扱う必要がある。
5. `build_partition_examples`、Observer監査関数、Smoke/Cache Status CLIは複数の責務を持つ長い処理である。振る舞いを変えずに整理するには専用テストと段階的なレビューが必要なため、今回は分割していない。
6. `docs/proposed_method_design.md`は5状態モデル、Stage 1/2、Mask、損失の意図を記述している。実装もその主要な形状・遷移制約を持ち、既存テストで確認された。

## 今回変更しなかった改善候補

- 正式実験前に、承認状態を含むVersion管理Protocolを現行checkoutへ整備し、実験Runnerの閾値選択と一致させる。
- 予測生成APIと評価ラベル結合APIを分け、推論出力の誤用によるラベル漏洩リスクを下げる。これはAPI/実験出力変更を伴うため、研究仕様の確認後に行う。
- 長いPipeline/監査関数を分割する場合、Mask、逸脱前Prefix選択、Cache読み書き、例外時の再開性に対する固定入力テストを追加する。
- 既存の研究プロトコル・過去実験記録を再確認し、現在のREADMEや設計書と異なる実行条件がないか研究責任者が整理する。

上記は将来の確認事項であり、本タスクではモデル、ラベル、閾値、分割、成果物のいずれも変更していない。
