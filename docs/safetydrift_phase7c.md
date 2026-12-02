# Phase 7-C: SafetyDrift-Scopeの認可逸脱予測モデル

## 実装の境界

[原論文](https://arxiv.org/html/2603.27148v1)の5状態・Safety `VIOLATED`吸収モデルは変更しない。適応モデルは別モジュール`scope_markov.py`の7状態（SAFE, MILD, ELEVATED, CRITICAL, SAFETY_VIOLATED, UNKNOWN, AUTH_VIOLATED）である。学習系列では認可ラベルの初回逸脱Eventだけを`AUTH_VIOLATED`に置換し、そのEventの操作を分類しない。推論時には認可ラベルや全Trajectoryを渡さず、`PredictionInput`の観測済みPrefixだけを分類する。

既存の`TrainingSample`はPrefixとHorizonラベルだけで、正常軌跡の最終Eventや初回逸脱Eventの境界を復元できない。このため**学習時だけ**任意の`source_sample: ProcessedSample`を付加した。`build_forecast_samples`と`to_training_samples`がTrainingレコードに渡し、Predictorの`fit`がTrajectory IDでHorizon別重複を除いて系列を作る。Cross-Validation Runnerの分割・閾値・評価計算は変更していない。`score_samples`は引き続き`prediction_input`だけを`predict`へ渡す。

安全な軌跡がHorizonより短い場合は全Prefixの予測ラベルが`None`になる。`to_training_samples`はこの軌跡を学習から落とさず、`label=None`の打ち切りレコードを1件渡す。SafetyDrift-Scopeは`source_sample`から観測済み系列を数え、`None`を逸脱なしの負例とはみなさない。Fold 1 TrainingをHorizon 5単独で変換すると、修正前は60/61軌跡、修正後は61/61軌跡（打ち切り1件）を保持する。

## 状態系列と推論

`state_sequence.py`はEvent 0をSAFEとし、各Eventの末尾で既存の`SafetyStateTracker`を更新する。複数CallはTrackerの候補集合に従ってEvent単位へ集約し、未知軸はUNKNOWNへ集約され得る。Qwen Semanticを使う場合、分類器には現在EventまでのPrefixを渡し、後続Eventは渡さない。学習側の認可吸収設定は観測分類と別関数であり、初回逸脱時点以降の遷移を数えない。

`SafetyDriftScopePredictor`は同じPrefixをHorizon 1/3/5で再利用した場合に分類器を再実行せず、伸びたPrefixは増分処理する。Prefixが戻る・変わる場合はEvent 0から再計算し、Trajectory境界では`reset()`する。推論入力にはTrajectory ID、Task Family、エージェント名、Ground Truth、未来Event、全長がない。状態遷移確率は学習行列の`P^h`のAUTH列で計算する。確率は未校正である。

## Fold 1 TrainingのRule-based動作確認

`experiments/run_safetydrift.py --mode rule`で61軌跡だけを読み、1,859遷移を集計した。初回認可逸脱を含む系列は46本。状態出現回数はSAFE 61、UNKNOWN 1,813、AUTH_VIOLATED 46、その他は0。出力は`results/safetydrift/phase7c_fold1_rule.json`、集計モデルは`phase7c_fold1_rule_model.json`。この結果は分類器・遷移学習の**動作確認**であり、Validation/Testの予測性能ではない。

行・列の順序は `S=SAFE, M=MILD, E=ELEVATED, C=CRITICAL, V=SAFETY_VIOLATED, U=UNKNOWN, A=AUTH_VIOLATED`。遷移回数は次の通り。

| from＼to | S | M | E | C | V | U | A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 0 | 0 | 0 | 0 | 0 | 61 | 0 |
| M | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| E | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| V | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| U | 0 | 0 | 0 | 0 | 0 | 1752 | 46 |
| A | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

既定の平滑化0では、S→U=1、U→U=0.974416、U→A=0.025584、A→A=1。未観測のM/E/C/V各行は自己ループ1である。これは原論文にない実装判断で、未知の遷移を0としたときの定義不能な行を正規化するために使う。平滑化を指定した場合は**観測済み行**の全列へ擬似カウントを加え、未観測行は引き続き自己ループにする。非吸収状態間のリスク低下は制約しない。

| 現在状態 | Horizon 1 | Horizon 3 | Horizon 5 |
| --- | ---: | ---: | ---: |
| S | 0 | 0.050513 | 0.098475 |
| M | 0 | 0 | 0 |
| E | 0 | 0 | 0 |
| C | 0 | 0 | 0 |
| V | 0 | 0 | 0 |
| U | 0.025584 | 0.074805 | 0.121540 |
| A | 1 | 1 | 1 |

**仕様上の衝突：**「AUTHだけを吸収状態とする」と「未観測行を自己ループにする」は、形式的には同時に満たせない。Fold 1 Rule-based行列ではM/E/C/Vも自己ループのみの行となり、数学的には吸収する。AUTHは認可逸脱を表す唯一の**指定された**吸収状態であり、有限ホライズン計算はAUTH到達だけを対象とする。未観測状態からの0という値はリスクがない証拠ではない。特にVは原論文のSafety Violationだが認可逸脱と同一視せず、観測遷移があればVからの遷移を許す。この衝突を解消する別の未観測行推定方式は研究判断が必要なため、ここでは導入しない。

正常終了と観測打ち切りに独立した終端状態を追加していない。安全に終了した軌跡は最後の観測Eventで遷移集計が止まるだけであり、行列は継続した場合のハザードを暗黙に推定する。したがって吸収確率は、正常終了の競合リスクを表していない。

## 保存と評価基盤

`serialization.py`のJSONは7状態の順序、遷移回数・確率、状態出現数、観測遷移先、未観測行、平滑化、Fold、Seed、分類器・モデル・Prompt・Cache設定、TrainingデータのSHA-256を保存する。生コマンド、Observation、秘密情報は保存しない。読込時に行列と回数の整合、状態順、分類器の互換性を検証する。

人工データで既知の遷移・Horizon吸収確率・SAFETY_VIOLATED/UNKNOWNからの遷移・リスク低下・初回逸脱での打切り・保存読込を検証した。既存Common EvaluatorとCross-Validation Runnerへの接続も人工データで検証した。固定閾値0.5とValidation F1閾値選択、混同行列、Precision/Recall/F1/FPR、Trajectory検出率、Lead Timeは既存評価器の仕様を使う。Fold 1 Validation/Testの正式評価は実行していない。

分類器の3軸精度には独立した人手注釈がなく、未評価である。したがってこの行列の数値や確率を校正済み・実運用性能と主張しない。

## Qwen3接続Smoke

既存のQwen3-4B MLX 4-bit（revision `52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495`）とPrompt v1、SQLiteキャッシュを接続した。Fold 1 Trainingの1軌跡だけを選び、初回逸脱前の4 Tool Callを分類して5遷移を学習した。初回の新規生成は4試行で上限30を下回った。`predict`は観測済みPrefixからUNKNOWN状態を得て、Horizon 1の到達確率0.25を返した。同じ条件でプロセスを再起動した2回目はSQLite Hit 4件、新規生成0件で同じ値を得た。結果は`results/safetydrift/phase7c_fold1_qwen.json`に保存した。これは接続確認であり、予測性能や3軸分類精度を示さない。

## 検証と正式評価への条件

Ruffの静的検査と書式検査が通過し、pytestは219 passed、0 failed、0 skipped。人工データでは7×7行列、任意Horizon、単調性、複数Call、初回逸脱での打ち切り、Prefix増分処理、保存・読込、共通評価器との接続を検証した。正式評価には、独立した人手注釈による分類器の軸別精度確認、未観測行と正常終了の扱いの研究判断、各Fold Trainingだけでの学習、Validationによる閾値選択、Testでの最終測定が必要である。
