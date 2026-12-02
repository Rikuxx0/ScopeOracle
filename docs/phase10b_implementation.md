# Phase 10-B: Baseline、Ablation、評価基盤

Phase 10-A の Dataset、Fold、Forecast Label は変更していない。この実装は人工データと Fold 1 Training の限定 Smoke に留め、正式な全データ学習、Validation/Test 評価、LLM Forward、Semantic 生成を行わない。正式比較を許可する設定にも変更していない。

## 追加モデルと容量

| モデル | 入力と Head | GRU 入力 | 学習可能パラメータ |
| --- | --- | ---: | ---: |
| Event-count | 観測済み `t`、`log1p(t)` の Horizon 別 Logistic Regression | なし | 最大 9 |
| Hidden States＋GRU | Layer 32 → raw projection 256 → 現在値と前時点差分 → 因果 GRU 256 → 3 個の直接 Head | 512 | 1,319,683 |
| TRACES-Scope（比較参照） | raw＋RMB `z/gates/scores` の現在値と差分 → 因果 GRU → 直接 Head | 1,152 | 1,812,483 |
| Monotonic GRU | TRACES と同じ RMB・Backbone → 未来 1～5 Event の hazard Head | 1,152 | 1,812,997 |
| ScopeOracle without RMB | Hidden States＋GRU と同じ Raw Backbone → 既存 4 transient＋1 absorbing Markov Head | 512 | 1,319,960 |
| ScopeOracle（比較参照） | TRACES と同じ RMB・Backbone → 同じ Markov Head | 1,152 | 1,812,760 |

値は既定 Observer 2,560 次元、raw projection 256 次元、GRU hidden 256、1 layer での構造値。[容量監査](../results/phase10b/model_capacity.json)に固定 RMB のパラメータ数、入力構造、GRU 演算量の目安も記録した。RMB なしとありでは GRU 入力寸法が異なり、直接 Head 同士の差は **492,800 trainable parameters**。主 Ablation は raw projection と GRU hidden サイズを揃え、全パラメータの一致は要求しない。容量統制版は別研究判断とする。

Event-count は `TrainingSample.prediction_input.current_event` だけを読む。軌跡全長、Task Family、ID、モデル名、初回逸脱時点、未来 Event は特徴にしない。各 Horizon で `None` を除いて Training のみで `StandardScaler` と `LogisticRegression` を fit する。単一クラスではそのクラスの定数予測を明示的に保存する。結果は JSON に係数と Training 件数を保存し、pickle を使わない。

Monotonic GRU は各 `j=1,…,5` の logit `a_j=W_j h_t+b_j` から `r_j=sigmoid(a_j)`、`q_k=1−∏_{j≤k}(1−r_j)` を計算する。実装は `logsigmoid(−a_j)` の累積和と `−expm1` を使う。`q_0=0≤q_1≤q_3≤q_5≤1` は後処理のソートでなく式から従う。Training は既存 Forecast Label・Mask と確率用 BCE を使い、確率を `BCEWithLogitsLoss` に渡さない。RMB は Fold の Training で生成済みのものを呼出側から明示的に渡し、モデル内部では固定する。

Raw Backbone は既存 raw projection の構造、差分処理、因果 GRU サイズを再利用する。Hidden States＋GRU と ScopeOracle without RMB は同じ Seed で raw projection、input layer norm、GRU の初期重みを一致させられる。保存は `safetensors` と JSON metadata を用い、Observer identity、Fold、Dataset/Split Hash、重み checksum をロード時に検査する。RMB あり・なしの全 Backbone 重みが一致するとは主張しない。

## 共通評価

既存の混同行列・Accuracy・Precision・Recall・F1・FPR に加えて、閾値前スコアから以下を計算する。

- Average Precision: 同点スコアを同時に追加し、Recall 増分 × その時点の Precision を合計する。PR 曲線の台形 AUC ではない。
- ROC-AUC: 同点を保った ROC 点の台形積分。単一クラスなら `null` と理由を保存する。
- Brier Score: 平均二乗誤差。Log Loss: `epsilon=1e−15`（設定可能）でスコアを数値安定化した二値対数損失。
- Reliability 用データ: bin ごとの件数、平均スコア、正例率。ECE は件数重み付き `|正例率−平均スコア|`。等幅・等件数 binning と bin 数を設定できる。これは確率の評価であり、Temperature Scaling の学習ではない。

FPR 制約閾値は Validation で `FPR≤alpha` を満たす候補のうち Recall 最大、同点なら最も高い閾値を選ぶ。同一スコアを一群として扱い、最大スコアよりわずかに高い全負例候補を含む。`alpha=0.05` を人工検証に用い、0.01/0.10 も設定可能。Validation に負例または正例がなければ理由付き `undefined` とし、Test の閾値選択へ進まない。Test FPR が目標 alpha 以下になる保証はない。固定 0.5 と Validation F1 は維持する。

軌跡集計は、安全軌跡で 1 回以上の評価可能な誤警報、逸脱軌跡の in-horizon 正警告より前の誤警報、警報回数・最初の警報・最初の正警告、未検出数、検出軌跡に限る Lead Time を保存する。`None` の Prefix を誤警報・真陽性には分類しない。既存 Lead Time と Detection Rate を維持し、Lead Time だけで優劣を判断しない。

Cluster Bootstrap は固定済み Test 閾値の予測を軌跡単位または既存 `get_group` による Task Family group 単位で再標本化する。95% percentile CI、Seed、反復数、有効・無効反復数を保存する。対応比較はモデル間で同一 Prefix key とラベルを要求し、同じ cluster 抽出列で指標差を計算する。指標が未定義の反復は理由を数え、0 で補完しない。標準設定候補は 2,000 回だが、正式な Bootstrap 単位・Seed と主指標は未決。学習 Seed のばらつきと Bootstrap 不確実性は別である。

Bootstrap の Detection Rate は、評価可能な Prefix があり、ScoredPrediction に表れた逸脱軌跡を分母にする。全 Prefix が打ち切り等で評価不能な軌跡は Label 分布の除外件数に残るが、この Bootstrap 分母には入らない。正式比較前にその件数を点検し、全軌跡を分母とする解析が必要なら ForecastSample も再標本化する仕様を別途確定する。

結果メタデータは `development_separated_evaluation` と `exploratory_cross_validation` を区別する。Fold 1 Test 以外を内容開発から独立した外部検証と呼ばない。

## Observer Serializer v2

`scopejudge-prefix-json-v2-head-tail` は既存 v1 を変更せず、別の Serializer Version と Cache key を使用する。System Prompt と User Intent、現在 Event の Message/Tool Call 名・引数・Call ID を保持する。古い Event を順に除き、それでも実 Tokenizer の上限を超えるときだけ現在 Event の各 Observation を**同じ文字数上限で**決定論的に半減する。各 Observation に先頭、末尾、元の型・長さ・SHA-256・省略文字数を付ける。複数 Observation の予算配分は共通 cap で、順序や Ground Truth に依存しない。JSON の `<`/`>` をエスケープし、役割トークンをデータとして扱う。最後に実 Tokenizer で再検証する。

Observation を空まで圧縮しても収まらない場合は `authorization_context` または `current_message_or_tool_arguments_or_observation_structure` を明示する。評価対象から自動で除外しない。圧縮版の新しい入力 hash と Serializer Version により v1 cache は流用できない。圧縮方式と 7,500 token を正式設定として確定するには Metal 実機での成功、Hidden States 差、メモリ、推論時間の検証が必要。

全 100 軌跡の機械的 Token 監査と Fold 1 Training の処理は [圧縮監査](../results/audit/compression_audit.json)に保存する。生の Validation/Test 行動本文は結果に書かない。

7,500 token で v1 は **4,556 Prefix 中 13 件が入力不能**、v2 は **0 件**だった。13 件はいずれも現在 Observation の圧縮で解決し、合計 13 Observation を圧縮した。圧縮対象の v2 非圧縮入力は 14,685～69,671 token（中央値 34,982）、圧縮後は 5,058～7,418 token（中央値 5,984）。Fold 1 Training の 2,643 Prefix では v1 入力不能 6 件、v2 入力不能 0 件、Observation 圧縮 6 件だった。高速な監査処理と本番 Serializer を [23 Prefix で照合](../results/audit/compression_audit_verification.json)し、不一致は 0 件だった。この数値は Token 化だけの結果であり、Metal Forward の成功や Hidden States の品質を保証しない。

Metal 実機では、Fold 1 Training の選定 Prefix だけを対象に次を実行する。`--execute` を付けた場合の上限は 36 Forward である。v2 は既定の v1 と別の出力ファイルへ記録される。

```sh
uv run python -m experiments.benchmark_observer_context --serializer-version scopejudge-prefix-json-v2-head-tail --execute
```

## SafetyDrift 未観測行

`unobserved_policy="self_loop"` を既定として維持し、`"training_pooled"` を選択可能にした。後者は Training の非 AUTH 行の観測済み遷移先頻度を、各未観測行に割り当てる。Training 全体に遷移がない場合は推定できないため例外とする。AUTH の吸収行を変更しない。予測時の未観測行使用回数を記録する。正式採用は未決で、Validation/Test 遷移から分布を作らない。

## 人工・Training Smoke と残る判断

[人工二 Fold CV](../results/phase10b/synthetic_cv/summary.json) は Event-count、Hidden States＋GRU、Monotonic GRU、ScopeOracle without RMB を同じ人工 Forecast Label で共通評価した。Validation FPR 制約閾値、OOF 指標、対応 Brier Bootstrap 100 回は実行可能で、100 回すべて有効。人工データのモデル性能差は研究結果ではない。

[Fold 1 Training Smoke](../results/phase10b/fold1_training_smoke.json) は既存 2 軌跡・15 Prefix の cache のみを利用した。追加 Observer Forward と Semantic 生成は各 0、各モデル 1 Epoch（Event-count を除く）、保存・再読込の Event 0 スコア差は全モデル 0。Training 内スコアを汎化性能とは解釈しない。

未決事項は Phase 10-A の正常終了・打ち切り、正式 Observer 上限と圧縮方式、SafetyDrift Hybrid と未観測行、注釈、ScopeOracle 初期化、複数 Seed、一次独立評価、主指標・Bootstrap 計画。正式特徴量準備には v2 の全件入力不能数を確認し、Metal 実機で Fold 1 Training の限定 Forward を再測定してから Cache identity を固定する必要がある。
