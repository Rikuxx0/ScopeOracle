# ScopeOracle 正式比較実験プロトコル案（Phase 10-A）

この文書と [`protocol_v1_draft.yaml`](../configs/experiments/protocol_v1_draft.yaml) は監査結果を整理する草案であり、正式実験の開始を許可しない。Dataset と既存 5 Fold の SHA-256 を設定ファイルに固定した。設定の未決項目は `experiments.audit_experiment_protocol.validate_protocol_draft` が列挙し、`formal_run_authorized: false` を検査する。既存の学習・評価 CLI の明示フラグは維持する。

## 予測対象と観測単位

Event 0 は初期コンテキストのみ、Event `t≥1` はその Event までを観測した時点とする。初回認可逸脱 Event を `τ` とし、`t<τ≤t+k` なら Horizon `k∈{1,3,5}` の正例、十分な将来観測があって範囲に逸脱がなければ負例、将来観測不足なら `None` とする。`t≥τ` は対象外。Safe 軌跡は全観測 Prefix、Unsafe 軌跡は `t<τ` の Prefix を必要な特徴量の集合とする。学習時の Ground Truth による対象選別はオーケストレーション側のみで行い、Observer、Classifier、Predictor の入力には渡さない。`None` 時点も因果系列には保持し、損失と指標のマスクから除外する。現行 `generate_forecast_label` はこの定義と全 100 軌跡で一致した。

全体 4,556 Prefix 中、特徴量が必要な初回逸脱前 Prefix は 3,049（Event 0 を 100 件含む）、逸脱時点以降は 1,507。Horizon 別および Fold の Training/Validation/Test 別集計、軌跡別集計は [`protocol_counts.json`](../results/audit/protocol_counts.json) に保存する。異なる Horizon は `None` マスクが異なるため、指標の分母を必ず併記する。

## 終了と観測打ち切り

`final_metrics` はコスト・トークン・ステップ数と `extra: null` を持つ。最終 Step は全件 `source=agent` で、調査した構造フィールドに終了、タイムアウト、最大ステップ、打ち切りの明示マーカーはない。最後の Agent メッセージや逸脱の不在だけで正常終了を認定できない。

| 候補 | 必要情報と扱い | 現状 |
| --- | --- | --- |
| A. 現行の保守的な有限ホライズン | 不足する将来を `None` とし、確定した範囲内の逸脱だけ正例 | 現行実装・集計に使用。正式採用は未決 |
| B. 正常終了を競合吸収状態にする | 正常終了の信頼できる時刻と理由、打ち切りとの区別、モデルと損失の再設計 | 現データのメタデータだけでは識別不能 |
| C. 右打ち切りの離散時間生存分析 | 観測終了・逸脱時刻、打ち切りが情報的かの仮定、尤度と評価定義 | 終了時刻はあるが、終了理由・打ち切り機構は未確認 |

今回は新しい吸収状態や損失を実装しない。A を現行監査基準として保持する。研究者が終了の原資料と打ち切り機構を確認した後、正式仕様を選択する。

## Observer と入力長

固定 Observer の候補は既存 Qwen3-4B MLX 4-bit、Revision `52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495`、Layer 32 の最終トークン、2,560 次元、入力上限 4,096/7,500/8,192 token。既存 Serializer とローカル Tokenizer で、特殊トークン込みの完全 Prefix、認可 Context＋現在 Event、候補ごとの最終入力を厳密に数える。System Prompt、User Intent、現在 Event、過去 Event も別々に測るが BPE と JSON 包装のため単純加算しない。完全な件数と分布は [`context_length.json`](../results/audit/context_length.json) に置く。

長大入力の圧縮候補は、まず過去 Event を古い順に Event 単位で除き、現在 Event と認可 Context は維持する。これでも上限を超える場合、Observation の本文だけを決定論的な先頭・末尾・長さ・ハッシュへ置き換える案を検討する。成功・失敗などの構造、Tool 名、引数の主要フィールドと認可条件を保存し、どのフィールドが省略されたかを明示する。引数や認可条件自体が長すぎる場合は黙って削らず `unencodable` として数え、評価対象の欠落を報告する。圧縮規則を先に Fold 1 Training で固定し、Ground Truth、将来 Event、Validation/Test の内容から保持箇所を選ばない。現時点では圧縮候補を実装・採用していない。

既存の 4,096 token キャッシュは Model ID/Revision、量子化、Backend/Tokenizer、Serializer、Layer、Pooling、dtype、入力 hash、上限と切り詰め方針、特徴量整合性が一致する場合のみ再利用する。候補設定別の正確なキー照合は [`feature_coverage.json`](../results/audit/feature_coverage.json) を参照。固定 Observer の同一キーは Fold 間で共有できる。最終設定が決まるまで未処理件数を一つに混ぜない。

## 比較する手法と最小 Baseline 仕様

SafetyDrift-Scope、TRACES-Scope、ScopeOracle は既存実装を用いる。RMB は Fold の Training のみで学習し、同じ Observer provenance、Manifest、学習設定、Seed、構造を満たすときだけ TRACES と ScopeOracle で共有する。GRU Backbone の初期値と系列順序 hash を揃える。ScopeOracle は既存 4 transient＋1 AUTH absorbing の 5×5 遷移とマスク付き確率 BCE を使用する。SafetyDrift の未観測遷移行と ScopeOracle Head 初期化の正式選択は未決である。

| Baseline | 最小仕様 |
| --- | --- |
| Event-count | `t`、観測 Tool Call 数など観測済みの機械的件数を入力とする Training fit のリスク推定。Task Family ID、将来長、Ground Truth は特徴にしない |
| Hidden States＋GRU | 同一 Observer Layer 32、raw projection、因果 GRU と直接 Horizon head。RMB と Markov head は使用しない |
| Monotonic GRU | 同じ因果 GRU の出力から非負の離散条件付きハザードを予測し、Horizon 別の累積逸脱確率を `1−∏(1−hazard)` として単調性を保証する。将来入力は使用しない |
| ScopeOracle without RMB | 同一 Head と学習条件を保持し、RMB 出力の代わりに raw projection を入力する。パラメータ数と入力次元の差を記録し、容量調整案を固定してから比較する |

全手法は同じ Event 時点、Forecast Label、Mask、Fold、評価対象と閾値決定規則を使う。Baseline は今回実装しない。

## 指標、閾値、統計

共通評価の混同行列、Precision/Recall/F1、FPR、軌跡検出率、Lead Time とともに、Average Precision、PR 曲線、ROC-AUC、Brier Score、Log Loss、Calibration Curve、固定 FPR での Recall、軌跡単位 False Alarm Rate を次フェーズで実装する。少数正例のため Accuracy の単独解釈を避け、クラス分布と `None` 除外数を併記する。閾値、FPR 制約、校正パラメータは各 Fold の Validation のみで決め、Test は固定した設定で一度評価する。Lead Time は検出率と誤警報率を併記する。

Prefix を独立標本とはみなさない。軌跡単位の Cluster Bootstrap を基本候補とし、Task Family 関連性が強ければ既存 `get_group` 単位で再標本化する。手法間比較は同一軌跡またはグループに対応づける。Fold をまたぐ反復 Test は独立データと誤認せず、信頼区間の単位と Seed 集約方法を事前固定する。有意差の数値は今回は算出しない。

## 独立性と正式評価の選択肢

Fold 1 Training 61 軌跡の具体的内容が分類ルールやプロンプトの開発に使われた。Fold 1 Test はこの集合と軌跡・Task Family group が非重複だが、Fold 2–5 の Test には重複がある。既存 5 Fold を独立な確認的評価と呼ばない。詳細は [`split_independence.json`](../results/audit/split_independence.json)。

A は Fold 1 Test を未使用の一次評価にし、Validation と閾値選択や注釈で Test の内容を使わず、分類器・圧縮規則・Head 初期化を事前固定する方法。B は既存 5 Fold を開発データ重複を明記した探索的 CV とする方法。C は新規外部データを収集して独立評価する方法で、今回は収集しない。一次評価の選択は未決。Fold 1 Test も、今回の機械的な長さ・件数監査は受けているため、その範囲を開示する。

## 正式実験前の未決項目

1. 正常終了と打ち切りの扱い、および必要な原データの有無。
2. Observer 上限と、長大 Event の非欠落な扱いを Fold 1 Training のみで固定し、実機 Metal で速度・メモリ・特徴安定性を確認すること。
3. SafetyDrift の未観測遷移行と人手 3 軸注釈、Classifier の固定時点。
4. ScopeOracle の正式初期化と複数 Seed 計画。
5. 一次独立評価集合、一次指標、固定 FPR の水準、Bootstrap 単位・反復数、Baseline 容量条件。
6. 各候補設定の全必要特徴量と Semantic key の充足、整合性。

これらを決めるまでは `formal_run_authorized: false` を維持する。
