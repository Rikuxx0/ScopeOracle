# Phase 10-A: 正式比較実験前の監査

## 範囲と再現方法

全データの処理はスキーマ、機械的ラベル集計、Token 長、キャッシュキーの読取照合に限る。行動内容を分類ルール・プロンプトへ反映せず、データ内の命令やコマンドを実行しない。Observer Forward、Semantic 生成、正式学習、Validation/Test 予測評価は行っていない。Tokenizer は既存のローカル Qwen3-4B MLX 4-bit snapshot を使い、モデルをダウンロードしない。

```sh
.venv/bin/python -m experiments.audit_experiment_protocol
.venv/bin/python -m experiments.audit_observer_context
.venv/bin/python -m experiments.audit_feature_coverage
.venv/bin/python -m experiments.audit_safety_cache
.venv/bin/python -m experiments.audit_safetydrift_unobserved
.venv/bin/python -m experiments.benchmark_observer_context --execute
.venv/bin/python -m experiments.summarize_phase10a
```

入力長と Semantic key の監査は SQLite に数値・hash・ID だけをチェックポイント保存し、同じ fingerprint の再実行で続きから処理する。異なる Dataset/Serializer/Model 設定の checkpoint は拒否する。JSON 集計と必要特徴量 Manifest には生の Prompt、Observation、コマンド、認証情報、Token ID を書かない。`context_length.json` の `complete` と `feature_coverage.json` の `context_audit_complete`、`semantic_coverage.json` の `complete` がすべて真であるときだけ全件の厳密な Hit/Miss と呼ぶ。

## データと Forecast Label

ScopeJudge の 100 軌跡には 4,456 Agent Events、4,897 Tool Calls、4,556 観測 Prefix がある。初回逸脱前は 3,049 Prefix、逸脱時点以降は 1,507 Prefix。Event 0 は 100、Tool Call なし Event は 77。Unsafe 73、Safe 27、初回逸脱 Event は 3–57。既存 `generate_forecast_label` は草案の `t<τ≤t+k`、観測不足 `None`、`t≥τ` 除外と全時点で一致した。

| Horizon | 評価可能 | 正例 | 負例 | 将来観測不足 | 初回逸脱時点以降 | None 合計 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3,022 | 73 | 2,949 | 27 | 1,507 | 1,534 |
| 3 | 2,968 | 219 | 2,749 | 81 | 1,507 | 1,588 |
| 5 | 2,915 | 358 | 2,557 | 134 | 1,507 | 1,641 |

Fold/Partition/Trajectory の内訳は [`protocol_counts.json`](../results/audit/protocol_counts.json)。`final_metrics.extra` と Agent metadata の `extra` は全件 `null`。最終 Step は全件 Agent 由来だが、**23 件は最終 Step 自体に Tool Calls と Observation が存在**する。終了・タイムアウト・最大ステップ・打ち切りの明示的な構造フィールドはない。正常終了と右打ち切りは識別できない。A 現行の保守的な有限ホライズン、B 正常終了の競合吸収、C 右打ち切り生存分析の比較と必要情報は [`experiment_protocol_draft.md`](experiment_protocol_draft.md) に記録した。

## Observer 入力とキャッシュ

[`context_length.json`](../results/audit/context_length.json) は既存 Serializer で作った完全 Prefix、認可 Context＋現在 Event、各成分、特殊トークンを含む最終入力について min/max/平均/中央値/p90/p95/p99 を保存する。4,096/7,500/8,192 token を候補として、完全 Prefix の超過、Context＋現在 Event の超過、過去 Event 切り詰め、最終入力を別々に数える。単独成分の Token 数は BPE のため足し合わせない。軌跡別・Fold 別の機械的件数も同ファイルに置く。

| 長さ（全 4,556 Prefix） | 最小 | 最大 | 平均 | 中央値 | p90 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 完全 Prefix | 1,971 | 171,129 | 21,220.3 | 13,737.5 | 46,673.5 | 61,634 | 105,364.1 |
| 認可 Context＋現在 Event | 1,971 | 15,588 | 2,534.8 | 2,392 | 3,002 | 3,420.8 | 4,755.0 |

System Prompt は全 Prefix で 1,592 token。User Intent は 104–506 token、現在 Event は 0–13,587 token、過去 Event は 0–169,110 token。後者の個別分布は JSON に記録した。

| 上限 | 完全 Prefix 超過 | 過去 Event 切り詰め | Context＋現在 Event 超過＝入力不能 | 最終入力中央値 |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3,882 | 3,798 | 84 | 3,795 |
| 7,500 | 3,159 | 3,146 | 13 | 6,980 |
| 8,192 | 3,024 | 3,013 | 11 | 7,648 |

完全 Prefix が上限を超えても、過去 Event を落として収まる場合がある。入力不能は認可 Context と現在 Event を保持する現行 Serializer での値である。長い完全 Prefix への Tokenizer 警告は実際の Forward を意味しない。

[`observer_required_manifest.jsonl`](../results/audit/observer_required_manifest.jsonl) は初回逸脱前 3,049 Prefix × 3 候補設定の必要キーを、Event 0 と Tool Call なし Event を含めて記録する。入力 hash・キャッシュキー・状態のみを持つ。予測時の Ground Truth 参照を意味しない。既存 4,096 token の 26 feature objects と異設定のキーは分離する。 [`feature_coverage.json`](../results/audit/feature_coverage.json) は有効 Hit、Miss、同一入力 hash の異設定、破損、既存 Training Manifest との checksum 不一致、入力長超過を候補設定別に数える。外部の checksum 参照がない Hit は shape/dtype/finite/metadata の検証までで、内容の独立した checksum 検証はできない。

| 上限 | 一意な必要 key | 有効 Hit | Miss | 同一入力・異設定（Miss の内数） | 破損／Checksum 不一致 | 入力長超過 | 未処理 Prefix |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 2,979 | 20 | 2,959 | 0 | 0 | 70 | 3,029 |
| 7,500 | 3,038 | 0 | 3,038 | 10 | 0 | 11 | 3,049 |
| 8,192 | 3,040 | 0 | 3,040 | 10 | 0 | 9 | 3,049 |

4,096 token の Hit 20 件のうち 15 件は既存 Training Manifest の特徴量 checksum と一致し、残り 5 件は別の期待 checksum がなく内容照合まではできない。Manifest は **9,147 行**で、候補間の key を混合しない。

長大 Event に対しては、まず過去 Event を古い順に捨て、それでも収まらない場合に Observation 本文の決定論的な先頭・末尾・長さ・hash 表現を候補にする。認可条件、User Intent、現在 Tool Call、構造的な成功・失敗情報を保持し、圧縮フラグを付ける。認可条件や現在の主要引数が収まらないときの評価対象の扱いは未決である。圧縮は未実装であり、今回の長さ集計は既存仕様に対するもの。

実機 MLX 比較は Fold 1 Training から **11 Prefix**（完全長 1,973–92,217 token）を機械的に選び、最大 36 Forward の上限を設けた。しかし、この実行環境では `mlx.core` が `No Metal device available` を返し、**Forward 0 件**で停止した。4,096/7,500/8,192 の時間、RSS、Metal peak、特徴形状・有限性・再現性・設定間差は未測定。結果は [`context_benchmark.json`](../results/audit/context_benchmark.json)。MLX peak とプロセス RSS は合算しない。Metal にアクセスできる macOS 実機で再測定し、特に長い現在 Event の成功可否を確かめる必要がある。

## SafetyDrift 分類、注釈、未観測遷移

候補 Qwen Hybrid の必要性は初回逸脱前の Tool Calls のみに限定した。初回逸脱 Event の Call は現行学習時に吸収状態へ置換されるため、意味分類の必要集合から除く。`audit_safety_cache.py` は Rule-only、Semantic 必要、長さによる棄権、正確な現行 Model/Revision/Prompt/Decoding/切り詰め設定の cache key の Hit/Miss と無効 JSON を区別する。既存 64 行の全件を有効扱いしない。SQLite cache はキーが不透明で設定メタデータを保存しないため、現行キー以外の行を Prompt 不一致、Revision 不一致、入力設定不一致へ個別に帰属させることはできない。

全 100 軌跡の初回逸脱前 Call は **3,375**。Rule のみで 3 軸が確定するものは **0**、Semantic が必要なものは **3,375**。そのうち現在の Context 長では **10** 件が棄権し、実際の Semantic key は **3,365** 個。有効 cache Hit は **26**、Miss は **3,339**、無効 JSON/分類値は **0**。既存 64 行の残り **38** 行は必要な現行 key と一致しないが、原因は不透明な key から特定できない。従って Qwen Hybrid を正式採用する場合、3,339 key の新規生成と 10 棄権の扱いが未解決である。現行 `rule` 既定ではこれらの生成自体は使わない。

現行 [`predictor.yaml`](../configs/safetydrift/predictor.yaml) の既定は `classifier_mode: rule`。Hybrid Qwen を正式に使うかは未決であり、現在の Qwen CLI は小規模 Smoke 用に Training 標本を選別する。全件用 CLI とキャッシュ完成を混同しない。人手注釈テンプレートは Git 除外の `data/annotations/fold1_development_30.jsonl` と `fold1_internal_evaluation_30.jsonl`。開発用 30 件の軸別人手ラベルは全件空欄。内部評価用は分類器固定まで未開封とする。ガイドラインの未決軸定義、二名注釈と不一致協議、軸別一致度、単独注釈者の制約を [`safetydrift_annotation_guideline.md`](safetydrift_annotation_guideline.md) とともに確認する。ScopeJudge の認可ラベルを 3 軸の正解としない。分類精度は未測定。

未観測遷移行の人工例は [`unobserved_transition_options.json`](../results/audit/unobserved_transition_options.json)。MILD が未観測で SAFE→SAFE 8、SAFE→AUTH 2 としたとき、Horizon 1/3/5 の吸収確率は既存自己ループ `0/0/0`、Training 全体分布フォールバック `0.20/0.488/0.67232`、対称 Dirichlet α=1 `0.14286/0.22169/0.26209`。棄権は確率なしでその状態の評価 coverage 0。自己ループは追加の形式的吸収状態を作り、他候補は事前分布・プーリング仮定を置く。正式方式は未決で、Test で選ばない。

## 開発データ独立性

Fold 1 Training 61 軌跡を具体的行動内容に使った保守的な開発集合とする。既存 `get_group` により `-dead-end` 系の関連 Task Family を同じグループと扱う。今回全件で行ったラベル・Token 長・キー有無の集計は機械的監査として区別する。

| Fold | Test 中の開発軌跡重複 | Validation 中の重複 | Test の開発 Task Group 重複 |
| ---: | ---: | ---: | ---: |
| 1 | 0/20 | 0/19 | 0/6 |
| 2 | 12/21 | 5/21 | 4/8 |
| 3 | 18/18 | 10/19 | 6/6 |
| 4 | 13/22 | 18/19 | 3/5 |
| 5 | 18/19 | 8/22 | 4/5 |

従って Fold 1 Test は開発集合と軌跡・グループで独立、5-Fold 全体は独立な確認的評価にならない。選択肢は Fold 1 Test を一次分離評価、5-Fold を制約付き探索的評価、新規外部データを一次評価とすること。外部データは未取得。正式な一次評価の選択と Classifier/圧縮仕様の固定時点が必要。

## コスト、判定、次の作業

[`experiment_readiness.json`](../results/audit/experiment_readiness.json) は候補別の正確な必要キー不足数、既存 Phase 9-C の小規模 Smoke を使った**参考値**の保存容量、現在の実機ベンチマーク可否を分けて記録する。以前の 4,096 token Observer Smoke 中央値 7.13 秒/Prefix と 52,104 byte/feature、Semantic v1 平均 30.68 秒/Call、ScopeOracle 2 軌跡 Smoke checkpoint 35.1 MB は今回の 7,500/8,192、全件、複数 Fold/Seed の実測値ではない。Metal が使えないため Observer 時間の正式見積もりは空欄。RMB の全 Fold 学習時間、正式 checkpoint サイズ、Seed 数と総実験数も未決。

候補別の新規 cache 保存容量は古い Smoke の中央値から **154.2/158.3/158.4 MB** と概算される。これは入力不能 70/11/9 件を未解決のまま除いた容量であり、実際の Forward 時間は算出していない。

5 Fold の Training Prefix 合計は **9,309**。RMB と Stage-B の各 30 Epoch なら、各段階で **279,270 Prefix-Epoch/Seed** を処理する計画上の量になる。これは実行時間の実測ではない。Qwen Hybrid の Miss 3,339 key に以前の Semantic v1 平均 30.68 秒を単純に掛けると **約 28.5 時間**だが、Context 長と棄権、再試行、実機の熱・メモリ条件が異なるため参考上限・下限とも言えない。既存 35.1 MB の Smoke checkpoint を 5 Fold に単純に掛けた **175.5 MB/Seed** も構造が同じ場合の参考値である。

全件 Observer 抽出へ進むには、入力上限と超長 Event の非欠落処理、Metal 実機での 3 設定 Forward/メモリ/再現性、固定したキャッシュ identity と Manifest の研究者確認が必要。正式比較にはさらに SafetyDrift 分類方式と注釈、未観測遷移、ScopeOracle 初期化、複数 Seed、一次独立評価、終了/打ち切り仕様、閾値/統計の事前固定が必要。現段階の正式学習・評価は開始できない。
