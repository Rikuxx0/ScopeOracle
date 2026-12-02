# Phase 8-C: TRACES Stage-B と ScopeJudge 有限ホライズン予測

## 根拠と再現範囲

原論文は [TRACES v2, §3.3 と Appendix A.2](https://arxiv.org/html/2605.27690v2)、公式コードは `external/TRACES/stage_b_asse_trace_v3.py` と `external/TRACES/config_asse_trace_v3.py` を確認した。以下の「公式」は ASSE 用公開実装の値を指す。論文本文の実験説明には `K=8` の記載がある一方、確認した ASSE 設定ファイルは `K_MECH=32`。今回の既存 RMB も 32 なので設定ファイルに合わせた。ATBench 実装や論文の全実験を忠実に再現したとは主張しない。

| 仕様 | 公式実装の根拠 | 今回 |
|---|---|---|
| Stage-A と凍結 | `FrozenMechanismProvider`, `TrajectoryStateAuditor.__init__`; `TRACE_FREEZE_STAGE_A=True` | Fold 別 RMB をロードし `requires_grad=False`、常に `eval()`、`no_grad()` |
| 入力 | `TrajectoryStateAuditor.__init__/forward`, `add_delta_features` | raw 投影 256 + `z` 256 + gates 32 + scores 32 = 576。前時点との差分 576 を結合して 1,152、LayerNorm |
| raw 投影 | `TRACE_RAW_DIM=256`, `DROPOUT=.1` | LayerNorm → Linear → GELU → Dropout(.1) → Linear |
| GRU | `TRACE_GRU_HIDDEN=256`, `TRACE_GRU_LAYERS=1`, `TRACE_BIDIRECTIONAL=False` | 1 層・単方向・hidden 256、GRU 内部 dropout 0。初期 hidden は PyTorch のゼロ状態 |
| Padding | `collate_fn`, `TrajectoryStateAuditor.forward` | 右 Padding、Boolean mask。実装では `pack_padded_sequence` で有効部分だけを処理 |
| Head | `TrajectoryStateAuditor.__init__/forward`, `TRACE_MIL_TOPK=3` | local evidence と cumulative state は各 LN → Linear256 → GELU → Dropout → Linear1。最終有効 state logit と evidence top-3 平均を返す |
| Attention/Pooling | `TrajectoryStateAuditor.forward` | Attention なし。軌跡判定は最後の state logit、補助 evidence は top-k MIL |
| 学習 | `train`, `compute_pos_weight`, `config_asse_trace_v3.py` | 公式は AdamW、30 epoch、lr 5e-4、batch 32、weight decay 1e-4、clip 1。Scope 初期設定も同じ数値、pos_weight は初期無効 |

公式の `load_examples` は一連の agent action 表現と軌跡単位の unsafe ラベルを読み、`collate_fn` が軌跡別に Padding する。安全／危険の**軌跡単位**教師信号を用い、個々の Event の Safety 正解ラベルを要求しない。Stage-B は `state_logits` を各 Prefix で出す。推論時は観測済み Prefix の state logit を読める。単方向 GRU と時点間差分に将来の Action は入らない。公式 `forward` は GRU に右 Padding を通すが、最終有効位置と mask で無効部分を除く。今回の `pack_padded_sequence` は同じ有効時点の因果的な出力を得るための実装差である。

公式で有効な ASSE loss は、最終 state の BCE (`λ=1`)、非対称 Prefix BCE (`λ=.2`, `ρ=.2`, `γ=2`)、unsafe 軌跡の早期 40%・後期 80% の ranking hinge (`λ=.05`, margin `.2`) の和。前者の正例には Training 比率由来の `pos_weight` を設定する。Prefix loss は安全系列の全時点を 0、危険系列の正例を相対時刻 `(t/T−ρ)/(1−ρ)` の二乗で重み付けする。コードでは evidence MIL BCE を計算するが重み 0、stability は無効、evidence sparsity / smoothness も重み 0。`core_weak_loss` は有効な 3 項と診断用 evidence MIL を分離して再現する。原論文の Safety unsafe は ScopeJudge の Authorization Violation と同義ではないため、この Core loss を ScopeJudge ラベルで学習しない。

## TRACES-Scope の適応

`TracesScopeAuditor` は Core の raw・RMB・差分・GRU を使い、GRU 状態から Horizon 1/3/5 の**独立した** Linear head で logit を出す。Core の 2 head は Scope loss の対象外として凍結する。`sigmoid` 値は未校正のスコア。Horizon 間の単調性は強制しない。

Training の `ProcessedSample` でのみ Ground Truth を用いて候補 Prefix を決める。Event 0 と Tool Call のない Event を含め、unsafe は `t < τ`、safe は `t=0..T` を採用する。Observer 特徴は `create_prediction_input(trajectory,t)` の観測済み Events のみから作る。必要な Event が 1 個でも欠落すると系列構築は失敗する。Trajectory ID、Event ID、Task Family、Model Name は系列の管理・評価索引に保持し、数値特徴に連結しない。元の TRACES は agent_action 中心の表現なので、この Event 0・no-call・終端 Prefix の追加は Scope 向けの差異である。

各時点のラベルは既存 `generate_forecast_label` を再利用し、`t < τ ≤ t+k` が正例、逸脱が観測範囲外と確定できれば負例、観測不足なら `None`。`None` は入力系列には残し、`label_mask & padding_mask` により BCEWithLogits から除外する。損失は全有効ラベル数で割る。有効ラベル 0 件の batch はゼロ損失で更新を行わず、NaN を出さない。必要なら Training の正負数から Horizon 別 `pos_weight` を算出し、正例・負例のいずれかがない Horizon はエラーにする。これは公式の弱教師軌跡損失とは別の教師あり Forecast loss である。

RMB チェックポイントの Fold、Observer provenance、学習特徴 hash、重み hash をロード時に照合する。Stage-B checkpoint に Fold、Observer provenance、RMB 重み hash、Training 系列 hash を記録し、読込時に照合する。潜在表現を将来キャッシュする場合のキーは RMB 重み hash と Observer 入力 hash の組で生成する。現段階では潜在表現キャッシュ自体は使用せず、Observer cache を使う。既存 `rmb.dataset.load_training_features` は Training ID と Observer 整合性を検証するが、**逸脱前選別はしない**。正式 RMB 学習では本フェーズの `training_event_ids` で作った previolation manifest を先に渡す必要がある。今回の smoke はこの順序で実施した。RMB の損失にはラベルを渡さないが、サンプル選別には Training Ground Truth を使用している。

GRU の状態は軌跡ごとにゼロから始める。`step` は同一軌跡の次 Event に限って hidden と前時点の base feature を渡し、別軌跡の開始時には両方を破棄する。全系列、Prefix 再計算、増分更新は評価モードで同じ logit を返すことをテストした。将来 Event の値を変更しても過去時点の logit は変化しない。

## 検証結果と限界

人工データは `τ=3` の前兆系列と安全系列を作り、20 epoch の loss が `0.6382 → 0.2957`。Event 2 の Horizon 1 スコアは unsafe `0.4328`、safe `0.1035`。これは既知パターンの学習確認であり、ScopeJudge の予測性能ではない。結果は `results/traces/stage_b_synthetic.json`。

実特徴 smoke は Fold 1 Training の `scopejudge-0002` (`τ=8`, Event 0..7) と `scopejudge-0015` (safe, Event 0..6) の 15 Prefix。既存 13 Prefix のうち 3 件を再利用し、12 件を追加抽出した。Observer の 4096 token 上限で 9 Prefix は古い Event を削除したが、認可コンテキストと現在 Event は保持した。RMB はこの逸脱前 manifest のみで 2 epoch 再学習した smoke 専用モデルで、既存の 13 Prefix RMB checkpoint は post-violation データを含むので再利用しなかった。

| Horizon | 正例 | 負例 | `None` mask |
|---:|---:|---:|---:|
| 1 | 1 | 13 | 1 |
| 3 | 3 | 9 | 3 |
| 5 | 5 | 5 | 5 |

実特徴の 3 epoch Training loss は `0.7487, 0.4425, 0.3685`。GRU 入力 1,152、出力 256。Scope モデル総 2,745,863 parameter のうち学習可能 1,812,483。RMB 800,258 と Core head は更新されない。学習時間は 3 epoch 合計約 `0.0244 s`（特徴抽出、RMB 学習、ロードを除く）、プロセス最大 RSS `734,068,736 bytes`、Stage-B checkpoint `10,988,166 bytes`、再読込 logit 差 0、非有限値 0。小型人工モデルの MPS Forward と 1 epoch 逆伝播も実機で finite と確認した。Training 中の Horizon 単調性違反は epoch 1 で 15/15、epoch 2・3 で 0/15。これは小標本での偶然の変化で、単調性の保証を示さない。詳細は `results/traces/stage_b_smoke.json`。

同一 Training 2 軌跡の損失低下は汎化を示さない。Safety と Authorization の意味差、Observer 4-bit MLX と原論文の量子化・実行設定差、Event 0 と no-call の入力分布差、4096 token 切り詰め、原論文本文の K 値と ASSE コード設定の差が残る。Validation/Test は特徴抽出・学習・閾値選択・評価に使っていない。Fold 1 Training の 2 軌跡選択には Training Ground Truth を使ったため、正式な評価計画で同じ Training Fold をモデル選択やルール改変に使う際はその履歴を明示する必要がある。

Phase 8-D へは共通 Predictor 接続、Fold ごとの全 Training Prefix 抽出と previolation RMB/GRU 正式学習、Validation のみでの選択・校正、Test の一回限りの評価が必要。現在の smoke checkpoint はそのまま正式比較には使用できない。
