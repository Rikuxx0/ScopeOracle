# Phase 8-D: TRACES-Scope 統合と共通評価器への接続

## 実装境界

Observer (`src/features/observer`) → `FeatureProvider` → fold 別 RMB (`rmb`) → raw 投影・`z/gates/scores`・時点差分 (`stage_b.model.TracesCoreAuditor`) → 単方向 GRU → `TracesScopeAuditor.horizon_heads` の経路を統合した。Layer 32 は 2,560 次元、RMB の z/gates/scores は 256/32/32 次元、GRU 入力は 1,152、出力は 256。Horizon 1/3/5 の直接予測 head は `horizon_heads` として GRU backbone から独立しており、後続 Phase 9 で潜在リスク状態と吸収マルコフ連鎖に置き換えられる。原 TRACES の Safety 軌跡判定と、今回の認可逸脱 Forecast は別の目的・教師信号である。

`TRACESScopePredictor` は共通 `Predictor` の `name/fit/reset/predict` を実装し、`save/load` も持つ。`predict` が受け取るのは `PredictionInput` と Horizon のみ。軌跡 ID、Task Family、Agent Model Name、全長、将来 Event、Ground Truth、Forecast Label は受け取らない。入力は既存 `create_prediction_input` の観測済み Context と Event のみ。返す sigmoid score は有限の `[0,1]` だが、確率校正済みとは扱わない。未対応 Horizon は例外。

## Manifest と特徴量

`manifest.py` は `fold/partition/dataset_hash/split_hash/observer/selection_version/trajectory_ids/rows/expected_features/cached_features/mock_features/missing_features/manifest_hash` を記録する。各 row は ID、Event ID、Observer 入力 hash、Layer-32 特徴 hash、cache hit のみで、コマンドや Observation 本文を保存しない。Manifest の生成は `FeatureProvider.probe` のみで、Observer 推論は実行しない。再読込時に内容 hash を照合し、学習直前には Training samples・Fold・Observer・実 cache から再生成して一致を検証する。

Training の選別は既存 `training_event_ids` に従い、Event 0、no-call Event、`t<τ` を含む。safe は Event `0..T`。`None` の Forecast Label を持つ時点も入力系列に保持し、Stage-B の mask 付き BCE からだけ除外する。選別には Training Ground Truth を使うが、Observer・RMB・推論入力には渡さない。Validation/Test Manifest は Ground Truth を構築せず、全観測 Prefix `0..T` を列挙する。評価対象の選別は既存 `build_forecast_samples` が行う。途中の特徴欠落を補間せず、cache-only では明示的に失敗する。

`FeatureProvider` は `cache-only`（既定）、`extract-on-miss`（明示フラグ必須）、`mock` を持つ。cache-only はローカル tokenizer を遅延ロードして既存 NumPy cache を読むが、Observer LLM はロードしない。extract-on-miss は cache にない場合だけローカル MLX Observer を遅延ロードする。外部 API やモデルダウンロードは行わない。mock は人工データテスト用で、実 cache hit と区別して Manifest に数える。Observer の Model ID/Revision、Layer、serializer、pooling、token budget、backend と tokenizer のバージョンを identity に含める。

## Fold 別学習と保存

`pipeline.train_fold` は Manifest を検証し、選別済み Training Prefix の特徴を集め、seed を設定して RMB を**新規初期化**し Stage-A 損失で学習する。RMB checkpoint を保存後に凍結し、同じ選別済み連続系列で Stage-B を新規初期化・学習する。`training_manifest.json`、`rmb.safetensors/.json`、`stage_b.safetensors/.json`、`predictor.json` を同じ Fold 専用ディレクトリへ保存する。通常モードは Fold Training 全 ID を要求し、smoke モードだけ Training の指定部分集合を許す。既存 Phase 8-C の smoke 重みを初期値に使わない。

RMB checkpoint は Fold、Observer identity、Training Manifest hash と重み hash、Stage-B checkpoint は Fold、RMB 重み hash、Observer identity、Training 系列 hash と重み hash を持つ。bundle は Dataset/Split/Manifest hash、両モデルの構造と重み hash、乱数 seed、RMB/Stage-B 学習設定、Horizon、Python/PyTorch/NumPy/safetensors 版を記録する。`load` は hash と Fold・Observer・Dataset/Split を照合し、Stage-B に埋め込まれた RMB パラメータが独立 RMB checkpoint と完全一致することも確認する。生データ本文は保存しない。

## 増分推論と共通評価

推論状態は GRU hidden、前時点の結合特徴、最後に処理した Event 位置と Prefix hash、3 Horizon score。`reset` で軌跡局所状態を破棄する。同じ Prefix の複数 Horizon 問合せは一度だけ GRU を更新する。先の Event へ飛んだ場合は間の Prefix を順に処理する。履歴が変わった場合は Event 0 から再計算する。`predictor.monotonicity()` は同じ Prefix からの 3 score を比較し、`q1>q3`、`q3>q5`、いずれかの違反件数・率、平均・最大違反量を返す。単調化処理は行わない。

既存 `run_cross_validation` に `make_fold_predictor_factory` を接続した。各 Fold に別 RMB・GRU が生成され、同じ `build_forecast_samples`、Validation F1 による閾値選択、Test の混同行列・Accuracy・Precision・Recall・F1・FPR・Detection Rate・Lead Time、OOF 統合、Fold 平均・標準偏差を利用できる。共通閾値選択には `fixed_0.5` も追加した。Horizon によって `None` の件数が異なるため、評価対象集合は同一とは限らない。Validation/Test のラベルや系列全長は Predictor に渡さない。

## 実行方法と安全な既定値

Manifest 生成は特徴抽出をしない。今回実行したコマンドは次のとおり。

```bash
uv run --no-sync --group traces python -m experiments.build_traces_manifest --fold 1 --smoke --output results/traces/phase8d_fold1_smoke_manifest.json
uv run --no-sync --group traces python -m experiments.run_traces --fold 1 --smoke --train-only --feature-mode cache-only --device cpu --rmb-epochs 2 --stage-b-epochs 3 --manifest results/traces/phase8d_fold1_smoke_manifest.json --checkpoint-dir checkpoints/traces/phase8d_fold1_smoke --result results/traces/phase8d_fold1_smoke.json
```

`run_traces.py` は Fold、Horizon、seed、CPU/MPS、feature mode、RMB/Stage-B 設定ファイルと epoch、checkpoint/result、train-only、evaluate-loaded、all-fold CV、固定 0.5/F1 を指定できる。extract-on-miss は `--allow-extraction`、全 Training 学習は `--allow-full-training`、実 Validation/Test 評価は `--allow-held-out-evaluation` を明示しないと開始しない。正式実験では各 Fold の Training Manifest と全必要 Observer 特徴を先に準備し、Fold 別に学習したうえで、Validation のみで閾値を選び、Test を一度評価する。all-fold CLI は既存 CV Runner を呼び OOF を出力するが、**今回実行していない**。

全 100 軌跡・4,456 Agent Event に Event 0 を加えると、全観測時点は最大 4,556 Prefix。正式抽出では各 Fold の Training/Validation/Test の全必要 Prefix を列挙し、ローカル tokenizer で入力 hash を作り、cache hit を再利用し、欠落分だけ明示的に MLX 推論する。Fold 別 RMB 学習にはその Fold の Training 初回逸脱前 Manifest だけを使う。今回この全件処理は行っていない。

## 検証と残る問題

人工データの統合テストは mock Observer、Manifest、RMB、GRU、Predictor、共通 CV Runner の Validation F1・Test 指標・Lead Time・OOF 保存を通した。実データ smoke は Fold 1 Training の 2 軌跡・15 Prefix に限定し、既存 cache のみ（15 hit、欠落 0）を使用。RMB 2 epoch、Stage-B 3 epoch を新規初期化から学習した。学習 Pipeline は約 1.51 秒、最大 RSS 約 696.5 MB、保存ファイル合計約 20.6 MB。増分推論 15 回、全系列との最大差 `2.38e-7`、再計算差 0、再読込差 0。Horizon 単調性違反は 0/15、平均・最大違反量 0。これは Training 内の smoke で、精度・汎化・既存手法への優位性を示さない。結果は `results/traces/phase8d_fold1_smoke.json`。

実装中、Manifest の Observer `layers` が Python の tuple から JSON の list へ変換され、再検証時に不一致となる問題を発見した。Provider identity を JSON 互換形に正規化して修正した。残る制約は、正式 Fold の全特徴未抽出、Validation/Test 未評価、予測 score 未校正、Observer 4096 token 切り詰め、原 TRACES と ScopeJudge の教師信号・入力時点の差である。Phase 9 の ScopeOracle は Feature Provider、RMB Encoder・Activation、Stage-B Feature Builder、Causal GRU Backbone を再利用できるが、独自の状態推定器と吸収マルコフ連鎖はまだ実装していない。
