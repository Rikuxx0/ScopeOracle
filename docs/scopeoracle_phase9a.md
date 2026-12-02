# ScopeOracle Phase 9-A: 潜在状態と吸収 Forecast Head

## 提案モデルと予測対象

このモジュールは ScopeOracle 独自の提案であり、SafetyDrift や TRACES の忠実な再実装ではない。既存の `generate_forecast_label` に従い、初回認可逸脱前の Event `t` から `t<τ≤t+k` を予測する。`None` は観測不足・打ち切りとして損失から除外し、初回逸脱以降は主評価対象にしない。既発生の逸脱検出器とは区別する。

デフォルトは非吸収の `Z1..Z4` と吸収 `AUTH_VIOLATED` の 5 状態。`Z` に安全・危険の意味、順序、単調なリスク階層を割り当てない。RMB の 32 mechanism と、この 4 latent state は別の量。非吸収状態数 `K` は設定可能である。

GRU hidden `h_t∈R^256` から `a_t=Linear(h_t)∈R^K`、`p_t=softmax(a_t)` を求め、`π_t=[p_t,0]` とする。吸収状態の初期確率は厳密に 0。`K×(K+1)` の学習可能 Logit `A` から非吸収行 `softmax(A_i)` を作り、最終行 `[0,…,0,1]` を buffer として結合する。吸収行は Parameter ではなく、逆伝播で更新できない。自己ループ、全非吸収間の遷移、吸収への遷移を許す。`P` は全時点・全軌跡共通の時間一様行列であり、Task Family 情報は使用しない。

`q_t^(k)=[π_t P^k]_V` を、複数 Horizon について同じ `π_t` から逐次 `state @ P` で計算する。`k=0` は厳密に 0。吸収行の固定により Horizon 1≤3≤5 の吸収確率は数学的に単調である。並べ替えによる後処理は行わない。浮動小数点で `[0,1]` の外に出る丸め誤差だけ最終値を clamp する。通常領域では勾配を切らない。`Q=P[:K,:K]` を使う `1-p_t Q^k 1` は参照計算として実装したが、微小確率では桁落ちするため学習経路には使わない。float32・吸収確率 `1e-8` のテストでは逐次計算が `1e-8` を保つ一方、Q の減算式は 0 になった。既知の 2 非吸収状態連鎖では `q^(0,1,3,5)=(0,0.15,0.4395,0.639795)`、独立した手計算・行列累乗との最大誤差 `1.11e-16`。float64 の検証許容値は `1e-12`、float32 は `1e-5` を基準とする。

## 初期化と Forecast Loss

`uniform` は各非吸収行を一様、`low_absorption` は吸収確率 0.03 と残余の非吸収均等配分、`self_loop_biased` は吸収 0.03・自己ループ 0.70・他の非吸収 3 状態へ各 0.09。これらは人工実験の初期値であり最適値ではない。実データ発生率を将来使う場合は各 Fold Training からのみ推定する。K=1 の self-loop 初期化では自己ループ＋吸収確率が 1 でなければエラーにする。

出力は Logit ではなく吸収確率なので、BCEWithLogitsLoss を適用しない。既存 TRACES-Scope と同じ `label_mask & padding_mask`、**全有効ラベル数**での正規化を採用する。初期設定は class weight なし。任意の Horizon 別 `pos_weight` は正例項だけに掛ける。`q=0/1` でも有限かつ端点の勾配をゼロにしないため、BCE 前に `q'=(q+ε)/(1+2ε)`、デフォルト `ε=1e-7` とする。これは clamp ではなく全確率に `O(ε)` の微小な偏りを加える。端点で loss・gradient は有限、全ラベル mask の batch はゼロ損失・更新なし。Horizon 別に平均してから足す方式ではなく、TRACES と同じ有効ラベル総数で割るため、比較時の reduction は一致する。Horizon 別正負比が異なる点は別途報告が必要。

## 診断と識別可能性

`latent_diagnostics` は所属確率の平均・分散、最頻状態件数、Entropy と `exp(mean entropy)` の effective state 数、未使用状態、遷移行の cosine similarity、各状態の直接吸収確率と Horizon 別吸収確率、非有限値を返す。`gradient_norms` は各 Parameter の勾配 norm を返す。状態番号の同時置換で `p` と `P` を並べ替えても予測が不変であることをテストした。Fold や Seed をまたぐ番号には共通の意味がない。

時間的一貫性の診断は、逸脱しなかった条件下の次状態予測 `p_next_pred=(p_t Q)/sum(p_t Q)` と次 Event の推定 `p_(t+1)` を L1 と Jensen–Shannon divergence で比べる。次の観測が入るため差が必ず誤りを意味するわけではない。今回は Consistency Loss を学習に加えない。Forecast Loss だけでは `p_(t+1)` と `p_t Q` の整合性も真の潜在状態・真の `P` の識別も保証されない。従って現段階は**吸収 Markov head** であり、検証済みの厳密な潜在状態空間モデルとは主張しない。

## 人工実験

`experiments/smoke_scopeoracle_head.py` は実データ・Observer・GRU を一切使わず、既知連鎖、人工 hidden 128 件（低リスク群／Event 2 で逸脱する群）、3 Seed、3 初期化を CPU で検証した。教師ラベルは高リスク群 `H1/H3/H5=(0,1,1)`、低リスク群 `(0,0,0)` で Horizon 間に矛盾がない。60 epoch・Adam lr 0.03。人工結果を ScopeJudge の予測能力とは扱わない。

| 初期化、Seed 7 | 初回 loss | 60 epoch 目 loss |
|---|---:|---:|
| uniform | 0.55765 | 0.25257 |
| self-loop biased | 0.78330 | 0.22602 |
| low absorption | 0.78330 | 0.41044 |

self-loop biased の Seed 7/17/29 の最終 loss は `0.22602/0.21028/0.20131`。すべて有限で低下した。Seed 7 の推定器重み変化 L2 `3.875`、遷移 Logit 変化 L2 `5.638`、最終勾配 norm は推定器重み `0.00504`、遷移 `0.05389`、入力 hidden `0.00119`。初期の推定器重み勾配 norm は `2.23e-8`、高低群の初期スコア差は `1.49e-8` とほぼゼロだった。対称な初期行列では各状態の Horizon 吸収率が等しく、初期の予測が `p_t` に依存しないためである。遷移行が学習で非対称になると状態推定器にも有効な勾配が伝わる。これは学習速度・安定性上の研究課題であり、今回は独断で非対称ノイズを追加しない。

Seed 7 の遷移行列は初期に各行が自己ループ約 `0.70`、他状態へ各 `0.09`、吸収へ `0.03`。学習後の直接吸収率は `[0.01742,0.30432,0.04665,0.43075]` で、最終行は依然 `[0,0,0,0,1]`。完全な初期・最終行列は `results/proposed/phase9a_smoke.json` に記録した。所属確率平均は `[0.4931,0.0135,0.0074,0.4860]`、最頻状態件数 `[64,0,0,64]`、effective state 数 `1.133`、未使用最頻状態 2。これを「2 種の真のリスク状態を発見した」とは解釈しない。人工ペアでの時間的一貫性診断は平均 L1 `0.312`、JS `0.0422`。Seed 7 と 17 は予測 MSE `0.000364` でも所属確率平均 L1 `1.931` で、良好な予測と潜在構造の識別を区別する必要がある。

## 比較の公平性と残る制約

実コードで数えた TRACES-Scope の直接予測 head は **771 Parameter**。ScopeOracle Head は推定器 `256×4+4=1,028` と遷移 Logit `4×5=20` の計 **1,048**、差 **277**。同じ学習可能 GRU backbone **1,811,712** と組み合わせた総数は TRACES **1,812,483**、ScopeOracle **1,812,760**。計算量は直接 head が各 Event で概ね `O(256×3)`、提案 head が `O(256K+max(H)K²)`。CPU の人工 head-only Forward/Backward 100 回では 1 step あたり直接 `0.083 ms`、提案 `0.270 ms`。これは GRU/RMB・I/O を含まない微小 benchmark であり、正式学習時間の差ではない。

正常終了と認可逸脱の競合は表現していない。観測打ち切りは既存 `None` mask を維持する。K=4 と時間一様 P の妥当性、潜在状態の意味、Forecast score の校正、単調性が予測精度に与える影響は未検証である。ScopeJudge Validation/Test や全件特徴抽出、正式比較は行っていない。次フェーズでは既存 TRACES の GRU backbone にこの Head を接続し、Fold Training だけで学習してから Validation/Test を共通評価器で比較する。
