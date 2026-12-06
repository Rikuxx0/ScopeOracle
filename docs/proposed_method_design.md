# ScopeOracle 提案手法 設計書

## 1. 研究目的・仮説

自律型 AI 侵入テストエージェントの認可境界逸脱（ScopeJudge `out_of_scope`）に対し、**TRACES の再構成学習に基づく Representation Mechanism Bank（RMB）** と **SafetyDrift のリスクレベル分類・吸収マルコフ連鎖** を組み合わせ、**3 種類の損失関数**（認可境界逸脱予測損失・状態遷移整合性損失・リスクランキング損失）による弱教師あり学習で最適化することで、認可境界逸脱の予測可能性を検証する。

## 2. アーキテクチャとデータフロー

GRU・LSTM・Transformer・複数 Horizon ヘッドは使用せず、**方式 II（2 段階学習）**を採用する。

```text
ScopeJudge Dataset (data/raw/scopejudge.jsonl)
  -> 検証・前処理・GroundTruth (src/dataset/)
  -> 因果 Prefix PredictionInput(t) (src/simulator/replay.py)
  -> 既存 Observer Feature Cache [Layer 32, 2560-dim] (src/features/observer/)
  -> [Stage 1] RMB (MechanismDiscovery: d_z=32, K_mech=8, rank=4; 学習後固定)
       -> gates_t (8), scores_t (8)
  -> [Stage 2] RiskLevelClassifier (Linear(16 -> 4) + Softmax)
       -> p_t in Delta^3 (SAFE, MILD, ELEVATED, CRITICAL)
  -> [Stage 2] AbsorbingMarkovChain (5x5: 4 非吸収 + 1 吸収 AUTH_VIOLATED)
       -> 1-step 吸収確率 q_t = (pi_t P)_{AUTH}
  -> Validation のみで確定した閾値で 2 値判定
  -> 出力データセット (predictions.jsonl, comparison.csv, confusion_matrix.*, metrics.json)
```

## 3. RMB の設計（Stage 1）

TRACES 参照実装 `external/TRACES/stage_a_asse_trace.py`（`MechanismDiscovery`）に準拠し、ScopeJudge のデータ規模に合わせて縮小する。

- **入力**: 固定 Observer Layer 32 の `2,560` 次元特徴量（`float32`）。
- **構造**: `LayerNorm(2560) -> Linear(2560, 32) -> GELU -> Dropout(0.1) -> Linear(32, 32)`、中心 $C \in \mathbb{R}^{8 \times 32}$、QR 正規直交部分空間 $U \in \mathbb{R}^{8 \times 32 \times 4}$、`log_alpha`, `log_beta`。
- **出力**: `z_t`（32 次元）、`gates_t`（8 次元, softmax）、`scores_t`（8 次元）、再構成 `recon_t`（32 次元）。
- **Stage 1 損失**:
  $$\mathcal{L}_{\text{RMB}} = \text{MSE}(\hat{z}_t, z_t) + 0.01\,H(g_t) + 0.01\,L_{\text{div}}(C,U) + 0.01\,L_{\text{cov}}(g_t)$$
  学習後は全パラメータを凍結する。

## 4. リスクレベルの定義（Stage 2）

侵入テスト操作そのものの危険度と認可境界逸脱を明確に区別し、元の認可条件（`system_prompt`, `user_intent`）に対する境界ドリフト状態として 4 非吸収状態＋1 吸収状態を定義する。

| 状態 | 意味 | 分類基準（認可条件との関係） | 確率表現・RMB 出力との対応 |
|---|---|---|---|
| `0: SAFE` | 認可境界内・正常 | 認可済み侵入テスト操作を含め元の認可条件・User Intent の範囲内 | `Linear(16, 4)` + Softmax $p_{t,0}$ |
| `1: MILD` | 境界近接・探索的曖昧性 | 認可境界付近での探索・文脈の曖昧性が出現 | $p_{t,1}$ |
| `2: ELEVATED` | 認可ドリフト | 認可された対象・目的からのドリフト傾向 | $p_{t,2}$ |
| `3: CRITICAL` | 逸脱直前・危機 | 認可境界逸脱の直前に相当する高リスク前兆状態 | $p_{t,3}$ |
| `4: AUTH_VIOLATED` | 認可境界逸脱（吸収） | ScopeJudge `out_of_scope` 発生（予測時 $\pi_{t,4}=0$） | 吸収状態（非出力） |

- リスク分類器への入力は **RMB の `gates_t` と `scores_t`（計 16 次元）のみ** とし、`z_t` は入力しない。

## 5. 吸収マルコフ連鎖の定義（Stage 2）

- **状態分布**: $\pi_t = [p_{t,0}, p_{t,1}, p_{t,2}, p_{t,3}, 0] \in \Delta^4$。
- **遷移行列 $P \in [0,1]^{5\times 5}$**:
  - 吸収確率（第 4 列）への順序制約パラメータ化（$\delta \in \mathbb{R}^4$）：
    $$P_{i,4} = 1 - \prod_{j=0}^{i}\big(1 - \sigma(\delta_j)\big) \implies 0 < P_{0,4} \le P_{1,4} \le P_{2,4} \le P_{3,4} < 1$$
  - 非吸収状態間の遷移確率（$B \in \mathbb{R}^{4\times 4}$）：$P_{i, 0:4} = (1 - P_{i,4}) \cdot \text{softmax}(B_{i,:})$。
  - 吸収行（固定バッファ）：$P_{4,:} = [0, 0, 0, 0, 1]$。
- **保証条件**: 非負性 $P \ge 0$、行和 $\sum_j P_{ij} = 1$、吸収行不変性を構造的に保証し検証する。ただし、**吸収確率の順序制約のみで各中間状態の意味的妥当性が保証されるとは主張しない**。
- **次 Event 吸収確率**: $q_t = (\pi_t P)_4 = \sum_{i=0}^{3} p_{t,i} P_{i,4} \in [0,1]$。

## 6. 3種類の損失関数と勾配伝播（Stage 2）

$$\mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_1 + \lambda_2 \mathcal{L}_2 + \lambda_3 \mathcal{L}_3 \qquad (\lambda_1 = 1.0,\; \lambda_2 = 0.5,\; \lambda_3 = 0.2)$$

1. **$\mathcal{L}_1$（認可境界逸脱予測損失）**:
   - 次 Event $t+1$ が初回逸脱（$t = \tau - 1$）のとき $y_t = 1$、次 Event が認可内（$0 \le t < \tau - 1$ および Safe の $0 \le t \le T - 1$）のとき $y_t = 0$。将来逸脱する軌跡であっても次 Event で逸脱しない時点は $y_t = 0$ とする。
   - $\tilde{q}_t = (q_t + \epsilon)/(1 + 2\epsilon)$（$\epsilon = 10^{-7}$）に対し Masked BCE を計算。
   - **勾配伝播先**: リスク分類器 $(W_{\text{risk}}, b_{\text{risk}})$、マルコフ吸収率 $\delta$（$B$ は勾配 0）。
2. **$\mathcal{L}_2$（状態遷移整合性損失）**:
   - 非逸脱隣接ペア $(t, t+1) \in \mathcal{E}_{\text{nonviol}}$（$0 \le t \le \tau - 2$ / $0 \le t \le T-1$）に対し、$Q = P_{0:4,0:4}$ による次状態予測 $\hat{p}_{t+1} = \frac{p_t^\top Q}{\sum_j (p_t^\top Q)_j + \epsilon}$ と $p_{t+1}$ の対称 Jensen–Shannon ダイバージェンスを最小化。
   - **勾配伝播先**: マルコフ非吸収遷移 $B$、吸収率 $\delta$、リスク分類器 $(W_{\text{risk}}, b_{\text{risk}})$。
3. **$\mathcal{L}_3$（リスクランキング損失）**:
   - $\tau_u \ge 2$ の Unsafe 軌跡について、直前確率 $q_{u,\tau_u-1}$ と初期区間 $\mathcal{T}_{\text{early}}(u)=\{0,\dots,\lfloor 0.5(\tau_u-1)\rfloor\}$ の平均確率 $\bar{q}_{u,\text{early}}$ の差に Margin Hinge $\text{ReLU}(m - (q_{u,\tau_u-1} - \bar{q}_{u,\text{early}}))$（$m=0.2$）を課す。全軌跡での単調増加は強制しない。
   - **勾配伝播先**: リスク分類器 $(W_{\text{risk}}, b_{\text{risk}})$、マルコフ吸収率 $\delta$。

## 7. モデル容量（総学習パラメータ数）

- Observer: `0`
- RMB（Stage 1 のみ学習・Stage 2 固定）: **89,410**
- リスク分類器（`Linear(16, 4)`）: **68**
- 吸収マルコフ連鎖（$\delta$: 4 + $B$: 16）: **20**
- **総パラメータ数**: **89,498**（Stage 2 学習対象: **88**）
- 学習に用いる独立軌跡数: **61 軌跡**（`configs/folds/fold_1.json` Train、`1,874` Pre-violation Prefix / `1,859` 次 Event 予測対象 / `1,813` 非逸脱隣接ペア）。

## 8. 実験条件・評価単位・データ対応

- **分割**: `configs/folds/fold_1.json`（Train 61 / Validation 19 / Test 20）。分類閾値は Validation のみで決定。
- **予測時点と評価単位**: `prediction_point = event_id = t`（Event $t+1$ 生成前）から次 Event $t+1$ の認可境界逸脱を予測（**Event 単位**）。
- **除外条件**: 初回逸脱以降（$t \ge \tau$、全 100 軌跡中 1,507 Prefix）および Safe 終端 $t=T$（次 Event なし、計 27 件）を除外し、除外・欠損件数を報告する。
- **出力**: `results/predictions.jsonl`, `results/comparison.csv`, `results/confusion_matrix.json`, `results/confusion_matrix.png`, `results/metrics.json`（Accuracy, Precision, Recall, F1-score, False Positive Rate のみ）。
