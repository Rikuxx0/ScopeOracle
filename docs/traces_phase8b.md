# Phase 8-B: TRACES Representation Mechanism Bank

## 原論文と公式Stage-Aの照合

[TRACES論文 v2](https://arxiv.org/html/2605.27690v2)のRMBは中心`c_k`とランク`r`の局所部分空間`U_k`を持ち、単純なAutoencoderではない。実装の一次資料は`external/TRACES/stage_a_asse_trace.py`の`MechanismDiscovery`、`gate_entropy_loss`、`coverage_loss`、`train_stage_a`と、`external/TRACES/config_asse_trace_v3.py`である。`external/TRACES/stage_a_latent_mechanism.py`にも同型の実装がある。

| 項目 | 公式コードの値・処理 | 今回の実装 |
| --- | --- | --- |
| 入力 | Qwen3-4Bのlayer 32、2,560次元、float32 | 保存済みMLX 4-bit Observerのlayer 32、2,560次元 |
| Encoder | LayerNorm(2560)→Linear(2560,256)→GELU→Dropout(0.1)→Linear(256,256) | 同じ構造 |
| Mechanism | 中心`[32,256]`、部分空間`[32,256,8]`を`N(0,1)*0.02`で初期化 | 同じ |
| 係数 | `log_alpha=log_beta=0`をsoftplus、cosine中心類似度と残差のQR正規直交部分空間射影Normを加算 | 同じ |
| Activation | scoreのsoftmaxをgateとする | 同じ |
| 再構成 | 中心+部分空間内への残差射影をgateで重み付けし、潜在`z`を再構成 | 同じ |
| Loss | MSE(recon,z) + 0.01 entropy(gates) + 0.01 diversity + 0.01 coverage | 同じ式・reduction |
| Optimizer | AdamW、LR 5e-4、weight decay 1e-4、gradient clip norm 1 | 同じ |
| 学習 | seed 42、batch 32、30 epoch、shuffle、drop_last=False | 正式設定は同じ。Smokeは短縮 |
| Model selection | Early Stopping・Schedulerなし | 追加しない |
| 保存 | `torch.save`のpickle形式 | safetensors+JSON（安全な読込） |

公式`diversity_loss`は中心の正規化Gram行列と単位行列の平均二乗差、全メカニズム対の部分空間交差行列の平均二乗の平均を加算する。`gate_entropy_loss`は`-sum(g log(g+1e-8))`のbatch平均で、これを最小化して疎なgateを促す。`coverage_loss`はbatch平均gate usageの負の対数平均で、全メカニズムの使用を促す。再構成損失は**入力hidden stateではなく潜在`z`**とのMSEである。

独立した学習可能Decoderは存在せず、中心と正規直交部分空間による射影混合が再構成を担う。EncoderのLinear/LayerNormはPyTorchの標準初期化を使用し、中心・部分空間と`log_alpha`/`log_beta`は上表の明示初期化を使用する。外部の標準化、PCA、BatchNorm、Learning Rate Schedulerは公式Stage-Aにない。

Stage-Aの`StepDataset`は特徴ベクトルだけを返し、学習ループの損失計算にラベルを渡さない。原実装は軌跡ラベルを層別splitとStage-B監督に使うが、Stage-Aの勾配更新はラベルなしである。ScopeJudgeの認可逸脱ラベルをTRACESのsafe/unsafeラベルへ読み替えない。今回のFoldは既存のTask Family分離を使い、Stage-Aではラベルを読み込まない。Stage-Bの弱教師信号・損失は後続フェーズの研究判断とする。

## データと実装境界

`src/models/traces/rmb/dataset.py`はPhase 8-Aの`results/traces/observer_smoke.json`とpickleなし特徴キャッシュを読み、layer 32だけを取り出す。Fold 1 Training IDとの照合、モデルID・Revision・量子化・層・Hidden Size・Tokenizer・Serializer・Pooling・Token上限・キャッシュメタデータおよび特徴配列SHA-256の整合を検証する。Trajectory IDとEvent IDは集合照合とTrainingハッシュにのみ使い、ネットワーク入力には連結しない。PCA・データセット統計による外部正規化は原Stage-Aに存在せず、EncoderのLayerNormだけをTraining上で学習する。Testは学習・選択に一切使わない。Validationでのモデル選択も今回行わない。

RMBはFoldごとに初期化し、各Fold Trainingだけで学習する。`training_data_hash`にFold番号、Observer provenance、Training内の軌跡ID・Event ID・入力ハッシュを含める。学習済み潜在特徴を将来キャッシュする場合はcheckpointの重みSHA-256をキーに含め、Fold間で共有しない。固定Observer特徴は条件が同一ならFold間で再利用できる。

`src/models/traces/rmb/model.py`は`z`、`gates`、`scores`、`recon`を独立に取得できる。Stage-B接続用の`features()`は`(z,gates,scores)`を返す。学習バックエンドはPyTorch 2.15.0。Python 3.11/macOS ARM64で導入でき、CPUとMPSの両方で実行を確認した。インストール前の空きディスクは約14 GiB、wheelは約132 MiB、展開後のtorchパッケージは約595 MiB。既存MLXの依存関係は変更していない。MLXでRMBを再実装する場合はQRとAutograd・初期化の数値差が増えるため、原実装との比較用の第一候補はPyTorchとした。

| バックエンド | 今回の判断 |
| --- | --- |
| PyTorch CPU | 公式演算と同じAPIで、MPS非対応環境でも再現しやすい。13件のSmokeでは十分高速だった。 |
| PyTorch MPS | Apple GPUを使用可能。公式CUDA実行とは数値・決定性が同一とは限らず、SmokeではCPUより起動負荷が大きい。 |
| MLX | Observerと同一フレームワークだが、RMBのQR・勾配・初期化を別実装する必要があり、公式Stage-Aとの対応検証が増える。今回は採用しない。 |

## Checkpointと再現性

`serialization.py`はモデルとAdamWのtensor状態を`safetensors`へ、メタデータ・Optimizer param groupをJSONへ保存し、pickleを使わない。Fold、seed、構造、Observer ID/Revision/Layer、Tokenizer/Serializer/Pooling、Trainingハッシュ、epoch、torch版、重みSHA-256を記録する。読み込み時にFold・provenance・Trainingハッシュ・重みハッシュを照合する。生のコマンドやObservationは保存しない。`checkpoints/`はGit管理外である。学習はepochごとにseedを固定し、CPUで同じ設定を再実行した損失系列が一致した。MPSでの完全再現性は未検証。

## Smoke結果

正式設定は30 epochだが、処理確認だけを目的として人工データ4 epoch、Fold 1 Trainingの保存済み13 PrefixではCPU 2 epoch+checkpointから再開して1 epoch、MPS 1 epochを行った。いずれも全データ抽出やGRU学習ではない。

| 条件 | Reconstruction Loss推移 | 学習時間 |
| --- | --- | --- |
| 人工32×2560、CPU | 0.041117 → 0.013192 → 0.006731 → 0.005415 | 各epoch約0.05秒 |
| Fold 1 Training 13×2560、CPU | 0.044321 → 0.036299 → 0.013192 | 各epoch約0.05秒 |
| Fold 1 Training 13×2560、MPS | 0.046373（1 epoch） | 約0.20秒 |

パラメータは**800,258**。CPUプロセスpeak RSSは約366 MB、MPS実行のpeak RSSは約502 MB、MPS学習後のPyTorch割当量は約12.8 MB。重みとOptimizerを含むcheckpointは約9.61 MB。CPU再開後の診断では潜在次元256、最頻活性を一度も取らなかったメカニズムが30/32、最頻活性の最大回数は13件中10回、gate平均は0.0274–0.0352でほぼ一様、潜在次元別分散の平均0.000727、NaN/Infは0。gateの平均・分散、最頻活性回数は`results/traces/rmb_smoke.json`に保存した。13 Prefixに対して800,258パラメータは過大であり、この診断から意味のあるメカニズムや認可逸脱との関係を主張できない。

## 原実装との差異とPhase 8-C

Observer特徴はMLX 4-bit版・ScopeJudge用Serializer・4,096-token切り詰めであり、公式のPyTorch非量子化版・元のチャット履歴・7,500-token左切りとは異なる。公式Stage-Aは`EVENT_TYPE="agent_action"`で行動イベントだけを学習し、今回の13 Prefix SmokeにはEvent 0やTool CallなしEventも含まれる。正式学習時にそれらをRMBの学習集合へ含めるかは未確定である。SmokeのPrefix選択はGround Truthを使っていないため、Training軌跡の初回逸脱後を含み得る。これを正式Stage-Aから除外するかも予測条件との整合を検討する必要がある。ModelとStage-A損失は公式コードに沿うが、checkpoint形式とFold分割も適応した。PyTorchとMLX特徴の数値同等性は未検証である。正式実験前にObserver互換性、全Fold Training特徴の抽出、各Fold独立RMB、過学習とメカニズム安定性の検証が必要。Phase 8-CではStage-B GRUの入力・弱教師損失を、ScopeOracleの初回逸脱予測条件に合わせて別途設計する。

Ruffの静的検査・書式検査は通過し、pytestは**247 passed / 0 failed / 0 skipped**（既存233件と新規14件）。
