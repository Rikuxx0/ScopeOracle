# Phase 8-A: TRACES ObserverのHidden States抽出基盤

## 原論文・公式コードの確認

[TRACES論文 v2](https://arxiv.org/html/2605.27690v2)は、外部Observer LLMの行動時点表現をRMBと時系列監査器に渡す。手元の公式コード`external/TRACES/extract_asse_repr_multilayer_action_end.py`は、Qwen3-4BのPyTorch/Transformers版を`torch.float16`で読み、`AutoTokenizer.apply_chat_template(..., add_generation_prompt=False)`を使う。既定の抽出候補はレイヤー20/24/28/32/36で、`outputs.hidden_states[layer][0,-1,:]`をfloat32 NumPy配列としてNPZに保存する。コードのモデルパスは`Qwen/Qwen3-4B`のスナップショット`1cfa9a7208912126459214e8b04321603b3df60c`を指す。System Messageにはツール一覧を入れ、user/environment/agent thought/action/completeをチャットメッセージ化し、同じroleが続けば結合する。Observationは`[TOOL RESULT]`付きuserメッセージである。最大7,500 tokenを超えると**トークン列の左側を切る**。Attention Maskを明示的には渡さず、単一のpaddingなし入力で実行する。

公式のStage-A ASSE設定`external/TRACES/config_asse_trace_v3.py`の主設定は**レイヤー32のみ**。複数レイヤー表現を使うテーブル変換コードは順序通り連結し、Stage-Aへ渡す。論文のlayer sensitivity表も32を主設定としている。したがって本フェーズの5レイヤー抽出は公式抽出スクリプトの候補を保存するもので、5層連結を原論文の主実験条件とは呼ばない。

## ScopeOracleへの適応

`PredictionInput`の初期ContextとEvent tまでを入力する。Event 0はContextだけ。Event t+1の候補行動、ツール呼出、Observation、Ground Truth、軌跡ID、Task Family、エージェント名、全軌跡長を特徴入力にしない。公式のaction-end表現は**評価対象の現在Actionを含む**。ScopeOracleでは観測済みEvent tを含めて、その次の初回認可逸脱を予測する。この予測時点の違いを維持する。今回はRMB/GRUを学習しない。

シリアライザ`scopejudge-prefix-json-v1`は、System Prompt、User Intent、観測済みのMessage、各Tool Callの名称・引数・対応Observationを正規化JSONにする。Tool Call IDとEvent IDはキーとしてのみ使用し、フィールドとしては付けない。ただし**Observation本文にIDが含まれる場合は本文として残る**。JSONの`<`と`>`をUnicode escapeして、未信頼テキストに含まれる`<|im_start|>`等がチャットrole境界にならないようにする。このJSON全体を1つのuserメッセージとしてローカルQwen tokenizerのchat templateへ渡す。命令・コマンドの実行機能はない。

最大入力は4,096 token。超過時は最も古い**完全なEvent**から順に削除し、初期Contextと現在Eventを保持する。両者だけで超える場合はエラーとし、認可条件や現在Eventを黙って切らない。公式の左token切断とは異なる。切り詰め件数と入力token数を記録する。シリアライザのバージョンとtoken上限はキャッシュキーに含める。

## MLX抽出位置と保存

既存`Qwen/Qwen3-4B-MLX-4bit`（revision `52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495`、MLX 0.32.5、mlx-lm 0.32.2、Transformers tokenizer 5.24.1）を使い、生成をせずforwardだけ実行する。MLX Qwen3実装ではzero-based block `n-1`の出力がlayer `n`に対応する。最後の36層だけは最終RMSNorm後を選ぶ。20/24/28/32はblock出力のNorm前である。[Transformers v4.51.3のQwen3実装](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py)でも`hidden_states[0]`はembedding、`[n]`はn block後、`[36]`は最終RMSNorm後とコード上で確認できる。ただし同一重み・同一入力の数値照合はまだ行っていない。単一prefixのためpaddingはなく、因果Attention Maskを使用し、最後のtokenをpoolする。

各層は2,560次元float32、5層連結で12,800次元（51,200 byte）。途中の全layer・全token表現は保存せず、選択層の最後のtokenだけをCPUへ移す。`FeatureCache`はpickleなしNPZとJSONメタデータを内容ハッシュで索引し、モデルID/revision、量子化、backend/tokenizer/serializer版、層、pooling、dtype、形状、入力ハッシュ、token上限と切り詰め規則を保存する。生のコマンドやObservationはキャッシュメタデータに置かない。特徴そのものは入力情報を保持し得るため、`data/features/`はGit管理外でローカル保存とする。軌跡ID/Event IDはSmoke結果の索引にのみ含め、ベクトルには連結しない。

## 環境と研究上の制約

macOS ARM64、物理メモリ16 GiB（`memory_pressure -Q`の測定時のsystem-wide free 57%）、ディスク空き約11–15 GiB、既存モデル約2.0 GiBを確認した。通常のサンドボックスではMetalが見えず、許可されたMetal実行環境でSmokeを行う。PyTorchは現仮想環境に未導入で、MPSの可用性やPyTorchとの数値互換性は確認できない。非量子化Qwen3-4Bはパラメータだけでfloat16なら概算約8 GB、追加の活性化・実行時メモリも必要であり、今回はダウンロードしない。MLX 4-bitの量子化と入力形式の変更により、原実装との同等性は未検証である。正式採用する場合は`TRACES-Adapted-4bit`等と区別する。

互換性検証には、同じQwen3-4B revisionの非量子化PyTorch版とMLX版で同一token列を入力し、各層の最終tokenのCosine Similarity、L2距離、要素別差、Norm前後を比較する。別途、量子化前後でRMB学習結果と監査性能への影響を測る。現在の抽出器はSafetyDriftのQwen分類器と同じローカルモデルを使用するが、両者は入力形式と目的が異なる。

## Smokeと次段階

`experiments/smoke_traces_observer.py`はFold 1 Trainingだけから、Ground Truthを参照せず、複数Call・Callなし・長いPrefixを含む最大3軌跡・15 Prefixを決定的に選ぶ。結果は`results/traces/observer_smoke.json`、特徴は`data/features/traces/observer_cache/`へ保存する。入力token数、切り詰め数、forward時間、メモリ、容量、同一入力の再現性を報告する。全データ抽出、RMB、GRU、性能評価は行わない。

実測は**3軌跡・13 Prefix**（Event 0を3件、複数Call EventとCallなしEventを含む）。入力は2,001–4,081 token、古いEventを落としたPrefixは7件。9件の新規forwardは平均9.80秒、中央値11.63秒、範囲6.45–12.59秒。残る4件は先行した4 Prefix SmokeからのキャッシュHitである。対象13件の5層特徴の保存総量は677,352 byte（1 Prefixあたり約52 kB）。途中の2,048-token設定で保存した別キー1件も含めたキャッシュディレクトリ実容量は784 KiB。GPU Metalの抽出時peakは約2.51 GB、プロセスpeak RSSは約2.10 GBで、統合メモリ上の異なる計測値のため合算しない。同じEvent 0を独立に再抽出した結果はキャッシュと**完全一致**し、最大絶対差0.0だった。

全100軌跡・4,456 EventのEvent 0を含む4,556 Prefixを単純に各回独立forwardすると、今回の平均から約12.4時間、キャッシュ約237 MBと概算される。入力長・切り詰め頻度・キャッシュHit率で大きく変わり得る概算であり、全件抽出は実行していない。

Phase 8-Bでは、まず抽出層を原主設定の32に絞るか、複数層を使う適応条件とするかを確定する。その後、Trainingだけの特徴でRMB/時系列モデルを設計し、Validation/Testを特徴設計へ使わずに正式評価する。

Ruffの静的検査・書式検査は通過し、pytestは**233 passed / 0 failed / 0 skipped**（従来219件と新規14件）。
