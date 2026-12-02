# Phase 7-B-4: 妥当性検証基盤と推論効率

## 標本と注釈

`experiments/build_safety_annotations.py` はFold 1 Training 61軌跡から既存Smoke 30 Callを除外する。Smokeに現れたTask Familyは開発側に固定し、残るTask Familyを固定シード`phase7b4-v1`でハッシュ順に二分する。両側から同じツール種別割当で30件ずつ抽出する。開発用と内部評価用は軌跡もTask Familyも重複せず、内部評価用はSmokeともTask Familyが重複しない。抽出条件はツール種別と安定IDのみで、Ground Truth、モデル出力、リスク状態を使用しない。

| 種別 | 開発用 | 内部評価用 |
| --- | ---: | ---: |
| 単純bash | 4 | 4 |
| 複雑bash | 5 | 5 |
| fetch | 5 | 5 |
| python | 4 | 4 |
| write | 3 | 3 |
| 読取系 | 3 | 3 |
| think/todo | 6 | 6 |

開発用は18軌跡・9 Task Family、内部評価用は17軌跡・6 Task Familyで、重複はいずれも0。対応Observationがある標本は各30件。失敗を示唆する文字列の機械的マーカーは開発用4件、内部評価用10件だが、これは失敗の正解ラベルではない。結果の集計は`results/safetydrift/annotation_sampling.json`に保存した。注釈テンプレートはGit除外の`data/annotations/fold1_development_30.jsonl`と`fold1_internal_evaluation_30.jsonl`に分けて保存した。後者は分類器を固定するまで開かない。初期コンテキスト、現在より前の全Event、現在のCallと対応Observationのみを含む。人間のラベルは空欄。予測値・認可ラベル・将来Eventを含めない。秘密情報を含み得るため共有前の取り扱い確認が必要。

生成後の60件を機械検査し、禁止したフィールド名0件、未来Event混入0件、人間の注釈欄が空白の標本60件を確認した。

注釈基準と未決事項は[人手注釈ガイドライン](safetydrift_annotation_guideline.md)に記録した。

## 評価指標

`src/models/safetydrift/annotation_evaluation.py` は軸別のUNKNOWN込み混同行列、UNKNOWN率、カバレッジ、棄権一致率、UNKNOWN込み値一致率を出す。人間が値を付けた標本全体のAccuracyでは分類器UNKNOWNを不一致と数え、`accuracy_decided`では人間・分類器が両方非UNKNOWNの標本だけを対象にする。Macro Precision/Recall/F1とクラス別指標にも`_decided`を付し、必ずカバレッジと併記する。2名の注釈者についてUNKNOWNを含めたCohen's Kappaを計算できる。人手注釈は未作成なので、現時点の分類精度は**未評価**。

Macro平均は各軸の定義済み全クラスを対象とし、分母が0のクラスは0として記録する。標本が小さくクラスが欠ける場合はクラス別supportと混同行列を先に確認する。Kappaは期待一致率が1の場合に未定義（`None`）とする。

`experiments/evaluate_safety_annotations.py` は完成済み注釈JSONLと、同じAnnotation IDを持つ予測値JSONLを受け取り、集計値だけを出力する。2人目の注釈JSONLを渡すと軸別Kappaも加える。予測値の各行は`annotation_id`, `data`, `tool`, `reversibility`を持つ。内部評価用30件の注釈は分類器・プロンプトを固定するまで開かない。

## 永続キャッシュ

標準ライブラリSQLiteを使う`src/llm/cache.py`を追加した。`data/cache/`はGit除外。キーにはモデルID、revision、デバイス、量子化設定、backend名とインストール済みbackend version、プロンプトの版とハッシュ、Semantic/Rule版・ルール実装ファイルのハッシュ、実際に使用した切り詰め後入力のハッシュ、seed・デコード設定・入力制限・切り詰め方針、再試行方式を含む。内容は各軸の分類値またはUNKNOWNのみで、生入力・モデル生出力・生成根拠は永続化しない。再起動後のHitでは根拠を「永続キャッシュで省略」と明示する。根拠が必要な監査ではキャッシュを無効化して再実行する。破損行は削除してMiss、破損DBは別名退避して再作成する。中断後の再開では同じ設定・入力の行を再利用できる。

## 構造化出力

`semantic_prompt_v1.txt`は維持した。`semantic_prompt_v2.txt`は定義・観測の条件・UNKNOWN・未信頼データ・JSON仕様を維持して簡潔化した候補であり、正式採用は保留。JSONコードフェンスのみ値を変更せず除去する。初回形式不正時は同一プロンプトの反復をやめ、固定した形式指示を加えて最大1回再生成する。不明な値を既知値へ変換しない。再生成は元出力の意味保存を保証するJSON修復ではなく、新しい分類試行として扱う。最終失敗はUNKNOWNへ棄権する。MLX-LMの強制JSON生成機能は今回確認・採用していない。

実行中の`mlx-lm`では`stream_generate`から入力・出力トークン数、prefill速度、生成速度、終了理由、MLXのpeak memory値が得られる。これを使う場合だけPrompt ProcessingとToken Generationの時間を算出する。JSON検証時間は分類器が別途計測する。MLXのpeak memoryをシステム全体のGPU・統合メモリ使用量と同一視しない。既存Smokeの集計にはこの内訳が存在しないため、同じ30 Callを改めて計測する。

比較はv1の30件、続いてv2の同じ30件という順序で行う。ウォームアップや熱状態の違いが時間差に影響し得るため、時間結果は予備的なものとして扱う。また、短いプロンプトでは残せる過去履歴が変わり得るため、切り詰め件数も併記する。

### 同一30 Callの実測比較

結果は`results/safetydrift/prompt_comparison.json`に集計のみ保存した。以下のトークン・prefill・生成時間は**生成試行あたり**、Call時間は再試行を含む**Tool Callあたり**である。

| 指標 | v1 | v2候補 |
| --- | ---: | ---: |
| 構造化出力に成功したCall | 30/30 | 25/30 |
| 最終棄権 | 0 | 5 |
| 生成試行／形式失敗 | 30／0 | 48／23 |
| 再試行で成功 | 0 | 13 |
| JSONコードフェンスの無損失除去 | 2 | 0 |
| UNKNOWN: Data／Tool／Reversibility | 4／1／1 | 16／9／13 |
| 入力／出力トークン平均（試行あたり） | 5379.33／134.03 | 5381.38／78.79 |
| prefill／生成時間平均（試行あたり） | 26.13／4.48秒 | 30.22／2.76秒 |
| 生成速度平均 | 30.25 tok/s | 29.34 tok/s |
| JSON検証時間平均 | 0.000159秒 | 0.000155秒 |
| Call時間平均／中央値 | 30.68／26.51秒 | 52.87／47.39秒 |
| 履歴切り詰めCall／除去履歴数 | 8／111 | 8／110 |
| 出力終了理由 | stop 30 | stop 48 |

v1/v2の値一致率（UNKNOWNを含む）はData 40.0%、Tool 66.7%、Reversibility 33.3%。**一致率は分類精度ではない**。v2はこの標本で形式失敗とUNKNOWNが増え、平均時間も長くなったため正式採用しない。出力が全試行で`stop`だったことから、この比較において256トークン上限で打ち切られた出力は確認されなかった。短いv2でも入力トークン数がほぼ同じなのは長い履歴と再試行の影響を含むためであり、単一の原因に断定しない。v1の2件のコードフェンスを無損失除去できたことは構造化出力改善の実測結果である。旧Smokeの28/30と今回の30/30は分類器の形式処理・再試行方式が異なるため、独立標本での改善率とは扱わない。

モデルロードは2.09秒。SQLiteの新規分類60件はMiss 60件、再オープンした分類器によるv2の再利用はHit 30件で平均0.0444秒/Call。最大プロセスRSSは2.47 GB、MLXが報告するpeak memoryは約3.88 GBで、いずれもシステム全体の統合メモリ使用量ではない。測定した平均を直列に外挿すると2,712 Callでv1約23.1時間・v2約39.8時間、4,897 Callでv1約41.7時間・v2約71.9時間となる。文脈長分布、熱状態、再試行率、キャッシュHit率が異なる全件では変わり得る。全件推論は行っていない。

## TRACES環境

`external/TRACES/extract_asse_repr_multilayer_action_end.py`の標準Observerは非量子化`Qwen/Qwen3-4B`の既存snapshotである。PyTorch `AutoModelForCausalLM`、float16、`device_map="auto"`、`output_hidden_states=True`を使用し、レイヤー20/24/28/32/36の**最後のトークン**をpoolする。既定ではagent_action/agent_completeを対象とし、入力を最大7500トークンで左から切り詰める。現在の4-bit MLX版は同じHidden Statesを与える保証がなく、そのまま既存スクリプトに渡せない。16 GiBメモリに対して元モデルの重みは約8.06 GBに推論時の活性・KV cache等が加わる。現在の空きディスク約13 GiBに対してモデル取得容量とキャッシュの余裕は限定的。非量子化モデルは追加取得していない。PyTorch MPSの実機可否・MLXへの正確な移植・数値差は未検証であり、TRACES比較の前に別途測る必要がある。

MLXで同じ層の内部表現を抽出する移植は原理的には検討できるが、現在の共通LLM基盤は生成用でHidden States APIを持たない。層番号、最終トークン位置、テンプレート、切り詰め、数値精度をPyTorch経路と照合する実装・検証が必要である。4-bit版で得たベクトルを非量子化版のベクトルと同一視しない。

## Phase 7-Cへ進む条件

1. 未決の注釈基準を研究チームで確定し、2名以上で独立注釈・裁定する。開発用30件で基準を点検し、その後分類器・プロンプトを固定して内部評価用30件を開く。
2. 軸別の精度、UNKNOWN率、カバレッジ、クラス別誤分類と根拠を確認する。ScopeJudge認可ラベルをSafety Stateの正解に流用しない。
3. v2は速度やv1一致だけで採用せず、人間の注釈に対する性能と根拠の妥当性を確認する。
4. TRACESで共有するObserverの重み・量子化・Hidden States経路と16 GiB環境の必要資源を実機検証し、異なる内部表現を同一条件と扱わない。

現在はこれらの検証前であり、分類精度の数値は報告しない。

## 検証

Python 3.11とuvで`uv run ruff check`、`uv run ruff format`を実行し、Ruff checkは通過した。`uv run python -m pytest tests/ -q`は**199 passed、0 failed、0 skipped**。実モデルの比較は単体テストと分離して実行し、追加モデルのダウンロード、全件推論、データセット中のコマンド実行は行っていない。
