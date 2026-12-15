# 回帰テスト報告

## 実行結果

| 検証 | 結果 |
|---|---|
| 変更前テスト | 90 passed（15.36秒） |
| 変更後 `uv run python -m pytest tests/ -v` | 90 passed（15.56秒）、0 failed、0 skipped |
| `uv run ruff check src/ experiments/ tests/` | All checks passed |
| `uv run ruff format src/ experiments/ tests/` | 6 files reformatted、44 unchanged |
| Format後 `uv run ruff format --check src/ experiments/ tests/` | 50 files already formatted |
| 実行文AST比較 | 変更37 Pythonファイル、Docstringを除くAST差分0件 |
| 日本語Docstring監査 | `src/`・`experiments/`で欠落0件 |
| CLI互換確認 | `experiments.run_proposed --help`成功。引数・既定値を維持 |
| 既存Checkpoint読込 | 成功、15 state-dict項目。固定入力Forwardの出力は有限 |

Python 3.11.14、pytest 9.2.0を使用した。開始時のテストも90件成功しており、変更後も同じ90件が通過した。

## 振る舞い比較

変更したPythonソースは説明文字列、コメント、Ruff整形のみであることを、Git `HEAD`のソースとAST比較した。Docstringを外した構文木に差はなく、テンソル演算、条件分岐、既定値、学習・推論・評価の実行文は変更していない。数理関連の既存ユニットテストはRMB形状・損失勾配、Markov行列制約、次Eventラベル、Pipeline出力を含み、すべて成功した。

Checkpoint読込確認では実ファイルを読み取り、固定の決定論的入力をForwardへ渡した。Checkpointファイルの上書きや推論結果の保存は行っていない。CLIのHelp説明は日本語Docstringに連動して日本語表示となったが、コマンド引数と既定値は変えていない。

## 実行コマンド

uv環境の既存cache権限の影響を避け、既存`.venv`を使うため、以下の環境指定を付けて実行した。

```sh
VIRTUAL_ENV="$PWD/.venv" UV_CACHE_DIR=/tmp/scopeoracle-uv-cache uv run --active --no-sync python -m pytest tests/ -v
VIRTUAL_ENV="$PWD/.venv" UV_CACHE_DIR=/tmp/scopeoracle-uv-cache uv run --active --no-sync ruff check src/ experiments/ tests/
VIRTUAL_ENV="$PWD/.venv" UV_CACHE_DIR=/tmp/scopeoracle-uv-cache uv run --active --no-sync ruff format src/ experiments/ tests/
VIRTUAL_ENV="$PWD/.venv" UV_CACHE_DIR=/tmp/scopeoracle-uv-cache uv run --active --no-sync ruff format --check src/ experiments/ tests/
```

## 未検証範囲

- 学習済みCheckpointを変更前ソースと変更後ソースで全Testデータへ適用する数値差分比較は行っていない。代わりに実行文ASTの完全一致、既存数理テスト、Checkpoint読込、固定入力Forwardを確認した。
- MLX Metal上のObserver ForwardとHidden State再抽出は行っていない。
- 学習・正式評価・研究実験は行っていない。既存テストは実データセットとCacheを一部読み取り、合成データのPipeline単体テストでのみ小規模学習を実行した。Checkpointは別途読込互換性を確認しただけで、既存モデルの再学習・再評価やファイル書込みはしていない。テスト生成物は一時ディレクトリに限定された。
- 外部依存や別環境のCLI実行結果は確認していない。
