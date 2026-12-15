# 研究データ完全性報告

## 検証方法

作業前に、Git追跡外を含む保護対象ディレクトリの全通常ファイルについて相対パス、byte数、SHA-256を`data-integrity-before.json`へ記録した。作業後、Manifestに記録された各ファイルの存在・サイズ・SHA-256を再検証し、同一の範囲でファイル追加・削除も確認した。

対象は`data/`、`checkpoints/`、`results/`、`external/`、`configs/folds/`、`configs/traces/`、作業前から存在した`docs/`ファイルである。今回新規作成した`docs/refactoring/`配下の報告物は研究成果物ではなく検証結果のため、既存研究文書の前後比較対象から除外した。`docs/refactoring/data-integrity-before.json`には作業前の全Manifestを保存している。

## 結果

| 項目 | 作業前 | 作業後 | 差分 |
|---|---:|---:|---:|
| 保護対象ファイル数 | 31,286 | 31,286 | 0 |
| 合計サイズ | 3,040,669,528 bytes | 3,040,669,528 bytes | 0 |
| 欠落ファイル | — | 0 | — |
| サイズまたはSHA-256不一致 | — | 0 | — |
| 追加ファイル | — | 0 | — |
| 削除ファイル | — | 0 | — |

ファイルパス、サイズ、SHA-256は全件一致した。元データセット、3,049件を含むObserver Cache、Manifest、分割、Checkpoint、既存結果、アーカイブ、`external/`に不一致はない。

作業開始時のGit状態は`## main...origin/main`（clean）で、`git-status-before.txt`に記録した。現在の変更は今回のREADME、Docstring/コメント、整形、および`docs/refactoring/`成果物である。
