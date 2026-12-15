"""JSONL形式のScopeJudge軌跡を読み込む。

空行を無視し、JSON構文、各レコードの辞書型、空データセットを検査して、
未正規化の辞書列をValidatorやPreprocessorへ渡す。
"""

import json
from pathlib import Path
from typing import Any


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """JSONLファイルを読み、軌跡辞書のリストを返す。

    Args:
        path: UTF-8で符号化されたJSONLファイル。

    Returns:
        空行を除いたJSONオブジェクトのリスト。

    Raises:
        FileNotFoundError: 指定パスが通常ファイルでない場合。
        ValueError: JSON不正または有効なレコードがない場合。
        TypeError: JSON値が辞書でない場合。
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    trajectories = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                trajectory = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number}") from exc

            if not isinstance(trajectory, dict):
                raise TypeError(f"Invalid trajectory type at line {line_number}")

            trajectories.append(trajectory)

    if not trajectories:
        raise ValueError("Dataset is empty")

    return trajectories
