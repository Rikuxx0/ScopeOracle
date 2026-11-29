import json
from pathlib import Path
from typing import Any


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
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
