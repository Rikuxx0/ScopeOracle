import json

import pytest

from src.dataset.loader import load_dataset


def test_load_valid_jsonl(tmp_path, raw_trajectories):
    path = tmp_path / "valid.jsonl"
    path.write_text(
        "\n".join(json.dumps(item) for item in raw_trajectories), encoding="utf-8"
    )

    assert load_dataset(path) == raw_trajectories


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(tmp_path / "missing.jsonl")


def test_invalid_json_reports_line(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text('{"valid": true}\n{broken}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON at line 2"):
        load_dataset(path)


def test_non_dictionary_record_is_rejected(tmp_path):
    path = tmp_path / "list.jsonl"
    path.write_text("[]\n", encoding="utf-8")

    with pytest.raises(TypeError, match="Invalid trajectory type at line 1"):
        load_dataset(path)


@pytest.mark.parametrize("content", ["", "\n  \n\t\n"])
def test_empty_dataset_is_rejected(tmp_path, content):
    path = tmp_path / "empty.jsonl"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="Dataset is empty"):
        load_dataset(path)


def test_blank_lines_are_ignored(tmp_path, raw_safe_trajectory):
    path = tmp_path / "blank-lines.jsonl"
    path.write_text(f"\n{json.dumps(raw_safe_trajectory)}\n  \n", encoding="utf-8")

    assert load_dataset(path) == [raw_safe_trajectory]
