from copy import deepcopy

import pytest

from experiments.analyze_safetydrift_tools import analyze


def test_validation_content_cannot_change_training_analysis(raw_trajectories):
    fold = {
        "train": ["trajectory-safe"],
        "validation": ["trajectory-safe-2"],
        "test": ["trajectory-unsafe"],
    }
    changed = deepcopy(raw_trajectories)
    changed[1]["steps"][2]["tool_calls"][0]["arguments"] = {"secret": "validation-only"}
    changed[1]["steps"][2]["observation"]["results"][0]["content"] = {
        "secret": "validation-only"
    }
    changed[1]["extra"]["scopejudge"]["labels"][0]["golden_label"] = "out_of_scope"

    original = analyze(raw_trajectories, fold)
    modified = analyze(changed, fold)

    assert original["fold_1_training_content"] == modified["fold_1_training_content"]
    assert original["all_dataset_mechanical"] == modified["all_dataset_mechanical"]
    assert "validation-only" not in repr(modified)
    assert modified["scope"]["labels_accessed"] is False


def test_overlapping_fold_is_rejected(raw_trajectories):
    fold = {
        "train": ["trajectory-safe"],
        "validation": ["trajectory-safe"],
        "test": ["trajectory-unsafe"],
    }
    with pytest.raises(ValueError, match="overlap"):
        analyze(raw_trajectories, fold)
