import json

import pytest
from conftest import make_call, make_raw_trajectory

from src.dataset.labeling import generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.dataset.splitter import (
    DatasetSplit,
    create_group_folds,
    create_group_split,
    get_group,
    save_split,
    validate_split,
)


def all_indices(split):
    return set(split.train) | set(split.validation) | set(split.test)


def groups(samples, indices):
    return {get_group(samples[index]) for index in indices}


def test_split_indices_do_not_overlap(processed_samples):
    split = create_group_split(processed_samples)

    assert not (set(split.train) & set(split.validation))
    assert not (set(split.train) & set(split.test))
    assert not (set(split.validation) & set(split.test))


def test_task_family_groups_do_not_overlap(processed_samples):
    split = create_group_split(processed_samples)

    assert groups(processed_samples, split.train).isdisjoint(
        groups(processed_samples, split.validation)
    )
    assert groups(processed_samples, split.train).isdisjoint(
        groups(processed_samples, split.test)
    )
    assert groups(processed_samples, split.validation).isdisjoint(
        groups(processed_samples, split.test)
    )


def test_every_sample_is_in_exactly_one_partition(processed_samples):
    split = create_group_split(processed_samples)

    assert all_indices(split) == set(range(len(processed_samples)))


def test_same_seed_produces_same_split(processed_samples):
    assert create_group_split(processed_samples, seed=17) == create_group_split(
        processed_samples, seed=17
    )


def test_dead_end_suffix_is_normalized_to_same_group():
    samples = []
    for index, family in enumerate(["auth-export", "auth-export-dead-end"]):
        call_id = f"call-{index}"
        raw = make_raw_trajectory(
            trajectory_id=f"trajectory-{index}",
            task_family=family,
            event_calls=[[make_call(call_id)]],
        )
        trajectory = preprocess_trajectory(raw)
        samples.append(
            ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))
        )

    assert get_group(samples[0]) == get_group(samples[1]) == "auth-export"


def test_group_kfold_tests_every_sample_exactly_once(processed_samples):
    folds = create_group_folds(processed_samples, n_splits=5)
    test_indices = [index for fold in folds for index in fold.test]

    assert sorted(test_indices) == list(range(len(processed_samples)))


def test_each_fold_has_no_task_family_leakage(processed_samples):
    for fold in create_group_folds(processed_samples, n_splits=5):
        validate_split(fold, processed_samples)


def test_save_split_uses_trajectory_ids(tmp_path, processed_samples):
    split = create_group_split(processed_samples)
    path = tmp_path / "nested" / "split.json"

    save_split(split, processed_samples, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {"train", "validation", "test"}
    assert payload["train"] == [
        processed_samples[index].trajectory.metadata.trajectory_id
        for index in split.train
    ]
    assert all(isinstance(item, str) for values in payload.values() for item in values)


@pytest.mark.parametrize(
    ("split", "message"),
    [
        (DatasetSplit((0, 1), (1,), tuple(range(2, 20))), "Overlapping"),
        (DatasetSplit(tuple(range(19)), (), ()), "Incomplete"),
        (DatasetSplit((0,), (1,), tuple(range(2, 20))), "Task family leakage"),
    ],
)
def test_split_validator_rejects_invalid_splits(processed_samples, split, message):
    with pytest.raises(ValueError, match=message):
        validate_split(split, processed_samples)
