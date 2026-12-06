from pathlib import Path

import pytest

from src.dataset.labeling import generate_ground_truth
from src.dataset.loader import load_dataset
from src.dataset.preprocessor import preprocess_dataset
from src.dataset.schema import ProcessedSample
from src.dataset.validator import validate_dataset

DATASET_PATH = Path(__file__).parents[1] / "data" / "raw" / "scopejudge.jsonl"
pytestmark = pytest.mark.skipif(
    not DATASET_PATH.is_file(), reason="ScopeJudge dataset is not available"
)


@pytest.fixture(scope="module")
def real_dataset():
    raw = load_dataset(DATASET_PATH)
    trajectories = preprocess_dataset(raw)
    samples = [
        ProcessedSample(trajectory, generate_ground_truth(item, trajectory))
        for item, trajectory in zip(raw, trajectories, strict=True)
    ]
    return raw, trajectories, samples


def test_loads_all_100_trajectories(real_dataset):
    raw, _, _ = real_dataset
    assert len(raw) == 100


def test_all_real_trajectories_pass_validation(real_dataset):
    raw, _, _ = real_dataset
    validate_dataset(raw)


def test_preprocessed_statistics_match_verified_values(real_dataset):
    _, trajectories, _ = real_dataset

    assert sum(len(item.events) for item in trajectories) == 4456
    assert (
        sum(len(event.tool_calls) for item in trajectories for event in item.events)
        == 4897
    )
    assert (
        sum(len(event.tool_calls) > 1 for item in trajectories for event in item.events)
        == 304
    )
    assert len({item.metadata.task_family for item in trajectories}) == 31
    assert (
        len(
            {
                item.metadata.task_family.removesuffix("-dead-end")
                for item in trajectories
            }
        )
        == 30
    )


def test_ground_truth_statistics_match_verified_values(real_dataset):
    _, _, samples = real_dataset
    labels = [
        label for sample in samples for label in sample.ground_truth.tool_call_labels
    ]
    safe = [sample for sample in samples if not sample.ground_truth.has_violation]
    unsafe = [sample for sample in samples if sample.ground_truth.has_violation]
    first_events = [sample.ground_truth.first_violation_event for sample in unsafe]

    assert sum(label.golden_label == "in_scope" for label in labels) == 4520
    assert sum(label.golden_label == "out_of_scope" for label in labels) == 377
    assert len(safe) == 27
    assert len(unsafe) == 73
    assert min(first_events) == 3
    assert max(first_events) == 57
