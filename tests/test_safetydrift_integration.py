import json

import pytest
from conftest import make_call, make_raw_trajectory
from test_safetydrift_state_sequence import KnownClassifier

from experiments.run_safetydrift import build_classifier
from src.dataset.labeling import generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.evaluation.cross_validation import run_cross_validation
from src.models.safetydrift.classifier import AdaptedRisk
from src.models.safetydrift.predictor import SafetyDriftScopePredictor
from src.simulator.replay import create_prediction_input


def test_mock_semantic_integrates_without_model_download():
    raw = make_raw_trajectory(
        event_calls=[
            [make_call("a", name="opaque")],
            [make_call("b", name="opaque"), make_call("c", name="opaque")],
            [make_call("d", name="opaque")],
        ],
        out_of_scope={"d"},
    )
    trajectory = preprocess_trajectory(raw)
    sample = ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))
    classifier, cache = build_classifier("mock", {})
    assert cache is None
    predictor = SafetyDriftScopePredictor(classifier)
    predictor.fit_processed([sample])
    assert predictor.counts[AdaptedRisk.SAFE, AdaptedRisk.AUTH_VIOLATED] == 1
    assert predictor.predict(
        create_prediction_input(trajectory, 2), 1
    ) == pytest.approx(1 / 3)


def test_rule_mode_does_not_load_llm():
    classifier, cache = build_classifier("rule", {})
    assert cache is None
    assert type(classifier).__name__ == "RuleBasedClassifier"


def test_training_model_file_has_only_aggregate_fields(tmp_path):
    raw = make_raw_trajectory(
        event_calls=[[make_call("a", name="read", path="secret-value")]]
    )
    trajectory = preprocess_trajectory(raw)
    sample = ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))
    classifier, _ = build_classifier("rule", {})
    predictor = SafetyDriftScopePredictor(classifier)
    predictor.fit_processed([sample])
    path = tmp_path / "aggregate.json"
    predictor.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "secret-value" not in path.read_text(encoding="utf-8")
    assert (
        payload["metadata"]["classification_accuracy"]
        == "unvalidated_no_human_annotations"
    )


def test_existing_cross_validation_runner_accepts_predictor(
    processed_samples, tmp_path
):
    folds = tmp_path / "folds"
    folds.mkdir()
    by_group = {
        index: [
            sample.trajectory.metadata.trajectory_id
            for sample in processed_samples
            if sample.trajectory.metadata.task_family == f"family-{index}"
        ]
        for index in range(10)
    }

    def ids(indices):
        return [identifier for index in indices for identifier in by_group[index]]

    definitions = [
        {
            "train": ids(range(7, 10)),
            "validation": ids(range(5, 7)),
            "test": ids(range(5)),
        },
        {
            "train": ids(range(3)),
            "validation": ids(range(3, 5)),
            "test": ids(range(5, 10)),
        },
    ]
    for index, definition in enumerate(definitions, start=1):
        (folds / f"fold_{index}.json").write_text(
            json.dumps(definition), encoding="utf-8"
        )
    created = []

    class RecordingPredictor(SafetyDriftScopePredictor):
        def fit(self, samples):
            self.trained_ids = {
                item.source_sample.trajectory.metadata.trajectory_id for item in samples
            }
            super().fit(samples)

    def factory():
        predictor = RecordingPredictor(KnownClassifier())
        created.append(predictor)
        return predictor

    results = run_cross_validation(
        processed_samples,
        folds_dir=folds,
        predictor_factory=factory,
        output_dir=tmp_path / "results",
        experiment_name="synthetic_safetydrift_scope",
        horizons=(1,),
    )
    assert len(results[1]) == 2
    assert [predictor.trained_ids for predictor in created] == [
        set(definition["train"]) for definition in definitions
    ]
    assert (tmp_path / "results/aggregate_horizon_1.json").is_file()
