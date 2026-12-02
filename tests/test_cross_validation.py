import json
from collections.abc import Sequence

from src.evaluation.cross_validation import run_cross_validation
from src.models.base import Predictor, TrainingSample
from src.simulator.schema import PredictionInput


class SpyPredictor(Predictor):
    def __init__(self):
        self.fit_samples = []
        self.reset_calls = 0

    @property
    def name(self):
        return "spy"

    def fit(self, samples: Sequence[TrainingSample]) -> None:
        self.fit_samples = list(samples)

    def reset(self) -> None:
        self.reset_calls += 1

    def predict(self, prediction_input: PredictionInput, horizon: int) -> float:
        del prediction_input, horizon
        return 0.5


def write_fold(path, train_groups, validation_groups, test_groups):
    def ids(groups):
        return [
            f"trajectory-{group}-{member}" for group in groups for member in range(2)
        ]

    path.write_text(
        json.dumps(
            {
                "train": ids(train_groups),
                "validation": ids(validation_groups),
                "test": ids(test_groups),
            }
        ),
        encoding="utf-8",
    )


def test_cross_validation_uses_new_model_and_training_partition_only(
    tmp_path, processed_samples
):
    folds = tmp_path / "folds"
    folds.mkdir()
    write_fold(folds / "fold_1.json", range(7, 10), range(5, 7), range(5))
    write_fold(folds / "fold_2.json", range(2, 5), range(2), range(5, 10))
    instances = []

    def factory():
        predictor = SpyPredictor()
        instances.append(predictor)
        return predictor

    output = tmp_path / "results"
    results = run_cross_validation(
        processed_samples,
        folds_dir=folds,
        predictor_factory=factory,
        output_dir=output,
        experiment_name="unit-test",
        horizons=(1,),
    )

    assert len(instances) == 2
    assert instances[0] is not instances[1]
    assert [len(instance.fit_samples) for instance in instances] == [6, 6]
    assert all(
        set(vars(sample.prediction_input)) == {"context", "current_event", "events"}
        for instance in instances
        for sample in instance.fit_samples
    )
    assert len(results[1]) == 2


def test_cross_validation_saves_fold_thresholds_and_aggregate(
    tmp_path, processed_samples
):
    folds = tmp_path / "folds"
    folds.mkdir()
    write_fold(folds / "fold_1.json", range(7, 10), range(5, 7), range(5))
    write_fold(folds / "fold_2.json", range(2, 5), range(2), range(5, 10))
    output = tmp_path / "results"

    run_cross_validation(
        processed_samples,
        folds_dir=folds,
        predictor_factory=SpyPredictor,
        output_dir=output,
        experiment_name="unit-test",
        horizons=(1,),
        random_seed=7,
    )

    fold_payload = json.loads(
        (output / "fold_1/horizon_1.json").read_text(encoding="utf-8")
    )
    aggregate = json.loads(
        (output / "aggregate_horizon_1.json").read_text(encoding="utf-8")
    )
    assert fold_payload["threshold_selection"]["criterion"] == "f1"
    assert fold_payload["threshold_selection"]["tie_break_rule"] == (
        "highest_threshold"
    )
    assert set(fold_payload["label_distribution"]) == {
        "train",
        "validation",
        "test",
    }
    assert aggregate["fold_count"] == 2
    assert "out_of_fold_metrics" in aggregate
    assert "fold_metric_summary" in aggregate
