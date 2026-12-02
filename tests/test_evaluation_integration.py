from pathlib import Path

import pytest

from experiments.run_dummy import load_samples
from src.evaluation.cross_validation import load_fold, run_cross_validation
from src.evaluation.evaluator import build_forecast_samples
from src.models.dummy import AlwaysNegativePredictor

ROOT = Path(__file__).parents[1]
DATASET = ROOT / "data/raw/scopejudge.jsonl"
FOLDS = ROOT / "configs/folds"
pytestmark = pytest.mark.skipif(
    not DATASET.is_file(), reason="ScopeJudge dataset is not available"
)


def test_real_scopejudge_five_fold_dummy_evaluation(tmp_path):
    samples = load_samples(DATASET)
    results = run_cross_validation(
        samples,
        folds_dir=FOLDS,
        predictor_factory=AlwaysNegativePredictor,
        output_dir=tmp_path / "evaluation",
        experiment_name="integration-always-negative",
        horizons=(1, 3, 5),
    )

    assert set(results) == {1, 3, 5}
    assert all(len(fold_results) == 5 for fold_results in results.values())
    outer_test_ids = [
        trajectory_id
        for path in sorted(FOLDS.glob("fold_*.json"))
        for trajectory_id in load_fold(path).test
    ]
    assert len(outer_test_ids) == len(set(outer_test_ids)) == 100

    for horizon, fold_results in results.items():
        trajectory_ids = {
            prediction.trajectory_id
            for result in fold_results
            for prediction in result.predictions
        }
        eligible_ids = {
            sample.trajectory_id
            for sample in build_forecast_samples(samples, horizon)
            if sample.label is not None
        }
        assert trajectory_ids == eligible_ids
        assert all(result.horizon == horizon for result in fold_results)
        assert (tmp_path / f"evaluation/aggregate_horizon_{horizon}.json").is_file()
