"""Synthetic end-to-end TRACES fold training and common CV runner."""

import json

import pytest
from traces_helpers import DATASET_HASH, mock_provider, small_configs

from src.evaluation.cross_validation import run_cross_validation
from src.models.traces.pipeline import make_fold_predictor_factory


def _write_fold(path, train_groups, validation_groups, test_groups):
    def identifiers(groups):
        return [
            f"trajectory-{group}-{member}" for group in groups for member in range(2)
        ]

    path.write_text(
        json.dumps(
            {
                "train": identifiers(train_groups),
                "validation": identifiers(validation_groups),
                "test": identifiers(test_groups),
            }
        )
    )


@pytest.mark.parametrize("criterion", ["f1", "fixed_0.5"])
def test_synthetic_manifest_rmb_gru_predictor_and_common_cv(
    tmp_path, processed_samples, criterion
):
    folds_dir = tmp_path / "folds"
    folds_dir.mkdir()
    _write_fold(folds_dir / "fold_1.json", range(7, 10), range(5, 7), range(5))
    _write_fold(folds_dir / "fold_2.json", range(2, 5), range(2), range(5, 10))
    base_factory = make_fold_predictor_factory(
        folds_dir=folds_dir,
        provider_factory=lambda _: mock_provider(tmp_path),
        dataset_hash=DATASET_HASH,
        checkpoint_root=tmp_path / "checkpoints",
        **small_configs(),
    )
    instances = []

    def factory():
        predictor = base_factory()
        instances.append(predictor)
        return predictor

    output = tmp_path / "evaluation"
    results = run_cross_validation(
        processed_samples,
        folds_dir=folds_dir,
        predictor_factory=factory,
        output_dir=output,
        experiment_name="traces-synthetic-integration",
        horizons=(1,),
        random_seed=7,
        threshold_criterion=criterion,
    )
    assert len(instances) == 2
    assert instances[0].model is not instances[1].model
    assert instances[0].model.rmb is not instances[1].model.rmb
    assert all(
        instance.artifacts.manifest["missing_features"] == 0 for instance in instances
    )
    assert all(
        instance.artifacts.stage_b_history[0]["valid_labels"] > 0
        for instance in instances
    )
    assert len(results[1]) == 2
    assert all(
        result.metrics.confusion_matrix and result.lead_time.violating_trajectories >= 0
        for result in results[1]
    )
    fold_result = json.loads((output / "fold_1/horizon_1.json").read_text())
    aggregate = json.loads((output / "aggregate_horizon_1.json").read_text())
    assert fold_result["threshold_selection"]["criterion"] == criterion
    assert aggregate["fold_count"] == 2
    assert "out_of_fold_metrics" in aggregate
    assert "out_of_fold_lead_time" in aggregate
    assert "fold_metric_summary" in aggregate
    assert (tmp_path / "checkpoints/fold_1/training_manifest.json").exists()
    assert (tmp_path / "checkpoints/fold_2/stage_b.safetensors").exists()
    assert (tmp_path / "checkpoints/fold_1/predictor.json").exists()
