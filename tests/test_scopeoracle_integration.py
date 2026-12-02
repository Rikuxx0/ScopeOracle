"""Artificial end-to-end CV uses the shared evaluator without real held-out data."""

import json
import sys

import pytest
from traces_helpers import DATASET_HASH, mock_provider, small_configs

from experiments.run_scopeoracle import main
from src.evaluation.cross_validation import run_cross_validation
from src.models.proposed.pipeline import make_fold_predictor_factory
from src.models.proposed.schema import ScopeOracleConfig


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
def test_common_cv_and_oof_on_artificial_trajectories(
    tmp_path, processed_samples, criterion
):
    folds = tmp_path / "folds"
    folds.mkdir()
    _write_fold(folds / "fold_1.json", range(7, 10), range(5, 7), range(5))
    _write_fold(folds / "fold_2.json", range(2, 5), range(2), range(5, 10))
    factory = make_fold_predictor_factory(
        folds_dir=folds,
        provider_factory=lambda _: mock_provider(tmp_path),
        dataset_hash=DATASET_HASH,
        checkpoint_root=tmp_path / "checkpoints",
        proposed_config=ScopeOracleConfig(
            hidden_dim=6, initialization="asymmetric_self_loop"
        ),
        **small_configs(),
    )
    instances = []

    def capture():
        predictor = factory()
        instances.append(predictor)
        return predictor

    output = tmp_path / "evaluation"
    result = run_cross_validation(
        processed_samples,
        folds_dir=folds,
        predictor_factory=capture,
        output_dir=output,
        experiment_name="scopeoracle-artificial",
        horizons=(1,),
        random_seed=7,
        threshold_criterion=criterion,
    )
    assert len(result[1]) == 2
    assert len(instances) == 2
    assert instances[0].model is not instances[1].model
    assert instances[0].model.rmb is not instances[1].model.rmb
    assert all(item.metrics.confusion_matrix for item in result[1])
    assert all(item.lead_time.violating_trajectories >= 0 for item in result[1])
    aggregate = json.loads((output / "aggregate_horizon_1.json").read_text())
    assert aggregate["fold_count"] == 2
    assert "out_of_fold_metrics" in aggregate
    assert "out_of_fold_lead_time" in aggregate
    assert "fold_metric_summary" in aggregate
    assert (
        json.loads((output / "fold_1/horizon_1.json").read_text())[
            "threshold_selection"
        ]["criterion"]
        == criterion
    )
    assert (tmp_path / "checkpoints/fold_1/diagnostics.json").exists()
    assert (tmp_path / "checkpoints/fold_2/predictor.json").exists()


def test_factory_selects_fold_specific_shared_rmb(tmp_path):
    folds = tmp_path / "folds"
    folds.mkdir()
    _write_fold(folds / "fold_1.json", range(7, 10), range(5, 7), range(5))
    _write_fold(folds / "fold_2.json", range(2, 5), range(2), range(5, 10))
    factory = make_fold_predictor_factory(
        folds_dir=folds,
        provider_factory=lambda _: mock_provider(tmp_path),
        dataset_hash=DATASET_HASH,
        checkpoint_root=tmp_path / "checkpoints",
        shared_rmb_root=tmp_path / "shared_traces",
        proposed_config=ScopeOracleConfig(hidden_dim=6),
        **small_configs(),
    )
    assert factory().shared_rmb_checkpoint == tmp_path / "shared_traces/fold_1/rmb"
    assert factory().shared_rmb_checkpoint == tmp_path / "shared_traces/fold_2/rmb"


@pytest.mark.parametrize(
    "arguments",
    [
        ["--train-only"],
        ["--evaluate-loaded"],
        ["--cross-validation"],
        ["--train-only", "--feature-mode", "extract-on-miss"],
    ],
)
def test_cli_requires_explicit_expensive_or_heldout_authorization(
    monkeypatch, arguments
):
    monkeypatch.setattr(sys, "argv", ["run_scopeoracle.py", *arguments])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
