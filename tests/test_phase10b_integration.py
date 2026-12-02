"""Two-fold artificial comparison through the unchanged Forecast Label path."""

import json

from traces_helpers import DATASET_HASH, mock_provider, small_configs

from src.evaluation import cross_validation as cv
from src.evaluation.bootstrap import cluster_bootstrap
from src.evaluation.cross_validation import run_cross_validation
from src.models.ablations.predictor import make_fold_predictor_factory
from src.models.event_count import EventCountPredictor
from src.models.proposed.schema import ScopeOracleConfig
from src.models.traces.rmb.model import MechanismDiscovery


def _folds(directory):
    directory.mkdir()

    def ids(groups):
        return [
            f"trajectory-{group}-{member}" for group in groups for member in range(2)
        ]

    for number, (train, validation, test) in enumerate(
        ((range(7, 10), range(5, 7), range(5)), (range(2, 5), range(2), range(5, 10))),
        1,
    ):
        (directory / f"fold_{number}.json").write_text(
            json.dumps(
                {"train": ids(train), "validation": ids(validation), "test": ids(test)}
            ),
            encoding="utf-8",
        )


def test_all_extra_models_share_artificial_cv_and_paired_bootstrap(
    tmp_path, processed_samples, monkeypatch
):
    folds = tmp_path / "folds"
    _folds(folds)
    threshold_inputs = []
    original_select = cv.select_threshold

    def select_validation_only(predictions, criterion, *, alpha=None):
        threshold_inputs.append({item.trajectory_id for item in predictions})
        return original_select(predictions, criterion, alpha=alpha)

    monkeypatch.setattr(cv, "select_threshold", select_validation_only)
    config = small_configs()
    stage = config["stage_b_config"]
    proposed = ScopeOracleConfig(hidden_dim=stage.hidden_size, horizons=stage.horizons)
    factories = {
        "event_count": lambda: EventCountPredictor((1,)),
        **{
            kind: make_fold_predictor_factory(
                kind=kind,
                folds_dir=folds,
                provider_factory=lambda number: mock_provider(
                    tmp_path / f"mock_{number}"
                ),
                dataset_hash=DATASET_HASH,
                stage_config=stage,
                training_config=config["stage_b_training"],
                proposed_config=proposed,
                rmb_factory=(lambda number: MechanismDiscovery(config["rmb_config"]))
                if kind == "monotonic_gru"
                else None,
            )
            for kind in (
                "hidden_states_gru",
                "monotonic_gru",
                "scopeoracle_without_rmb",
            )
        },
    }
    results = {}
    for name, factory in factories.items():
        output = tmp_path / name
        results[name] = run_cross_validation(
            processed_samples,
            folds_dir=folds,
            predictor_factory=factory,
            output_dir=output,
            experiment_name=f"synthetic_{name}",
            horizons=(1,),
            threshold_criterion="fpr_constrained",
            threshold_alpha=0.05,
            evaluation_regime="exploratory_cross_validation",
        )
        assert len(results[name][1]) == 2
        aggregate = json.loads((output / "aggregate_horizon_1.json").read_text())
        assert aggregate["evaluated_samples"] == 20
        assert aggregate["evaluation_regime"] == "exploratory_cross_validation"
        assert (
            aggregate["out_of_fold_probability_metrics"]["average_precision"]
            is not None
        )
        fold_payload = json.loads((output / "fold_1/horizon_1.json").read_text())
        assert fold_payload["threshold_selection"]["criterion"] == "fpr_constrained"
        assert (
            fold_payload["evaluation"]["trajectory_metrics"]["unsafe_trajectories"] > 0
        )
    left = [item for result in results["event_count"][1] for item in result.predictions]
    right = [
        item
        for result in results["scopeoracle_without_rmb"][1]
        for item in result.predictions
    ]
    paired = cluster_bootstrap(
        left, "brier_score", comparison=right, repetitions=40, seed=5
    )
    assert paired.paired and paired.valid_repetitions == 40
    validation_ids = [
        set(json.loads((folds / f"fold_{index}.json").read_text())["validation"])
        for index in (1, 2)
    ]
    assert len(threshold_inputs) == 8
    assert all(
        observed == validation_ids[index % 2]
        for index, observed in enumerate(threshold_inputs)
    )
