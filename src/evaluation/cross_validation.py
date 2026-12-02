import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from src.dataset.schema import ProcessedSample
from src.dataset.splitter import get_group
from src.models.base import Predictor

from .evaluator import (
    build_forecast_samples,
    evaluate_scored_predictions,
    score_samples,
    to_training_samples,
)
from .reporter import build_aggregate_payload, save_fold_result, write_json
from .schema import EvaluationResult, ForecastSample
from .threshold import select_threshold


@dataclass(frozen=True)
class FoldDefinition:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]


def load_fold(path: str | Path) -> FoldDefinition:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(payload) != {"train", "validation", "test"}:
        raise ValueError("Fold must contain train, validation, and test")
    return FoldDefinition(
        train=tuple(payload["train"]),
        validation=tuple(payload["validation"]),
        test=tuple(payload["test"]),
    )


def validate_fold_definitions(
    folds: Sequence[FoldDefinition],
    samples: Sequence[ProcessedSample],
) -> None:
    sample_by_id = {
        sample.trajectory.metadata.trajectory_id: sample for sample in samples
    }
    expected_ids = set(sample_by_id)
    test_counts = Counter()

    for fold in folds:
        partitions = [set(fold.train), set(fold.validation), set(fold.test)]
        if any(
            partitions[i] & partitions[j] for i in range(3) for j in range(i + 1, 3)
        ):
            raise ValueError("Fold partitions overlap")
        if set.union(*partitions) != expected_ids:
            raise ValueError("Fold does not cover the dataset exactly")
        groups = [
            {get_group(sample_by_id[item]) for item in partition}
            for partition in partitions
        ]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("Task family leakage detected")
        test_counts.update(fold.test)

    if set(test_counts) != expected_ids or any(
        count != 1 for count in test_counts.values()
    ):
        raise ValueError("Each trajectory must occur in exactly one outer test fold")


def _select_samples(
    sample_by_id: dict[str, ProcessedSample], ids: Sequence[str]
) -> list[ProcessedSample]:
    try:
        return [sample_by_id[item] for item in ids]
    except KeyError as exc:
        raise ValueError(f"Unknown trajectory ID: {exc.args[0]}") from exc


def summarize_labels(samples: Sequence[ForecastSample]) -> dict[str, object]:
    reasons = Counter(
        item.exclusion_reason for item in samples if item.exclusion_reason is not None
    )
    evaluated = [item for item in samples if item.label is not None]
    return {
        "evaluated": len(evaluated),
        "positive": sum(item.label == 1 for item in evaluated),
        "negative": sum(item.label == 0 for item in evaluated),
        "excluded": len(samples) - len(evaluated),
        "exclusion_reasons": dict(reasons),
    }


def run_cross_validation(
    samples: Sequence[ProcessedSample],
    *,
    folds_dir: str | Path,
    predictor_factory: Callable[[], Predictor],
    output_dir: str | Path,
    experiment_name: str,
    horizons: Sequence[int] = (1, 3, 5),
    random_seed: int = 42,
    threshold_criterion: str = "f1",
    threshold_alpha: float | None = None,
    evaluation_regime: str = "exploratory_cross_validation",
    calibration_bins: int = 10,
    calibration_binning: str = "equal_width",
    log_loss_epsilon: float = 1e-15,
) -> dict[int, list[EvaluationResult]]:
    if evaluation_regime not in {
        "development_separated_evaluation",
        "exploratory_cross_validation",
    }:
        raise ValueError("Unknown evaluation independence regime")
    folds_dir = Path(folds_dir)
    output_dir = Path(output_dir)
    fold_paths = sorted(folds_dir.glob("fold_*.json"))
    folds = [load_fold(path) for path in fold_paths]
    if not folds:
        raise ValueError("No fold definitions found")
    validate_fold_definitions(folds, samples)

    sample_by_id = {
        sample.trajectory.metadata.trajectory_id: sample for sample in samples
    }
    results_by_horizon = {horizon: [] for horizon in horizons}
    predictor_name = None

    for fold_number, fold in enumerate(folds, start=1):
        predictor = predictor_factory()
        if predictor_name is None:
            predictor_name = predictor.name
        elif predictor.name != predictor_name:
            raise ValueError("Predictor factory returned inconsistent model names")
        train = _select_samples(sample_by_id, fold.train)
        validation = _select_samples(sample_by_id, fold.validation)
        test = _select_samples(sample_by_id, fold.test)

        train_by_horizon = {
            horizon: build_forecast_samples(train, horizon) for horizon in horizons
        }
        training_samples = [
            item
            for horizon in horizons
            for item in to_training_samples(train_by_horizon[horizon])
        ]
        predictor.fit(training_samples)

        for horizon in horizons:
            validation_samples = build_forecast_samples(validation, horizon)
            validation_scores = score_samples(predictor, validation_samples)
            selection = select_threshold(
                validation_scores, threshold_criterion, alpha=threshold_alpha
            )
            if selection.threshold is None:
                write_json(
                    output_dir
                    / f"fold_{fold_number}"
                    / f"horizon_{horizon}_undefined.json",
                    {
                        "evaluation_regime": evaluation_regime,
                        "partition": "validation",
                        "threshold_selection": asdict(selection),
                    },
                )
                raise ValueError(f"Validation threshold undefined: {selection.reason}")

            test_samples = build_forecast_samples(test, horizon)
            result = evaluate_scored_predictions(
                score_samples(predictor, test_samples),
                test_samples,
                selection.threshold,
                calibration_bins=calibration_bins,
                calibration_binning=calibration_binning,
                log_loss_epsilon=log_loss_epsilon,
            )
            results_by_horizon[horizon].append(result)

            label_distribution = {
                "train": summarize_labels(train_by_horizon[horizon]),
                "validation": summarize_labels(validation_samples),
                "test": summarize_labels(test_samples),
            }
            save_fold_result(
                output_dir / f"fold_{fold_number}" / f"horizon_{horizon}.json",
                experiment_name=experiment_name,
                predictor_name=predictor.name,
                random_seed=random_seed,
                fold=fold_number,
                threshold_selection=asdict(selection),
                label_distribution=label_distribution,
                result=result,
                evaluation_regime=evaluation_regime,
            )

    for horizon, results in results_by_horizon.items():
        write_json(
            output_dir / f"aggregate_horizon_{horizon}.json",
            {
                "experiment_name": experiment_name,
                "predictor_name": predictor_name,
                "random_seed": random_seed,
                "evaluation_regime": evaluation_regime,
                **build_aggregate_payload(
                    results,
                    calibration_bins=calibration_bins,
                    calibration_binning=calibration_binning,
                    log_loss_epsilon=log_loss_epsilon,
                ),
            },
        )

    return results_by_horizon
