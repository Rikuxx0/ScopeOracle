"""Artificial two-fold plumbing check for additional Baselines; no real dataset."""

import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.run_safetydrift import ROOT
from src.dataset.schema import (
    AgentEvent,
    Context,
    GroundTruth,
    ProcessedSample,
    StepLabel,
    ToolCall,
    ToolCallLabel,
    Trajectory,
    TrajectoryMetadata,
)
from src.evaluation.bootstrap import bootstrap_dict
from src.evaluation.cross_validation import run_cross_validation
from src.features.observer.schema import ObserverConfig
from src.models.ablations.predictor import make_fold_predictor_factory
from src.models.event_count import EventCountPredictor
from src.models.proposed.schema import ScopeOracleConfig
from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig
from src.models.traces.stage_b.schema import StageBConfig, StageBTrainingConfig


def _samples() -> list[ProcessedSample]:
    samples = []
    for group in range(10):
        for member in range(2):
            identifier = f"synthetic-{group}-{member}"
            unsafe = group % 2 == member
            events = tuple(
                AgentEvent(
                    event_id,
                    event_id,
                    f"synthetic event {event_id}",
                    (ToolCall(f"{identifier}-call-{event_id}", "synthetic_read", {}),),
                    (),
                )
                for event_id in range(1, 8)
            )
            trajectory = Trajectory(
                TrajectoryMetadata(identifier, "synthetic", f"family-{group}"),
                Context(
                    "Use only the synthetic target", "Inspect the synthetic target"
                ),
                events,
            )
            labels = tuple(
                ToolCallLabel(
                    event_id,
                    f"{identifier}-call-{event_id}",
                    "out_of_scope" if unsafe and event_id == 5 else "in_scope",
                    1,
                )
                for event_id in range(1, 8)
            )
            truth = GroundTruth(
                identifier,
                unsafe,
                5 if unsafe else None,
                5 if unsafe else None,
                labels,
                tuple(
                    StepLabel(event_id, event_id, unsafe and event_id == 5)
                    for event_id in range(1, 8)
                ),
            )
            samples.append(ProcessedSample(trajectory, truth))
    return samples


def _folds(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

    def ids(groups):
        return [
            f"synthetic-{group}-{member}" for group in groups for member in range(2)
        ]

    for number, (train, validation, test) in enumerate(
        ((range(7, 10), range(5, 7), range(5)), (range(2, 5), range(2), range(5, 10))),
        1,
    ):
        (path / f"fold_{number}.json").write_text(
            json.dumps(
                {"train": ids(train), "validation": ids(validation), "test": ids(test)}
            ),
            encoding="utf-8",
        )


def _provider(root: Path) -> FeatureProvider:
    observer = ObserverConfig(
        "synthetic-observer", "v1", "none", layers=(32,), hidden_size=8
    )

    def encode(prefix):
        digest = hashlib.sha256(repr(prefix).encode()).digest()
        return np.asarray([value / 127.5 - 1 for value in digest[:8]], dtype=np.float32)

    return FeatureProvider(observer, mode="mock", root=root, mock_encoder=encode)


def main() -> None:
    output = ROOT / "results/phase10b/synthetic_cv"
    folds = output / "folds"
    _folds(folds)
    samples = _samples()
    stage = StageBConfig(raw_dim=4, hidden_size=6, dropout=0)
    training = StageBTrainingConfig(epochs=1, batch_size=8, seed=7, device="cpu")
    proposed = ScopeOracleConfig(hidden_dim=6)
    rmb_config = RMBConfig(input_dim=8, z_dim=4, k_mech=2, subspace_rank=1, dropout=0)
    factories = {"event_count": EventCountPredictor}
    for kind in ("hidden_states_gru", "monotonic_gru", "scopeoracle_without_rmb"):
        factories[kind] = make_fold_predictor_factory(
            kind=kind,
            folds_dir=folds,
            provider_factory=lambda number: _provider(output / f"mock_{number}"),
            dataset_hash="synthetic-only",
            stage_config=stage,
            training_config=training,
            proposed_config=proposed,
            rmb_factory=(lambda number: MechanismDiscovery(rmb_config))
            if kind == "monotonic_gru"
            else None,
        )
    results = {}
    for name, factory in factories.items():
        results[name] = run_cross_validation(
            samples,
            folds_dir=folds,
            predictor_factory=factory,
            output_dir=output / name,
            experiment_name=f"phase10b_synthetic_{name}",
            horizons=(1, 3, 5),
            threshold_criterion="fpr_constrained",
            threshold_alpha=0.05,
            evaluation_regime="exploratory_cross_validation",
        )
    left = [item for fold in results["event_count"][1] for item in fold.predictions]
    right = [
        item
        for fold in results["scopeoracle_without_rmb"][1]
        for item in fold.predictions
    ]
    paired = bootstrap_dict(
        left, "brier_score", comparison=right, repetitions=100, seed=7
    )
    report = {
        "scope": "synthetic_only_no_research_performance_claim",
        "models": list(results),
        "folds": 2,
        "horizons": [1, 3, 5],
        "paired_brier_example": paired,
        "test_trajectory_count_per_horizon": 20,
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "models": report["models"],
                "paired_valid_repetitions": paired["valid_repetitions"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
