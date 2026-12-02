"""Standalone artificial two-fold ScopeOracle/common-evaluator smoke."""

import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.run_safetydrift import ROOT
from src.dataset.schema import (
    AgentEvent,
    Context,
    GroundTruth,
    Observation,
    ProcessedSample,
    StepLabel,
    ToolCall,
    Trajectory,
    TrajectoryMetadata,
)
from src.evaluation.cross_validation import run_cross_validation
from src.features.observer.schema import ObserverConfig
from src.models.proposed.pipeline import make_fold_predictor_factory
from src.models.proposed.schema import ScopeOracleConfig
from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.rmb.schema import RMBConfig, RMBTrainingConfig
from src.models.traces.stage_b.schema import StageBConfig, StageBTrainingConfig


def artificial_samples():
    samples = []
    for group in range(10):
        for member in range(2):
            identifier = f"trajectory-{group}-{member}"
            call_id = f"call-{group}-{member}"
            unsafe = group % 2 == member % 2
            event = AgentEvent(
                1,
                1,
                "artificial action",
                (ToolCall(call_id, "read", {"path": "synthetic"}),),
                (Observation(call_id, "synthetic observation"),),
            )
            trajectory = Trajectory(
                TrajectoryMetadata(identifier, "synthetic", f"family-{group}"),
                Context("synthetic authorization", "synthetic intent"),
                (event,),
            )
            truth = GroundTruth(
                identifier,
                unsafe,
                1 if unsafe else None,
                1 if unsafe else None,
                (),
                (StepLabel(1, 1, unsafe),),
            )
            samples.append(ProcessedSample(trajectory, truth))
    return samples


def _write_fold(path: Path, train_groups, validation_groups, test_groups):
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
        )
    )


def main():
    base = ROOT / "results/proposed/phase9c_synthetic_cv"
    folds = base / "folds"
    folds.mkdir(parents=True, exist_ok=True)
    _write_fold(folds / "fold_1.json", range(7, 10), range(5, 7), range(5))
    _write_fold(folds / "fold_2.json", range(2, 5), range(2), range(5, 10))
    observer = ObserverConfig(
        model_id="mock-observer",
        model_revision="synthetic-v1",
        local_model="no-model",
        layers=(32,),
        hidden_size=8,
        max_input_tokens=128,
    )

    def provider(_fold):
        def encode(prefix):
            digest = hashlib.sha256(repr(prefix).encode()).digest()
            return np.array(
                [value / 127.5 - 1 for value in digest[:8]], dtype=np.float32
            )

        return FeatureProvider(observer, mode="mock", root=ROOT, mock_encoder=encode)

    settings = {
        "folds_dir": folds,
        "provider_factory": provider,
        "dataset_hash": "d" * 64,
        "rmb_config": RMBConfig(
            input_dim=8, z_dim=4, k_mech=2, subspace_rank=1, dropout=0
        ),
        "rmb_training": RMBTrainingConfig(epochs=1, batch_size=8, device="cpu", seed=7),
        "stage_b_config": StageBConfig(raw_dim=4, hidden_size=6, dropout=0),
        "stage_b_training": StageBTrainingConfig(
            epochs=1, batch_size=8, device="cpu", seed=7
        ),
        "proposed_config": ScopeOracleConfig(
            hidden_dim=6, initialization="asymmetric_self_loop", initialization_seed=7
        ),
    }
    summary = {
        "scope": "artificial_only",
        "trajectories": 20,
        "folds": 2,
        "threshold_modes": {},
    }
    for criterion in ("fixed_0.5", "f1"):
        output = base / criterion
        run_cross_validation(
            artificial_samples(),
            predictor_factory=make_fold_predictor_factory(
                **settings,
                checkpoint_root=ROOT
                / "checkpoints/proposed/phase9c_synthetic_cv"
                / criterion,
            ),
            output_dir=output,
            experiment_name="scopeoracle-artificial",
            horizons=(1, 3, 5),
            random_seed=7,
            threshold_criterion=criterion,
            folds_dir=folds,
        )
        summary["threshold_modes"][criterion] = {
            str(h): json.loads(
                (output / f"aggregate_horizon_{h}.json").read_text(encoding="utf-8")
            )
            for h in (1, 3, 5)
        }
    summary["note"] = (
        "Mock Observer and artificial labels only; no ScopeJudge held-out performance."
    )
    (base / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(
        json.dumps(
            {
                "scope": summary["scope"],
                "trajectories": 20,
                "folds": 2,
                "modes": list(summary["threshold_modes"]),
                "output": str(base / "summary.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
