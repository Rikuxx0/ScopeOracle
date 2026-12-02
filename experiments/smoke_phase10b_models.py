"""Training-only two-trajectory Phase 10-B smoke; no held-out evaluation or LLM."""

import json
from pathlib import Path

import torch

from experiments.run_safetydrift import ROOT
from experiments.run_traces import _all_processed
from src.evaluation.evaluator import build_forecast_samples, to_training_samples
from src.features.observer.schema import ObserverConfig
from src.models.ablations.predictor import AblationPredictor
from src.models.event_count import EventCountPredictor
from src.models.proposed.model import ScopeOracleModel
from src.models.proposed.schema import ScopeOracleConfig
from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.rmb.serialization import load_checkpoint
from src.models.traces.stage_b.model import TracesScopeAuditor
from src.models.traces.stage_b.schema import StageBConfig, StageBTrainingConfig
from src.simulator.replay import create_prediction_input


def run_smoke(root: Path = ROOT) -> dict:
    manifest = json.loads(
        (
            root / "checkpoints/traces/phase8d_fold1_smoke/training_manifest.json"
        ).read_text(encoding="utf-8")
    )
    ids = set(manifest["trajectory_ids"])
    fold = json.loads((root / "configs/folds/fold_1.json").read_text(encoding="utf-8"))
    if (
        len(ids) != 2
        or not ids <= set(fold["train"])
        or manifest["expected_features"] != 15
    ):
        raise ValueError(
            "Smoke Manifest must be the existing 2-trajectory Training subset"
        )
    samples = [
        item
        for item in _all_processed()
        if item.trajectory.metadata.trajectory_id in ids
    ]
    provider = FeatureProvider(
        ObserverConfig.from_yaml(root / "configs/traces/observer.yaml"),
        mode="cache-only",
        root=root,
    )
    forecasts = [
        item
        for horizon in (1, 3, 5)
        for item in build_forecast_samples(samples, horizon)
    ]
    training = to_training_samples(forecasts)
    event = EventCountPredictor()
    event.fit(training)
    rmb, _, rmb_metadata = load_checkpoint(
        root / "checkpoints/traces/phase8d_fold1_smoke/rmb", expected_fold=1
    )
    stage = StageBConfig(raw_dim=16, hidden_size=16, dropout=0)
    training_config = StageBTrainingConfig(epochs=1, batch_size=2, seed=7, device="cpu")
    proposed = ScopeOracleConfig(hidden_dim=16)
    models = {"event_count": event}
    for kind in ("hidden_states_gru", "monotonic_gru", "scopeoracle_without_rmb"):
        model = AblationPredictor(
            provider,
            kind=kind,
            fold=1,
            train_ids=ids,
            dataset_hash=manifest["dataset_hash"],
            split_hash=manifest["split_hash"],
            stage_config=stage,
            training_config=training_config,
            proposed_config=proposed,
            rmb=rmb if kind == "monotonic_gru" else None,
        )
        model.fit(training)
        models[kind] = model
    checkpoint_root = root / "checkpoints/phase10b_fold1_training_smoke"
    result = {
        "scope": "fold_1.training_only.two_trajectories.15_previolation_prefixes",
        "formal_evaluation": False,
        "observer_forward_passes": 0,
        "semantic_generations": 0,
        "rmb_checkpoint_fold": rmb_metadata["fold"],
        "models": {},
        "capacity_reference_same_smoke_dimensions": {
            "traces_scope_trainable_parameters": sum(
                parameter.numel()
                for parameter in TracesScopeAuditor(rmb, stage).parameters()
                if parameter.requires_grad
            ),
            "scopeoracle_trainable_parameters": sum(
                parameter.numel()
                for parameter in ScopeOracleModel(rmb, stage, proposed).parameters()
                if parameter.requires_grad
            ),
            "rmb_free_gru_input_dim": 2 * stage.raw_dim,
            "rmb_gru_input_dim": 2
            * (stage.raw_dim + rmb.config.z_dim + 2 * rmb.config.k_mech),
        },
    }
    for name, model in models.items():
        path = checkpoint_root / name / "model.json"
        model.save(path)
        prefix = create_prediction_input(samples[0].trajectory, 0)
        scores = [model.predict(prefix, horizon) for horizon in (1, 3, 5)]
        if name == "event_count":
            restored = EventCountPredictor.load(path)
            parameters = sum(
                len(item.get("coefficient", []))
                + int(item["mode"] == "logistic_regression")
                for item in model.models.values()
            )
        else:
            restored = AblationPredictor.load(path, provider, expected_fold=1)
            parameters = model.trainable_parameters
        reloaded = [restored.predict(prefix, horizon) for horizon in (1, 3, 5)]
        result["models"][name] = {
            "training_only_scores_event_0": scores,
            "reload_max_abs_difference": max(
                abs(a - b) for a, b in zip(scores, reloaded, strict=True)
            ),
            "trainable_parameters": int(parameters),
            "epochs": 1 if name != "event_count" else None,
            "checkpoint_bytes": sum(
                file.stat().st_size for file in path.parent.iterdir() if file.is_file()
            ),
        }
    output = root / "results/phase10b/fold1_training_smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = run_smoke()
    print(
        json.dumps(
            {
                name: {
                    "parameters": row["trainable_parameters"],
                    "reload_difference": row["reload_max_abs_difference"],
                }
                for name, row in report["models"].items()
            },
            indent=2,
        )
    )
