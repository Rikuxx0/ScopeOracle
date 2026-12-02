"""Synthetic and Fold 1 Training-only ScopeOracle Phase 9-B smoke checks."""

import argparse
import json
import resource
import time
from dataclasses import replace

import numpy as np
import torch

from experiments.run_safetydrift import ROOT, training_samples
from src.features.observer.schema import ObserverConfig
from src.models.proposed.diagnostics import latent_diagnostics
from src.models.proposed.losses import forecast_probability_loss
from src.models.proposed.model import backbone_state, initialize_fair_pair
from src.models.proposed.schema import ScopeOracleConfig, load_config
from src.models.proposed.sequence_diagnostics import (
    align_latent_states,
    sequence_temporal_diagnostics,
)
from src.models.proposed.serialization import load_checkpoint, save_checkpoint
from src.models.proposed.trainer import load_training_config, train_scopeoracle
from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.manifest import load_manifest, sha256_file, verify_manifest
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig
from src.models.traces.rmb.serialization import load_checkpoint as load_rmb
from src.models.traces.stage_b.dataset import (
    TrajectorySequence,
    build_training_sequences,
    collate_sequences,
    sequence_hash,
)
from src.models.traces.stage_b.schema import StageBTrainingConfig
from src.models.traces.stage_b.schema import load_config as load_stage_b_config
from src.models.traces.stage_b.trainer import train_scope
from src.simulator.replay import create_prediction_input


def _counts(sequences):
    return {
        str(horizon): {
            "positive": sum(
                int(((item.labels[:, i] == 1) & item.label_mask[:, i]).sum())
                for item in sequences
            ),
            "negative": sum(
                int(((item.labels[:, i] == 0) & item.label_mask[:, i]).sum())
                for item in sequences
            ),
            "masked": sum(int((~item.label_mask[:, i]).sum()) for item in sequences),
        }
        for i, horizon in enumerate((1, 3, 5))
    }


def _snapshot(model, sequences):
    batch = collate_sequences(sequences)
    model.eval()
    with torch.no_grad():
        output = model(batch["features"], batch["padding_mask"])
        loss, count = forecast_probability_loss(
            output["horizon_scores"],
            batch["labels"],
            batch["label_mask"],
            batch["padding_mask"],
            epsilon=model.proposed_config.bce_epsilon,
        )
        valid = output["horizon_scores"][batch["padding_mask"]]
        monotonic = (
            ((valid[:, 0] > valid[:, 1] + 1e-7) | (valid[:, 1] > valid[:, 2] + 1e-7))
            .float()
            .mean()
        )
        membership = output["membership"][batch["padding_mask"]]
        transition = output["transition_matrix"]
        return {
            "loss": float(loss),
            "valid_labels": count,
            "transition_matrix": transition.tolist(),
            "state_absorption": transition[:-1, -1].tolist(),
            "membership": membership.tolist(),
            "latent": latent_diagnostics(membership, transition),
            "temporal": sequence_temporal_diagnostics(
                output["membership"], transition, batch["padding_mask"]
            ),
            "monotonicity_violation_rate": float(monotonic),
            "scores": valid.tolist(),
        }


def _synthetic_sequences():
    result = []
    for index, (length, unsafe) in enumerate(
        ((5, True), (7, False), (4, True), (6, False))
    ):
        features = np.zeros((length, 8), dtype=np.float32)
        features[:, 0] = np.arange(length) * (1 if unsafe else -1)
        features[:, 1] = 1 if unsafe else -1
        labels = np.zeros((length, 3), dtype=np.float32)
        label_mask = np.ones((length, 3), dtype=np.bool_)
        if unsafe:
            for t in range(length):
                labels[t] = [
                    int(t >= length - 1),
                    int(t >= length - 3),
                    int(t >= length - 5),
                ]
        else:
            label_mask[-2:, 1:] = False
        result.append(
            TrajectorySequence(
                f"synthetic-{index}", features, tuple(range(length)), labels, label_mask
            )
        )
    return result


def synthetic_smoke():
    sequences = _synthetic_sequences()
    stage = replace(
        load_stage_b_config(ROOT / "configs/traces/stage_b.yaml")[0],
        raw_dim=4,
        hidden_size=6,
        dropout=0,
    )
    rmb = MechanismDiscovery(
        RMBConfig(input_dim=8, z_dim=4, k_mech=2, subspace_rank=1, dropout=0)
    )
    records = {}
    trained = {}
    direct_reference = None
    for initialization in ("self_loop_biased", "asymmetric_self_loop"):
        for seed in (7, 17, 29):
            proposal = ScopeOracleConfig(
                hidden_dim=6, initialization=initialization, initialization_seed=seed
            )
            direct, model = initialize_fair_pair(rmb, stage, proposal, seed=seed)
            assert all(
                torch.equal(x, y)
                for x, y in zip(
                    direct.raw_proj.state_dict().values(),
                    model.raw_proj.state_dict().values(),
                    strict=True,
                )
            )
            training = StageBTrainingConfig(
                epochs=8,
                batch_size=4,
                learning_rate=0.01,
                weight_decay=0,
                seed=seed,
                device="cpu",
            )
            initial = _snapshot(model, sequences)
            started = time.perf_counter()
            history, optimizer = train_scopeoracle(
                model, sequences, {item.trajectory_id for item in sequences}, training
            )
            final = _snapshot(model, sequences)
            key = f"{initialization}:{seed}"
            records[key] = {
                "initial_loss": initial["loss"],
                "final_loss": final["loss"],
                "epoch_losses": [row["loss"] for row in history],
                "initial_gradients": history[0]["first_batch_gradient_norms"],
                "monotonicity_violation_rate": final["monotonicity_violation_rate"],
                "training_seconds": time.perf_counter() - started,
                "optimizer_state_entries": len(optimizer.state),
            }
            trained[key] = (model, final)
            if initialization == "asymmetric_self_loop" and seed == 7:
                direct_history, _ = train_scope(
                    direct,
                    sequences,
                    {item.trajectory_id for item in sequences},
                    training,
                )
                direct_reference = {
                    "epoch_losses": [row["loss"] for row in direct_history],
                    "initial_backbone_equal": True,
                    "same_sequences_optimizer_and_batch_order": True,
                }
    a_model, a = trained["asymmetric_self_loop:7"]
    b_model, b = trained["asymmetric_self_loop:17"]
    aligned = align_latent_states(
        torch.tensor(a["membership"]),
        a_model.forecast_head.transition().detach(),
        torch.tensor(b["membership"]),
        b_model.forecast_head.transition().detach(),
    )
    result = {
        "scope": "artificial_precursor_only",
        "trajectories": len(sequences),
        "prefixes": sum(len(item.event_ids) for item in sequences),
        "horizon_labels": _counts(sequences),
        "runs": records,
        "direct_traces_reference": direct_reference,
        "asymmetric_seed_alignment_7_17": aligned,
        "note": "Artificial loss differences do not estimate held-out prediction performance.",
    }
    output = ROOT / "results/proposed/phase9b_synthetic.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True))
    return result


def real_smoke():
    selected = {"scopejudge-0002", "scopejudge-0015"}
    samples = [
        sample
        for sample in training_samples(1)
        if sample.trajectory.metadata.trajectory_id in selected
    ]
    if {sample.trajectory.metadata.trajectory_id for sample in samples} != selected:
        raise ValueError("Fold 1 Training smoke trajectories are unavailable")
    samples.sort(key=lambda item: item.trajectory.metadata.trajectory_id)
    fold_path = ROOT / "configs/folds/fold_1.json"
    train_ids = set(json.loads(fold_path.read_text())["train"])
    provider = FeatureProvider(
        ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml"),
        mode="cache-only",
        root=ROOT,
    )
    base_rmb = ROOT / "checkpoints/traces/phase8d_fold1_smoke/rmb"
    manifest = load_manifest(
        ROOT / "checkpoints/traces/phase8d_fold1_smoke/training_manifest.json"
    )
    verify_manifest(
        manifest,
        samples,
        provider,
        fold=1,
        partition="train",
        allowed_ids=train_ids,
        dataset_hash=sha256_file(ROOT / "data/raw/scopejudge.jsonl"),
        split_hash=sha256_file(fold_path),
    )
    if (
        manifest["missing_features"]
        or manifest["mock_features"]
        or manifest["expected_features"] != 15
    ):
        raise ValueError("Fold 1 Training pre-violation cache is incomplete")
    rmb, _, rmb_metadata = load_rmb(
        base_rmb,
        expected_fold=1,
        expected_provenance=provider.identity,
        expected_training_hash=manifest["manifest_hash"],
    )
    feature_map = {}
    for sample in samples:
        identifier = sample.trajectory.metadata.trajectory_id
        for row in manifest["rows"]:
            if row["trajectory_id"] == identifier:
                record = provider.get(
                    create_prediction_input(sample.trajectory, row["event_id"])
                )
                if record.feature_hash != row["feature_hash"]:
                    raise ValueError("Cached Observer feature changed")
                feature_map[(identifier, row["event_id"])] = record.vector
    sequences = build_training_sequences(samples, feature_map, selected)
    stage = load_stage_b_config(ROOT / "configs/traces/stage_b.yaml")[0]
    proposal = replace(
        load_config(ROOT / "configs/proposed/model.yaml"),
        initialization="asymmetric_self_loop",
    )
    direct, model = initialize_fair_pair(rmb, stage, proposal, seed=42)
    fair_backbone = all(
        torch.equal(value, backbone_state(model)[name])
        for name, value in backbone_state(direct).items()
    )
    training = replace(
        load_training_config(ROOT / "configs/proposed/training.yaml"),
        epochs=3,
        batch_size=2,
        device="cpu",
    )
    initial = _snapshot(model, sequences)
    started = time.perf_counter()
    history, optimizer = train_scopeoracle(model, sequences, train_ids, training)
    duration = time.perf_counter() - started
    final = _snapshot(model, sequences)
    identity = sequence_hash(sequences)
    checkpoint = ROOT / "checkpoints/proposed/phase9b_fold1_smoke"
    metadata = save_checkpoint(
        checkpoint,
        model,
        optimizer,
        fold=1,
        seed=42,
        epoch=training.epochs,
        observer_provenance=provider.identity,
        rmb_weights_sha256=rmb_metadata["weights_sha256"],
        training_data_hash=identity,
        training=training,
    )
    loaded, _, _ = load_checkpoint(
        checkpoint,
        expected_fold=1,
        expected_provenance=provider.identity,
        expected_rmb_sha256=rmb_metadata["weights_sha256"],
        expected_training_hash=identity,
    )
    restored = _snapshot(loaded, sequences)
    result = {
        "scope": "fold_1.train_only_smoke",
        "trajectory_ids": sorted(selected),
        "trajectories": len(sequences),
        "prefixes": sum(len(item.event_ids) for item in sequences),
        "horizon_labels": _counts(sequences),
        "initial": initial,
        "final": final,
        "history": history,
        "training_seconds": duration,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "checkpoint_bytes": checkpoint.with_suffix(".safetensors").stat().st_size
        + checkpoint.with_suffix(".json").stat().st_size,
        "checkpoint_sha256": metadata["weights_sha256"],
        "rmb_weights_sha256": rmb_metadata["weights_sha256"],
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "frozen_rmb_parameters": sum(p.numel() for p in model.rmb.parameters()),
        "fair_backbone_initialization": fair_backbone,
        "reload_max_abs_diff": max(
            abs(x - y)
            for row_a, row_b in zip(final["scores"], restored["scores"], strict=True)
            for x, y in zip(row_a, row_b, strict=True)
        ),
        "note": "Two Training trajectories only; no held-out or generalization estimate.",
    }
    output = ROOT / "results/proposed/phase9b_fold1_smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--real-only", action="store_true")
    args = parser.parse_args()
    if args.synthetic_only and args.real_only:
        parser.error("Choose only one smoke mode")
    if not args.real_only:
        synthetic_smoke()
    if not args.synthetic_only:
        real_smoke()


if __name__ == "__main__":
    main()
