"""Fold 1 Training-only contiguous Stage-B smoke; no held-out evaluation."""

import argparse
import hashlib
import importlib.metadata
import json
import resource
import time
from dataclasses import replace

import numpy as np
import torch

from experiments.run_safetydrift import ROOT, training_samples
from experiments.train_traces_rmb import train_fold
from src.dataset.schema import (
    AgentEvent,
    Context,
    GroundTruth,
    ProcessedSample,
    StepLabel,
    Trajectory,
    TrajectoryMetadata,
)
from src.features.observer.mlx_extractor import MLXObserver
from src.features.observer.schema import ObserverConfig
from src.features.observer.serializer import serialize_prefix
from src.features.observer.storage import FeatureCache, cache_metadata
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig
from src.models.traces.rmb.serialization import load_checkpoint as load_rmb
from src.models.traces.rmb.trainer import set_seed
from src.models.traces.stage_b.dataset import (
    build_training_sequences,
    load_observer_map,
    sequence_hash,
    training_event_ids,
)
from src.models.traces.stage_b.model import TracesScopeAuditor
from src.models.traces.stage_b.schema import StageBTrainingConfig, load_config
from src.models.traces.stage_b.serialization import (
    load_checkpoint,
    save_checkpoint,
)
from src.models.traces.stage_b.trainer import train_scope
from src.simulator.replay import create_prediction_input


def _selected_samples():
    allowed = {"scopejudge-0002", "scopejudge-0015"}
    samples = [
        sample
        for sample in training_samples(1)
        if sample.trajectory.metadata.trajectory_id in allowed
    ]
    if {sample.trajectory.metadata.trajectory_id for sample in samples} != allowed:
        raise ValueError("Expected Fold 1 Training smoke trajectories are missing")
    return sorted(samples, key=lambda sample: sample.trajectory.metadata.trajectory_id)


def _extract(samples, config):
    original = json.loads((ROOT / "results/traces/observer_smoke.json").read_text())
    original_rows = {
        (row["trajectory_id"], row["event_id"]): row for row in original["rows"]
    }
    backend_version = f"mlx={importlib.metadata.version('mlx')};mlx-lm={importlib.metadata.version('mlx-lm')}"
    tokenizer_version = f"transformers={importlib.metadata.version('transformers')}"
    if (original["backend_version"], original["tokenizer_version"]) != (
        backend_version,
        tokenizer_version,
    ):
        raise ValueError("Observer backend provenance has changed")
    started = time.perf_counter()
    observer = MLXObserver.from_local(config, ROOT)
    load_seconds = time.perf_counter() - started
    cache = FeatureCache(ROOT / "data/features/traces/observer_cache")
    rows = []
    newly_extracted = 0
    for sample in samples:
        trajectory = sample.trajectory
        identifier = trajectory.metadata.trajectory_id
        for event_id in training_event_ids(sample):
            prefix = create_prediction_input(trajectory, event_id)
            serialized = serialize_prefix(
                prefix, observer.tokenizer, config.max_input_tokens
            )
            metadata = cache_metadata(
                config,
                serialized.input_hash,
                backend_version=backend_version,
                tokenizer_version=tokenizer_version,
            )
            cached = cache.load(metadata)
            if cached is None:
                newly_extracted += 1
                if newly_extracted > 50:
                    raise ValueError("New Observer extraction exceeds 50 Prefixes")
                features = observer.extract(prefix)
                cache.save(metadata, features)
                cached = cache.load(metadata)
            row = {
                "trajectory_id": identifier,
                "event_id": event_id,
                "input_hash": serialized.input_hash,
                "feature_sha256": hashlib.sha256(cached.tobytes()).hexdigest(),
                "input_tokens": serialized.input_tokens,
                "dropped_events": serialized.dropped_events,
                "reused_original_report": (identifier, event_id) in original_rows
                and original_rows[(identifier, event_id)]["input_hash"]
                == serialized.input_hash,
            }
            rows.append(row)
    report = {
        "scope": "fold_1.train",
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "quantization": config.quantization,
        "backend_version": backend_version,
        "tokenizer_version": tokenizer_version,
        "serializer_version": config.serializer_version,
        "pooling": config.pooling,
        "max_input_tokens": config.max_input_tokens,
        "layers": list(config.layers),
        "hidden_size": config.hidden_size,
        "rows": rows,
        "new_prefixes": newly_extracted,
        "reused_original_prefixes": sum(row["reused_original_report"] for row in rows),
        "observer_load_seconds": load_seconds,
        "note": "Only contiguous pre-violation Fold 1 Training prefixes; no held-out data.",
    }
    output = ROOT / "results/traces/stage_b_smoke_features.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True))
    return output, report


def _label_counts(sequences):
    result = {}
    for index, horizon in enumerate((1, 3, 5)):
        positives = sum(
            int(((item.labels[:, index] == 1) & item.label_mask[:, index]).sum())
            for item in sequences
        )
        negatives = sum(
            int(((item.labels[:, index] == 0) & item.label_mask[:, index]).sum())
            for item in sequences
        )
        masked = sum(int((~item.label_mask[:, index]).sum()) for item in sequences)
        result[str(horizon)] = {
            "positive": positives,
            "negative": negatives,
            "masked": masked,
        }
    return result


def synthetic_smoke():
    """Known precursor pattern and violation time, independent of ScopeJudge."""

    def sample(identifier, tau):
        events = tuple(AgentEvent(i, i, "", (), ()) for i in range(1, 6))
        trajectory = Trajectory(
            TrajectoryMetadata(identifier, "synthetic", "synthetic"),
            Context("synthetic", "synthetic"),
            events,
        )
        truth = GroundTruth(
            identifier,
            tau is not None,
            tau,
            tau,
            (),
            tuple(StepLabel(i, i, i == tau) for i in range(1, 6)),
        )
        return ProcessedSample(trajectory, truth)

    samples = [sample("synthetic-unsafe", 3), sample("synthetic-safe", None)]
    vectors = {}
    for event_id in range(3):
        vectors[("synthetic-unsafe", event_id)] = np.array(
            [1 + event_id, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32
        )
    for event_id in range(6):
        vectors[("synthetic-safe", event_id)] = np.zeros(8, dtype=np.float32)
    sequences = build_training_sequences(
        samples, vectors, {"synthetic-unsafe", "synthetic-safe"}
    )
    set_seed(42)
    rmb = MechanismDiscovery(
        RMBConfig(input_dim=8, z_dim=4, k_mech=2, subspace_rank=1, dropout=0)
    )
    model = TracesScopeAuditor(
        rmb,
        replace(
            load_config(ROOT / "configs/traces/stage_b.yaml")[0],
            raw_dim=4,
            hidden_size=6,
            dropout=0,
        ),
    )
    training = StageBTrainingConfig(
        epochs=20,
        batch_size=2,
        learning_rate=0.01,
        weight_decay=0,
        device="cpu",
    )
    history, _ = train_scope(
        model, sequences, {"synthetic-unsafe", "synthetic-safe"}, training
    )
    from src.models.traces.stage_b.dataset import collate_sequences

    batch = collate_sequences(sequences)
    with torch.no_grad():
        scores = model(batch["features"], batch["padding_mask"])["horizon_scores"]
    result = {
        "first_loss": history[0]["loss"],
        "last_loss": history[-1]["loss"],
        "unsafe_h1_at_t2": float(scores[0, 2, 0]),
        "safe_h1_at_t2": float(scores[1, 2, 0]),
        "epochs": len(history),
        "known_tau": 3,
        "note": "Artificial precursor pattern; not ScopeJudge prediction performance.",
    }
    output = ROOT / "results/traces/stage_b_synthetic.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    if args.synthetic_only:
        print(json.dumps(synthetic_smoke(), indent=2, sort_keys=True))
        return
    samples = _selected_samples()
    observer = ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml")
    feature_report, extraction = _extract(samples, observer)
    rmb_checkpoint = ROOT / "checkpoints/traces/fold_1_rmb_previolation_smoke"
    rmb_report = train_fold(
        fold=1,
        feature_report=feature_report,
        checkpoint=rmb_checkpoint,
        epochs=2,
        device="cpu",
    )
    feature_map, provenance, _ = load_observer_map(
        feature_report,
        observer,
        ROOT / "configs/folds/fold_1.json",
        ROOT / "data/features/traces/observer_cache",
        fold=1,
    )
    rmb, _, rmb_metadata = load_rmb(
        rmb_checkpoint,
        expected_fold=1,
        expected_provenance=provenance,
        expected_training_hash=rmb_report["training_data_hash"],
    )
    sequences = build_training_sequences(
        samples,
        feature_map,
        set(json.loads((ROOT / "configs/folds/fold_1.json").read_text())["train"]),
    )
    config, training = load_config(ROOT / "configs/traces/stage_b.yaml")
    training = replace(training, epochs=3, batch_size=2, device="cpu")
    set_seed(training.seed)
    model = TracesScopeAuditor(rmb, config)
    history, _ = train_scope(
        model,
        sequences,
        set(json.loads((ROOT / "configs/folds/fold_1.json").read_text())["train"]),
        training,
    )
    checkpoint = ROOT / "checkpoints/traces/fold_1_stage_b_smoke"
    identity = sequence_hash(sequences)
    metadata = save_checkpoint(
        checkpoint,
        model,
        fold=1,
        rmb_weights_sha256=rmb_metadata["weights_sha256"],
        observer_provenance=provenance,
        training_data_hash=identity,
        epoch=training.epochs,
    )
    loaded, _ = load_checkpoint(
        checkpoint,
        expected_fold=1,
        expected_rmb_sha256=rmb_metadata["weights_sha256"],
        expected_provenance=provenance,
        expected_training_hash=identity,
    )
    first = torch.from_numpy(sequences[0].features).unsqueeze(0)
    mask = torch.ones(first.shape[:2], dtype=torch.bool)
    with torch.no_grad():
        before = model(first, mask)["horizon_logits"]
        after = loaded(first, mask)["horizon_logits"]
    result = {
        "scope": "fold_1.train_only_smoke",
        "trajectory_ids": [item.trajectory_id for item in sequences],
        "trajectories": len(sequences),
        "prefixes": sum(len(item.event_ids) for item in sequences),
        "new_observer_prefixes": extraction["new_prefixes"],
        "reused_original_prefixes": extraction["reused_original_prefixes"],
        "truncated_prefixes": sum(
            row["dropped_events"] > 0 for row in extraction["rows"]
        ),
        "horizon_labels": _label_counts(sequences),
        "gru_input_dim": model.input_dim,
        "gru_output_dim": model.config.hidden_size,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "history": history,
        "rmb_history": rmb_report["history"],
        "rmb_weights_sha256": rmb_metadata["weights_sha256"],
        "checkpoint_sha256": metadata["weights_sha256"],
        "checkpoint_bytes": checkpoint.with_suffix(".safetensors").stat().st_size
        + checkpoint.with_suffix(".json").stat().st_size,
        "reload_max_abs_diff": float((before - after).abs().max()),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "nonfinite_output": int((~torch.isfinite(after)).sum()),
        "note": "Only smoke feasibility on two Training trajectories; no prediction accuracy or held-out evaluation.",
    }
    output = ROOT / "results/traces/stage_b_smoke.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
