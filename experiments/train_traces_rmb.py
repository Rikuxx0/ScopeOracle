"""Train a fold-specific TRACES Stage-A RMB from cached observer features."""

import argparse
import importlib.metadata
import json
import resource
from dataclasses import replace
from pathlib import Path

import torch

from src.features.observer.schema import ObserverConfig
from src.models.traces.rmb.dataset import load_training_features
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import load_config
from src.models.traces.rmb.serialization import load_checkpoint, save_checkpoint
from src.models.traces.rmb.trainer import diagnose, set_seed, train_stage_a

ROOT = Path(__file__).resolve().parents[1]


def train_fold(
    *,
    fold: int,
    feature_report: Path,
    checkpoint: Path,
    epochs: int | None = None,
    device: str | None = None,
    resume: bool = False,
) -> dict:
    observer = ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml")
    model_config, training = load_config(ROOT / "configs/traces/rmb.yaml")
    if model_config.input_dim != observer.hidden_size:
        raise ValueError("RMB input dimension differs from observer hidden size")
    if epochs is not None:
        training = replace(training, epochs=epochs)
    if device is not None:
        training = replace(training, device=device)
    dataset = load_training_features(
        feature_report,
        observer,
        ROOT / f"configs/folds/fold_{fold}.json",
        ROOT / "data/features/traces/observer_cache",
        fold=fold,
        layer=32,
    )
    if resume:
        model, optimizer, metadata = load_checkpoint(
            checkpoint,
            expected_fold=fold,
            expected_provenance=dataset.provenance,
            expected_training_hash=dataset.training_hash,
        )
        if model.config != model_config:
            raise ValueError("Checkpoint RMB architecture differs from current config")
        start_epoch = metadata["epoch"]
    else:
        set_seed(training.seed)
        model, optimizer, start_epoch = MechanismDiscovery(model_config), None, 0
    history, optimizer = train_stage_a(
        model, dataset.matrix, training, optimizer=optimizer, start_epoch=start_epoch
    )
    metadata = save_checkpoint(
        checkpoint,
        model,
        optimizer,
        epoch=training.epochs,
        training=training,
        provenance=dataset.provenance,
        training_hash=dataset.training_hash,
        fold=fold,
    )
    return {
        "fold": fold,
        "training_prefixes": len(dataset.matrix),
        "training_data_hash": dataset.training_hash,
        "observer": dataset.provenance,
        "architecture": metadata["model"],
        "training": metadata["training"],
        "history": history,
        "diagnostics": diagnose(model, dataset.matrix),
        "checkpoint_weights_bytes": checkpoint.with_suffix(".safetensors")
        .stat()
        .st_size,
        "checkpoint_metadata_bytes": checkpoint.with_suffix(".json").stat().st_size,
        "torch_version": importlib.metadata.version("torch"),
        "checkpoint_weights_sha256": metadata["weights_sha256"],
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "mps_allocated_bytes": (
            torch.mps.current_allocated_memory() if training.device == "mps" else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--feature-report", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", choices=("cpu", "mps", "auto"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = train_fold(
        fold=args.fold,
        feature_report=args.feature_report,
        checkpoint=args.checkpoint,
        epochs=args.epochs,
        device=args.device,
        resume=args.resume,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in {"history", "diagnostics"}
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
