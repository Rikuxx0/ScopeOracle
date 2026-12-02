"""Independent fold training from a verified, pre-violation manifest."""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.dataset.schema import ProcessedSample
from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.manifest import build_manifest, save_manifest, verify_manifest
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig, RMBTrainingConfig
from src.models.traces.rmb.serialization import save_checkpoint as save_rmb
from src.models.traces.rmb.trainer import set_seed, train_stage_a
from src.models.traces.stage_b.dataset import build_training_sequences, sequence_hash
from src.models.traces.stage_b.model import TracesScopeAuditor
from src.models.traces.stage_b.schema import StageBConfig, StageBTrainingConfig
from src.models.traces.stage_b.serialization import save_checkpoint as save_stage_b
from src.models.traces.stage_b.trainer import train_scope
from src.simulator.replay import create_prediction_input


@dataclass(frozen=True)
class FoldArtifacts:
    model: TracesScopeAuditor
    manifest: dict
    rmb_metadata: dict
    stage_b_metadata: dict
    rmb_history: list[dict]
    stage_b_history: list[dict]
    checkpoint_dir: Path


def train_fold(
    samples: Sequence[ProcessedSample],
    manifest: dict,
    provider: FeatureProvider,
    *,
    fold: int,
    train_ids: set[str],
    dataset_hash: str,
    split_hash: str,
    rmb_config: RMBConfig,
    rmb_training: RMBTrainingConfig,
    stage_b_config: StageBConfig,
    stage_b_training: StageBTrainingConfig,
    checkpoint_dir: str | Path,
    smoke_mode: bool = False,
) -> FoldArtifacts:
    """Train only the selected Training partition; never consume held-out examples."""
    selected_ids = {item.trajectory.metadata.trajectory_id for item in samples}
    if (
        not samples
        or len(selected_ids) != len(samples)
        or not selected_ids <= train_ids
    ):
        raise ValueError(
            "Training samples must be unique and within the Fold Training split"
        )
    if not smoke_mode and selected_ids != train_ids:
        raise ValueError("Formal training requires every Fold Training trajectory")
    if provider.observer.hidden_size != rmb_config.input_dim:
        raise ValueError("Observer and RMB feature dimensions differ")
    verify_manifest(
        manifest,
        samples,
        provider,
        fold=fold,
        partition="train",
        allowed_ids=train_ids,
        dataset_hash=dataset_hash,
        split_hash=split_hash,
    )
    if set(manifest["trajectory_ids"]) != selected_ids:
        raise ValueError("Manifest and Training trajectory IDs differ")
    sample_by_id = {item.trajectory.metadata.trajectory_id: item for item in samples}
    feature_map = {}
    for row in manifest["rows"]:
        identifier, event_id = row["trajectory_id"], row["event_id"]
        record = provider.get(
            create_prediction_input(sample_by_id[identifier].trajectory, event_id)
        )
        if record.input_hash != row["input_hash"]:
            raise ValueError("Observer input hash changed after Manifest generation")
        if (
            row["feature_hash"] is not None
            and record.feature_hash != row["feature_hash"]
        ):
            raise ValueError("Observer feature hash changed after Manifest generation")
        feature_map[(identifier, event_id)] = record.vector
    # Explicit extraction, if enabled, finishes before this final manifest is sealed.
    final_manifest = build_manifest(
        samples,
        provider,
        fold=fold,
        partition="train",
        allowed_ids=train_ids,
        dataset_hash=dataset_hash,
        split_hash=split_hash,
    )
    if final_manifest["missing_features"]:
        raise ValueError("Training Manifest still contains missing Observer features")
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(checkpoint_dir / "training_manifest.json", final_manifest)
    ordered = [
        feature_map[(row["trajectory_id"], row["event_id"])]
        for row in final_manifest["rows"]
    ]
    matrix = np.stack(ordered).astype(np.float32)
    set_seed(rmb_training.seed)
    rmb = MechanismDiscovery(rmb_config)
    rmb_history, optimizer = train_stage_a(rmb, matrix, rmb_training)
    rmb_metadata = save_rmb(
        checkpoint_dir / "rmb",
        rmb,
        optimizer,
        epoch=rmb_training.epochs,
        training=rmb_training,
        provenance=provider.identity,
        training_hash=final_manifest["manifest_hash"],
        fold=fold,
    )
    sequences = build_training_sequences(
        list(samples), feature_map, train_ids, horizons=stage_b_config.horizons
    )
    set_seed(stage_b_training.seed)
    model = TracesScopeAuditor(rmb, stage_b_config)
    stage_b_history, _ = train_scope(model, sequences, train_ids, stage_b_training)
    stage_b_metadata = save_stage_b(
        checkpoint_dir / "stage_b",
        model,
        fold=fold,
        rmb_weights_sha256=rmb_metadata["weights_sha256"],
        observer_provenance=provider.identity,
        training_data_hash=sequence_hash(sequences),
        epoch=stage_b_training.epochs,
    )
    return FoldArtifacts(
        model,
        final_manifest,
        rmb_metadata,
        stage_b_metadata,
        rmb_history,
        stage_b_history,
        checkpoint_dir,
    )


def training_identity(artifacts: FoldArtifacts) -> str:
    content = {
        "manifest_hash": artifacts.manifest["manifest_hash"],
        "rmb_weights_sha256": artifacts.rmb_metadata["weights_sha256"],
        "stage_b_weights_sha256": artifacts.stage_b_metadata["weights_sha256"],
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def make_fold_predictor_factory(
    *,
    folds_dir: str | Path,
    provider_factory: Callable[[int], FeatureProvider],
    dataset_hash: str,
    checkpoint_root: str | Path,
    rmb_config: RMBConfig,
    rmb_training: RMBTrainingConfig,
    stage_b_config: StageBConfig,
    stage_b_training: StageBTrainingConfig,
):
    """One independent predictor per ordered fold for the common CV runner."""
    from src.evaluation.cross_validation import load_fold
    from src.models.traces.predictor import TRACESScopePredictor

    paths = sorted(Path(folds_dir).glob("fold_*.json"))
    if not paths:
        raise ValueError("No fold files found")
    position = 0

    def factory() -> TRACESScopePredictor:
        nonlocal position
        if position >= len(paths):
            raise ValueError("Predictor factory called beyond available folds")
        path = paths[position]
        position += 1
        fold_number = int(path.stem.removeprefix("fold_"))
        split = load_fold(path)
        return TRACESScopePredictor(
            provider_factory(fold_number),
            fold=fold_number,
            train_ids=set(split.train),
            dataset_hash=dataset_hash,
            split_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
            checkpoint_dir=Path(checkpoint_root) / f"fold_{fold_number}",
            rmb_config=rmb_config,
            rmb_training=rmb_training,
            stage_b_config=stage_b_config,
            stage_b_training=stage_b_training,
        )

    return factory
