"""Fold-scoped ScopeOracle training from verified observed-prefix features."""

import hashlib
import json
import shutil
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from src.dataset.schema import ProcessedSample
from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.manifest import (
    build_manifest,
    load_manifest,
    save_manifest,
    verify_manifest,
)
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig, RMBTrainingConfig
from src.models.traces.rmb.serialization import load_checkpoint as load_rmb
from src.models.traces.rmb.serialization import save_checkpoint as save_rmb
from src.models.traces.rmb.trainer import set_seed, train_stage_a
from src.models.traces.stage_b.dataset import (
    build_training_sequences,
    collate_sequences,
    sequence_hash,
)
from src.models.traces.stage_b.model import TracesCoreAuditor
from src.models.traces.stage_b.schema import StageBConfig, StageBTrainingConfig
from src.simulator.replay import create_prediction_input

from .diagnostics import latent_diagnostics
from .model import ScopeOracleModel, backbone_state, initialize_fair_pair
from .schema import ScopeOracleConfig
from .sequence_diagnostics import sequence_temporal_diagnostics
from .serialization import save_checkpoint as save_model
from .trainer import train_scopeoracle


@dataclass(frozen=True)
class FoldArtifacts:
    model: ScopeOracleModel
    manifest: dict
    rmb_metadata: dict
    model_metadata: dict
    rmb_history: list[dict]
    model_history: list[dict]
    diagnostics: dict
    backbone_initial_sha256: str
    batch_order_sha256: str
    training_sequence_order: tuple[str, ...]
    checkpoint_dir: Path


def backbone_hash(model: TracesCoreAuditor) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(backbone_state(model).items()):
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def batch_order_hash(
    trajectory_ids: Sequence[str], training: StageBTrainingConfig
) -> str:
    digest = hashlib.sha256()
    for epoch in range(1, training.epochs + 1):
        order = torch.randperm(
            len(trajectory_ids),
            generator=torch.Generator().manual_seed(training.seed + epoch),
        ).tolist()
        digest.update(
            json.dumps(
                [trajectory_ids[index] for index in order], separators=(",", ":")
            ).encode()
        )
    return digest.hexdigest()


@torch.no_grad()
def training_diagnostics(model: ScopeOracleModel, sequences) -> dict:
    batch = collate_sequences(sequences)
    device = next(model.parameters()).device
    model.eval()
    padding = batch["padding_mask"].to(device)
    output = model(batch["features"].to(device), padding)
    membership = output["membership"][padding]
    matrix = output["transition_matrix"]
    scores = output["horizon_scores"][padding]
    gaps = matrix[:-1, -1]
    return {
        "source_partition": "train",
        "transition_matrix": matrix.cpu().tolist(),
        "direct_absorption": gaps.cpu().tolist(),
        "direct_absorption_range": float((gaps.max() - gaps.min()).cpu()),
        "latent": latent_diagnostics(membership, matrix),
        "temporal": sequence_temporal_diagnostics(
            output["membership"], matrix, padding
        ),
        "monotonicity_violation_rate": float(
            (
                (scores[:, 0] > scores[:, 1] + 1e-7)
                | (scores[:, 1] > scores[:, 2] + 1e-7)
            )
            .float()
            .mean()
            .cpu()
        )
        if scores.shape[-1] == 3
        else None,
    }


def _get_feature_map(samples, manifest, provider):
    sample_by_id = {item.trajectory.metadata.trajectory_id: item for item in samples}
    feature_map = {}
    for row in manifest["rows"]:
        identifier, event_id = row["trajectory_id"], row["event_id"]
        record = provider.get(
            create_prediction_input(sample_by_id[identifier].trajectory, event_id)
        )
        if record.input_hash != row["input_hash"] or (
            row["feature_hash"] is not None
            and record.feature_hash != row["feature_hash"]
        ):
            raise ValueError("Observer feature differs from Training Manifest")
        feature_map[(identifier, event_id)] = record.vector
    return feature_map


def _shared_rmb(path, manifest, provider, fold, config, training, destination):
    source = Path(path)
    source_manifest = load_manifest(source.parent / "training_manifest.json")
    if source_manifest != manifest:
        raise ValueError("Shared RMB Training Manifest or trajectory set differs")
    rmb, _, metadata = load_rmb(
        source,
        expected_fold=fold,
        expected_provenance=provider.identity,
        expected_training_hash=manifest["manifest_hash"],
    )
    if metadata["model"] != asdict(config) or metadata["training"] != asdict(training):
        raise ValueError("Shared RMB architecture, training settings, or seed differ")
    for suffix in (".json", ".safetensors"):
        target = destination.with_suffix(suffix)
        original = source.with_suffix(suffix)
        if original.resolve() != target.resolve():
            shutil.copy2(original, target)
    return rmb, metadata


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
    proposed_config: ScopeOracleConfig,
    checkpoint_dir: str | Path,
    shared_rmb_checkpoint: str | Path | None = None,
    smoke_mode: bool = False,
) -> FoldArtifacts:
    selected_ids = {item.trajectory.metadata.trajectory_id for item in samples}
    if (
        not samples
        or len(selected_ids) != len(samples)
        or not selected_ids <= train_ids
    ):
        raise ValueError("Training samples must be unique and within Fold Training")
    if not smoke_mode and selected_ids != train_ids:
        raise ValueError("Formal training requires the complete Fold Training set")
    if provider.observer.hidden_size != rmb_config.input_dim:
        raise ValueError("Observer and RMB feature dimensions differ")
    if rmb_training.seed != stage_b_training.seed:
        raise ValueError("RMB and Backbone seeds must match for shared comparison")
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
    feature_map = _get_feature_map(samples, manifest, provider)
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
    destination = Path(checkpoint_dir)
    destination.mkdir(parents=True, exist_ok=True)
    save_manifest(destination / "training_manifest.json", final_manifest)
    if shared_rmb_checkpoint is None:
        matrix = np.stack(
            [
                feature_map[(row["trajectory_id"], row["event_id"])]
                for row in final_manifest["rows"]
            ]
        ).astype(np.float32)
        set_seed(rmb_training.seed)
        rmb = MechanismDiscovery(rmb_config)
        rmb_history, rmb_optimizer = train_stage_a(rmb, matrix, rmb_training)
        rmb_metadata = save_rmb(
            destination / "rmb",
            rmb,
            rmb_optimizer,
            epoch=rmb_training.epochs,
            training=rmb_training,
            provenance=provider.identity,
            training_hash=final_manifest["manifest_hash"],
            fold=fold,
        )
    else:
        rmb, rmb_metadata = _shared_rmb(
            shared_rmb_checkpoint,
            final_manifest,
            provider,
            fold,
            rmb_config,
            rmb_training,
            destination / "rmb",
        )
        rmb_history = []
    sequences = build_training_sequences(
        list(samples), feature_map, train_ids, horizons=stage_b_config.horizons
    )
    direct_reference, model = initialize_fair_pair(
        rmb, stage_b_config, proposed_config, seed=stage_b_training.seed
    )
    initial_hash = backbone_hash(model)
    direct_initial_hash = backbone_hash(direct_reference)
    if initial_hash != direct_initial_hash:
        raise RuntimeError("TRACES and ScopeOracle fresh Backbone hashes differ")
    order_hash = batch_order_hash(
        [item.trajectory_id for item in sequences], stage_b_training
    )
    before = training_diagnostics(model, sequences)
    model_history, optimizer = train_scopeoracle(
        model, sequences, train_ids, stage_b_training
    )
    after = training_diagnostics(model, sequences)
    model_metadata = save_model(
        destination / "scopeoracle",
        model,
        optimizer,
        fold=fold,
        seed=stage_b_training.seed,
        epoch=stage_b_training.epochs,
        observer_provenance=provider.identity,
        rmb_weights_sha256=rmb_metadata["weights_sha256"],
        training_data_hash=sequence_hash(sequences),
        training=stage_b_training,
    )
    diagnostics = {
        "source_partition": "train",
        "fair_comparison": {
            "scopeoracle_backbone_initial_sha256": initial_hash,
            "traces_backbone_initial_sha256": direct_initial_hash,
            "shared_batch_order_sha256": order_hash,
        },
        "before": before,
        "after": after,
        "gradient_history": [item["mean_gradient_norms"] for item in model_history],
    }
    (destination / "diagnostics.json").write_text(
        json.dumps(diagnostics, sort_keys=True, indent=2), encoding="utf-8"
    )
    return FoldArtifacts(
        model,
        final_manifest,
        rmb_metadata,
        model_metadata,
        rmb_history,
        model_history,
        diagnostics,
        initial_hash,
        order_hash,
        tuple(item.trajectory_id for item in sequences),
        destination,
    )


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
    proposed_config: ScopeOracleConfig,
    shared_rmb_root: str | Path | None = None,
):
    from src.evaluation.cross_validation import load_fold

    from .predictor import ScopeOraclePredictor

    paths = sorted(Path(folds_dir).glob("fold_*.json"))
    if not paths:
        raise ValueError("No fold files found")
    position = 0

    def factory() -> ScopeOraclePredictor:
        nonlocal position
        if position >= len(paths):
            raise ValueError("Predictor factory called beyond available folds")
        path = paths[position]
        position += 1
        fold_number = int(path.stem.removeprefix("fold_"))
        split = load_fold(path)
        return ScopeOraclePredictor(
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
            proposed_config=proposed_config,
            shared_rmb_checkpoint=(
                Path(shared_rmb_root) / f"fold_{fold_number}" / "rmb"
                if shared_rmb_root is not None
                else None
            ),
        )

    return factory
