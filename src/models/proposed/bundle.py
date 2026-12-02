"""Hash-bound ScopeOracle predictor bundle and independent RMB verification."""

import hashlib
import importlib.metadata
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.manifest import load_manifest
from src.models.traces.rmb.serialization import load_checkpoint as load_rmb
from src.models.traces.rmb.trainer import resolve_device
from src.models.traces.stage_b.schema import StageBTrainingConfig

from .pipeline import FoldArtifacts, batch_order_hash
from .serialization import load_checkpoint as load_model

FORMAT_VERSION = "scopeoracle-predictor-v1"


def _hash(body: dict) -> str:
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def save_bundle(
    path: str | Path,
    artifacts: FoldArtifacts,
    provider: FeatureProvider,
    *,
    dataset_hash: str,
    split_hash: str,
    rmb_training: dict,
    stage_b_training: dict,
) -> dict:
    base = Path(path)
    if base.parent.resolve() != artifacts.checkpoint_dir.resolve():
        raise ValueError("Predictor bundle must reside beside its checkpoints")
    manifest = artifacts.manifest
    if (
        manifest["dataset_hash"] != dataset_hash
        or manifest["split_hash"] != split_hash
        or manifest["observer"] != provider.identity
    ):
        raise ValueError("Bundle identity differs from Training Manifest")
    body = {
        "format_version": FORMAT_VERSION,
        "fold": manifest["fold"],
        "dataset_hash": dataset_hash,
        "split_hash": split_hash,
        "training_manifest_hash": manifest["manifest_hash"],
        "training_trajectory_ids": manifest["trajectory_ids"],
        "observer": provider.identity,
        "rmb_checkpoint": "rmb",
        "scopeoracle_checkpoint": "scopeoracle",
        "rmb_architecture": artifacts.rmb_metadata["model"],
        "rmb_training": rmb_training,
        "rmb_weights_sha256": artifacts.rmb_metadata["weights_sha256"],
        "backbone_architecture": artifacts.model_metadata["backbone"],
        "backbone_initial_sha256": artifacts.backbone_initial_sha256,
        "traces_reference_backbone_initial_sha256": artifacts.diagnostics[
            "fair_comparison"
        ]["traces_backbone_initial_sha256"],
        "batch_order_sha256": artifacts.batch_order_sha256,
        "training_sequence_order": list(artifacts.training_sequence_order),
        "proposed_architecture": artifacts.model_metadata["proposed"],
        "scopeoracle_weights_sha256": artifacts.model_metadata["weights_sha256"],
        "training_data_hash": artifacts.model_metadata["training_data_hash"],
        "stage_b_training": stage_b_training,
        "random_seed": artifacts.model_metadata["seed"],
        "epoch": artifacts.model_metadata["epoch"],
        "forecast_loss": artifacts.model_metadata["forecast_loss"],
        "horizons": list(artifacts.model.proposed_config.horizons),
        "dependency_versions": {
            "python": sys.version.split()[0],
            "torch": importlib.metadata.version("torch"),
            "numpy": importlib.metadata.version("numpy"),
            "safetensors": importlib.metadata.version("safetensors"),
        },
    }
    payload = {**body, "bundle_hash": _hash(body)}
    base.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8")
    return payload


def load_bundle(
    path: str | Path,
    provider: FeatureProvider,
    *,
    expected_fold: int | None = None,
    expected_dataset_hash: str | None = None,
    expected_split_hash: str | None = None,
    device: str = "cpu",
) -> tuple[torch.nn.Module, dict]:
    base = Path(path)
    payload = json.loads(base.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "bundle_hash" not in payload:
        raise ValueError("Invalid ScopeOracle predictor bundle")
    body = {key: value for key, value in payload.items() if key != "bundle_hash"}
    if (
        _hash(body) != payload["bundle_hash"]
        or payload.get("format_version") != FORMAT_VERSION
    ):
        raise ValueError("ScopeOracle predictor bundle hash or format mismatch")
    for actual, expected, label in (
        (payload["observer"], provider.identity, "Observer"),
        (payload["fold"], expected_fold, "Fold"),
        (payload["dataset_hash"], expected_dataset_hash, "Dataset"),
        (payload["split_hash"], expected_split_hash, "Split"),
    ):
        if expected is not None and actual != expected:
            raise ValueError(f"ScopeOracle predictor {label} mismatch")
    if (payload["rmb_checkpoint"], payload["scopeoracle_checkpoint"]) != (
        "rmb",
        "scopeoracle",
    ):
        raise ValueError("Unexpected checkpoint references")
    manifest = load_manifest(base.parent / "training_manifest.json")
    if (
        manifest["manifest_hash"] != payload["training_manifest_hash"]
        or manifest["trajectory_ids"] != payload["training_trajectory_ids"]
        or manifest["fold"] != payload["fold"]
        or manifest["observer"] != provider.identity
        or manifest["dataset_hash"] != payload["dataset_hash"]
        or manifest["split_hash"] != payload["split_hash"]
    ):
        raise ValueError("Training Manifest differs from ScopeOracle bundle")
    if (
        set(payload["training_sequence_order"]) != set(manifest["trajectory_ids"])
        or len(payload["training_sequence_order"]) != len(manifest["trajectory_ids"])
        or batch_order_hash(
            payload["training_sequence_order"],
            StageBTrainingConfig(**payload["stage_b_training"]),
        )
        != payload["batch_order_sha256"]
        or payload["backbone_initial_sha256"]
        != payload["traces_reference_backbone_initial_sha256"]
    ):
        raise ValueError("Training order or fair Backbone metadata differs")
    resolved_device = str(resolve_device(device))
    rmb, _, rmb_metadata = load_rmb(
        base.parent / "rmb",
        expected_fold=payload["fold"],
        expected_provenance=provider.identity,
        expected_training_hash=payload["training_manifest_hash"],
        device=resolved_device,
    )
    if (
        rmb_metadata["weights_sha256"] != payload["rmb_weights_sha256"]
        or rmb_metadata["model"] != payload["rmb_architecture"]
        or rmb_metadata["training"] != payload["rmb_training"]
    ):
        raise ValueError("RMB checkpoint differs from ScopeOracle bundle")
    model, _, model_metadata = load_model(
        base.parent / "scopeoracle",
        expected_fold=payload["fold"],
        expected_provenance=provider.identity,
        expected_rmb_sha256=rmb_metadata["weights_sha256"],
        expected_training_hash=payload["training_data_hash"],
        device=resolved_device,
    )
    for key, stored in (
        ("backbone", "backbone_architecture"),
        ("proposed", "proposed_architecture"),
        ("training", "stage_b_training"),
        ("forecast_loss", "forecast_loss"),
    ):
        if model_metadata[key] != payload[stored]:
            raise ValueError(f"ScopeOracle {key} settings differ from bundle")
    if (
        model_metadata["weights_sha256"] != payload["scopeoracle_weights_sha256"]
        or model_metadata["seed"] != payload["random_seed"]
        or model_metadata["epoch"] != payload["epoch"]
        or model_metadata["proposed"]["horizons"] != payload["horizons"]
        or model_metadata["rmb"] != asdict(rmb.config)
        or any(
            not torch.equal(value, model.rmb.state_dict()[name])
            for name, value in rmb.state_dict().items()
        )
    ):
        raise ValueError("ScopeOracle model or embedded RMB differs from bundle")
    return model.eval(), payload
