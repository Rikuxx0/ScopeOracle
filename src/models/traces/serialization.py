"""Fold-bound predictor bundle linking independent RMB and Stage-B checkpoints."""

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import torch

from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.pipeline import FoldArtifacts
from src.models.traces.rmb.serialization import load_checkpoint as load_rmb
from src.models.traces.rmb.trainer import resolve_device
from src.models.traces.stage_b.serialization import load_checkpoint as load_stage_b

FORMAT_VERSION = "traces-scope-predictor-v1"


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
    random_seed: int,
    rmb_training: dict,
    stage_b_training: dict,
) -> dict:
    base = Path(path)
    if base.parent.resolve() != artifacts.checkpoint_dir.resolve():
        raise ValueError("Predictor bundle must reside beside its model checkpoints")
    body = {
        "format_version": FORMAT_VERSION,
        "fold": artifacts.manifest["fold"],
        "random_seed": random_seed,
        "dataset_hash": dataset_hash,
        "split_hash": split_hash,
        "training_manifest_hash": artifacts.manifest["manifest_hash"],
        "observer": provider.identity,
        "rmb_checkpoint": "rmb",
        "stage_b_checkpoint": "stage_b",
        "rmb_architecture": artifacts.rmb_metadata["model"],
        "rmb_weights_sha256": artifacts.rmb_metadata["weights_sha256"],
        "stage_b_architecture": artifacts.stage_b_metadata["architecture"],
        "stage_b_weights_sha256": artifacts.stage_b_metadata["weights_sha256"],
        "stage_b_training_hash": artifacts.stage_b_metadata["training_data_hash"],
        "rmb_training": rmb_training,
        "stage_b_training": stage_b_training,
        "horizons": list(artifacts.model.config.horizons),
        "dependency_versions": {
            "python": sys.version.split()[0],
            "torch": importlib.metadata.version("torch"),
            "numpy": importlib.metadata.version("numpy"),
            "safetensors": importlib.metadata.version("safetensors"),
        },
    }
    if (
        artifacts.manifest["dataset_hash"] != dataset_hash
        or artifacts.manifest["split_hash"] != split_hash
        or artifacts.manifest["observer"] != provider.identity
    ):
        raise ValueError("Bundle identity differs from the Training Manifest")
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
    device = str(resolve_device(device))
    payload = json.loads(base.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "bundle_hash" not in payload:
        raise ValueError("Invalid TRACES predictor bundle")
    body = {key: value for key, value in payload.items() if key != "bundle_hash"}
    if (
        _hash(body) != payload["bundle_hash"]
        or payload.get("format_version") != FORMAT_VERSION
    ):
        raise ValueError("TRACES predictor bundle hash or format mismatch")
    for actual, expected, label in (
        (payload["observer"], provider.identity, "Observer"),
        (payload["fold"], expected_fold, "Fold"),
        (payload["dataset_hash"], expected_dataset_hash, "Dataset"),
        (payload["split_hash"], expected_split_hash, "Split"),
    ):
        if expected is not None and actual != expected:
            raise ValueError(f"TRACES predictor {label} mismatch")
    if (payload["rmb_checkpoint"], payload["stage_b_checkpoint"]) != ("rmb", "stage_b"):
        raise ValueError("Unexpected checkpoint references")
    rmb, _, rmb_metadata = load_rmb(
        base.parent / "rmb",
        expected_fold=payload["fold"],
        expected_provenance=provider.identity,
        expected_training_hash=payload["training_manifest_hash"],
        device=device,
    )
    if rmb_metadata["weights_sha256"] != payload["rmb_weights_sha256"]:
        raise ValueError("RMB checkpoint hash differs from predictor bundle")
    model, stage_b_metadata = load_stage_b(
        base.parent / "stage_b",
        expected_fold=payload["fold"],
        expected_rmb_sha256=rmb_metadata["weights_sha256"],
        expected_provenance=provider.identity,
        expected_training_hash=payload["stage_b_training_hash"],
        device=device,
    )
    if stage_b_metadata["weights_sha256"] != payload["stage_b_weights_sha256"]:
        raise ValueError("Stage-B checkpoint hash differs from predictor bundle")
    if any(
        not torch.equal(value, model.rmb.state_dict()[name])
        for name, value in rmb.state_dict().items()
    ):
        raise ValueError("Embedded Stage-B RMB differs from the Fold RMB checkpoint")
    return model, payload
