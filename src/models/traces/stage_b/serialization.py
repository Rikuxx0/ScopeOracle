"""Hash-checked, pickle-free Scope Stage-B checkpoints."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig

from .model import TracesScopeAuditor
from .schema import StageBConfig

FORMAT_VERSION = "traces-scope-stage-b-1"


def save_checkpoint(
    path: str | Path,
    model: TracesScopeAuditor,
    *,
    fold: int,
    rmb_weights_sha256: str,
    observer_provenance: dict,
    training_data_hash: str,
    epoch: int,
) -> dict:
    if fold < 1 or epoch < 0 or not training_data_hash or len(rmb_weights_sha256) != 64:
        raise ValueError("Checkpoint requires fold, epoch, training and RMB identities")
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    weights = base.with_suffix(".safetensors")
    temporary = base.with_suffix(".tmp.safetensors")
    save_file(
        {
            name: value.detach().cpu().contiguous()
            for name, value in model.state_dict().items()
        },
        str(temporary),
    )
    os.replace(temporary, weights)
    metadata = {
        "format_version": FORMAT_VERSION,
        "fold": fold,
        "epoch": epoch,
        "architecture": asdict(model.config),
        "rmb_architecture": asdict(model.rmb.config),
        "rmb_weights_sha256": rmb_weights_sha256,
        "observer_provenance": observer_provenance,
        "training_data_hash": training_data_hash,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
    }
    base.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata


def load_checkpoint(
    path: str | Path,
    *,
    expected_fold: int,
    expected_rmb_sha256: str,
    expected_provenance: dict,
    expected_training_hash: str | None = None,
    device: str = "cpu",
) -> tuple[TracesScopeAuditor, dict]:
    base = Path(path)
    metadata = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    checks = (
        (metadata.get("format_version"), FORMAT_VERSION, "format"),
        (metadata.get("fold"), expected_fold, "fold"),
        (metadata.get("rmb_weights_sha256"), expected_rmb_sha256, "RMB checkpoint"),
        (
            metadata.get("observer_provenance"),
            expected_provenance,
            "Observer provenance",
        ),
    )
    for actual, expected, label in checks:
        if actual != expected:
            raise ValueError(f"Stage-B {label} mismatch")
    if (
        expected_training_hash is not None
        and metadata.get("training_data_hash") != expected_training_hash
    ):
        raise ValueError("Stage-B Training data mismatch")
    weights = base.with_suffix(".safetensors")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != metadata["weights_sha256"]:
        raise ValueError("Stage-B weights checksum mismatch")
    rmb = MechanismDiscovery(RMBConfig(**metadata["rmb_architecture"]))
    architecture = dict(metadata["architecture"])
    architecture["horizons"] = tuple(architecture["horizons"])
    model = TracesScopeAuditor(rmb, StageBConfig(**architecture))
    model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    model.to(device).eval()
    return model, metadata
