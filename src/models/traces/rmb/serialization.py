"""Pickle-free RMB checkpoints with model and AdamW state."""

import hashlib
import importlib.metadata
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .model import MechanismDiscovery
from .schema import RMBConfig, RMBTrainingConfig
from .trainer import make_optimizer

FORMAT_VERSION = "traces-rmb-stage-a-1"


def save_checkpoint(
    path: str | Path,
    model: MechanismDiscovery,
    optimizer: torch.optim.AdamW,
    *,
    epoch: int,
    training: RMBTrainingConfig,
    provenance: dict,
    training_hash: str,
    fold: int,
) -> dict:
    if epoch < 0 or not training_hash or fold < 1:
        raise ValueError("Checkpoint requires epoch, Training hash, and fold")
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        f"model.{name}": value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
    }
    optimizer_state = optimizer.state_dict()
    non_tensor_state = {}
    for param_id, state in optimizer_state["state"].items():
        extras = {}
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                tensors[f"optimizer.{param_id}.{key}"] = (
                    value.detach().cpu().contiguous()
                )
            else:
                extras[key] = value
        if extras:
            non_tensor_state[str(param_id)] = extras
    weights_path = base.with_suffix(".safetensors")
    temp_path = weights_path.with_suffix(".tmp.safetensors")
    save_file(tensors, str(temp_path))
    os.replace(temp_path, weights_path)
    weights_hash = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    metadata = {
        "format_version": FORMAT_VERSION,
        "fold": fold,
        "epoch": epoch,
        "model": asdict(model.config),
        "training": asdict(training),
        "provenance": provenance,
        "training_data_hash": training_hash,
        "optimizer": "AdamW",
        "optimizer_param_groups": optimizer_state["param_groups"],
        "optimizer_non_tensor_state": non_tensor_state,
        "torch_version": torch.__version__,
        "dependency_versions": {
            "python": sys.version.split()[0],
            "torch": importlib.metadata.version("torch"),
            "numpy": importlib.metadata.version("numpy"),
            "safetensors": importlib.metadata.version("safetensors"),
        },
        "weights_sha256": weights_hash,
    }
    base.with_suffix(".json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2), encoding="utf-8"
    )
    return metadata


def load_checkpoint(
    path: str | Path,
    *,
    expected_fold: int | None = None,
    expected_provenance: dict | None = None,
    expected_training_hash: str | None = None,
    device: str = "cpu",
) -> tuple[MechanismDiscovery, torch.optim.AdamW, dict]:
    base = Path(path)
    metadata = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    if (
        metadata.get("format_version") != FORMAT_VERSION
        or metadata.get("optimizer") != "AdamW"
    ):
        raise ValueError("Unknown RMB checkpoint format")
    for value, expected, label in (
        (metadata["fold"], expected_fold, "fold"),
        (metadata["provenance"], expected_provenance, "provenance"),
        (metadata["training_data_hash"], expected_training_hash, "Training hash"),
    ):
        if expected is not None and value != expected:
            raise ValueError(f"RMB checkpoint {label} mismatch")
    weights_path = base.with_suffix(".safetensors")
    if (
        hashlib.sha256(weights_path.read_bytes()).hexdigest()
        != metadata["weights_sha256"]
    ):
        raise ValueError("RMB checkpoint weights hash mismatch")
    stored = load_file(str(weights_path), device="cpu")
    model = MechanismDiscovery(RMBConfig(**metadata["model"]))
    model_state = {
        key.removeprefix("model."): value
        for key, value in stored.items()
        if key.startswith("model.")
    }
    model.load_state_dict(model_state, strict=True)
    model.to(device)
    optimizer = make_optimizer(model, RMBTrainingConfig(**metadata["training"]))
    state = {
        int(key): value for key, value in metadata["optimizer_non_tensor_state"].items()
    }
    for key, value in stored.items():
        if key.startswith("optimizer."):
            _, param_id, field = key.split(".", 2)
            state.setdefault(int(param_id), {})[field] = value
    optimizer.load_state_dict(
        {"state": state, "param_groups": metadata["optimizer_param_groups"]}
    )
    return model, optimizer, metadata
