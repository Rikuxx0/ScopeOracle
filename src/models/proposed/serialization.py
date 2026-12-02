"""Pickle-free ScopeOracle model and AdamW checkpoint with provenance checks."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig
from src.models.traces.stage_b.schema import StageBConfig, StageBTrainingConfig

from .absorption import validate_chain
from .model import ScopeOracleModel
from .schema import ScopeOracleConfig

FORMAT_VERSION = "scopeoracle-phase9b-1"


def save_checkpoint(
    path: str | Path,
    model: ScopeOracleModel,
    optimizer: torch.optim.AdamW,
    *,
    fold: int,
    seed: int,
    epoch: int,
    observer_provenance: dict,
    rmb_weights_sha256: str,
    training_data_hash: str,
    training: StageBTrainingConfig,
) -> dict:
    if fold < 1 or seed < 0 or epoch < 0 or not observer_provenance:
        raise ValueError("Fold, seed, epoch and Observer provenance are required")
    if len(rmb_weights_sha256) != 64 or len(training_data_hash) != 64:
        raise ValueError("RMB and Training identities must be SHA-256 hashes")
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        f"model.{name}": value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
    }
    state = optimizer.state_dict()
    extras = {}
    for param_id, fields in state["state"].items():
        for name, value in fields.items():
            if isinstance(value, torch.Tensor):
                tensors[f"optimizer.{param_id}.{name}"] = (
                    value.detach().cpu().contiguous()
                )
            else:
                extras.setdefault(str(param_id), {})[name] = value
    weights = base.with_suffix(".safetensors")
    temporary = base.with_suffix(".tmp.safetensors")
    save_file(tensors, str(temporary))
    os.replace(temporary, weights)
    metadata = {
        "format_version": FORMAT_VERSION,
        "fold": fold,
        "seed": seed,
        "epoch": epoch,
        "observer_provenance": observer_provenance,
        "rmb_weights_sha256": rmb_weights_sha256,
        "training_data_hash": training_data_hash,
        "rmb": asdict(model.rmb.config),
        "backbone": asdict(model.config),
        "proposed": asdict(model.proposed_config),
        "training": asdict(training),
        "fixed_absorbing_row": [0.0] * model.proposed_config.num_latent_states + [1.0],
        "forecast_loss": {
            "type": "masked_probability_bce",
            "epsilon": model.proposed_config.bce_epsilon,
        },
        "optimizer": "AdamW",
        "optimizer_param_groups": state["param_groups"],
        "optimizer_non_tensor_state": extras,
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
    expected_fold: int | None = None,
    expected_provenance: dict | None = None,
    expected_rmb_sha256: str | None = None,
    expected_training_hash: str | None = None,
    device: str = "cpu",
) -> tuple[ScopeOracleModel, torch.optim.AdamW, dict]:
    base = Path(path)
    metadata = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    if (
        metadata.get("format_version") != FORMAT_VERSION
        or metadata.get("optimizer") != "AdamW"
    ):
        raise ValueError("Unknown ScopeOracle checkpoint format")
    for key, expected in (
        ("fold", expected_fold),
        ("observer_provenance", expected_provenance),
        ("rmb_weights_sha256", expected_rmb_sha256),
        ("training_data_hash", expected_training_hash),
    ):
        if expected is not None and metadata[key] != expected:
            raise ValueError(f"ScopeOracle checkpoint {key} mismatch")
    weights = base.with_suffix(".safetensors")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != metadata["weights_sha256"]:
        raise ValueError("ScopeOracle checkpoint weights hash mismatch")
    stored = load_file(str(weights), device="cpu")
    rmb = MechanismDiscovery(RMBConfig(**metadata["rmb"]))
    backbone = dict(metadata["backbone"])
    backbone["horizons"] = tuple(backbone["horizons"])
    proposed = dict(metadata["proposed"])
    proposed["horizons"] = tuple(proposed["horizons"])
    model = ScopeOracleModel(
        rmb, StageBConfig(**backbone), ScopeOracleConfig(**proposed)
    )
    model.load_state_dict(
        {
            key.removeprefix("model."): value
            for key, value in stored.items()
            if key.startswith("model.")
        },
        strict=True,
    )
    fixed = [0.0] * model.proposed_config.num_latent_states + [1.0]
    if (
        metadata["fixed_absorbing_row"] != fixed
        or model.forecast_head.transition.absorbing_row.tolist() != fixed
    ):
        raise ValueError("Fixed absorbing row was altered")
    matrix = model.forecast_head.transition()
    k = model.proposed_config.num_latent_states
    initial = torch.full((1, k + 1), 1 / k)
    initial[:, -1] = 0
    validate_chain(initial, matrix)
    if metadata["forecast_loss"] != {
        "type": "masked_probability_bce",
        "epsilon": model.proposed_config.bce_epsilon,
    }:
        raise ValueError("Forecast loss metadata mismatch")
    model.to(device)
    settings = StageBTrainingConfig(**metadata["training"])
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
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
    model.eval()
    return model, optimizer, metadata
