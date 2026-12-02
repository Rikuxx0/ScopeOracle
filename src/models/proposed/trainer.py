"""Forecast-only ScopeOracle training with frozen RMB and masked trajectories."""

import hashlib
import time
from pathlib import Path

import torch
import yaml

from src.models.traces.rmb.trainer import resolve_device, set_seed
from src.models.traces.stage_b.dataset import TrajectorySequence, collate_sequences
from src.models.traces.stage_b.schema import StageBTrainingConfig
from src.models.traces.stage_b.trainer import training_pos_weight

from .losses import forecast_probability_loss
from .model import ScopeOracleModel
from .sequence_diagnostics import sequence_temporal_diagnostics


def load_training_config(path: str | Path) -> StageBTrainingConfig:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("ScopeOracle training config must be a mapping")
    return StageBTrainingConfig(**payload)


def trainable_parameter_names(model: ScopeOracleModel) -> tuple[str, ...]:
    return tuple(
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    )


def _rmb_hash(model: ScopeOracleModel) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.rmb.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _module_gradient_norms(model: ScopeOracleModel) -> dict[str, float]:
    groups = {
        "raw_projection": model.raw_proj.parameters(),
        "input_layer_norm": model.input_ln.parameters(),
        "gru": model.gru.parameters(),
        "state_estimator": model.forecast_head.state_estimator.parameters(),
        "transition_logits": model.forecast_head.transition.parameters(),
    }
    return {
        name: sum(
            float(parameter.grad.detach().norm().cpu()) ** 2
            for parameter in parameters
            if parameter.grad is not None
        )
        ** 0.5
        for name, parameters in groups.items()
    }


def train_scopeoracle(
    model: ScopeOracleModel,
    sequences: list[TrajectorySequence],
    train_ids: set[str],
    config: StageBTrainingConfig,
) -> tuple[list[dict], torch.optim.AdamW]:
    if not sequences or len({item.trajectory_id for item in sequences}) != len(
        sequences
    ):
        raise ValueError("Training requires unique nonempty trajectories")
    if any(item.trajectory_id not in train_ids for item in sequences):
        raise ValueError("Validation/Test trajectories cannot update ScopeOracle")
    if any(item.features.shape[1] != model.rmb.config.input_dim for item in sequences):
        raise ValueError("Observer and RMB feature dimensions differ")
    set_seed(config.seed)
    device = resolve_device(config.device)
    model.to(device)
    frozen_hash = _rmb_hash(model)
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        parameters, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    pos_weight = (
        training_pos_weight(sequences).to(device) if config.use_pos_weight else None
    )
    history = []
    for epoch in range(1, config.epochs + 1):
        generator = torch.Generator().manual_seed(config.seed + epoch)
        order = torch.randperm(len(sequences), generator=generator).tolist()
        model.train()
        started = time.perf_counter()
        total_loss = 0.0
        valid_labels = 0
        updated_batches = 0
        gradient_sums = {
            name: 0.0
            for name in (
                "raw_projection",
                "input_layer_norm",
                "gru",
                "state_estimator",
                "transition_logits",
            )
        }
        first_gradients = None
        temporal_weighted = {"mean_l1": 0.0, "mean_js": 0.0}
        temporal_max = 0.0
        temporal_pairs = 0
        for start in range(0, len(order), config.batch_size):
            batch = collate_sequences(
                [sequences[index] for index in order[start : start + config.batch_size]]
            )
            features = batch["features"].to(device)
            padding = batch["padding_mask"].to(device)
            output = model(features, padding)
            loss, count = forecast_probability_loss(
                output["horizon_probabilities"],
                batch["labels"].to(device),
                batch["label_mask"].to(device),
                padding,
                pos_weight=pos_weight,
                epsilon=model.proposed_config.bce_epsilon,
            )
            temporal = sequence_temporal_diagnostics(
                output["membership"].detach(),
                output["transition_matrix"].detach(),
                padding,
            )
            if temporal["pairs"]:
                temporal_pairs += temporal["pairs"]
                for name in temporal_weighted:
                    temporal_weighted[name] += temporal[name] * temporal["pairs"]
                temporal_max = max(temporal_max, temporal["max_l1"])
            if count == 0:
                continue
            optimizer.zero_grad()
            loss.backward()
            gradients = _module_gradient_norms(model)
            if first_gradients is None:
                first_gradients = gradients.copy()
            for name, value in gradients.items():
                gradient_sums[name] += value
            torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip_norm)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * count
            valid_labels += count
            updated_batches += 1
        if _rmb_hash(model) != frozen_hash:
            raise RuntimeError(
                "Frozen RMB parameters changed during ScopeOracle training"
            )
        history.append(
            {
                "epoch": epoch,
                "loss": total_loss / valid_labels if valid_labels else None,
                "valid_labels": valid_labels,
                "updated_batches": updated_batches,
                "seconds": time.perf_counter() - started,
                "first_batch_gradient_norms": first_gradients,
                "mean_gradient_norms": {
                    name: value / updated_batches if updated_batches else 0.0
                    for name, value in gradient_sums.items()
                },
                "temporal_consistency": {
                    "pairs": temporal_pairs,
                    "mean_l1": temporal_weighted["mean_l1"] / temporal_pairs
                    if temporal_pairs
                    else None,
                    "mean_js": temporal_weighted["mean_js"] / temporal_pairs
                    if temporal_pairs
                    else None,
                    "max_l1": temporal_max if temporal_pairs else None,
                },
            }
        )
    model.eval()
    return history, optimizer
