"""Fold-scoped Scope forecast training; only Training sequences update weights."""

import time

import torch

from src.models.traces.rmb.trainer import resolve_device, set_seed

from .dataset import TrajectorySequence, collate_sequences
from .losses import forecast_loss, monotonicity_diagnostics
from .model import TracesScopeAuditor
from .schema import StageBTrainingConfig


def training_pos_weight(sequences: list[TrajectorySequence]) -> torch.Tensor:
    positives = torch.zeros(sequences[0].labels.shape[1])
    negatives = torch.zeros_like(positives)
    for item in sequences:
        labels = torch.from_numpy(item.labels)
        mask = torch.from_numpy(item.label_mask)
        positives += ((labels == 1) & mask).sum(0)
        negatives += ((labels == 0) & mask).sum(0)
    if (positives == 0).any() or (negatives == 0).any():
        raise ValueError(
            "Cannot compute pos_weight without both classes in every horizon"
        )
    return negatives / positives


def train_scope(
    model: TracesScopeAuditor,
    sequences: list[TrajectorySequence],
    train_ids: set[str],
    config: StageBTrainingConfig,
) -> tuple[list[dict], torch.optim.AdamW]:
    if not sequences or len({item.trajectory_id for item in sequences}) != len(
        sequences
    ):
        raise ValueError("Training requires unique nonempty trajectories")
    if any(item.trajectory_id not in train_ids for item in sequences):
        raise ValueError("Validation/Test trajectories cannot be used for training")
    if any(item.features.shape[1] != model.rmb.config.input_dim for item in sequences):
        raise ValueError("Observer and RMB dimensions differ")
    set_seed(config.seed)
    device = resolve_device(config.device)
    model.to(device)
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
        loss_sum = 0.0
        valid_sum = 0
        diagnostics = {"h1_gt_h3": 0, "h3_gt_h5": 0, "any_violation": 0, "events": 0}
        batches = 0
        for offset in range(0, len(order), config.batch_size):
            batch = collate_sequences(
                [
                    sequences[index]
                    for index in order[offset : offset + config.batch_size]
                ]
            )
            features = batch["features"].to(device)
            padding = batch["padding_mask"].to(device)
            output = model(features, padding)
            loss, valid = forecast_loss(
                output["horizon_logits"],
                batch["labels"].to(device),
                batch["label_mask"].to(device),
                padding,
                pos_weight,
            )
            if valid:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip_norm)
                optimizer.step()
                loss_sum += float(loss.detach().cpu()) * valid
                valid_sum += valid
                batches += 1
            current = monotonicity_diagnostics(
                output["horizon_scores"].detach(), padding
            )
            for key in diagnostics:
                diagnostics[key] += current[key]
        history.append(
            {
                "epoch": epoch,
                "loss": loss_sum / valid_sum if valid_sum else None,
                "valid_labels": valid_sum,
                "updated_batches": batches,
                "seconds": time.perf_counter() - started,
                "monotonicity": {
                    **diagnostics,
                    "violation_rate": diagnostics["any_violation"]
                    / diagnostics["events"]
                    if diagnostics["events"]
                    else 0.0,
                },
            }
        )
    model.eval()
    return history, optimizer
