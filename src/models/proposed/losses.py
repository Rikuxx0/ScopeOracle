"""Masked, numerically bounded BCE on absorption probabilities, not logits."""

import math

import torch


def forecast_probability_loss(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    label_mask: torch.Tensor,
    padding_mask: torch.Tensor,
    *,
    pos_weight: torch.Tensor | None = None,
    epsilon: float = 1e-7,
) -> tuple[torch.Tensor, int]:
    if (
        probabilities.ndim != 3
        or labels.shape != probabilities.shape
        or label_mask.shape != probabilities.shape
        or padding_mask.shape != probabilities.shape[:2]
        or label_mask.dtype != torch.bool
        or padding_mask.dtype != torch.bool
    ):
        raise ValueError("Expected probabilities/labels/mask [batch,time,horizons]")
    if not math.isfinite(epsilon) or not 0 < epsilon < 0.5:
        raise ValueError("Invalid BCE smoothing epsilon")
    if (
        not torch.is_floating_point(probabilities)
        or not torch.isfinite(probabilities).all()
        or not torch.isfinite(labels).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("Nonfinite or invalid probabilities and labels")
    valid = label_mask & padding_mask.unsqueeze(-1)
    if valid.any() and not torch.all((labels[valid] == 0) | (labels[valid] == 1)):
        raise ValueError("Valid Forecast Labels must be binary")
    if pos_weight is not None and (
        pos_weight.shape != (probabilities.shape[-1],)
        or not torch.isfinite(pos_weight).all()
        or (pos_weight < 0).any()
    ):
        raise ValueError("Invalid per-horizon positive weights")
    count = int(valid.sum().item())
    if count == 0:
        return probabilities.sum() * 0, 0
    # Affine smoothing keeps gradients nonzero at exact 0/1; unlike clamp it
    # perturbs every probability by O(epsilon), which is documented.
    smooth = (probabilities + epsilon) / (1 + 2 * epsilon)
    positive = -labels * torch.log(smooth)
    if pos_weight is not None:
        positive = positive * pos_weight
    per_label = positive - (1 - labels) * torch.log1p(-smooth)
    return per_label[valid].sum() / count, count
