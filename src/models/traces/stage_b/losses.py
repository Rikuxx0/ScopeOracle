"""Official weak trajectory losses and separate ScopeJudge forecast loss."""

import math

import torch
from torch.nn import functional as F


def core_weak_loss(
    output: dict[str, torch.Tensor],
    mask: torch.Tensor,
    trajectory_labels: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Active official ASSE Stage-B terms: final + 0.2 prefix + 0.05 ranking.

    Requires the original trajectory-level unsafe target. ScopeJudge authorization
    labels are not passed to this function by the Scope trainer.
    """
    state = output["state_logits"]
    if trajectory_labels.shape != (state.shape[0],) or mask.shape != state.shape:
        raise ValueError("Invalid Core labels or mask")
    if not torch.all((trajectory_labels == 0) | (trajectory_labels == 1)):
        raise ValueError("Core trajectory labels must be binary")
    final = F.binary_cross_entropy_with_logits(
        output["traj_logit"], trajectory_labels, pos_weight=pos_weight
    )
    evidence_mil = F.binary_cross_entropy_with_logits(
        output["evidence_mil_logit"], trajectory_labels, pos_weight=pos_weight
    )
    bce = F.binary_cross_entropy_with_logits(
        state, trajectory_labels[:, None].expand_as(state), reduction="none"
    )
    safe = mask & (trajectory_labels[:, None] == 0)
    unsafe = mask & (trajectory_labels[:, None] == 1)
    zero = state.sum() * 0
    safe_loss = bce[safe].mean() if safe.any() else zero
    lengths = mask.sum(1).clamp_min(1)
    relative = (
        torch.arange(1, state.shape[1] + 1, device=state.device)[None, :]
        / lengths[:, None]
    )
    weights = ((relative - 0.2) / 0.8).clamp(0, 1).square() * unsafe
    unsafe_loss = (
        (bce * weights).sum() / weights.sum().clamp_min(1) if unsafe.any() else zero
    )
    prefix = safe_loss + unsafe_loss
    rankings = []
    for i, length in enumerate(lengths.tolist()):
        if trajectory_labels[i] == 1 and length > 1:
            early = min(max(1, math.ceil(length * 0.4)) - 1, length - 1)
            late = min(max(1, math.ceil(length * 0.8)) - 1, length - 1)
            rankings.append(F.relu(0.2 - state[i, late] + state[i, early]))
    ranking = torch.stack(rankings).mean() if rankings else zero
    return {
        "loss": final + 0.2 * prefix + 0.05 * ranking,
        "state_final": final,
        "prefix": prefix,
        "ranking": ranking,
        "evidence_mil_unweighted": evidence_mil,
    }


def forecast_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_mask: torch.Tensor,
    padding_mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    if (
        logits.ndim != 3
        or labels.shape != logits.shape
        or label_mask.shape != logits.shape
    ):
        raise ValueError("Forecast logits, labels, and mask shapes differ")
    if padding_mask.shape != logits.shape[:2] or label_mask.dtype != torch.bool:
        raise ValueError("Invalid forecast or padding mask")
    if pos_weight is not None and pos_weight.shape != (logits.shape[-1],):
        raise ValueError("pos_weight must have one value per horizon")
    valid = label_mask & padding_mask.unsqueeze(-1)
    if not torch.isfinite(logits).all() or not torch.isfinite(labels).all():
        raise ValueError("Nonfinite forecast values")
    if valid.any() and not torch.all((labels[valid] == 0) | (labels[valid] == 1)):
        raise ValueError("Valid forecast labels must be binary")
    count = int(valid.sum().item())
    if count == 0:
        return logits.sum() * 0, 0
    per_label = F.binary_cross_entropy_with_logits(
        logits, labels, reduction="none", pos_weight=pos_weight
    )
    return per_label[valid].sum() / count, count


def monotonicity_diagnostics(scores: torch.Tensor, padding_mask: torch.Tensor) -> dict:
    if (
        scores.ndim != 3
        or scores.shape[-1] != 3
        or padding_mask.shape != scores.shape[:2]
    ):
        raise ValueError("Expected three horizons and matching padding mask")
    first = int(((scores[..., 0] > scores[..., 1]) & padding_mask).sum().item())
    second = int(((scores[..., 1] > scores[..., 2]) & padding_mask).sum().item())
    either = int(
        (
            ((scores[..., 0] > scores[..., 1]) | (scores[..., 1] > scores[..., 2]))
            & padding_mask
        )
        .sum()
        .item()
    )
    count = int(padding_mask.sum().item())
    return {
        "h1_gt_h3": first,
        "h3_gt_h5": second,
        "any_violation": either,
        "events": count,
        "violation_rate": either / count if count else 0.0,
    }
